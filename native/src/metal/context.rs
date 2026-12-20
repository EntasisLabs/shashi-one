pub const CHUNK: usize = 128;
use crate::{
    archive::{check, Result},
    gpu::*,
};

pub const MAX_INPUT: usize = 131072;
pub const MAX_OUTPUT: usize = 8192;
pub const BODY: usize = 8 * 1024 * 1024;
pub const SMALL: usize = 2048;
const ROW: usize = 2048; // 4 heads * 256 dimensions * 2 bytes
const SINK: usize = 128;
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    #[default]
    Bf16,
    Geo8,
    Geo4,
}
impl Mode {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "bf16" => Ok(Self::Bf16),
            "geo8" => Ok(Self::Geo8),
            "geo4" => Ok(Self::Geo4),
            _ => Err("expected --kv bf16, geo8 or geo4".into()),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Geo8 => "geo8",
            Self::Geo4 => "geo4",
        }
    }
    pub fn bits(self) -> usize {
        match self {
            Self::Bf16 => 0,
            Self::Geo8 => 8,
            Self::Geo4 => 4,
        }
    }
}
#[derive(Debug)]
pub struct Plan {
    pub mode: Mode,
    pub slots: usize,
    pub cold: usize,
    pub draft: usize,
}
impl Plan {
    pub fn new(input: usize, limit: usize, requested: Mode) -> Result<Self> {
        check(
            (1..=MAX_INPUT).contains(&input),
            "formatted input must contain 1 to 131072 tokens",
        )?;
        check(
            (1..=MAX_OUTPUT).contains(&limit),
            "output limit must be 1 to 8192 tokens",
        )?;
        let slots = (input + limit - 1).next_multiple_of(128);
        let mode = if input > 8192 && limit > 1 {
            requested
        } else {
            Mode::Bf16
        };
        let cold = if mode.bits() > 0 {
            (input - 512) / 1024 * 1024
        } else {
            0
        };
        let draft = ((input - 1) % 128 + limit).next_multiple_of(128);
        Ok(Self {
            mode,
            slots,
            cold,
            draft,
        })
    }
    pub fn packed_bytes(&self) -> usize {
        self.cold * (128 * self.mode.bits() + 8)
    }
    pub fn kv_bytes(&self) -> usize {
        16 * ((self.slots - self.cold) * ROW + self.packed_bytes())
    }
}
pub struct History {
    pub count: u32,
    pub bits: u32,
    pub key: B,
    pub value: B,
}
impl History {
    pub fn new() -> Self {
        Self {
            count: 0,
            bits: 0,
            key: alloc(1),
            value: alloc(1),
        }
    }
    pub fn reset(&mut self, k: B, v: B, slots: usize) -> Result<()> {
        self.count = 0;
        self.bits = 0;
        for b in [self.key, self.value] {
            replace(b, 4, 0, 0, 0)?;
        }
        for b in [k, v] {
            replace(b, slots * ROW, 0, 0, 0)?;
        }
        Ok(())
    }
    pub fn freeze(&mut self, k: B, v: B, plan: &Plan, input: usize) -> Result<()> {
        let n = plan.cold;
        if n == 0 {
            return Ok(());
        }
        let bits = plan.mode.bits();
        for (dense, packed) in [(k, self.key), (v, self.value)] {
            replace(packed, plan.packed_bytes(), 0, 0, 0)?;
            begin();
            call(
                K::Freeze,
                (4 * n) as u32,
                n as u32,
                bits as u32,
                &[dense, packed],
            );
            end()?;
            replace(
                dense,
                (plan.slots - n) * ROW,
                SINK * ROW,
                n * ROW,
                (input - n - SINK) * ROW,
            )?;
        }
        self.count = n as u32;
        self.bits = bits as u32;
        Ok(())
    }
}
pub struct Attention {
    pub logits: B,
    pub tiles: B,
}
impl Attention {
    pub fn new() -> Self {
        Self {
            logits: alloc(1),
            tiles: alloc(1),
        }
    }
    pub fn reserve(&self, input: usize, slots: usize, draft: bool) -> Result<()> {
        let dense = if draft { 4 } else { 128 };
        let small = dense * 16 * slots.min(SMALL + 128) * 4;
        let stripe = if !draft && input > SMALL {
            512 * input.next_multiple_of(128) * 2
        } else {
            0
        };
        let parts = if slots > SMALL {
            4 * 16 * slots.div_ceil(128) * 258 * 4
        } else {
            4
        };
        replace(self.logits, small.max(stripe), 0, 0, 0)?;
        replace(self.tiles, parts, 0, 0, 0)
    }
    pub fn chunk(&self, pos: u32, m: u32, [q, qbuf, k, v, y]: [B; 5]) {
        let stride = (pos + m).next_multiple_of(128);
        let splits = stride.div_ceil(2048);
        call(K::ChunkQ, 128 * 4096 / 32, pos, m, &[q, qbuf]);
        for h in [0, 4, 8, 12] {
            let p = [pos, m, stride, h];
            dispatch(K::ChunkScores, stride, 128, p, &[qbuf, k, self.logits]);
            dispatch(K::ChunkSoft, 512, 256, p, &[self.logits]);
            dispatch(
                K::ChunkPV,
                256 * splits,
                128,
                p,
                &[self.logits, v, self.tiles],
            );
            dispatch(K::ChunkJoin, 4096, 32, p, &[q, self.tiles, y]);
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn budgets() {
        for (n, t) in [(0, 1), (1, 0), (MAX_INPUT + 1, 1), (1, MAX_OUTPUT + 1)] {
            assert!(Plan::new(n, t, Mode::Geo4).is_err());
        }
        let p = Plan::new(MAX_INPUT, MAX_OUTPUT, Mode::Geo4).unwrap();
        assert_eq!((p.slots, p.cold, p.draft), (139264, 130048, 8320));
        assert_eq!(p.kv_bytes(), 16 * (9216 * 2048 + 130048 * 520));
        for (n, t) in [(8192, 2), (10000, 1)] {
            assert_eq!(Plan::new(n, t, Mode::Geo8).unwrap().mode, Mode::Bf16);
        }
        assert_eq!(Plan::new(8193, 2, Mode::Geo8).unwrap().cold, 7168);
    }

    // Exercises the actual Metal kernels at the last supported positions
    // without requiring a model download or token-by-token generation.
    #[test]
    #[ignore = "requires Apple Metal and about 1 GB of temporary buffers"]
    fn metal_ceiling() -> Result<()> {
        use half::bf16;
        init()?;
        let mut h = History::new();
        let a = Attention::new();
        let k = alloc(1);
        let v = alloc(1);
        let qbuf = alloc(128 * 4096);
        let out = alloc(128 * 4096);
        let mut query = vec![0f32; 128 * 8192];
        for row in query.chunks_mut(512) {
            row[0] = 16.;
        }
        let q = upload(&query);
        let max = MAX_INPUT + MAX_OUTPUT;
        for mode in [Mode::Bf16, Mode::Geo8, Mode::Geo4] {
            let p = Plan::new(MAX_INPUT, MAX_OUTPUT, mode)?;
            a.reserve(MAX_INPUT, p.slots, false)?;
            h.reset(k, v, p.slots)?;
            zero(k);
            zero(v);
            // One sparse key in cold history, one in each exact region.
            let write = |b: B, row: usize, head: usize, j: usize, x: f32| {
                assert!(row < p.slots);
                unsafe {
                    gpu_ptr(b)
                        .cast::<bf16>()
                        .add(row * 1024 + head * 256 + j)
                        .write(bf16::from_f32(x));
                }
            };
            for head in 0..4 {
                for (t, scale) in [(42, 1.), (73248, 3.), (MAX_INPUT - 2, -1.)] {
                    write(k, t, head, 0, 12.);
                    write(v, t, head, 23 + head, scale);
                }
            }
            let read = |row: usize, j: usize| unsafe { gpu_ptr(out).add(row * 256 + j).read() };
            let verify = |n: usize, strong: usize, value: f32, row: usize| {
                let expected =
                    0.5 * value / (strong as f32 + ((n - strong) as f32) * (-12f32).exp());
                let actual = read(row, 23 + (row % 16) / 4);
                assert!(
                    (actual - expected).abs() < 0.009,
                    "{mode:?} row {row} got {actual}, expected {expected}"
                );
                assert!(read(row, 170).abs() < 0.002);
            };
            if mode == Mode::Bf16 {
                begin();
                a.chunk((MAX_INPUT - 128) as u32, 128, [q, qbuf, k, v, out]);
                end()?;
                for row in 0..128 * 16 {
                    let late = row / 16 >= 126;
                    verify(
                        MAX_INPUT - 127 + row / 16,
                        if late { 3 } else { 2 },
                        if late { 3. } else { 4. },
                        row,
                    );
                }
            }
            h.freeze(k, v, &p, MAX_INPUT)?;
            // Simulate a full reply. Test that only preceding keys, including
            // the last generated key in each causal row, contribute.
            for head in 0..4 {
                for j in 0..4 {
                    write(k, max - 4 - p.cold + j, head, 0, 12.);
                    write(v, max - 4 - p.cold + j, head, 23 + head, 2.);
                }
            }
            for m in 1..=4u32 {
                let param = [(max - 4) as u32, m, h.count, h.bits];
                begin();
                dispatch(
                    K::Tile,
                    16 * m * (max as u32 / 128),
                    32,
                    param,
                    &[q, k, v, h.key, h.value, a.tiles],
                );
                dispatch(K::Merge, 16 * m, 32, param, &[q, a.tiles, out]);
                end()?;
                for row in 0..16 * m as usize {
                    verify(
                        max - 3 + row / 16,
                        4 + row / 16,
                        5. + 2. * (row / 16) as f32,
                        row,
                    );
                }
            }
            eprintln!("{} cache at {max} slots passed", mode.name());
        }
        Ok(())
    }
}
