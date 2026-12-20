use crate::{
    archive::{check, Bundle, Result},
    gpu::*,
};
use half::{bf16, f16};
use std::collections::HashMap;
pub fn bf(x: f32) -> f32 {
    bf16::from_f32(x).to_f32()
}
pub struct Tensor<'a> {
    pub data: &'a [u8],
    tag: String,
    pub dims: Vec<usize>,
}
pub type Map<'a> = HashMap<String, Tensor<'a>>;
pub fn tensors(data: &[u8]) -> Map<'_> {
    let size = u64::from_le_bytes(data[..8].try_into().unwrap()) as usize;
    let obj: serde_json::Value = serde_json::from_slice(&data[8..8 + size]).unwrap();
    let body = &data[8 + size..];
    obj.as_object()
        .unwrap()
        .iter()
        .filter(|(k, _)| *k != "__metadata__")
        .map(|(k, v)| {
            let off = &v["data_offsets"];
            let t = Tensor {
                tag: v["dtype"].as_str().unwrap().into(),
                data: &body[off[0].as_u64().unwrap() as usize..off[1].as_u64().unwrap() as usize],
                dims: serde_json::from_value(v["shape"].clone()).unwrap(),
            };
            (k.clone(), t)
        })
        .collect()
}
fn floats(d: &[u8]) -> Vec<f32> {
    d.as_chunks::<4>()
        .0
        .iter()
        .map(|&x| f32::from_le_bytes(x))
        .collect()
}
impl Tensor<'_> {
    pub fn f(&self) -> Vec<f32> {
        match self.tag.as_str() {
            "F32" => floats(self.data),
            "BF16" => self
                .data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&p| bf16::from_le_bytes(p).to_f32())
                .collect(),
            "F16" => self
                .data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&p| f16::from_le_bytes(p).to_f32())
                .collect(),
            dtype => panic!("unexpected dtype {dtype}"),
        }
    }
    pub fn gpu(&self) -> B {
        upload(&self.f())
    }
}
// Inputs already contain BF16 values. Keep those exact bits on the
// device and promote only in registers where the dot products need FP32.
fn compact(v: &[f32]) -> B {
    let data: Vec<bf16> = v.iter().copied().map(bf16::from_f32).collect();
    debug_assert!(data.iter().zip(v).all(|(a, b)| a.to_f32() == *b));
    upload(&data)
}
fn transpose(x: &[f32], k: usize) -> Vec<f32> {
    let n = x.len() / k;
    let mut y = vec![0.; x.len()];
    for i in 0..n {
        for j in 0..k {
            y[j * n + i] = x[i * k + j];
        }
    }
    y
}
pub struct Adapter {
    ids: B,
    factor: B,
    frame: B,
    scale: B,
}
impl Adapter {
    pub fn load(data: &[u8], i: usize) -> Self {
        // Pinned V11 has four uncompressed, little-endian arrays with 128-byte NPY headers.
        let array = |name: &str, n: usize| {
            let name = name.as_bytes();
            let offset = data.windows(name.len()).position(|s| s == name).unwrap() + name.len();
            let j = data[offset..]
                .windows(6)
                .position(|s| s == b"\x93NUMPY")
                .unwrap()
                + offset;
            &data[j + 128..j + 128 + n * 4]
        };
        let factor = transpose(
            &floats(array("factor.npy", 65536))[i * 32768..(i + 1) * 32768],
            64,
        );
        let frame = floats(array("frame.npy", 131072));
        Self {
            ids: upload(&array("columns.npy", 1024)[i * 2048..(i + 1) * 2048]),
            factor: upload(&factor.into_iter().map(bf).collect::<Vec<_>>()),
            frame: upload(&frame.into_iter().map(bf).collect::<Vec<_>>()),
            scale: upload(array("scale.npy", 1)),
        }
    }
    pub fn run(&self, x: B, y: B, rank: B, m: u32) {
        run(K::Adjust, 64 * m, &[x, self.ids, self.factor, rank]);
        run(K::Frame, 128 * m, &[y, rank, self.frame, self.scale]);
    }
}
pub struct Scratch {
    z: B,

    q: B,
    step: B,
    pub rank: B,
}
impl Scratch {
    pub fn new(rows: usize) -> Self {
        Self {
            z: alloc(12288 * rows / 2),
            q: alloc(4 * 12288 / 4),
            step: alloc(4),
            rank: alloc(64 * rows),
        }
    }
}

// Expand MTP's little-endian 3-bit codes once. Its original affine
// scales and offsets then work unchanged with the 4-bit Metal kernel.
fn widen(bytes: &[u8]) -> Vec<u32> {
    assert!(bytes.len().is_multiple_of(3));
    bytes
        .as_chunks::<3>()
        .0
        .iter()
        .map(|&[a, b, c]| {
            let w = u32::from_le_bytes([a, b, c, 0]);
            (0..8).fold(0, |v, j| v | ((w >> (3 * j) & 7) << (4 * j)))
        })
        .collect()
}
pub enum Mat {
    Affine {
        n: u32,
        k: u32,
        w: B,
        s: B,
        b: B,
    },
    Pair {
        n: u32,
        k: u32,
        bits: u32,
        code: B,
        levels: B,
        book: B,
        row: B,
        lut: B,
        table: B,
        inv: B,
        factor: B,
        u: B,
        v: B,
    },
}
impl Mat {
    pub fn load(d: &Map, name: &str, tables: &Map, layer: usize) -> Self {
        let key = |suffix: &str| {
            if name.is_empty() {
                suffix.to_owned()
            } else {
                format!("{name}.{suffix}")
            }
        };
        let get = |s: &str| &d[&key(s)];
        if !d.contains_key(&key("code")) {
            let w = get("weight");
            let n = w.dims[0] as u32;
            let k = get("scales").dims[1] as u32 * 64;
            assert_eq!(get("scales").tag, "BF16");
            assert_eq!(get("biases").tag, "BF16");
            let weights = if w.dims[1] * 8 == k as usize {
                upload(w.data)
            } else {
                assert_eq!(w.dims[1] * 32, k as usize * 3);
                upload(&widen(w.data))
            };
            return Self::Affine {
                n,
                k,
                w: weights,
                s: upload(get("scales").data),
                b: upload(get("biases").data),
            };
        }
        let n = get("code").dims[0] as u32;
        let k = get("inv").dims[0] as u32;
        let bits = get("table").dims[0].ilog2();
        assert!((bits == 5 || bits == 6) && get("code").dims[1] == (k * bits / 16) as usize);
        let step = tables[&format!("{layer}.{name}.step")].f()[0];
        let book = &tables[&format!("{layer}.{name}.book")];
        assert_eq!(book.data.len(), (16 << bits) * 4);
        let factor = get("row")
            .f()
            .into_iter()
            .map(|f| f * step)
            .collect::<Vec<f32>>();
        let residual = |s: &str| {
            let scales = get(&format!("{s}s")).f();
            let x = get(s).data;
            assert_eq!(scales.len(), 16);
            x.iter()
                .enumerate()
                .map(|(i, &a)| bf(f16::from_f32(a as i8 as f32 * scales[i % 16]).to_f32()))
                .collect::<Vec<_>>()
        };
        let c = get("code").data;
        let l = get("levels").data;
        let (code, levels) = if bits == 5 {
            planes(c, l, k as usize / 8)
        } else {
            (upload(c), upload(l))
        };
        let carrier = book
            .data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&a| {
                let x = i16::from_le_bytes(a) as f32;
                let y = f16::from_f32(x);
                assert_eq!(x, y.to_f32());
                y
            })
            .collect::<Vec<_>>();
        Self::Pair {
            n,
            k,
            bits,
            code,
            levels,
            book: upload(&carrier),
            row: upload(get("row").data),
            lut: upload(get("lut").data),
            table: upload(get("table").data),
            inv: compact(&get("inv").f()),
            factor: upload(&factor),
            u: compact(&residual("u")),
            v: compact(&transpose(&residual("v"), 16)),
        }
    }

    pub fn dot(&self, x: B, y: B, s: &Scratch, m: u32) {
        match *self {
            Self::Affine { n, k, w, s, b } => {
                if m > 4 {
                    dispatch(
                        K::AffPrompt,
                        n / 32 * m.div_ceil(32),
                        128,
                        [k, n, m, 0],
                        &[w, s, b, x, y],
                    );
                } else {
                    let op = [K::Aff1, K::Aff2, K::Aff3, K::Aff4][m as usize - 1];
                    dispatch(op, n / 8, 64, [k, n, m, 0], &[w, s, b, x, y]);
                }
            }
            Self::Pair {
                n,
                k,
                bits,
                code,
                levels,
                book,
                inv,
                factor,
                u,
                v,
                row,
                lut,
                table,
            } => {
                let p = [k, n, m, bits];
                dispatch(
                    K::Prepare,
                    m * 17,
                    256,
                    p,
                    &[x, v, inv, s.rank, s.q, s.step, s.z],
                );
                if m <= 4 {
                    let ops = if bits == 5 {
                        [K::Pair51, K::Pair52, K::Pair53, K::Pair54]
                    } else {
                        [K::Pair61, K::Pair62, K::Pair63, K::Pair64]
                    };
                    dispatch(
                        ops[m as usize - 1],
                        n / if m == 4 { 8 } else { 16 },
                        64,
                        p,
                        &[code, levels, book, s.q, s.step, factor, s.rank, u, y],
                    );
                } else {
                    dispatch(
                        K::Prefill,
                        n / 32 * m.div_ceil(32),
                        128,
                        p,
                        &[code, levels, row, lut, table, s.z, y],
                    );
                    dispatch(K::Correct, n / 32 * m, 32, p, &[y, s.rank, u]);
                }
            }
        }
    }
}
const VOCAB: usize = 248320;
fn slots(hot: &Tensor) -> Vec<usize> {
    let mut rows = vec![usize::MAX; VOCAB];
    for (i, &a) in hot.data.as_chunks::<4>().0.iter().enumerate() {
        rows[u32::from_le_bytes(a) as usize] = i
    }
    let mut cold = hot.dims[0];
    for row in &mut rows {
        if *row == usize::MAX {
            *row = cold;
            cold += 1;
        }
    }
    assert_eq!(cold, VOCAB);
    rows
}
fn gains(levels: &Tensor) -> Vec<f32> {
    let lut: Vec<_> = (0..256)
        .map(|i| bf(((i as f32 - 192.) / 16.).exp2()))
        .collect();
    levels.data.iter().map(|&i| lut[i as usize]).collect()
}
pub struct Embedding {
    slot: Vec<usize>,
    codes: Vec<u8>,
    gain: Vec<f32>,
    weight: Vec<u8>,
    scale: Vec<f32>,
    bias: Vec<f32>,
}
impl Embedding {
    pub fn load(bundle: &Bundle) -> Result<Self> {
        let raw = bundle.read("embed.safetensors.ans")?;
        let t = tensors(&raw);
        Ok(Self {
            slot: slots(&t["hot"]),
            codes: t["codes"].data.to_vec(),
            gain: gains(&t["levels"]),
            weight: t["weight"].data.to_vec(),
            scale: t["scales"].f(),
            bias: t["biases"].f(),
        })
    }
    pub fn embed(&self, id: u32, h: B, row: usize) {
        let mut x = [0f32; 4096];
        let r = self.slot[id as usize];
        for (j, val) in x.iter_mut().enumerate() {
            *val = if r < 32000 {
                let q = (self.weight[2048 * r + j / 2] >> (4 * (j % 2))) & 15;
                let s = 64 * r + j / 64;
                bf(q as f32 * self.scale[s] + self.bias[s])
            } else {
                let r = r - 32000;
                let q = self.codes[820 * r + j / 5] / [1, 3, 9, 27, 81][j % 5] % 3;
                (q as f32 - 1.) * self.gain[16 * r + j / 256]
            }
        }
        unsafe { input(h, row, &x) }
    }
}
pub struct Head {
    ids: B,
    partial: B,
    picks: B,
    pub norm: B,
    hot: Mat,
    sums: B,
    packed: B,
    gain: B,
    basis: B,
    u: B,
    scale: B,
    a: B,
    b: B,
}
impl Head {
    pub fn load(bundle: &Bundle) -> Result<Self> {
        let norm = tensors(&bundle.read("norm.safetensors")?)["weight"].gpu();
        let raw = bundle.read("head.safetensors.ans")?;
        let t = tensors(&raw);
        let patch = bundle.read("cold.safetensors")?;
        let c = tensors(&patch);
        let mut u = Vec::new();
        for q in c["coeff"].data.as_chunks::<4>().0 {
            for shift in [0, 4] {
                for &x in q {
                    u.push(((x >> shift) & 15) as i8 - 8);
                }
            }
        }
        // Expand 5 base-3 digits into ten bits, then group eight symbols per u16.
        let lut: Vec<u32> = (0u32..256)
            .map(|q| (0..5).map(|i| ((q / 3u32.pow(i)) % 3) << (i * 2)).sum())
            .collect();
        let mut packed = Vec::with_capacity(219320 * 512);
        for row in t["codes"].data.as_chunks::<820>().0 {
            let mut v = 0;
            let mut n = 0;
            for &code in row {
                v |= lut[code as usize] << n;
                n += 10;
                if n >= 16 {
                    packed.push(v as u16);
                    v >>= 16;
                    n -= 16;
                }
            }
        }
        check(packed.len() == 219320 * 512, "bad vocabulary")?;
        let mut ids = vec![0u32; VOCAB];
        for (id, r) in slots(&t["hot"]).into_iter().enumerate() {
            ids[r] = id as u32;
        }
        Ok(Self {
            norm,
            ids: upload(&ids),
            partial: alloc(4 * 1024 * 2),
            picks: alloc(4),
            hot: Mat::load(&t, "", &Map::new(), 0),
            sums: alloc(4 * 256),
            packed: upload(&packed),
            gain: compact(&gains(&t["levels"])),
            basis: upload(&transpose(&c["basis"].f(), 8)),
            u: upload(&u),
            scale: c["scale"].gpu(),
            a: alloc(29000 * 4),
            b: alloc(219320 * 4),
        })
    }

    pub fn score(&self, x: B, s: &Scratch, m: u32, draft: bool) {
        assert!((1..=4).contains(&m));
        self.hot.dot(x, self.a, s, m);
        if !draft {
            run(K::Sums, 8 * m, &[x, self.sums]);
            run(K::Basis, 8 * m, &[x, self.basis, s.rank]);
            let op = [K::Cold1, K::Cold2, K::Cold3, K::Cold4][m as usize - 1];
            dispatch(
                op,
                219320 / 8,
                64,
                [4096, 219320, m, 0],
                &[self.packed, self.gain, self.sums, x, self.b],
            );
        }
        let (rows, groups) = if draft {
            (29000, 128)
        } else {
            (VOCAB as u32, 1024)
        };
        call(
            K::Select,
            groups * m,
            rows,
            groups,
            &[
                self.a,
                self.b,
                s.rank,
                self.u,
                self.scale,
                self.ids,
                self.partial,
            ],
        );
        call(K::Winner, m, rows, groups, &[self.partial, self.picks]);
    }
    pub fn draft_margin(&self) {
        dispatch(K::Margin, 1, 256, [0; 4], &[self.a, self.ids, self.picks]);
    }
    pub fn margin(&self) -> (u32, f32) {
        let v = unsafe { output(self.picks, 3) };
        (v[1], f32::from_bits(v[2]))
    }
    pub fn choose(&self, m: usize) -> Result<Vec<u32>> {
        let ids = unsafe { output(self.picks, m) };
        check(
            ids.iter().all(|&id| id < VOCAB as u32),
            "Metal returned invalid scores",
        )?;
        Ok(ids)
    }
}
#[test]
fn packing() {
    let x = (0u32..8).fold(0, |a, j| a | (j << (j * 3)));
    assert_eq!(widen(&x.to_le_bytes()[..3]), [0x76543210]);
}
