#[cfg(target_os = "macos")]
use crate::context::{Attention, History, SMALL};
use crate::context::{Mode, Plan, CHUNK};
#[cfg(not(target_os = "macos"))]
use crate::context::{CACHE_FLOATS, CAP};
use crate::engram::{self, Edge, Engram, Stats};
use crate::{
    archive::{check, Bundle, Result},
    gpu::*,
    weights::*,
};
use std::{collections::HashMap, time::Instant};
use tokenizers::Tokenizer;

struct Work {
    s: Scratch,
    h: B,
    x: B,
    y: B,
    z: B,
    a: B,
    b: B,
    qkv: B,
    key: B,
    value: B,
    gate: B,
    up: B,
    mix: B,
    #[cfg(target_os = "macos")]
    attention: Attention,
    #[cfg(not(target_os = "macos"))]
    logits: B,
}
impl Work {
    fn new(rows: usize) -> Self {
        Self {
            s: Scratch::new(rows),
            h: alloc(rows * 4096),
            x: alloc(rows * 4096),
            y: alloc(rows * 4096),
            z: alloc(rows * 4096),
            a: alloc(rows * 32),
            b: alloc(rows * 32),
            qkv: alloc(rows * 8192),
            key: alloc(rows * 1024),
            value: alloc(rows * 1024),
            gate: alloc(rows * 12288),
            up: alloc(rows * 12288),
            mix: alloc(rows * 4096),
            #[cfg(target_os = "macos")]
            attention: Attention::new(),
            #[cfg(not(target_os = "macos"))]
            logits: alloc(rows * 16 * CAP),
        }
    }
}
struct Layer {
    w: HashMap<String, B>,
    p: HashMap<String, Mat>,
    linear: bool,
    first: B,
    second: B,
    adapter: Option<Adapter>,
    #[cfg(target_os = "macos")]
    history: History,
}
impl Layer {
    fn load(i: usize, d: Map, table: &Map, adapter: &[u8]) -> Self {
        let mut p = HashMap::new();
        let mut w = HashMap::new();
        for key in d.keys() {
            if key.ends_with(".code") || key.ends_with(".scales") {
                let name = key.rsplit_once('.').unwrap().0;
                p.insert(
                    name.split_once('.').unwrap().1.to_owned(),
                    Mat::load(&d, name, table, i),
                );
            }
        }
        for (k, t) in d {
            if k.split('.').nth(1).is_some_and(|s| p.contains_key(s)) {
                continue;
            }
            w.insert(k, t.gpu());
        }
        let linear = i % 4 != 3;
        let (first, second) = if linear {
            (alloc(4 * 8192 * 3), alloc(4 * 32 * 128 * 128))
        } else {
            #[cfg(target_os = "macos")]
            {
                (alloc(1), alloc(1))
            }
            #[cfg(not(target_os = "macos"))]
            {
                (alloc(CACHE_FLOATS), alloc(CACHE_FLOATS))
            }
        };
        Self {
            p,
            w,
            first,
            second,
            linear,
            #[cfg(target_os = "macos")]
            history: History::new(),
            adapter: (i >= 30).then(|| Adapter::load(adapter, i - 30)),
        }
    }

    fn cache(&self, s: &Work, pos: u32, m: u32, queries: u32) {
        self.p["k_proj"].dot(s.x, s.key, &s.s, m);
        self.p["v_proj"].dot(s.x, s.value, &s.s, m);
        #[cfg(target_os = "macos")]
        let offset = self.history.count;
        #[cfg(not(target_os = "macos"))]
        let offset = 0;
        dispatch(
            K::Rope,
            20 * m,
            32,
            [pos, queries, m, offset],
            &[
                s.qkv,
                s.key,
                s.value,
                self.w["self_attn.q_norm.weight"],
                self.w["self_attn.k_norm.weight"],
                self.first,
                self.second,
            ],
        );
    }
    fn run(&self, s: &Work, pos: u32, m: u32) {
        let block = |op, n, args: &[B]| dispatch(op, n, 32, [pos, m, m, 0], args);
        let w = &self.w;
        let dot = |name: &str, x, y| self.p[name].dot(x, y, &s.s, m);
        run(K::Rms, m, &[s.h, w["input_layernorm.weight"], s.x]);
        if self.linear {
            dot("in_proj_qkv", s.x, s.qkv);
            dot("in_proj_z", s.x, s.z);
            dot("in_proj_a", s.x, s.a);
            dot("in_proj_b", s.x, s.b);
            block(
                K::Conv,
                256,
                &[s.qkv, self.first, w["linear_attn.conv1d.weight"]],
            );
            run(K::Unit, 32 * m, &[s.qkv]);
            run(
                K::Decay,
                m,
                &[s.a, s.b, w["linear_attn.dt_bias"], w["linear_attn.A_log"]],
            );
            block(K::Delta, 4096, &[s.qkv, s.a, s.b, self.second, s.mix]);
            run(
                K::Finish,
                32 * m,
                &[s.mix, s.z, w["linear_attn.norm.weight"]],
            );
            dot("out_proj", s.mix, s.y);
        } else {
            dot("q_proj", s.x, s.qkv);
            self.cache(s, pos, m, m);

            #[cfg(target_os = "macos")]
            {
                let a = &s.attention;
                if pos < SMALL as u32 {
                    block(K::Score, 16 * m * (pos + m), &[s.qkv, self.first, a.logits]);
                    block(K::Attend, 16 * m, &[s.qkv, self.second, a.logits, s.mix]);
                }
                if pos + m > SMALL as u32 {
                    if m > 4 {
                        a.chunk(pos, m, [s.qkv, s.z, self.first, self.second, s.mix]);
                    } else {
                        let p = [pos, m, self.history.count, self.history.bits];
                        dispatch(
                            K::Tile,
                            16 * m * (pos + m).div_ceil(128),
                            32,
                            p,
                            &[
                                s.qkv,
                                self.first,
                                self.second,
                                self.history.key,
                                self.history.value,
                                a.tiles,
                            ],
                        );
                        dispatch(K::Merge, 16 * m, 32, p, &[s.qkv, a.tiles, s.mix]);
                    }
                }
            }
            #[cfg(not(target_os = "macos"))]
            {
                block(K::Score, 16 * m * (pos + m), &[s.qkv, self.first, s.logits]);
                block(K::Attend, 16 * m, &[s.qkv, self.second, s.logits, s.mix]);
            }
            dot("o_proj", s.mix, s.y);
        }
        run(K::Add, 128 * m, &[s.h, s.y]);
        run(K::Rms, m, &[s.h, w["post_attention_layernorm.weight"], s.x]);
        dot("gate_proj", s.x, s.gate);
        dot("up_proj", s.x, s.up);
        run(K::Gated, 384 * m, &[s.gate, s.up]);
        dot("down_proj", s.gate, s.y);
        if let Some(a) = &self.adapter {
            a.run(s.gate, s.y, s.s.rank, m);
        }
        run(K::Add, 128 * m, &[s.h, s.y]);
    }
}

struct Draft {
    layer: Layer,
    fc: Mat,
    emb_norm: B,
    hid_norm: B,
    norm: B,
    work: Work,
    concat: B,
    prev: B,
}
impl Draft {
    fn load(b: &Bundle) -> Result<Self> {
        let raw = b.read("mtp.safetensors.ans")?;
        let mut d = tensors(&raw);
        let fc = Mat::load(&d, "fc", &Map::new(), 0);
        let emb_norm = d.remove("pre_fc_norm_embedding.weight").unwrap().gpu();
        let hid_norm = d.remove("pre_fc_norm_hidden.weight").unwrap().gpu();
        let norm = d.remove("norm.weight").unwrap().gpu();
        let tensors = d
            .into_iter()
            .filter_map(|(k, v)| k.strip_prefix("layers.0.").map(|s| (s.to_owned(), v)))
            .collect();
        let layer = Layer::load(3, tensors, &Map::new(), &[]);
        Ok(Self {
            layer,
            fc,
            emb_norm,
            hid_norm,
            norm,
            work: Work::new(CHUNK),
            concat: alloc(8192 * CHUNK),
            prev: alloc(4096),
        })
    }
    fn next(&self, engine: &Engine, tokens: &[u32], source: B, pos: usize) -> Result<u32> {
        #[cfg(target_os = "linux")]
        drafting(true);
        let s = &self.work;
        let m = tokens.len() as u32;
        for (i, &id) in tokens.iter().enumerate() {
            engine.embedding.embed(id, s.h, i);
        }
        #[cfg(windows)]
        graph(Pass::Draft(m, source, engine.engram), pos, || {
            self.project(engine, source, 0, m)
        })?;
        #[cfg(not(windows))]
        self.project(engine, source, pos, m);
        end()?;
        Ok(engine.head.choose(1)?[0])
    }
    fn project(&self, engine: &Engine, source: B, pos: usize, m: u32) {
        let s = &self.work;
        begin();
        run(
            K::Splice,
            2 * m,
            &[s.h, source, self.emb_norm, self.hid_norm, self.concat],
        );
        self.fc.dot(self.concat, s.h, &s.s, m);

        // Only the last row needs a query and MLP. The draft is a single
        // attention layer, so older prompt rows contribute just keys/values.
        let (start, rows) = if m > 4 {
            run(
                K::Rms,
                m,
                &[s.h, self.layer.w["input_layernorm.weight"], s.x],
            );
            self.layer.cache(s, pos as u32, m, 0);
            call(K::Last, 128, m - 1, 0, &[s.h]);
            (pos as u32 + m - 1, 1)
        } else {
            (pos as u32, m)
        };
        self.layer.run(s, start, rows);
        call(K::Rms, 1, rows - 1, 0, &[s.h, self.norm, self.prev]);
        engine.head.score(self.prev, &s.s, 1, true);
        if engine.engram {
            engine.head.draft_margin();
        }
        #[cfg(target_os = "linux")]
        drafting(false);
    }
}
fn stop_token(id: u32) -> bool {
    matches!(id, 248044 | 248046)
}

// Every nonterminal step emits either the first correction or a bonus
// after the matching prefix. A stop token suppresses the bonus.
fn commit(guesses: &[u32], choices: &[u32]) -> (usize, usize) {
    // A proposed stop is checked using its predecessor. There is no
    // useful bonus prediction after it, including when it is rejected.
    let terminal = guesses.last().is_some_and(|&id| stop_token(id));
    assert!(choices.len() == guesses.len() + 1 || (terminal && choices.len() == guesses.len()));
    for (i, (&guess, &id)) in guesses.iter().zip(choices).enumerate() {
        if guess != id {
            return (i + 1, i);
        }
        if stop_token(id) {
            return (i + 1, i + 1);
        }
    }
    (choices.len(), guesses.len())
}
#[test]
fn accepted_prefix() {
    assert_eq!(commit(&[248046], &[248046]), (1, 1));
    assert_eq!(commit(&[248046], &[7]), (1, 0));
    assert_eq!(commit(&[9, 248044], &[9, 7]), (2, 1));
    assert_eq!(commit(&[9, 248044], &[9, 248044]), (2, 2));
    assert_eq!(commit(&[], &[9]), (1, 0));
    assert_eq!(commit(&[2, 3, 4], &[2, 3, 4, 5]), (4, 3));
    assert_eq!(commit(&[2, 3, 4], &[2, 3, 9, 5]), (3, 2));
    assert_eq!(commit(&[3, 4], &[2, 4, 7]), (1, 0));
    assert_eq!(commit(&[3, 4], &[3, 5, 7]), (2, 1));
    assert_eq!(commit(&[3, 4], &[3, 4, 7]), (3, 2));
    assert_eq!(commit(&[248044, 4], &[248044, 4, 7]), (1, 1));
    assert_eq!(commit(&[3, 248046], &[3, 248046, 7]), (2, 2));
    assert_eq!(commit(&[3, 4], &[3, 248046, 7]), (2, 1));
}

// Look only inside this request. An overlapping match can continue a
// repeated phrase, but each position still needs a full target score.
fn continuation(history: &[u32], depth: usize) -> Option<&[u32]> {
    const MIN: usize = 8;
    let n = history.len();
    if n <= MIN || depth == 0 {
        return None;
    }
    let mut best = MIN - 1;
    let mut from = None;
    for end in (MIN..n).rev() {
        if end + depth > n || history[end - MIN..end] != history[n - MIN..] {
            continue;
        }
        let mut len = MIN;
        while len < end && len < 64 && history[end - len - 1] == history[n - len - 1] {
            len += 1
        }
        if len > best {
            best = len;
            from = Some(end);
            if len == 64 {
                break;
            }
        }
    }
    from.map(|i| &history[i..i + depth])
}
#[test]
fn lookup_boundaries() {
    let h: Vec<u32> = (0..21).map(|i| i % 9).collect();
    assert_eq!(continuation(&h, 3), Some(&[3, 4, 5][..]));
    assert_eq!(continuation(&h, 1), Some(&[3][..]));
    assert_eq!(continuation(&h[..8], 3), None);
    assert_eq!(continuation(&h, 0), None);
}
pub struct Engine {
    pub kv: Mode,
    pub engram: bool,
    pub lookup: bool,
    draft: Draft,
    pub serial: bool,
    last: B,
    layers: Vec<Layer>,
    head: Head,
    embedding: Embedding,
    work: Work,
    tokenizer: Tokenizer,
}
const THINK_END: u32 = 248069;
pub const DEFAULT_THINK: usize = 704;

// Reserve the complete final answer before spending any tokens on thinking.
// A forced close needs a newline, the closing marker and two newlines (one ID).
fn allowance(input: usize, _limit: usize, requested: Option<usize>) -> Result<usize> {
    #[cfg(windows)]
    let ceiling = CAP + 1 - _limit;
    #[cfg(target_os = "linux")]
    let ceiling: usize = 4096;
    #[cfg(target_os = "macos")]
    let ceiling = crate::context::MAX_INPUT;
    let available = ceiling
        .saturating_sub(input + 3)
        .min(crate::context::MAX_OUTPUT);
    let budget = requested.unwrap_or(DEFAULT_THINK.min(available));
    if budget > available {
        return Err(format!("Up to {available} thinking tokens fit. Reduce the thinking budget, shorten the chat or use Direct.").into());
    }
    Ok(budget)
}

fn close_thinking(prompt: &mut Vec<u32>, work: &[u32]) -> bool {
    let keep = work
        .iter()
        .position(|&x| x == THINK_END || stop_token(x))
        .unwrap_or(work.len());
    let closed = work.get(keep) == Some(&THINK_END);
    prompt.extend_from_slice(&work[..keep]);
    if !closed {
        prompt.push(198);
    }
    prompt.extend_from_slice(&[THINK_END, 271]);
    closed
}

#[test]
fn thinking_limits_and_closure() {
    assert_eq!(allowance(20, 128, None).unwrap(), 704);
    assert!(allowance(20, 128, Some(usize::MAX)).is_err());
    assert_eq!(allowance(20, 128, Some(0)).unwrap(), 0);
    let edge = if cfg!(windows) {
        897
    } else if cfg!(target_os = "linux") {
        4096
    } else {
        131072
    };
    assert_eq!(allowance(edge - 3, 128, None).unwrap(), 0);
    assert_eq!(allowance(edge - 4, 128, None).unwrap(), 1);
    assert!(allowance(edge - 4, 128, Some(2)).is_err());
    for (work, closed) in [
        (vec![42, THINK_END, 66], true),
        (vec![42, 248046, 66], false),
        (vec![42], false),
    ] {
        let mut prompt = vec![198];
        assert_eq!(close_thinking(&mut prompt, &work), closed);
        assert_eq!(
            prompt,
            if closed {
                vec![198, 42, THINK_END, 271]
            } else {
                vec![198, 42, 198, THINK_END, 271]
            }
        );
    }
}

#[derive(Default)]
pub struct Thinking {
    pub budget: usize,
    pub tokens: usize,
    pub closed: bool,
    pub prefill: f64,
    pub decode: f64,
}
impl Thinking {
    pub fn json(&self) -> serde_json::Value {
        serde_json::json!({"budget":self.budget,"tokens":self.tokens,"closed":self.closed,
            "prefill_s":self.prefill,"decode_s":self.decode})
    }
}

pub struct Answer {
    pub thinking: Thinking,
    pub hip_calls: [u64; 2],
    pub kv: Mode,
    pub kv_pack_s: f64,
    pub kv_bytes: usize,
    pub stats: Stats,
    pub text: String,
    pub input: usize,
    pub ids: Vec<u32>,
    pub stop: bool,
    pub prefill: f64,
    pub decode: f64,
    pub accepted: usize,
    pub proposed: usize,
}
impl Engine {
    pub fn new(b: &Bundle) -> Result<Self> {
        init()?;
        let tokenizer = Tokenizer::from_bytes(zstd::bulk::decompress(
            &b.raw("tokenizer.json.zst")?,
            64 * 1024 * 1024,
        )?)?;
        let raw = b.read("pairs.safetensors")?;
        let table = tensors(&raw);
        let adapter = b.raw("adapter.npz")?;
        let mut layers = Vec::new();
        // Restrict transient data to at most four layers. Only this thread touches the backend.
        for start in (0..32).step_by(4) {
            std::thread::scope(|scope| -> Result<()> {
                let jobs: Vec<_> = (start..start + 4)
                    .map(|i| scope.spawn(move || b.read(&format!("layer-{i:02}.safetensors.ans"))))
                    .collect();
                for job in jobs {
                    let raw = job.join().map_err(|_| "decoder worker stopped")??;
                    layers.push(Layer::load(layers.len(), tensors(&raw), &table, &adapter));
                }
                Ok(())
            })?;
        }
        let draft = Draft::load(b)?;
        b.raw("config.json")?;
        let embedding = Embedding::load(b)?;
        let head = Head::load(b)?;
        #[cfg(target_os = "linux")]
        end()?;
        Ok(Self {
            kv: Mode::Bf16,
            layers,
            head,
            embedding,
            tokenizer,
            work: Work::new(CHUNK),
            draft,
            serial: false,
            engram: false,
            lookup: false,
            last: alloc(4096),
        })
    }

    fn step(&self, tokens: &[u32], pos: usize, prompt: bool) -> Result<Vec<u32>> {
        let s = &self.work;
        let m = tokens.len() as u32;
        for (i, &id) in tokens.iter().enumerate() {
            self.embedding.embed(id, s.h, i);
        }
        #[cfg(windows)]
        graph(Pass::Verify(m, prompt), pos, || self.verifier(0, m, prompt))?;
        #[cfg(not(windows))]
        self.verifier(pos, m, prompt);
        end()?;
        self.head.choose(if prompt { 1 } else { tokens.len() })
    }
    fn verifier(&self, pos: usize, m: u32, prompt: bool) {
        let s = &self.work;
        begin();
        for (i, layer) in self.layers.iter().enumerate() {
            layer.run(s, pos as u32, m);
            if i == 3 {
                flush();
            }
        }
        run(K::Rms, m, &[s.h, self.head.norm, s.x]);
        if prompt {
            call(K::Rms, 1, m - 1, 0, &[s.h, self.head.norm, self.last]);
            self.head.score(self.last, &s.s, 1, false);
        } else {
            self.head.score(s.x, &s.s, m, false);
        }
    }
    pub fn generate(
        &mut self,
        formatted: &str,
        limit: usize,
        requested: Option<usize>,
        cancelled: impl Fn() -> bool,
    ) -> Result<Answer> {
        let out = self.reply(formatted, limit, requested, cancelled);
        // Drop request-sized allocations even when an HTTP client disconnects.
        #[cfg(target_os = "macos")]
        self.reserve(1, 1, 1)?;
        out
    }
    fn reply(
        &mut self,
        formatted: &str,
        limit: usize,
        requested: Option<usize>,
        cancelled: impl Fn() -> bool,
    ) -> Result<Answer> {
        let direct = self.tokenizer.encode(formatted, false)?;
        let plan = Plan::new(direct.len(), limit, self.kv)?;
        if requested != Some(0) {
            let prefix = formatted
                .strip_suffix("\n</think>\n\n")
                .ok_or("invalid chat template")?;
            let mut prompt = self.tokenizer.encode(prefix, false)?.get_ids().to_vec();
            check(prompt.ends_with(&[248068, 198]), "invalid thinking prefix")?;
            let budget = allowance(prompt.len(), limit, requested)?;
            if budget > 0 {
                let input = prompt.len();
                let work_plan = Plan::new(input, budget, self.kv)?;
                let work = self.complete(&prompt, budget, &work_plan, &cancelled, true)?;
                let closed = close_thinking(&mut prompt, &work.ids);
                check(!cancelled(), "cancelled")?;
                let final_plan = Plan::new(prompt.len(), limit, self.kv)?;
                let mut answer = self.complete(&prompt, limit, &final_plan, cancelled, false)?;
                answer.input = input;
                answer.thinking = Thinking {
                    budget,
                    tokens: work.ids.len(),
                    closed,
                    prefill: work.prefill,
                    decode: work.decode,
                };
                return Ok(answer);
            }
        }
        self.complete(direct.get_ids(), limit, &plan, cancelled, false)
    }
    #[cfg(target_os = "macos")]
    fn reserve(&mut self, input: usize, slots: usize, draft: usize) -> Result<()> {
        for l in &mut self.layers {
            if !l.linear {
                l.history.reset(l.first, l.second, slots)?;
            }
        }
        let d = &mut self.draft.layer;
        d.history.reset(d.first, d.second, draft)?;
        self.work.attention.reserve(input, slots, false)?;
        self.draft.work.attention.reserve(input, draft, true)?;
        Ok(())
    }
    fn complete(
        &mut self,
        prompt: &[u32],
        limit: usize,
        plan: &Plan,
        cancelled: impl Fn() -> bool,
        thinking: bool,
    ) -> Result<Answer> {
        let input = prompt.len();
        let hip_start = crate::platform::hip_calls();
        let start = Instant::now();
        #[cfg(target_os = "macos")]
        self.reserve(input, plan.slots, plan.draft)?;
        for layer in &self.layers {
            if layer.linear {
                zero(layer.first);
                zero(layer.second);
            }
        }

        let mut ids = Vec::new();
        for (chunk, block) in prompt.chunks(CHUNK).enumerate() {
            check(!cancelled(), "cancelled")?;
            ids = self.step(block, chunk * CHUNK, true)?;
        }
        let pack = Instant::now();
        #[cfg(target_os = "macos")]
        if plan.cold > 0 {
            for l in &mut self.layers {
                if !l.linear {
                    check(!cancelled(), "cancelled")?;
                    l.history.freeze(l.first, l.second, plan, input)?;
                }
            }
        }
        let kv_pack_s = if plan.cold > 0 {
            pack.elapsed().as_secs_f64()
        } else {
            0.
        };
        let prefill = start.elapsed().as_secs_f64();
        let t = Instant::now();
        let mut pending = prompt[(input - 1) / CHUNK * CHUNK + 1..].to_vec();
        pending.push(ids[0]);
        let (mut cursor, mut accepted, mut proposed) = (0, 0, 0);
        // Earn the longer verification block by accepting the full draft.
        let mut horizon = 2;
        let mut memory = Engram::default();
        let mut history = if self.lookup {
            prompt.to_vec()
        } else {
            Vec::new()
        };
        while ids.len() < limit
            && !stop_token(*ids.last().unwrap())
            && !(thinking && ids.last() == Some(&THINK_END))
        {
            check(!cancelled(), "cancelled")?;
            let depth = if self.serial {
                0
            } else {
                horizon.min(limit - ids.len() - 1)
            };
            let mut path = [Edge::default(); 3];
            let mut examined = 0;

            let mut block = vec![*ids.last().unwrap()];

            let available = if self.serial {
                0
            } else {
                3.min(limit - ids.len() - 1)
            };
            if self.lookup {
                history.push(block[0]);
            }

            if self.engram && available > 0 {
                let mut survival = 1.;
                let mut static_survival = 1.;
                for d in 0..available {
                    let parent = block[d];
                    let top = if d == 0 {
                        let first = self.draft.next(self, &pending, self.work.x, cursor)?;
                        cursor += pending.len();
                        first
                    } else {
                        self.draft
                            .next(self, &[parent], self.draft.prev, cursor + d - 1)?
                    };
                    let (alt, gap) = self.head.margin();
                    check(
                        alt < 248320 && alt != top && gap >= 0. && gap.is_finite(),
                        "invalid draft scores",
                    )?;
                    let e = memory.predict(
                        Edge {
                            top,
                            alt,
                            gap,
                            key: fingerprint(self.draft.prev),
                            ..Edge::default()
                        },
                        d,
                        parent,
                        true,
                    );
                    path[d] = e;
                    examined += 1;
                    survival *= e.probability;
                    static_survival *= e.prior;
                    let stop = stop_token(e.token);
                    if !stop
                        && (engram::submit(d, survival) != engram::submit(d, static_survival)
                            || (d + 1 < available
                                && engram::extend(d, survival, e.next)
                                    != engram::extend(
                                        d,
                                        static_survival,
                                        engram::prior_next(d, e.gap),
                                    )))
                    {
                        memory.stats.redirects += 1;
                    }
                    if !stop && !engram::submit(d, survival) {
                        break;
                    }
                    block.push(e.token);
                    if stop || !engram::extend(d, survival, e.next) {
                        break;
                    }
                }
            } else if let Some(guesses) = continuation(&history, available) {
                block.extend_from_slice(guesses);
                // On a switch back to MTP, seed it only from the last
                // verified state block. No unverified KV survives the switch.
                cursor = 0;
            } else if depth > 0 {
                let first = self.draft.next(self, &pending, self.work.x, cursor)?;
                cursor += pending.len();
                block.push(first);
                // Only verified transitions advance the draft cursor.
                for i in 1..depth {
                    let token = block[i];
                    if stop_token(token) {
                        break;
                    }
                    block.push(
                        self.draft
                            .next(self, &[token], self.draft.prev, cursor + i - 1)?,
                    );
                }
            }
            let rows = block.len() - usize::from(stop_token(*block.last().unwrap()));
            let choices = self.step(&block[..rows], input + ids.len() - 1, false)?;
            let (n, hits) = commit(&block[1..], &choices);
            if self.engram {
                memory.reinforce(block[0], &path[..examined], &choices, block.len() - 1);
            }
            accepted += hits;
            proposed += block.len() - 1;
            horizon = if hits >= 2 && hits == block.len() - 1 {
                3
            } else {
                2
            };
            pending.clear();
            pending.extend_from_slice(&choices[..n]);
            ids.extend_from_slice(&pending);
            if thinking && pending.contains(&THINK_END) {
                break;
            }
            if self.lookup {
                history.extend_from_slice(&pending[..pending.len() - 1]);
            }
        }
        let stop = stop_token(*ids.last().unwrap());
        let decode = t.elapsed().as_secs_f64();
        let text = if thinking {
            String::new()
        } else {
            self.tokenizer
                .decode(&ids[..ids.len() - usize::from(stop)], false)?
        };
        let hip = crate::platform::hip_calls();
        Ok(Answer {
            thinking: Thinking::default(),
            hip_calls: [hip[0] - hip_start[0], hip[1] - hip_start[1]],
            kv: plan.mode,
            kv_bytes: plan.kv_bytes(),
            kv_pack_s,
            stats: memory.stats,
            text,
            input,
            stop,
            ids,
            prefill,
            decode,
            accepted,
            proposed,
        })
    }
}
impl Answer {
    pub fn rate(&self) -> f64 {
        self.ids.len().saturating_sub(1) as f64 / self.decode.max(1e-9)
    }
    pub fn reason(&self) -> &'static str {
        if self.stop {
            "stop"
        } else {
            "length"
        }
    }
}
