//! The single inference worker owns the command stream. Buffers live for the worker's lifetime.
use crate::archive::{check, Result};
use std::{
    ffi::{c_char, c_void, CString},
    ptr,
};
pub type B = u32;
extern "C" {
    fn gpu_init(src: *const c_char) -> i32;
    fn gpu_pipeline(index: u32, name: *const c_char) -> i32;
    fn gpu_buf(data: *const c_void, n: usize) -> B;
    fn gpu_pop(i: B);
    fn gpu_zero(i: B);
    pub(crate) fn gpu_ptr(i: B) -> *mut f32;
    fn gpu_begin();
    fn gpu_size() -> usize;
    fn gpu_call(i: u32, groups: u32, threads: u32, params: *const u32, args: *const B, n: u32);
    fn gpu_flush();
    fn gpu_end() -> i32;
}
macro_rules! kernels { ($($id:ident => $s:literal),+) => {
 #[derive(Copy,Clone)]
 pub enum K {$($id),+}
 pub fn init()->Result<()> {
   let src=CString::new(concat!(include_str!("v11.metal"),"\n",include_str!("context.metal")))?;
   check(unsafe{gpu_init(src.as_ptr())}!=0,"Metal initialization failed")?;
   $(let name=CString::new($s)?;
   check(unsafe{gpu_pipeline(K::$id as u32,name.as_ptr())}!=0,concat!("unable to build ",$s))?;)+
   Ok(())
 }
}}
kernels! {
    Last=>"take_last",
    Freeze=>"kv_freeze",Tile=>"kv_tile",Merge=>"kv_merge",
    ChunkQ=>"chunk_q",ChunkScores=>"chunk_qk",ChunkSoft=>"chunk_softmax",ChunkPV=>"chunk_pv",ChunkJoin=>"chunk_join",
    Planes=>"planes",
    Rms=>"rms",
    Prepare=>"prepare",
    Prefill=>"prefill",
    Correct=>"correct",
    Basis=>"basis",
    Splice=>"splice",
    Select=>"select_ids",
    Margin=>"draft_margin",Winner=>"winner",
    Pair51=>"pair51",
    Pair52=>"pair52",
    Pair53=>"pair53",
    Pair61=>"pair61",
    Pair62=>"pair62",
    Pair63=>"pair63",
    Aff1=>"aff1",
    Aff2=>"aff2",
    Aff3=>"aff3",
    Pair54=>"pair54",
    Pair64=>"pair64",
    Aff4=>"aff4",
    Cold4=>"cold4",
AffPrompt=>"aff_prompt",
    Sums=>"sums16",Cold1=>"cold1",
    Cold2=>"cold2",
    Cold3=>"cold3",
    Add=>"add_residual",
    Gated=>"gated",
    Conv=>"conv",
    Unit=>"unitqk",
    Decay=>"decay",
    Delta=>"delta",
    Finish=>"finish_delta",
    Rope=>"rope_cache",
    Score=>"attn_score",
    Attend=>"attend",
    Adjust=>"adjust",
    Frame=>"frame_add"
}
fn valid(b: B) -> B {
    assert!(b != 0, "Metal allocation failed");
    b
}
pub fn upload<T: Copy>(v: &[T]) -> B {
    valid(unsafe { gpu_buf(v.as_ptr().cast(), std::mem::size_of_val(v)) })
}
pub fn alloc(floats: usize) -> B {
    valid(unsafe { gpu_buf(ptr::null(), floats * 4) })
}
pub fn zero(b: B) {
    unsafe { gpu_zero(b) }
}
pub fn begin() {
    unsafe { gpu_begin() }
}
pub fn flush() {
    unsafe { gpu_flush() }
}
pub fn end() -> Result<()> {
    check(unsafe { gpu_end() } != 0, "Metal command failed")
}
pub fn call(k: K, groups: u32, a: u32, b: u32, args: &[B]) {
    dispatch(k, groups, 32, [a, b, 0, 0], args)
}
pub fn dispatch(k: K, groups: u32, width: u32, p: [u32; 4], args: &[B]) {
    unsafe {
        gpu_call(
            k as u32,
            groups,
            width,
            p.as_ptr(),
            args.as_ptr(),
            args.len() as u32,
        )
    }
}
pub fn run(k: K, groups: u32, args: &[B]) {
    call(k, groups, 0, 0, args)
}
pub unsafe fn input(dst: B, row: usize, v: &[f32]) {
    ptr::copy_nonoverlapping(v.as_ptr(), gpu_ptr(dst).add(4096 * row), v.len())
}
pub unsafe fn output(b: B, n: usize) -> Vec<u32> {
    std::slice::from_raw_parts(gpu_ptr(b).cast(), n).to_vec()
}

// All permanent buffers are allocated before the two temporary input
// buffers. Metal must have completed the conversion before release.
pub fn planes(code: &[u8], levels: &[u8], stride: usize) -> (B, B) {
    let count = levels.len() * 8;
    assert_eq!(count * 5, code.len() * 2);
    let low = alloc(count / 2);
    let high = alloc(count / 4);
    let c = upload(code);
    let l = upload(levels);
    begin();
    call(
        K::Planes,
        count as u32 / 32,
        stride as u32,
        0,
        &[c, l, low, high],
    );
    end().expect("Metal plane conversion");
    unsafe {
        gpu_pop(l);
        gpu_pop(c);
    }
    (low, high)
}

pub fn allocated() -> usize {
    unsafe { gpu_size() }
}

pub fn fingerprint(b: B) -> [u64; 2] {
    // Fixed pairs of normalized coordinates give a compact ordinal sketch.
    let x = unsafe { std::slice::from_raw_parts(gpu_ptr(b), 4096) };
    let mut out = [0; 2];
    for i in 0..128 {
        let a = (i * 151 + 73) % 4096;
        let c = (i * 223 + 118) % 4096;
        out[i / 64] |= ((x[a] > x[c]) as u64) << (i % 64);
    }
    out
}

pub fn replace(b: B, bytes: usize, sink: usize, skip: usize, tail: usize) -> Result<()> {
    extern "C" {
        fn gpu_replace(b: B, bytes: usize, sink: usize, skip: usize, tail: usize) -> i32;
    }
    check(
        unsafe { gpu_replace(b, bytes, sink, skip, tail) } != 0,
        "unable to allocate Metal history",
    )
}
