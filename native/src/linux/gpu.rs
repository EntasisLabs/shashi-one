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
    fn linux_draft(draft: i32);
    fn hip_calls(draft: i32) -> u64;
    fn gpu_zero(i: B);
    fn gpu_ptr(i: B) -> *mut f32;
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
   check(std::is_x86_feature_detected!("avx512bf16")&&std::is_x86_feature_detected!("avx512vnni")&&std::is_x86_feature_detected!("avx512bw")&&std::is_x86_feature_detected!("avx512dq"),"Required AVX512 support missing")?;
   let src=CString::new(backend())?;
   check(unsafe{gpu_init(src.as_ptr())}!=0,"Linux initialization failed")?;
   $(let name=CString::new($s)?;
   check(unsafe{gpu_pipeline(K::$id as u32,name.as_ptr())}!=0,concat!("unable to build ",$s))?;)+
   Ok(())
 }
}}
kernels! {
    Last=>"take_last",
    PairInit=>"pair_init", AffInit=>"aff_init",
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
    assert!(b != 0, "Linux allocation failed");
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
    check(unsafe { gpu_end() } != 0, "Linux command failed")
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

pub fn drafting(v: bool) {
    unsafe { linux_draft(v as i32) }
}
pub fn counters() -> [u64; 2] {
    unsafe { [hip_calls(0), hip_calls(1)] }
}
static AMD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub fn set_backend(name: &str) -> Result<()> {
    check(
        matches!(name, "auto" | "cpu" | "rocm"),
        "Linux supports --backend cpu or --backend rocm",
    )?;
    check(
        name != "rocm" || cfg!(feature = "rocm"),
        "This build has no ROCm support",
    )?;
    AMD.store(name == "rocm", std::sync::atomic::Ordering::Relaxed);
    Ok(())
}
pub fn backend() -> &'static str {
    if AMD.load(std::sync::atomic::Ordering::Relaxed) {
        "rocm"
    } else {
        "cpu"
    }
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
