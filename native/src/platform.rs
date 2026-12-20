#[cfg(target_os = "linux")]
pub use crate::gpu::{backend, set_backend as select};
#[cfg(target_os = "macos")]
pub const LIMITS: &str = "Metal · 131,072 input + 8,192 output";
#[cfg(windows)]
pub const LIMITS: &str = "CUDA · 1,024 combined positions";
#[cfg(target_os = "linux")]
pub const LIMITS: &str = "Linux · 4,096 input + 1,024 output";
#[cfg(not(target_os = "linux"))]
pub fn backend() -> &'static str {
    if cfg!(windows) {
        "cuda"
    } else {
        "metal"
    }
}
#[cfg(not(target_os = "linux"))]
pub fn select(name: &str) -> crate::archive::Result<()> {
    crate::archive::check(
        name == "auto" || name == backend(),
        "backend unavailable on this platform",
    )
}
pub fn hip_calls() -> [u64; 2] {
    #[cfg(target_os = "linux")]
    {
        crate::gpu::counters()
    }
    #[cfg(not(target_os = "linux"))]
    {
        [0, 0]
    }
}
