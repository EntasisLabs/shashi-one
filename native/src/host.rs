// Fixed-size platform caches on Linux and Windows.
use crate::archive::{check, Result};
pub const BODY: usize = 8 * 1024 * 1024;
pub const MAX_OUTPUT: usize = 1024;
#[cfg(windows)]
pub const CHUNK: usize = 8;
#[cfg(target_os = "linux")]
pub const CHUNK: usize = 64;
#[cfg(windows)]
pub const CAP: usize = 1024;
#[cfg(target_os = "linux")]
pub const CAP: usize = 4096 + MAX_OUTPUT;
#[cfg(windows)]
pub const CACHE_FLOATS: usize = 1024 * CAP;
#[cfg(target_os = "linux")]
pub const CACHE_FLOATS: usize = 512 * CAP;
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Bf16,
}
impl Mode {
    pub fn parse(s: &str) -> Result<Self> {
        check(s == "bf16", "only Metal supports geo4 and geo8")?;
        Ok(Self::Bf16)
    }
    pub fn name(self) -> &'static str {
        if cfg!(windows) {
            "fp32"
        } else {
            "bf16"
        }
    }
}
pub struct Plan {
    pub mode: Mode,
    pub cold: usize,
}
impl Plan {
    pub fn new(input: usize, limit: usize, mode: Mode) -> Result<Self> {
        check(
            input > 0 && (1..=MAX_OUTPUT).contains(&limit),
            "output limit must be between 1 and 1024",
        )?;
        #[cfg(windows)]
        check(
            input + limit - 1 <= CAP,
            "CUDA permits 1024 combined positions",
        )?;
        #[cfg(target_os = "linux")]
        check(input <= 4096, "Linux permits 4096 formatted input tokens")?;
        Ok(Self { mode, cold: 0 })
    }
    pub fn kv_bytes(&self) -> usize {
        16 * 4 * CACHE_FLOATS
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn limits() {
        let n = if cfg!(windows) { 1 } else { 4096 };
        assert!(Plan::new(n, 1024, Mode::Bf16).is_ok());
        assert!(Plan::new(n + 1, 1024, Mode::Bf16).is_err());
        assert!(Mode::parse("geo4").is_err());
    }
}
