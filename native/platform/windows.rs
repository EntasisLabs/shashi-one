// Build on Windows x64 with a CUDA 12.9 NVRTC SDK. Embed the resulting
// device-specific image. No compiler or CUDA toolkit is loaded at runtime.
use std::{
    env,
    ffi::{c_char, c_void, CString},
    path::PathBuf,
    ptr::null_mut,
};
type Handle = *mut c_void;
#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryExW(path: *const u16, reserved: Handle, flags: u32) -> Handle;
    fn GetProcAddress(handle: Handle, symbol: *const c_char) -> Handle;
}
pub fn build() {
    assert_eq!(env::var("TARGET").unwrap(), "x86_64-pc-windows-msvc");
    println!("cargo:rerun-if-changed=src/cuda/decoder.cu");
    println!("cargo:rerun-if-env-changed=SHASHI_NVRTC");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    let sdk = env::var_os("SHASHI_NVRTC")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env::var_os("CUDA_PATH").expect("set CUDA_PATH or SHASHI_NVRTC"))
                .join("bin")
        });
    unsafe {
        let mut nvrtc = null_mut();
        for file in ["nvrtc-builtins64_129.dll", "nvrtc64_120_0.dll"] {
            let path = sdk.join(file);
            assert!(path.is_absolute());
            let wide: Vec<u16> = path.to_str().unwrap().encode_utf16().chain([0]).collect();
            nvrtc = LoadLibraryExW(wide.as_ptr(), null_mut(), 0x900);
            assert!(
                !nvrtc.is_null(),
                "load {}: {}",
                path.display(),
                std::io::Error::last_os_error()
            );
        }
        macro_rules! api{($name:ident,$($arg:ty),*)=>{{
            let p=GetProcAddress(nvrtc,concat!(stringify!($name),"\0").as_ptr().cast());
            assert!(!p.is_null());
            std::mem::transmute::<Handle,unsafe extern "system" fn($($arg),*)->i32>(p)
        }}}
        let src = CString::new(include_bytes!("../src/cuda/decoder.cu").to_vec()).unwrap();
        let mut prog = null_mut();
        assert_eq!(
            0,
            api!(
                nvrtcCreateProgram,
                *mut Handle,
                *const c_char,
                *const c_char,
                i32,
                Handle,
                Handle
            )(
                &mut prog,
                src.as_ptr(),
                c"decoder.cu".as_ptr(),
                0,
                null_mut(),
                null_mut()
            )
        );
        let flags =
            [c"--gpu-architecture=sm_75", c"--std=c++17", c"--fmad=false"].map(|s| s.as_ptr());
        let code =
            api!(nvrtcCompileProgram, Handle, i32, *const *const c_char)(prog, 3, flags.as_ptr());
        let mut n = 0usize;
        if code != 0 {
            api!(nvrtcGetProgramLogSize, Handle, *mut usize)(prog, &mut n);
            let mut bytes = vec![0u8; n];
            api!(nvrtcGetProgramLog, Handle, *mut u8)(prog, bytes.as_mut_ptr());
            panic!("NVRTC {code}: {}", String::from_utf8_lossy(&bytes));
        }
        assert_eq!(0, api!(nvrtcGetCUBINSize, Handle, *mut usize)(prog, &mut n));
        let mut bytes = vec![0u8; n];
        assert_eq!(
            0,
            api!(nvrtcGetCUBIN, Handle, *mut u8)(prog, bytes.as_mut_ptr())
        );
        assert_eq!(0, api!(nvrtcDestroyProgram, *mut Handle)(&mut prog));
        std::fs::write(
            PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("sm75.cubin"),
            bytes,
        )
        .unwrap();
    }
}
