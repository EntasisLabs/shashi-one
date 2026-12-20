// Windows x64 CUDA driver bridge. A single inference thread owns the primary
// context, stream and allocations until process exit. No toolkit at runtime.
use crate::archive::{check, Result};
use std::{
    cell::RefCell,
    collections::HashMap,
    ffi::{c_char, c_void, CString},
    ptr::null_mut,
};
pub type B = u64;
type H = *mut c_void;
const IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/sm75.cubin"));
#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryExW(name: *const u16, reserved: H, flags: u32) -> H;
    fn GetProcAddress(handle: H, name: *const c_char) -> H;
}
macro_rules! driver {
 ($($name:ident($($a:ty),*);)*)=>{
 #[allow(non_snake_case)]
 struct Api {$( $name: unsafe extern "system" fn($($a),*)->i32, )*}
 impl Api {
 fn open()->Result<Self>{
  let filename:Vec<u16>="nvcuda.dll\0".encode_utf16().collect();
  unsafe{
   let handle=LoadLibraryExW(filename.as_ptr(),null_mut(),0x800);
   check(!handle.is_null(),"NVIDIA driver unavailable")?;
   Ok(Self{$($name:{
     let symbol=GetProcAddress(handle,concat!(stringify!($name),"\0").as_ptr().cast());
     check(!symbol.is_null(),concat!("driver missing ",stringify!($name)))?;
     std::mem::transmute::<H,unsafe extern "system" fn($($a),*)->i32>(symbol)
   },)*})
  }
 }
 }
 };
}
driver! {
 cuInit(u32);
 cuDeviceGet(*mut i32,i32);
 cuDeviceComputeCapability(*mut i32,*mut i32,i32);
 cuDevicePrimaryCtxRetain(*mut H,i32);
 cuCtxSetCurrent(H);
 cuModuleLoadData(*mut H,*const u8);
 cuModuleGetFunction(*mut H,H,*const c_char);
 cuMemGetInfo_v2(*mut usize,*mut usize);
 cuMemAlloc_v2(*mut B,usize);
 cuMemFree_v2(B);
 cuMemcpyHtoD_v2(B,*const c_void,usize);
 cuMemcpyDtoH_v2(*mut c_void,B,usize);
 cuMemsetD8_v2(B,u8,usize);
 cuCtxSynchronize();
 cuStreamCreate(*mut H,u32);
 cuStreamBeginCapture_v2(H,u32);
 cuStreamEndCapture(H,*mut H);
 cuGraphInstantiateWithFlags(*mut H,H,u64);
 cuGraphDestroy(H);
 cuGraphLaunch(H,H);
 cuLaunchKernel(H,u32,u32,u32,u32,u32,u32,u32,H,*mut H,*mut H);
}
fn checked(code: i32, op: &str) -> Result<()> {
    if code == 0 {
        Ok(())
    } else {
        Err(format!("CUDA driver error {code} in {op}").into())
    }
}
fn require(code: i32, op: &str) {
    assert_eq!(code, 0, "CUDA failure in {op}")
}
struct Device {
    api: Api,
    module: H,
    stream: H,
    graphs: HashMap<Pass, H>,
    functions: HashMap<&'static str, H>,
    buffers: HashMap<B, usize>,
    live: usize,
}
thread_local! {static GPU:RefCell<Option<Device>>=const {RefCell::new(None)};}
fn device<T>(f: impl FnOnce(&mut Device) -> T) -> T {
    GPU.with(|g| f(g.borrow_mut().as_mut().expect("initialize CUDA first")))
}
pub fn init() -> Result<()> {
    let api = Api::open()?;
    unsafe {
        checked((api.cuInit)(0), "driver initialization")?;
        let (mut card, mut major, mut minor) = (0, 0, 0);
        checked((api.cuDeviceGet)(&mut card, 0), "select device 0")?;
        checked(
            (api.cuDeviceComputeCapability)(&mut major, &mut minor, card),
            "device capability",
        )?;
        check(
            (major, minor) == (7, 5),
            "this build requires an sm_75 GPU on device 0",
        )?;
        let (mut ctx, mut module) = (null_mut(), null_mut());
        checked(
            (api.cuDevicePrimaryCtxRetain)(&mut ctx, card),
            "primary context",
        )?;
        checked((api.cuCtxSetCurrent)(ctx), "activate context")?;
        checked(
            (api.cuModuleLoadData)(&mut module, IMAGE.as_ptr()),
            "embedded sm75 kernels",
        )?;
        let (mut free, mut total) = (0, 0);
        checked(
            (api.cuMemGetInfo_v2)(&mut free, &mut total),
            "available memory",
        )?;
        check(
            free >= 4100 * 1024 * 1024,
            "need at least 4100 MiB of free device memory",
        )?;
        let mut stream = null_mut();
        checked(
            (api.cuStreamCreate)(&mut stream, 0),
            "create inference stream",
        )?;
        GPU.with(|g| {
            g.replace(Some(Device {
                api,
                module,
                stream,
                graphs: HashMap::new(),
                functions: HashMap::new(),
                buffers: HashMap::new(),
                live: 0,
            }))
        });
    }
    Ok(())
}
impl Device {
    fn launch(&mut self, name: &'static str, grid: u32, threads: u32, values: &[B]) {
        // CUDA copies each int or pointer by its declared device-side size. All
        // argument slots here are aligned u64 on little-endian x86-64.
        let mut params = [null_mut(); 12];
        assert!(values.len() <= params.len());
        for (arg, v) in params.iter_mut().zip(values) {
            *arg = std::ptr::from_ref(v).cast_mut().cast();
        }
        unsafe {
            let f = *self.functions.entry(name).or_insert_with(|| {
                let mut ptr = null_mut();
                let entry = CString::new(name).unwrap();
                require(
                    (self.api.cuModuleGetFunction)(&mut ptr, self.module, entry.as_ptr()),
                    name,
                );
                ptr
            });
            require(
                (self.api.cuLaunchKernel)(
                    f,
                    grid,
                    1,
                    1,
                    threads,
                    1,
                    1,
                    0,
                    self.stream,
                    params.as_mut_ptr(),
                    null_mut(),
                ),
                name,
            );
        }
    }
}
fn buffer(n: usize) -> B {
    device(|g| {
        let mut p = 0;
        unsafe { require((g.api.cuMemAlloc_v2)(&mut p, n), "allocate") };
        g.live += n;
        g.buffers.insert(p, n);
        p
    })
}
pub fn alloc(n: usize) -> B {
    buffer(n * 4)
}
pub fn upload<T: Copy>(v: &[T]) -> B {
    let n = std::mem::size_of_val(v);
    let p = buffer(n);
    device(|g| unsafe { require((g.api.cuMemcpyHtoD_v2)(p, v.as_ptr().cast(), n), "upload") });
    p
}
fn free(p: B) {
    device(|g| unsafe {
        require((g.api.cuMemFree_v2)(p), "free staging buffer");
        g.live -= g.buffers.remove(&p).unwrap();
    })
}
pub fn zero(p: B) {
    device(|g| unsafe { require((g.api.cuMemsetD8_v2)(p, 0, g.buffers[&p]), "reset state") })
}
pub unsafe fn input(dst: B, row: usize, v: &[f32]) {
    device(|g| {
        let off = 4096 * row * 4;
        assert!(off + v.len() * 4 <= g.buffers[&dst]);
        require(
            (g.api.cuMemcpyHtoD_v2)(dst + off as B, v.as_ptr().cast(), std::mem::size_of_val(v)),
            "input",
        );
    })
}
pub unsafe fn output(src: B, n: usize) -> Vec<u32> {
    let mut v = vec![0u32; n];
    device(|g| {
        assert!(n * 4 <= g.buffers[&src]);
        require(
            (g.api.cuMemcpyDtoH_v2)(v.as_mut_ptr().cast(), src, n * 4),
            "read",
        );
    });
    v
}
pub fn allocated() -> usize {
    device(|g| g.live)
}
pub fn fingerprint(p: B) -> [u64; 2] {
    let x = unsafe { output(p, 4096) };
    let mut out = [0; 2];
    for i in 0..128 {
        let a = (i * 151 + 73) % 4096;
        let c = (i * 223 + 118) % 4096;
        out[i / 64] |= ((f32::from_bits(x[a]) > f32::from_bits(x[c])) as u64) << (i % 64);
    }
    out
}
// The model, scratch and KV buffers are owned by this inference thread
// for the life of the process. Capture one graph per distinct launch shape.
// Only draft inputs alternate between the verified and predicted hidden state.
#[derive(Clone, Copy, Hash, Eq, PartialEq)]
pub enum Pass {
    Draft(u32, B, bool), // rows, source buffer, Engram shortlist
    Verify(u32, bool),   // rows, prefill
}

// No token data is captured. Set the position on the inference stream
// before every replay. All kernel offsets in the graph are relative to it.
pub fn graph(key: Pass, pos: usize, record: impl FnOnce()) -> Result<()> {
    let capture = device(|g| -> Result<bool> {
        unsafe {
            g.launch("cursor", 1, 1, &[pos as B]);
            if let Some(exec) = g.graphs.get(&key) {
                checked((g.api.cuGraphLaunch)(*exec, g.stream), "graph replay")?;
                Ok(false)
            } else {
                checked(
                    (g.api.cuStreamBeginCapture_v2)(g.stream, 0),
                    "begin graph capture",
                )?;
                Ok(true)
            }
        }
    })?;
    if !capture {
        return Ok(());
    }
    record();
    device(|g| unsafe {
        let (mut graph, mut exec) = (null_mut(), null_mut());
        checked(
            (g.api.cuStreamEndCapture)(g.stream, &mut graph),
            "finish graph capture",
        )?;
        let status = (g.api.cuGraphInstantiateWithFlags)(&mut exec, graph, 0);
        checked((g.api.cuGraphDestroy)(graph), "release capture")?;
        checked(status, "instantiate graph")?;
        g.graphs.insert(key, exec);
        checked((g.api.cuGraphLaunch)(exec, g.stream), "first graph launch")
    })
}
pub fn begin() {}
pub fn flush() {}
pub fn end() -> Result<()> {
    device(|g| unsafe { checked((g.api.cuCtxSynchronize)(), "synchronize") })
}
pub fn planes(code: &[u8], levels: &[u8], k: u32, bits: u32) -> (B, B) {
    let count = levels.len() * 4;
    assert_eq!(count * bits as usize, code.len());
    assert_eq!(count % 256, 0);
    let first = alloc(count);
    let second = buffer(count * if bits == 5 { 2 } else { 4 });
    let mut padded = code.to_vec();
    padded.extend_from_slice(&[0; 4]);
    let c = upload(&padded);
    let l = upload(levels);
    device(|g| {
        g.launch(
            if bits == 5 { "pack5" } else { "pack6" },
            count as u32 / 256,
            256,
            &[k as B, c, l, first, second],
        )
    });
    end().expect("pack weights");
    free(c);
    free(l);
    (first, second)
}
pub fn matrix(n: u32, k: u32, bits: u32, m: u32, args: &[B]) {
    const NAMES: [[&str; 8]; 3] = [
        [
            "affine_1", "affine_2", "affine_3", "affine_4", "affine_5", "affine_6", "affine_7",
            "affine_8",
        ],
        [
            "pair5_1", "pair5_2", "pair5_3", "pair5_4", "pair5_5", "pair5_6", "pair5_7", "pair5_8",
        ],
        [
            "pair6_1", "pair6_2", "pair6_3", "pair6_4", "pair6_5", "pair6_6", "pair6_7", "pair6_8",
        ],
    ];
    let name = NAMES[match bits {
        4 => 0,
        5 => 1,
        6 => 2,
        _ => unreachable!(),
    }][m as usize - 1];
    let mut values = [0; 11];
    values[0] = n as B;
    values[1] = k as B;
    values[2..2 + args.len()].copy_from_slice(args);
    device(|g| g.launch(name, n.div_ceil(8), 256, &values[..args.len() + 2]))
}
pub fn kernel(name: &'static str, grid: u32, threads: u32, args: &[B]) {
    device(|g| g.launch(name, grid, threads, args))
}
pub enum K {
    Last,
    Rms,
    Splice,
    Add,
    Gated,
    Conv,
    Unit,
    Decay,
    Delta,
    Finish,
    Rope,
    Score,
    Attend,
    Adjust,
    Frame,
}
pub fn call(k: K, groups: u32, x: u32, y: u32, args: &[B]) {
    dispatch(k, groups, 32, [x, y, 0, 0], args)
}
pub fn run(k: K, groups: u32, args: &[B]) {
    call(k, groups, 0, 0, args)
}
pub fn dispatch(k: K, groups: u32, _width: u32, p: [u32; 4], a: &[B]) {
    let pos = p[0] as B;
    device(|g| match k {
        K::Rms => g.launch(
            "rms",
            groups,
            256,
            &[a[0] + pos * 16384, a[1], a[2] + p[1] as B * 16384],
        ),
        K::Splice => g.launch("splice", groups, 256, a),
        K::Last => g.launch("copyrow", 16, 256, &[a[0], a[0] + pos * 16384]),
        K::Add | K::Gated => g.launch(
            if matches!(k, K::Add) { "add" } else { "gated" },
            groups / 8,
            256,
            &[groups as B * 32, a[0], a[1]],
        ),
        K::Conv => g.launch("conv", 32, 256, &[a[0], a[1], a[2], p[2] as B]),
        K::Unit => g.launch("unitqk", groups, 128, a),
        K::Decay => g.launch("decay", groups, 32, a),
        K::Delta => g.launch(
            "delta",
            512,
            256,
            &[a[0], a[1], a[2], a[3], a[4], p[2] as B],
        ),
        K::Finish => g.launch("finish_delta", groups, 128, a),
        K::Rope => {
            debug_assert!(p[1] == 0 || p[1] == p[2]);
            let width = if p[1] == 0 { 4 } else { 20 };
            g.launch(
                "rope_cache",
                width * p[2],
                256,
                &[a[0], a[1], a[2], a[3], a[4], pos, a[5], a[6], width as B],
            )
        }
        K::Score => g.launch("qk", 16 * p[2], 256, &[a[0], a[1], pos, a[2], 1024]),
        K::Attend => g.launch(
            "attend",
            16 * p[2],
            256,
            &[a[0], a[1], pos, a[2], 1024, a[3]],
        ),
        K::Adjust => {
            for t in 0..(groups / 64) as B {
                g.launch(
                    "adjust",
                    8,
                    256,
                    &[a[0] + 49152 * t, a[1], a[2], a[3] + 256 * t],
                );
            }
        }
        K::Frame => {
            for t in 0..(groups / 128) as B {
                g.launch(
                    "frame_add",
                    16,
                    256,
                    &[a[0] + 16384 * t, a[1] + 256 * t, a[2], a[3]],
                );
            }
        }
    })
}
