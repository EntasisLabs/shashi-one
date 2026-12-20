pub fn build() {
    println!("cargo:rerun-if-changed=linux");
    println!("cargo:rerun-if-env-changed=ROCM_PATH");
    let mut build = cc::Build::new();
    build
        .cpp(true)
        .std("c++17")
        .file("linux/bridge.cpp")
        .flag("-march=znver4")
        .flag("-ffp-contract=off")
        .flag("-mprefer-vector-width=512")
        .flag("-fopenmp")
        .flag("-Wno-maybe-uninitialized")
        .flag("-Wno-uninitialized");
    if std::env::var_os("CARGO_FEATURE_ROCM").is_some() {
        let root = std::env::var("ROCM_PATH").unwrap_or_else(|_| "/opt/rocm".into());
        build.define("SHASHI_HIP", None);
        for src in ["predict", "radeon"] {
            let obj = std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap())
                .join(format!("{src}.o"));
            let status = std::process::Command::new(format!("{root}/bin/hipcc"))
                .args([
                    "--offload-arch=gfx1103",
                    "-O3",
                    "-fPIC",
                    "-c",
                    &format!("linux/{src}.hip"),
                    "-o",
                ])
                .arg(&obj)
                .env("ROCM_PATH", &root)
                .status()
                .expect("ROCm compiler unavailable");
            assert!(status.success(), "HIP compilation failed");
            build.object(obj);
        }
        println!("cargo:rustc-link-search=native={root}/lib");
    }
    build.compile("shashi_linux");
    println!("cargo:rustc-link-lib=gomp");
    if std::env::var_os("CARGO_FEATURE_ROCM").is_some() {
        println!("cargo:rustc-link-lib=amdhip64");
    }
}
