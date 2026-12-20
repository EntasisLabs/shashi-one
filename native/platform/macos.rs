pub fn build() {
    println!("cargo:rerun-if-changed=src/metal/bridge.m");
    cc::Build::new()
        .file("src/metal/bridge.m")
        .flag("-fobjc-arc")
        .compile("shashi_bridge");
    for f in ["Metal", "Foundation"] {
        println!("cargo:rustc-link-lib=framework={f}");
    }
}
