use std::env;
use std::path::{Path, PathBuf};

fn generate(directory: &Path, binding: &Path, output: &str, backend: &str) {
    let config = binding.join("cbindgen.toml");
    let mut config = cbindgen::Config::from_file(config).expect("cannot read the cbindgen config");

    config.parse.include = Some(vec![
        "jit-gir".to_owned(),
        "jit-rt".to_owned(),
        "jit-backend".to_owned(),
        "jitastic".to_owned(),
        backend.to_owned(),
    ]);

    let bindings =
        cbindgen::generate_with_config(directory, config).expect("cannot generate the bindings");
    bindings.write_to_file(binding.join(output));
}

fn main() {
    let directory =
        PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("cargo sets the manifest dir"));
    let c = directory.join("../c");
    let cpp = directory.join("../cpp");

    let backend = match env::var("CARGO_CFG_TARGET_ARCH").as_deref() {
        Ok("aarch64") => "arm64",
        _ => "x64",
    };

    generate(&directory, &c, "include/jitastic.h", backend);
    generate(&directory, &cpp, "include/jitastic/ffi.hpp", backend);

    println!("cargo::rerun-if-changed=src");
    println!("cargo::rerun-if-changed=../c/cbindgen.toml");
    println!("cargo::rerun-if-changed=../cpp/cbindgen.toml");
    println!("cargo::rerun-if-changed=../../crates/jit-gir/src");
    println!("cargo::rerun-if-changed=../../crates/jit-rt/src");
    println!("cargo::rerun-if-changed=../../crates/jit-backend/src");
    println!("cargo::rerun-if-changed=../../crates/jitastic/src");
    println!("cargo::rerun-if-changed=../../crates/backends/{backend}/src");
}
