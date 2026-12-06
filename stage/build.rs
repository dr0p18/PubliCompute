//! Embed the native engine's library directory in the runtime search path
//! when the llama feature is enabled.
fn main() {
    println!("cargo:rerun-if-env-changed=PUBLICOMPUTE_LLAMA_LIB");
    for (cfg, fixtures) in [
        ("qwen_parity_fixture", &["PUBLICOMPUTE_Q35_GGUF"][..]),
        ("qwen_mtp_parity_fixture", &["PUBLICOMPUTE_Q35_MTP_GGUF"][..]),
        ("qwen4_fixture", &["PUBLICOMPUTE_QWEN4_GGUF"][..]),
        ("qwen4_split_fixture", &["PUBLICOMPUTE_QWEN4_TRUNK_GGUF", "PUBLICOMPUTE_QWEN4_PLE_GGUF"][..]),
        ("qwen4_sidecar_fixture", &["PUBLICOMPUTE_QWEN4_TRUNK_GGUF", "PUBLICOMPUTE_QWEN4_PLE_GGUF", "PUBLICOMPUTE_QWEN4_MTP_GGUF"][..]),
        ("qwen4_fused_fixture", &["PUBLICOMPUTE_QWEN4_FUSED_GGUF"][..]),
        ("qwen4_missing_mtp_fixture", &["PUBLICOMPUTE_QWEN4_MISSING_MTP_GGUF", "PUBLICOMPUTE_QWEN4_MISSING_SIDECAR_GGUF"][..]),
    ] {
        for fixture in fixtures {
            println!("cargo:rerun-if-env-changed={fixture}");
            if let Some(path) = std::env::var_os(fixture) {
                println!("cargo:rerun-if-changed={}", std::path::Path::new(&path).display());
            }
        }
        println!("cargo:rustc-check-cfg=cfg({cfg})");
        if fixtures.iter().all(|fixture| std::env::var_os(fixture).is_some_and(|path| std::path::Path::new(&path).is_file())) {
            println!("cargo:rustc-cfg={cfg}");
        }
    }
    if std::env::var_os("CARGO_FEATURE_LLAMA").is_some() {
        if let Ok(lib) = std::env::var("PUBLICOMPUTE_LLAMA_LIB") {
            println!("cargo:rustc-link-arg=-Wl,-rpath,{lib}");
        }
    }
}
