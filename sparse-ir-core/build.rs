fn main() {
    // Link a system BLAS only when the `system-blas` feature is on (#376).
    // Without the feature the GEMM dispatcher uses the pure-Rust faer backend,
    // nothing in the crate refers to `dgemm_`/`zgemm_`, and this script must
    // emit no library, search path or pkg-config probe at all: otherwise a
    // default build silently depends on a BLAS that it never calls.
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_SYSTEM_BLAS");
    if std::env::var_os("CARGO_FEATURE_SYSTEM_BLAS").is_none() {
        return;
    }

    // macOS なら Accelerate.framework を使う
    if cfg!(target_os = "macos") {
        println!("cargo:rustc-link-lib=framework=Accelerate");
        println!("cargo:warning=Using macOS Accelerate framework for BLAS");
    } else {
        // 他のOSなら pkg-config で探す
        let candidates = ["openblas", "blas", "cblas"];
        let mut found = false;

        for lib in candidates {
            if pkg_config::probe_library(lib).is_ok() {
                println!("cargo:warning=Found system BLAS: {}", lib);
                found = true;
                break;
            }
        }

        if !found {
            println!("cargo:warning=No system BLAS found! Tests may not link properly.");
            println!("cargo:warning=Consider installing OpenBLAS or another BLAS implementation.");
        }
    }
}
