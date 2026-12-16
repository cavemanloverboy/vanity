fn main() {
    // One GPU backend. `metal` wins over `opencl`, which wins over CUDA.
    #[cfg(feature = "metal")]
    build_metal_libs();
    #[cfg(all(feature = "opencl", not(feature = "metal")))]
    build_opencl_libs();
    #[cfg(all(feature = "gpu", not(feature = "opencl"), not(feature = "metal")))]
    build_cuda_libs();
}

#[cfg(all(feature = "gpu", not(feature = "opencl"), not(feature = "metal")))]
fn build_cuda_libs() {
    println!("cargo::rerun-if-changed=kernels/");
    println!("cargo::rerun-if-env-changed=VANITY_CUDA_ARCH");
    println!("cargo::rerun-if-env-changed=VANITY_COMB_WIDTH");

    let mut build = cc::Build::new();
    build
        .cuda(true)
        .debug(false) // otherwise `debug = true` in the profile becomes `nvcc -G`
        .include("kernels")
        .file("kernels/utils.cu")
        .file("kernels/vanity.cu")
        .file("kernels/vanity_keypair.cu")
        .file("kernels/mldsa44.cu")
        .file("kernels/base58.cu")
        .file("kernels/sha256.cu")
        .flag("-cudart=static");

    // Wider tables save curve additions but use more memory. Default 16
    // (~45 MB, fits in RTX 4090 72 MB L2); override with VANITY_COMB_WIDTH=5..16.
    let comb_width = match std::env::var("VANITY_COMB_WIDTH") {
        Ok(spec) if !spec.trim().is_empty() => spec
            .trim()
            .parse::<u8>()
            .expect(
                "VANITY_COMB_WIDTH must be an integer from 5 through 16",
            ),
        _ => 16,
    };
    assert!(
        (5..=16).contains(&comb_width),
        "VANITY_COMB_WIDTH must be an integer from 5 through 16"
    );
    build.flag(format!("-DCOMB_W={comb_width}"));

    // Which GPU architectures to generate code for. A cubin built for one
    // compute capability only runs on that capability (e.g. an sm_89 cubin
    // will NOT load on an sm_86 RTX 3090), and PTX only JITs *upward*, so a
    // single high target silently fails to launch on older cards. Default to
    // native SASS for the common Turing..Ada cards plus a PTX fallback for
    // anything newer; override with VANITY_CUDA_ARCH for a faster, targeted
    // build, e.g. `VANITY_CUDA_ARCH=86` (RTX 3090) or `VANITY_CUDA_ARCH=80,89`.
    match std::env::var("VANITY_CUDA_ARCH") {
        Ok(spec) if !spec.trim().is_empty() => {
            for arch in spec
                .split([';', ','])
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                build.flag(format!(
                    "-gencode=arch=compute_{arch},code=sm_{arch}"
                ));
            }
        }
        _ => {
            for arch in ["75", "80", "86", "89"] {
                build.flag(format!(
                    "-gencode=arch=compute_{arch},code=sm_{arch}"
                ));
            }
            // PTX fallback so newer GPUs (e.g. sm_90 H100) still JIT-load.
            build.flag("-gencode=arch=compute_89,code=compute_89");
        }
    }

    build.compile("libvanity.a");

    // Prefer CUDA_PATH/CUDA_HOME (set by toolkit installers and CI) so we
    // don't assume a /usr/local/cuda symlink. Stubs let -lcuda resolve at
    // link time on machines with a toolkit but no NVIDIA driver (compile-only
    // CI). The real libcuda.so.1 still comes from the driver at runtime.
    println!("cargo::rerun-if-env-changed=CUDA_PATH");
    println!("cargo::rerun-if-env-changed=CUDA_HOME");
    let cuda_root = std::env::var("CUDA_PATH")
        .or_else(|_| std::env::var("CUDA_HOME"))
        .unwrap_or_else(|_| "/usr/local/cuda".into());
    println!("cargo:rustc-link-search=native={cuda_root}/lib64");
    let stubs = format!("{cuda_root}/lib64/stubs");
    if std::path::Path::new(&stubs).is_dir() {
        println!("cargo:rustc-link-search=native={stubs}");
    }
    println!("cargo:rustc-link-lib=cudart");
    println!("cargo:rustc-link-lib=cuda");

    // Emit the location of the compiled library
    let out_dir = std::env::var("OUT_DIR").unwrap();
    println!("cargo:rustc-link-search=native={}", out_dir);
}

/// Build the OpenCL backend: embed the .cl kernel sources into a C header so
/// they can be compiled at runtime, then compile the C host (kernels/opencl/
/// host.c) which exposes the same extern "C" ABI as the CUDA host.
#[cfg(feature = "opencl")]
fn build_opencl_libs() {
    use std::path::Path;

    println!("cargo::rerun-if-changed=kernels/opencl/");
    println!("cargo::rerun-if-changed=kernels/pattern_table.h");

    let out_dir = std::env::var("OUT_DIR").unwrap();
    let target_os =
        std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();

    // Each .cl file becomes `static const char *CL_<NAME> = "...";`. The host
    // assembles these into per-program source arrays for clCreateProgramWithSource.
    let cl_files = [
        ("CL_PREAMBLE", "preamble.cl"),
        ("CL_SHA256", "sha256.cl"),
        ("CL_SHA512", "sha512.cl"),
        ("CL_BASE58", "base58.cl"),
        ("CL_FE", "fe.cl"),
        ("CL_PRECOMP", "precomp.cl"),
        ("CL_GE", "ge.cl"),
        ("CL_VANITY", "vanity.cl"),
        ("CL_KEYPAIR", "keypair.cl"),
        ("CL_DOPPLER", "doppler.cl"),
    ];

    let mut header = String::from(
        "/* Generated by build.rs — do not edit. */\n#pragma once\n\n",
    );
    for (sym, file) in cl_files {
        let path = format!("kernels/opencl/{file}");
        let src = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("reading {path}: {e}"));
        header.push_str(&format!("static const char *{sym} =\n"));
        for raw in src.split('\n') {
            let line = raw.strip_suffix('\r').unwrap_or(raw);
            let esc = line
                .replace('\\', "\\\\")
                .replace('"', "\\\"");
            header.push_str(&format!("    \"{esc}\\n\"\n"));
        }
        header.push_str("    ;\n\n");
    }

    let header_path = Path::new(&out_dir).join("cl_sources.h");
    std::fs::write(&header_path, header).expect("writing cl_sources.h");

    let mut build = cc::Build::new();
    build
        .file("kernels/opencl/host.c")
        .include(&out_dir)
        .include("kernels");
    if target_os == "macos" {
        build.flag("-Wno-deprecated-declarations");
        // Pin the SDK so the OpenCL.framework headers resolve regardless of
        // which clang (e.g. a Homebrew one) cc-rs picks up.
        if let Ok(out) = std::process::Command::new("xcrun")
            .args(["--show-sdk-path"])
            .output()
        {
            if out.status.success() {
                let sdk = String::from_utf8_lossy(&out.stdout)
                    .trim()
                    .to_string();
                if !sdk.is_empty() {
                    build.flag("-isysroot").flag(&sdk);
                }
            }
        }
    }
    build.compile("vanity");

    // Link the OpenCL ICD loader / framework.
    if target_os == "macos" {
        println!("cargo:rustc-link-lib=framework=OpenCL");
    } else {
        println!("cargo:rustc-link-lib=OpenCL");
    }

    println!("cargo:rustc-link-search=native={}", out_dir);
}

/// macOS Metal backend. Shaders are embedded and compiled at runtime with
/// Metal.framework (no `metal` CLI). Same extern "C" ABI as CUDA / OpenCL.
#[cfg(feature = "metal")]
fn build_metal_libs() {
    use std::path::Path;

    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "macos" {
        panic!("the metal feature requires macOS");
    }

    println!("cargo::rerun-if-changed=kernels/metal/");
    println!("cargo::rerun-if-changed=kernels/pattern_table.h");

    let out_dir = std::env::var("OUT_DIR").unwrap();
    let mut header = String::from(
        "/* Generated by build.rs — do not edit. */\n#pragma once\n\n",
    );
    for (sym, file) in [
        ("METAL_FIELD", "field.metal"),
        ("METAL_REST", "rest.metal"),
        ("METAL_MLDSA44", "mldsa44.metal"),
    ] {
        let path = format!("kernels/metal/{file}");
        let src = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("reading {path}: {e}"));
        header.push_str(&format!("static const char *{sym} =\n"));
        for raw in src.split('\n') {
            let line = raw.strip_suffix('\r').unwrap_or(raw);
            let esc = line.replace('\\', "\\\\").replace('"', "\\\"");
            header.push_str(&format!("    \"{esc}\\n\"\n"));
        }
        header.push_str("    ;\n\n");
    }
    let header_path = Path::new(&out_dir).join("metal_sources.h");
    std::fs::write(&header_path, header).expect("writing metal_sources.h");

    let mut build = cc::Build::new();
    build
        .file("kernels/metal/host.m")
        .include(&out_dir)
        .include("kernels")
        .flag("-fobjc-arc");
    if let Ok(out) = std::process::Command::new("xcrun")
        .args(["--show-sdk-path"])
        .output()
    {
        if out.status.success() {
            let sdk = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !sdk.is_empty() {
                build.flag("-isysroot").flag(&sdk);
            }
        }
    }
    build.compile("vanity_metal");

    println!("cargo:rustc-link-lib=framework=Foundation");
    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-search=native={}", out_dir);
}
