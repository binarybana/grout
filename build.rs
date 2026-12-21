//! Builds the cuda-oxide kernels in `oxide-kernels/` (whole SIMT `#[kernel]`s:
//! the decode glue fusion and the SIMT GEMVs) to PTX with `cargo oxide build`
//! and embeds it: `$OUT_DIR/oxide_kernels.ptx`, included by
//! `src/inkling/simt.rs` under `cfg(grout_oxide_ptx)`. The toolkit's `ptxas`
//! then compiles it to `oxide_kernels.cubin`, embedded too
//! (`cfg(grout_oxide_cubin)`): the driver takes 8 s for that at the first start
//! after every kernel edit, and blocks the weight upload meanwhile.
//!
//! Only with the `oxide-kernels` feature (on by default). Without it, or when
//! no cargo-oxide at the pinned commit is installed (a `cargo:warning`), no PTX
//! is embedded and the engine runs its cuTile kernels instead.
//!
//! The nested build runs on a copy of the crate (cargo-oxide touches the
//! crate's sources and writes its artifacts next to them), under
//! `<target>/oxide-kernels/`, with its own Cargo target dir and the inherited
//! Cargo / rustc environment scrubbed: the kernel crate has its own toolchain
//! (`oxide-kernels/rust-toolchain.toml`) and flags.

use std::env;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

/// The cuda-rust commit the kernel crate's cuda-oxide dependencies are pinned
/// to (`oxide-kernels/Cargo.toml`); cargo-oxide must be installed from it too.
const OXIDE_REV: &str = "a0aecbf715c896ddda76c56b0cdbd8072a5c251d";
const OXIDE_REPO: &str = "https://github.com/NVIDIA/cuda-rust.git";
/// Crate name, which is also the PTX file cargo-oxide writes.
const KERNEL_CRATE: &str = "grout_oxide_kernels";

fn install_cmd() -> String {
    format!("cargo +1.99.1 install --locked --git {OXIDE_REPO} --rev {OXIDE_REV} cargo-oxide")
}

fn warn(msg: &str) {
    for line in msg.lines() {
        println!("cargo:warning={line}");
    }
}

fn cargo_home() -> Option<PathBuf> {
    env::var_os("CARGO_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| env::var_os("HOME").map(|h| PathBuf::from(h).join(".cargo")))
}

/// The cargo-oxide to run: `$GROUT_CARGO_OXIDE` as given, else
/// `$CARGO_HOME/bin/cargo-oxide` if Cargo's install record says it came from
/// [`OXIDE_REV`]. `Err` explains why there is none.
fn find_cargo_oxide() -> Result<PathBuf, String> {
    if let Some(p) = env::var_os("GROUT_CARGO_OXIDE").filter(|v| !v.is_empty()) {
        let p = PathBuf::from(p);
        return if p.is_file() {
            Ok(p)
        } else {
            Err(format!("GROUT_CARGO_OXIDE={} does not exist", p.display()))
        };
    }
    let home = cargo_home().ok_or("cannot locate CARGO_HOME")?;
    let bin = home.join("bin").join("cargo-oxide");
    if !bin.is_file() {
        return Err(format!("cargo-oxide is not installed ({} not found)", bin.display()));
    }
    let record = fs::read_to_string(home.join(".crates2.json")).unwrap_or_default();
    // Keys look like "cargo-oxide 0.4.0 (git+https://...?rev=<pin>#<sha>)".
    let installed: Vec<&str> = record
        .match_indices("\"cargo-oxide ")
        .filter_map(|(i, _)| record[i + 1..].split('"').next())
        .collect();
    match installed.iter().find(|k| k.contains(&format!("#{OXIDE_REV}"))) {
        Some(_) => Ok(bin),
        None => Err(format!(
            "{} is not cargo-oxide from cuda-rust {} (installed: {})",
            bin.display(),
            &OXIDE_REV[..10],
            if installed.is_empty() { "unknown origin".to_string() } else { installed.join(", ") }
        )),
    }
}

/// `<target dir>/oxide-kernels`: OUT_DIR is `<target>/<profile>/build/<pkg>/out`,
/// so all profiles share one nested build. Falls back to OUT_DIR.
fn work_dir(out_dir: &Path) -> PathBuf {
    let anc: Vec<&Path> = out_dir.ancestors().collect();
    match anc.get(4) {
        Some(t) if anc[2].file_name().is_some_and(|n| n == "build") => t.join("oxide-kernels"),
        _ => out_dir.join("oxide-kernels"),
    }
}

fn copy_tree(from: &Path, to: &Path) -> std::io::Result<()> {
    fs::create_dir_all(to)?;
    for e in fs::read_dir(from)? {
        let e = e?;
        let dst = to.join(e.file_name());
        if e.file_type()?.is_dir() {
            copy_tree(&e.path(), &dst)?;
        } else {
            fs::copy(e.path(), dst)?;
        }
    }
    Ok(())
}

/// The kernel crate's inputs, relative to it.
const INPUTS: &[&str] = &["src", "Cargo.toml", "Cargo.lock", "rust-toolchain.toml", ".cargo/config.toml"];

/// Whether an inherited variable must not reach the nested build.
fn scrub(name: &str) -> bool {
    const KEEP: &[&str] = &["CARGO_HOME"];
    const KEEP_PREFIX: &[&str] = &["CARGO_NET_", "CARGO_HTTP_", "CARGO_REGISTRIES_"];
    const DROP: &[&str] = &[
        "CARGO", "RUSTC", "RUSTDOC", "RUSTFLAGS", "RUSTDOCFLAGS", "RUSTC_WRAPPER",
        "RUSTC_WORKSPACE_WRAPPER", "RUSTC_LINKER", "RUSTC_BOOTSTRAP", "RUSTUP_TOOLCHAIN",
        "OUT_DIR", "TARGET", "HOST", "NUM_JOBS", "OPT_LEVEL", "PROFILE", "DEBUG",
        "MAKEFLAGS", "MFLAGS", "CARGO_MAKEFLAGS",
    ];
    if KEEP.contains(&name) || KEEP_PREFIX.iter().any(|p| name.starts_with(p)) {
        return false;
    }
    DROP.contains(&name)
        || name.starts_with("CARGO_")
        || name.starts_with("DEP_")
        || name.starts_with("RUSTC_")
        || name.starts_with("CUDA_OXIDE_")
}

fn main() {
    println!("cargo::rustc-check-cfg=cfg(grout_oxide_ptx)");
    println!("cargo::rustc-check-cfg=cfg(grout_oxide_cubin)");
    println!("cargo::rerun-if-changed=build.rs");
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let _ = fs::remove_file(out_dir.join("oxide_kernels.ptx"));
    let _ = fs::remove_file(out_dir.join("oxide_kernels.cubin"));
    if env::var_os("CARGO_FEATURE_OXIDE_KERNELS").is_none() {
        return;
    }
    let manifest = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let krate = manifest.join("oxide-kernels");
    for f in INPUTS {
        println!("cargo::rerun-if-changed={}", krate.join(f).display());
    }
    for v in ["GROUT_CARGO_OXIDE", "GROUT_OXIDE_ARCH", "CARGO_HOME"] {
        println!("cargo::rerun-if-env-changed={v}");
    }
    // A (re)install of cargo-oxide rebuilds the kernels (or ends the fallback). Every `cargo install` of anything
    // rewrites the install record, so that is watched only while there is no cargo-oxide to watch.
    if let Some(home) = cargo_home() {
        let (bin, rec) = (home.join("bin").join("cargo-oxide"), home.join(".crates2.json"));
        if let Some(p) = [bin, rec].into_iter().find(|p| p.is_file()) {
            println!("cargo::rerun-if-changed={}", p.display());
        }
    }

    let cargo_oxide = match find_cargo_oxide() {
        Ok(p) => p,
        Err(why) => {
            warn(&format!(
                "==================================================================\n\
                 grout: NOT building the cuda-oxide kernels: {why}.\n\
                 The engine will run its (slower) cuTile kernels for the decode glue\n\
                 fusion and the SIMT GEMVs. Install cargo-oxide at the pinned commit:\n\
                 \x20   {}\n\
                 then rebuild; or build with --no-default-features (--features download)\n\
                 to silence this.\n\
                 ==================================================================",
                install_cmd()
            ));
            return;
        }
    };

    let work = work_dir(&out_dir);
    fs::create_dir_all(&work).unwrap();
    // Serialize concurrent builds (e.g. dev and release) sharing `work`.
    let lock = fs::File::create(work.join("lock")).unwrap();
    lock.lock().unwrap();

    // Named after the crate: some cargo-oxide commands name artifacts after the directory.
    let stage = work.join(KERNEL_CRATE);
    let _ = fs::remove_dir_all(stage.join("src"));
    for f in INPUTS {
        let (src, dst) = (krate.join(f), stage.join(f));
        if src.is_dir() {
            copy_tree(&src, &dst).unwrap();
        } else {
            fs::create_dir_all(dst.parent().unwrap()).unwrap();
            fs::copy(&src, &dst).unwrap_or_else(|e| panic!("copy {}: {e}", src.display()));
        }
    }
    let ptx = stage.join(format!("{KERNEL_CRATE}.ptx"));
    let _ = fs::remove_file(&ptx);

    // `sm_120a`: the fused trellis kernels use the block-scaled MMA (`glimmer_fused.rs`).
    let arch = env::var("GROUT_OXIDE_ARCH").unwrap_or_else(|_| "sm_120a".into());
    let mut cmd = Command::new(&cargo_oxide);
    cmd.args(["build", "--arch", &arch]).current_dir(&stage);
    for (k, _) in env::vars_os() {
        if let Some(k) = k.to_str().filter(|k| scrub(k)) {
            cmd.env_remove(k);
        }
    }
    cmd.env("CARGO_TARGET_DIR", work.join("target"));
    // Resolve `cargo` / `rustc` through rustup's proxies so the crate's
    // rust-toolchain.toml applies.
    if let Some(bin) = cargo_home().map(|h| h.join("bin")) {
        let mut paths = vec![bin];
        paths.extend(env::split_paths(&env::var_os("PATH").unwrap_or_default()));
        cmd.env("PATH", env::join_paths(paths).unwrap());
    }
    // Cargo reads build-script stdout for directives; send the build's to stderr.
    cmd.stdout(std::io::stderr());
    eprintln!("running {cmd:?}");
    let status = cmd
        .status()
        .unwrap_or_else(|e| panic!("failed to run {}: {e}", cargo_oxide.display()));
    if !status.success() || !ptx.is_file() {
        panic!(
            "building the cuda-oxide kernels (oxide-kernels/) failed ({status}); see the output above.\n\
             To build grout without them: cargo build --no-default-features --features download"
        );
    }
    if fs::read(stage.join("Cargo.lock")).ok() != fs::read(krate.join("Cargo.lock")).ok() {
        warn("oxide-kernels/Cargo.lock is out of date (the nested build changed it); \
              run `cargo metadata --format-version 1 >/dev/null` in oxide-kernels/ and commit it");
    }
    let dst = out_dir.join("oxide_kernels.ptx");
    let bytes = fs::read(&ptx).unwrap();
    fs::File::create(&dst).and_then(|mut f| f.write_all(&bytes)).unwrap();
    println!("cargo::rustc-cfg=grout_oxide_ptx");
    match assemble(&dst, &out_dir.join("oxide_kernels.cubin"), &arch) {
        Ok(()) => println!("cargo::rustc-cfg=grout_oxide_cubin"),
        Err(why) => warn(&format!("no cubin of the cuda-oxide kernels ({why}); the driver compiles their PTX at the first start")),
    }
}

/// Compiles `ptx` with `$CUDA_TOOLKIT_PATH/bin/ptxas`, else the one on the PATH.
fn assemble(ptx: &Path, cubin: &Path, arch: &str) -> Result<(), String> {
    let ptxas = env::var_os("CUDA_TOOLKIT_PATH")
        .map(|d| PathBuf::from(d).join("bin").join("ptxas"))
        .filter(|p| p.is_file())
        .unwrap_or_else(|| "ptxas".into());
    let mut cmd = Command::new(&ptxas);
    cmd.args(["-O3", "--gpu-name", arch]).arg(ptx).arg("-o").arg(cubin);
    cmd.stdout(std::io::stderr());
    eprintln!("running {cmd:?}");
    match cmd.status() {
        Ok(s) if s.success() && cubin.is_file() => Ok(()),
        Ok(s) => Err(format!("{} failed: {s}", ptxas.display())),
        Err(e) => Err(format!("{}: {e}", ptxas.display())),
    }
}
