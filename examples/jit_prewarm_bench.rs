//! Compiles the recorded JIT manifest (see `grout::jit_prewarm`) with nothing
//! else running, to measure how the cuTile frontend scales with threads:
//! `GROUT_JIT_PREWARM_THREADS=N cargo run --release --example jit_prewarm_bench`.
fn main() {
    let t0 = std::time::Instant::now();
    grout::jit_prewarm::start();
    match grout::jit_prewarm::wait() {
        Some(r) => println!("prewarm: {r}; wall {:.2}s", t0.elapsed().as_secs_f64()),
        None => println!("prewarm: nothing to do (no manifest, or disabled)"),
    }
}
