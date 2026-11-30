//! Dumps the global-layer attention inputs at depth for offline analysis of
//! sparse attention (`scripts/sparse_attn_analysis.py`).
//!
//! cargo run --release --example inkling_attn_dump -- --ref <kld ref>.safetensors \
//!     --ctx 131072 --rows 64 --out target/attn_dump/wt128k
//!
//! Feeds the reference's first `ctx - rows` tokens, then the last `rows` as
//! one eager chunk while recording every global visit's queries, sink logits
//! and relative bias, then writes the 8 int8 global caches' rows `[0, ctx)`.
//! Files (`.npy`): `q_<ci>` `[rows, 24, 128]` f16, `sink_<ci>` `[rows, 24]`,
//! `rel_<ci>` `[rows, 24, 1024]` f32, `k_<ci>` / `v_<ci>` `[8, ctx, 128]` i8,
//! `ks_<ci>` / `vs_<ci>` `[8, ctx, 2]` f16; `meta.txt` has the first query
//! position.

use anyhow::{Context, Result};
use clap::Parser;
use grout::inkling::InklingEngine;
use safetensors::SafeTensors;
use std::io::Write;
use std::path::{Path, PathBuf};

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "../hf_models/inkling_2_mini")]
    model: PathBuf,
    #[arg(long = "ref")]
    reference: PathBuf,
    #[arg(long, default_value_t = 131072)]
    ctx: usize,
    #[arg(long, default_value_t = 64)]
    rows: usize,
    #[arg(long, default_value_t = 2048)]
    chunk: usize,
    #[arg(long)]
    out: PathBuf,
}

fn npy(path: &Path, descr: &str, shape: &[usize], bytes: &[u8]) -> Result<()> {
    let sh = shape.iter().map(|s| format!("{s},")).collect::<String>();
    let mut h = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': ({sh}), }}");
    while (10 + h.len() + 1) % 64 != 0 {
        h.push(' ');
    }
    h.push('\n');
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    f.write_all(b"\x93NUMPY\x01\x00")?;
    f.write_all(&(h.len() as u16).to_le_bytes())?;
    f.write_all(h.as_bytes())?;
    f.write_all(bytes)?;
    Ok(())
}

fn bytes<T>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

fn main() -> Result<()> {
    let a = Args::parse();
    std::fs::create_dir_all(&a.out)?;
    let data = std::fs::read(&a.reference).with_context(|| format!("{}", a.reference.display()))?;
    let st = SafeTensors::deserialize(&data)?;
    let ids: Vec<u32> = st
        .tensor("input_ids")?
        .data()
        .chunks_exact(8)
        .map(|b| i64::from_le_bytes(b.try_into().unwrap()) as u32)
        .collect();
    anyhow::ensure!(ids.len() >= a.ctx, "reference has {} tokens", ids.len());
    let mut e = InklingEngine::load(&a.model, a.ctx + 64, a.chunk)?;
    let t0 = std::time::Instant::now();
    e.feed(&ids[..a.ctx - a.rows])?;
    eprintln!("fed {} tokens in {:.1} s", a.ctx - a.rows, t0.elapsed().as_secs_f64());
    e.attn_dump_begin();
    e.feed(&ids[a.ctx - a.rows..a.ctx])?;
    let dumps = e.attn_dump_take();
    let mut meta = std::fs::File::create(a.out.join("meta.txt"))?;
    for d in &dumps {
        let t = a.rows;
        writeln!(meta, "ci {} pos {}", d.ci, d.pos)?;
        npy(&a.out.join(format!("q_{}.npy", d.ci)), "<f2", &[t, 24, 128], bytes(&d.q))?;
        npy(&a.out.join(format!("sink_{}.npy", d.ci)), "<f4", &[t, 24], bytes(&d.sink))?;
        npy(&a.out.join(format!("rel_{}.npy", d.ci)), "<f4", &[t, 24, 1024], bytes(&d.rel))?;
        let (k, ks, v, vs) = e.global_cache(d.ci, a.ctx)?;
        npy(&a.out.join(format!("k_{}.npy", d.ci)), "|i1", &[8, a.ctx, 128], bytes(&k))?;
        npy(&a.out.join(format!("v_{}.npy", d.ci)), "|i1", &[8, a.ctx, 128], bytes(&v))?;
        npy(&a.out.join(format!("ks_{}.npy", d.ci)), "<f2", &[8, a.ctx, 2], bytes(&ks))?;
        npy(&a.out.join(format!("vs_{}.npy", d.ci)), "<f2", &[8, a.ctx, 2], bytes(&vs))?;
    }
    eprintln!("dumped {} visits to {}", dumps.len(), a.out.display());
    Ok(())
}
