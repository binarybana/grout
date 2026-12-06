//! Layer-by-layer decode vs multi-row numerics (M2's sampling-correctness
//! investigation): after prefilling `--prompt` + `--traj[..--at]`, feeds the
//! next `--rows` trajectory tokens (a) one token at a time (the decode
//! kernels) and (b) as one chunk of `--rows` rows (the verify kernels, non-ring
//! path), recording X after every half (and with `--router` the router
//! logits), and prints per site and row the rel-L2 / max |d| of (b) vs (a),
//! plus top-8 routing flips with the decode margins.
//!
//! `--force-routing`: (b)'s router logits are replaced by (a)'s, so routing
//! is identical and the remaining difference is the kernels' own error.

use anyhow::Result;
use clap::Parser;
use grout::qwen4::Qwen4Engine;
use grout::qwen4::config::{LAYERS, RESID, ROUTER_ROWS};
use grout::qwen4::engine::{Half, LoadOpts, Probe};
use std::cell::RefCell;
use std::collections::HashMap;
use std::path::PathBuf;

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "../hf_models/qwen4_35b_a3b_nvfp4")]
    model: PathBuf,
    #[arg(long, default_value = "chat")]
    prompt: String,
    #[arg(long, value_delimiter = ',')]
    traj: Vec<u32>,
    /// Trajectory tokens fed before the compared block.
    #[arg(long, default_value_t = 0)]
    at: usize,
    #[arg(long, default_value_t = 4)]
    rows: usize,
    #[arg(long)]
    router: bool,
    #[arg(long)]
    force_routing: bool,
    /// Print every site (default: only sites where the worst row grows).
    #[arg(long)]
    all: bool,
    /// (b) feeds `--traj[..--at]` in chunks of this many rows (the verify
    /// kernels; 0 = one chunk with the prompt); (a) always decodes them.
    #[arg(long, default_value_t = 0)]
    pre_rows: usize,
}


fn site_id(s: Option<(usize, Half)>) -> i32 {
    match s {
        None => -1,
        Some((l, h)) => (2 * l + usize::from(h == Half::Mlp)) as i32,
    }
}

fn topk(v: &[f32], k: usize) -> Vec<usize> {
    let mut i: Vec<usize> = (0..256).collect();
    i.sort_by(|&a, &b| v[b].total_cmp(&v[a]));
    i.truncate(k + 1);
    i
}

fn main() -> Result<()> {
    let a = Args::parse();
    let mut e = Qwen4Engine::load_with(&a.model, 4096, 1024, LoadOpts::from_env()?)?;
    let text = match a.prompt.as_str() {
        "chat" => e.render_prompt("Tell me a story about a fox, in one paragraph.", "off"),
        p => p.to_string(),
    };
    let ids = e.encode(&text)?;
    let r = a.rows;
    anyhow::ensure!(a.traj.len() >= a.at + r, "need {} trajectory tokens", a.at + r);
    let block = &a.traj[a.at..a.at + r];
    let mut pre = ids.clone();
    if a.pre_rows == 0 {
        pre.extend_from_slice(&a.traj[..a.at]);
    }
    let pre_a = |e: &mut Qwen4Engine| -> Result<()> {
        e.feed(&ids)?;
        for &t in &a.traj[..a.at] {
            e.feed(&[t])?;
        }
        Ok(())
    };
    let pre_b = |e: &mut Qwen4Engine| -> Result<()> {
        e.feed(&pre)?;
        if a.pre_rows > 0 {
            for c in a.traj[..a.at].chunks(a.pre_rows) {
                e.feed(c)?;
            }
        }
        Ok(())
    };

    // (a) decode: one token at a time.
    let xs_a: RefCell<HashMap<i32, Vec<f32>>> = RefCell::new(HashMap::new());
    let rt_a: RefCell<HashMap<usize, Vec<f32>>> = RefCell::new(HashMap::new());
    e.reset()?;
    pre_a(&mut e)?;
    for (j, &tok) in block.iter().enumerate() {
        let mut yo = |_: usize, _: Half, _: usize, _: usize| Ok(None);
        let mut onx = |s: Option<(usize, Half)>, _: usize, x: &[f32]| {
            xs_a.borrow_mut().entry(site_id(s)).or_default().extend_from_slice(&x[..RESID]);
            Ok(())
        };
        let mut rh = |l: usize, _: usize, _: usize, lg: &mut [f32]| {
            rt_a.borrow_mut().entry(l).or_default().extend_from_slice(&lg[..ROUTER_ROWS]);
            Ok(false)
        };
        let mut p = Probe { layers: LAYERS, y_override: &mut yo, on_x: &mut onx, router: None };
        if a.router {
            p.router = Some(&mut rh);
        }
        e.feed_probe(&[tok], &mut p)?;
        let _ = j;
    }
    let la = e.logits()?;

    // (b) one chunk of r rows.
    let xs_b: RefCell<HashMap<i32, Vec<f32>>> = RefCell::new(HashMap::new());
    let rt_b: RefCell<HashMap<usize, Vec<f32>>> = RefCell::new(HashMap::new());
    e.reset()?;
    pre_b(&mut e)?;
    {
        let mut yo = |_: usize, _: Half, _: usize, _: usize| Ok(None);
        let mut onx = |s: Option<(usize, Half)>, _: usize, x: &[f32]| {
            xs_b.borrow_mut().insert(site_id(s), x[..r * RESID].to_vec());
            Ok(())
        };
        let force = a.force_routing;
        let mut rh = |l: usize, _: usize, t: usize, lg: &mut [f32]| {
            rt_b.borrow_mut().insert(l, lg[..t * ROUTER_ROWS].to_vec());
            if force {
                lg[..t * ROUTER_ROWS].copy_from_slice(&rt_a.borrow()[&l]);
            }
            Ok(force)
        };
        let mut p = Probe { layers: LAYERS, y_override: &mut yo, on_x: &mut onx, router: None };
        if a.router || a.force_routing {
            p.router = Some(&mut rh);
        }
        e.feed_probe(block, &mut p)?;
    }
    let lb = e.logits()?;

    let (xa, xb) = (xs_a.into_inner(), xs_b.into_inner());
    let mut keys: Vec<i32> = xa.keys().copied().collect();
    keys.sort();
    let mut prev = 0f64;
    for k in keys {
        let (va, vb) = (&xa[&k], &xb[&k]);
        let mut rels = Vec::new();
        let mut maxd = 0f32;
        for j in 0..r {
            let (ra, rb) = (&va[j * RESID..(j + 1) * RESID], &vb[j * RESID..(j + 1) * RESID]);
            let (mut d2, mut n2) = (0f64, 0f64);
            for (x, y) in rb.iter().zip(ra) {
                d2 += ((x - y) as f64).powi(2);
                n2 += (*y as f64).powi(2);
                maxd = maxd.max((x - y).abs());
            }
            rels.push((d2 / n2.max(1e-30)).sqrt());
        }
        let worst = rels.iter().copied().fold(0f64, f64::max);
        let name = if k < 0 { "embed".to_string() } else { format!("L{:02}{}", k / 2, if k % 2 == 0 { "a" } else { "m" }) };
        if a.all || worst > 2.0 * prev.max(1e-7) || k == 2 * LAYERS as i32 - 1 {
            let rs: Vec<String> = rels.iter().map(|x| format!("{x:.1e}")).collect();
            println!("{name}: rows rel-L2 [{}] max|d| {maxd:.2e}", rs.join(" "));
        }
        prev = prev.max(worst);
    }
    if a.router {
        let (ra, rb) = (rt_a.into_inner(), rt_b.into_inner());
        let mut ls: Vec<usize> = ra.keys().copied().collect();
        ls.sort();
        let mut flips = 0;
        for l in ls {
            for j in 0..r {
                let ga = &ra[&l][j * ROUTER_ROWS..(j + 1) * ROUTER_ROWS];
                let gb = &rb[&l][j * ROUTER_ROWS..(j + 1) * ROUTER_ROWS];
                let (ta, tb) = (topk(ga, 8), topk(gb, 8));
                let dmax = ga.iter().zip(gb).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
                let mut sa = ta[..8].to_vec();
                let mut sb = tb[..8].to_vec();
                sa.sort();
                sb.sort();
                if sa != sb {
                    flips += 1;
                    println!(
                        "router flip L{l:02} row {j}: decode 8th/9th {}:{:.5}/{}:{:.5}, rows {}:{:.5}/{}:{:.5}; router max|d| {dmax:.2e}",
                        ta[7], ga[ta[7]], ta[8], ga[ta[8]], tb[7], gb[tb[7]], tb[8], gb[tb[8]]
                    );
                }
            }
        }
        println!("router flips: {flips}");
    }
    let (mut d2, mut n2) = (0f64, 0f64);
    for (x, y) in lb.iter().zip(&la) {
        d2 += ((x - y) as f64).powi(2);
        n2 += (*y as f64).powi(2);
    }
    println!("last-row logits rel-L2 {:.2e}", (d2 / n2).sqrt());
    Ok(())
}
