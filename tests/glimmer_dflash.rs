//! DFlash-2 drafter (`grout::glimmer::dflash`) against the Python oracle and against itself.
//!
//! Needs the NVFP4 target (embedding and lm_head only), the assistant checkpoint, the cuda-oxide kernels, and the dumps
//! `../hf_models/muse_glimmer_ref/dflash/{code1,long_code}.taps.safetensors` of `scripts/glimmer_dflash_accept.py`.
//! Every test prints SKIP and passes when one is missing; with `GLIMMER_REQUIRE=1` it fails instead.
//!
//!     gpu-run -m "glimmer dflash" -M 8 -- cargo test --release --test glimmer_dflash -- --nocapture --test-threads 1
//!     ... -- --ignored --nocapture bench      # draft time per round and bytes

use anyhow::{Context as _, Result, anyhow, ensure};
use cutile::core::f16;
use cutile::cuda_core::{Context, Stream, memcpy_dtoh_async, memcpy_htod_async};
use cutile::tensor::Tensor;
use grout::glimmer::config::HIDDEN;
use grout::glimmer::dflash::{self, BLOCK, DEFAULT_RING, Draft, Drafter, TAPS, TapRows};
use grout::glimmer::weights::{self, LoadOptions};
use memmap2::Mmap;
use safetensors::SafeTensors;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

/// `ring_for` a target with 8192-row prefill chunks.
const LARGE_RING: usize = 10304;
const BLOCKS: [usize; 5] = [4, 6, 8, 12, 16];
/// Largest oracle score gap at which another choice counts as a near-tie. Scores are of order 10-40.
const TIE: f32 = 0.15;

struct Dump {
    name: &'static str,
    m: Mmap,
}

impl Dump {
    fn open(name: &'static str) -> Option<Self> {
        let d = std::env::var("GROUT_GLIMMER_REF").unwrap_or_else(|_| "../hf_models/muse_glimmer_ref".into());
        let p = PathBuf::from(d).join("dflash").join(format!("{name}.taps.safetensors"));
        match std::fs::File::open(&p) {
            Ok(f) => Some(Self { name, m: unsafe { Mmap::map(&f) }.ok()? }),
            Err(e) => {
                skip(format!("{}: {e}", p.display()));
                None
            }
        }
    }

    fn raw(&self, name: &str) -> Result<(Vec<usize>, Vec<u8>)> {
        let st = SafeTensors::deserialize(&self.m)?;
        let t = st.tensor(name).with_context(|| format!("{}: {name}", self.name))?;
        Ok((t.shape().to_vec(), t.data().to_vec()))
    }

    fn f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let (s, d) = self.raw(name)?;
        Ok((s, d.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()))
    }

    fn ints(&self, name: &str) -> Result<Vec<usize>> {
        Ok(self.raw(name)?.1.chunks_exact(8).map(|b| i64::from_le_bytes(b.try_into().unwrap()) as usize).collect())
    }
}

/// The target's tap rows of a dump on the device, position = row.
struct Taps {
    t: Vec<Tensor<f32>>,
    seq: Vec<usize>,
}

impl Taps {
    fn new(s: &Arc<Stream>, d: &Dump) -> Result<Self> {
        let (shape, raw) = d.raw("taps")?;
        let (n, w) = (shape[0], TAPS.len() * HIDDEN);
        ensure!(shape[1] == w, "taps {shape:?}");
        let mut t = Vec::new();
        for i in 0..TAPS.len() {
            let mut v = Vec::with_capacity(n * HIDDEN);
            for r in 0..n {
                let a = (r * w + i * HIDDEN) * 2;
                v.extend(raw[a..a + HIDDEN * 2].chunks_exact(2).map(|b| f16::from_le_bytes([b[0], b[1]]).to_f32()));
            }
            let x = cutile::api::zeros::<f32>(&[n, HIDDEN]);
            use cutile::cuda_async::device_operation::DeviceOp;
            let x = x.sync_on(s).map_err(|e| anyhow!("{e:?}"))?;
            unsafe { memcpy_htod_async(x.device_pointer().cu_deviceptr(), v.as_ptr(), v.len(), s) }.map_err(|e| anyhow!("{e:?}"))?;
            sync(s)?;
            t.push(x);
        }
        Ok(Self { t, seq: d.ints("seq")? })
    }

    fn rows(&self, row0: usize, n: usize) -> TapRows<'_> {
        TapRows { taps: std::array::from_fn(|i| &self.t[i]), row0, n }
    }
}

fn sync(s: &Arc<Stream>) -> Result<()> {
    #[allow(unused_unsafe)]
    unsafe { s.synchronize() }.map_err(|e| anyhow!("{e:?}"))
}

fn down(s: &Arc<Stream>, t: &Tensor<f32>, n: usize) -> Result<Vec<f32>> {
    let mut v = vec![0f32; n];
    unsafe { memcpy_dtoh_async(v.as_mut_ptr(), t.device_pointer().cu_deviceptr(), n, s) }.map_err(|e| anyhow!("{e:?}"))?;
    sync(s)?;
    Ok(v)
}

/// The PTX module loads on the device and has every kernel the drafter launches.
#[test]
fn all_kernels_load() {
    assert_eq!((dflash::ring_for(4096), dflash::ring_for(10240)), (DEFAULT_RING, LARGE_RING));
    if !dflash::available() {
        return skip("no cuda-oxide kernels".into());
    }
    let _s = Context::new(0).and_then(|c| c.new_stream()).expect("CUDA");
    let names = [
        "dfl_embed_k",
        "dfl_taps_k",
        "dfl_norm_k",
        "dfl_prepare_k",
        "dfl_finish_k",
        "dfl_f16_proj_k",
        "dfl_qkv_k",
        "dfl_attn_k",
        "dfl_topk1_k",
        "dfl_topk2_k",
        "dfl_select_k",
        "dfl_bf16_to_f16_k",
        "glm_w4_plain_w4_n1_b4",
        "glm_w4_plain_w4_n2_b4",
        "glm_w4_plain_w1_n1_b4",
        "glm_w4_plain_w1_n2_b4",
        "glm_w4_swiglu_w1_n1_b4",
        "glm_w4_swiglu_w1_n2_b4",
    ];
    let bad: Vec<String> = names.iter().filter_map(|n| grout::glimmer::simt_gemv::function(n).err()).map(|e| format!("{e:#}")).collect();
    assert!(bad.is_empty(), "{bad:?}");
}

/// Something a test needs is missing: fails under `GLIMMER_REQUIRE=1`.
fn skip(why: String) {
    assert!(!std::env::var("GLIMMER_REQUIRE").is_ok_and(|v| v == "1"), "GLIMMER_REQUIRE=1: {why}");
    eprintln!("SKIP: {why}");
}

fn rig(ring: usize) -> Option<(Arc<Stream>, Drafter)> {
    let Some(dir) = weights::test_checkpoint() else {
        skip("no target checkpoint".into());
        return None;
    };
    let Some(dd) = dflash::default_dir(&dir) else {
        skip(format!("no drafter checkpoint next to {}", dir.display()));
        return None;
    };
    if !dflash::available() {
        skip("no cuda-oxide kernels".into());
        return None;
    }
    let s = Context::new(0).and_then(|c| c.new_stream()).expect("CUDA");
    let w = weights::load_with(&dir, &s, &LoadOptions { layers: Some(0..0) }).expect("target embedding and head");
    let t = Instant::now();
    let d = Drafter::load(&dd, &s, Arc::new(w), ring).expect("drafter");
    eprintln!("drafter loaded in {:.2} s", t.elapsed().as_secs_f64());
    Some((s, d))
}

/// Context = positions `< n` of the dump, as a server would feed it.
fn feed(d: &mut Drafter, t: &Taps, n: usize) -> Result<()> {
    d.reset();
    d.append_context(t.rows(0, n))
}

fn rel(a: &[f32], b: &[f32]) -> f64 {
    let (mut e, mut s) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        e += (*x as f64 - *y as f64).powi(2);
        s += (*y as f64).powi(2);
    }
    (e / s).sqrt()
}

#[test]
fn drafts_match_the_oracle() -> Result<()> {
    oracle(DEFAULT_RING)
}

/// With the ring of a target at 8192-row prefill chunks.
#[test]
fn drafts_match_the_oracle_large_ring() -> Result<()> {
    oracle(LARGE_RING)
}

/// The larger ring wraps: same drafts and context as a small one at the same positions.
#[test]
fn large_ring_wraps() -> Result<()> {
    let Some(dump) = Dump::open("long_code") else { return Ok(()) };
    let mut all = Vec::new();
    for ring in [LARGE_RING, 2112] {
        let Some((s, mut d)) = rig(ring) else { return Ok(()) };
        let taps = Taps::new(&s, &dump)?;
        // Positions 8000 ..: rows of the large ring wrap at 10304.
        let (base, mut at, mut out) = (8000, 0, Vec::new());
        d.reset();
        d.skip(base)?;
        while at + 17 < taps.seq.len() {
            let k = [16, 3, 200, 1, 16, 700][out.len() % 6].min(taps.seq.len() - 1 - at);
            d.launch_draft(Some(taps.rows(at, k)), taps.seq[at + k] as u32, BLOCK)?;
            at += k;
            let x = d.read()?;
            let n = d.len();
            out.push((n, d.visible(), d.context_rows(n - d.visible(), n)?, x));
        }
        ensure!(out.last().unwrap().0 > LARGE_RING + 1000, "no wrap: {}", out.last().unwrap().0);
        all.push(out);
    }
    assert_eq!(all[0].len(), all[1].len());
    for (a, b) in all[0].iter().zip(&all[1]) {
        assert!(a == b, "at {}: the ring size changes the context or the draft", a.0);
    }
    println!("{} drafts up to position {} equal in rings of {LARGE_RING} and 2112 rows", all[0].len(), all[0].last().unwrap().0);
    Ok(())
}

/// Fewer positions left than a block: the context still grows, the draft is empty, nothing fails.
#[test]
fn nothing_is_drafted_past_the_last_position() -> Result<()> {
    const MAX: usize = 1 << 20;
    let Some(dump) = Dump::open("code1") else { return Ok(()) };
    let Some((s, mut d)) = rig(DEFAULT_RING) else { return Ok(()) };
    let taps = Taps::new(&s, &dump)?;
    for (left, want) in [(17usize, 15), (16, 15), (15, 0), (1, 0), (0, 0)] {
        for k in [0usize, 5, 16, 21] {
            d.reset();
            d.skip(MAX - left - k)?;
            d.launch_draft((k > 0).then(|| taps.rows(0, k)), 1000, BLOCK)?;
            let x = d.read()?;
            assert_eq!((x.tokens.len(), x.conf.len(), d.len()), (want, want, MAX - left), "{left} positions left, {k} appended");
            assert!(x.conf.iter().all(|c| c.is_finite()));
        }
    }
    assert!(d.draft(1000, BLOCK)?.tokens.is_empty());
    d.reset();
    d.append_context(taps.rows(0, 40))?;
    assert_eq!(d.draft(taps.seq[40] as u32, BLOCK)?.tokens.len(), BLOCK - 1);
    Ok(())
}

fn oracle(ring: usize) -> Result<()> {
    let dumps: Vec<Dump> = ["code1", "long_code"].into_iter().filter_map(Dump::open).collect();
    if dumps.is_empty() {
        return Ok(());
    }
    let Some((s, mut d)) = rig(ring) else { return Ok(()) };
    let (mut worst, mut seqs, mut ties) = (0f64, 0, 0);
    for dump in &dumps {
        let taps = Taps::new(&s, dump)?;
        let at = dump.ints("anchors_at")?;
        for b in BLOCKS {
            let want = dump.ints(&format!("b{b}.draft"))?;
            let cand = dump.ints(&format!("b{b}.cand"))?;
            let (_, score) = dump.f32(&format!("b{b}.score"))?;
            let (_, unary) = dump.f32(&format!("b{b}.unary"))?;
            for (ai, &n) in at.iter().enumerate() {
                feed(&mut d, &taps, n)?;
                let mut err = Vec::new();
                let anchor = taps.seq[n] as u32;
                let got = d.draft_probed(anchor, b, &mut |name, t| {
                    if name.starts_with("hidden.") || name == "final" || (b == 16 && name.starts_with("L0.")) {
                        let (shape, w) = dump.f32(&format!("b{b}.{name}"))?;
                        let k: usize = shape[1..].iter().product();
                        err.push((name.to_string(), rel(&down(&s, t, k)?, &w[ai * k..(ai + 1) * k])));
                    }
                    Ok(())
                })?;
                let (un, _) = d.candidates()?;
                let m = (b - 1) * 16;
                err.push(("unary".into(), rel(&un, &unary[ai * m..(ai + 1) * m])));
                let top = err.iter().cloned().fold(("".to_string(), 0.0), |a, x| if x.1 > a.1 { x } else { a });
                worst = worst.max(top.1);
                if b == 16 {
                    let l: Vec<String> = err.iter().filter(|e| !e.0.starts_with("L0")).map(|e| format!("{} {:.1e}", e.0, e.1)).collect();
                    println!("{} n={n:5} visible {:4}: {}", dump.name, d.visible(), l.join(", "));
                }
                if top.1 > 2e-2 {
                    for (name, e) in &err {
                        println!("  {name:32} {e:.3e}");
                    }
                }
                assert!(top.1 <= 2e-2, "{} b{b} n={n}: {} relative L2 {:.3e}", dump.name, top.0, top.1);
                // The sequences, up to a documented near-tie.
                let w = &want[ai * (b - 1)..(ai + 1) * (b - 1)];
                seqs += 1;
                if let Some(i) = (0..b - 1).find(|&i| got.tokens[i] as usize != w[i]) {
                    // Scores of the oracle's own row: predecessor = its token i - 1.
                    let c = |r: usize| &cand[(ai * (b - 1) + r) * 16..][..16];
                    let p = if i == 0 { 0 } else { c(i - 1).iter().position(|&x| x == w[i - 1]).context("predecessor")? };
                    let row = &score[((ai * (b - 1) + i) * 16 + p) * 16..][..16];
                    let best = row.iter().cloned().fold(f32::MIN, f32::max);
                    let ours = c(i).iter().position(|&x| x == got.tokens[i] as usize).map(|j| row[j]);
                    println!("  {} b{b} n={n}: token {i} differs, oracle {} ({best:.3}) ours {} ({ours:?})", dump.name, w[i], got.tokens[i]);
                    let gap = ours.map(|o| best - o).unwrap_or(f32::INFINITY);
                    assert!(gap < TIE, "draft {i} differs at a gap of {gap}");
                    ties += 1;
                }
                // The graph path gives the eager path's bits.
                assert_eq!(d.draft(anchor, b)?, got, "graph vs eager");
            }
        }
    }
    println!("ring {ring}: {seqs} sequences, {ties} differ at a near-tie (< {TIE}); worst relative L2 {worst:.2e}");
    Ok(())
}

#[test]
fn context_does_not_depend_on_the_cut() -> Result<()> {
    let Some(dump) = Dump::open("long_code") else { return Ok(()) };
    let Some((s, mut d)) = rig(DEFAULT_RING) else { return Ok(()) };
    let taps = Taps::new(&s, &dump)?;
    let n = 2500usize;
    let anchor = taps.seq[n] as u32;
    feed(&mut d, &taps, n)?;
    let (want, want_d) = (d.context_rows(n - 2047, n)?, d.draft(anchor, BLOCK)?);
    for piece in [1usize, 3, 7, 16, 17, 100, 2048] {
        d.reset();
        let mut p = 0;
        while p < n {
            let k = piece.min(n - p);
            d.append_context(taps.rows(p, k))?;
            p += k;
        }
        assert_eq!(d.visible(), 2047);
        assert!(d.context_rows(n - 2047, n)? == want, "pieces of {piece}: context differs");
        assert_eq!(d.draft(anchor, BLOCK)?, want_d, "pieces of {piece}");
    }
    // Skipping what no query can see changes nothing; the last rows inside the draft's own graph neither.
    d.reset();
    d.skip(n - 2047)?;
    d.append_context(taps.rows(n - 2047, 2040))?;
    d.launch_draft(Some(taps.rows(n - 7, 7)), anchor, BLOCK)?;
    assert_eq!(d.read()?, want_d);
    assert!(d.context_rows(n - 2047, n)? == want);
    d.reset();
    d.launch_draft(Some(taps.rows(0, n)), anchor, BLOCK)?;
    assert_eq!(d.read()?, want_d);
    Ok(())
}

/// Rounds that commit 1..=16 tokens each through the smallest ring: after every wrap the drafter's state and drafts
/// equal a drafter that was fed the committed tokens only (rejected rows never enter the context).
#[test]
fn rounds_wrap_and_roll_back() -> Result<()> {
    let Some(dump) = Dump::open("long_code") else { return Ok(()) };
    let Some((s, mut d)) = rig(2112) else { return Ok(()) };
    let taps = Taps::new(&s, &dump)?;
    let end = taps.seq.len() - 1;
    let fresh = |d: &mut Drafter, n: usize, b: usize| -> Result<(Vec<u16>, Draft)> {
        feed(d, &taps, n)?;
        let lo = n.saturating_sub(2047);
        Ok((d.context_rows(lo, n)?, d.draft(taps.seq[n] as u32, b)?))
    };
    let mut len = 0;
    let mut got = Vec::new();
    let mut i = 0;
    while len < end - 16 {
        let k = [16, 1, 5, 16, 9, 2, 16, 13][i % 8];
        let b = BLOCKS[i % 5];
        d.launch_draft(Some(taps.rows(len, k)), taps.seq[len + k] as u32, b)?;
        len += k;
        if i % 37 == 0 || len > end - 32 {
            let dr = d.read()?;
            got.push((len, b, d.context_rows(len.saturating_sub(2047), len)?, dr));
        }
        i += 1;
    }
    // Cut back in place, then go on: within the ring nothing of the window is lost.
    let (cut, snap) = (len - 60, d.snapshot()?);
    let vis = d.truncate(cut)?;
    d.append_context(taps.rows(cut, 20))?;
    let after_cut = d.draft(taps.seq[cut + 20] as u32, BLOCK)?;
    // A cut far below the ring keeps what is left, and refills.
    let far = d.truncate(len - 2000)?;
    println!("ring 2112 at {len}: {vis} keys visible after a cut of 60, {far} after one of 2000");
    assert!(vis >= 1980 && far < 200);
    d.draft(taps.seq[len - 2000] as u32, BLOCK)?;
    // The snapshot brings the state back although the ring was overwritten.
    d.reset();
    d.append_context(taps.rows(0, 2047))?;
    d.restore(&snap)?;
    let (l, b) = (d.len(), BLOCK);
    let restored = d.draft(taps.seq[l] as u32, b)?;
    let rows = d.context_rows(l - 2047, l)?;
    let f = fresh(&mut d, l, b)?;
    assert!(rows == f.0 && restored == f.1, "snapshot");
    for (n, b, rows, dr) in &got {
        let f = fresh(&mut d, *n, *b)?;
        assert!(*rows == f.0, "context at {n} differs");
        assert_eq!(*dr, f.1, "draft at {n}, block {b}");
    }
    println!("{i} rounds, {} compared", got.len());
    // `after_cut` saw at most 60 + 20 keys fewer than a full window; with the larger ring it sees all of them.
    let full = fresh(&mut d, cut + 20, BLOCK)?.1;
    println!("draft after the cut: {:?}\n  full window       : {:?}", after_cut.tokens, full.tokens);
    Ok(())
}

#[test]
fn every_mode_gives_the_same_bits() -> Result<()> {
    let Some(dump) = Dump::open("code1") else { return Ok(()) };
    let Some((s, mut d)) = rig(DEFAULT_RING) else { return Ok(()) };
    let taps = Taps::new(&s, &dump)?;
    let mut want = None;
    for (graphs, pdl) in [(false, false), (false, true), (true, false), (true, true)] {
        d.set_mode(graphs, pdl);
        let mut all = Vec::new();
        for rep in 0..10 {
            d.reset();
            d.append_context(taps.rows(0, 150))?;
            for n in (155..taps.seq.len() - 1).step_by(5) {
                d.launch_draft(Some(taps.rows(n - 5, 5)), taps.seq[n] as u32, BLOCK)?;
                let x = d.read()?;
                if rep == 0 {
                    all.push(x);
                } else {
                    assert_eq!(all[(n - 155) / 5], x, "graphs {graphs}, pdl {pdl}, repeat {rep}");
                }
            }
        }
        match &want {
            None => want = Some(all),
            Some(w) => assert_eq!(*w, all, "graphs {graphs}, pdl {pdl}"),
        }
    }
    Ok(())
}

#[test]
#[ignore = "timing"]
fn bench_round() -> Result<()> {
    let Some(dump) = Dump::open("long_code") else { return Ok(()) };
    let Some((s, mut d)) = rig(DEFAULT_RING) else { return Ok(()) };
    let taps = Taps::new(&s, &dump)?;
    let (w, ring, other) = d.bytes();
    let m = |b: usize| b as f64 / (1 << 20) as f64;
    println!("bytes: weights {:.1} MiB, ring {:.1} MiB, buffers {:.1} MiB", m(w), m(ring), m(other));
    let n = 2600;
    feed(&mut d, &taps, n)?;
    sync(&s)?;
    for pass in 0..2 {
        let t = Instant::now();
        feed(&mut d, &taps, n)?;
        sync(&s)?;
        println!("append {n} context rows (pass {pass}): {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
    }
    for pdl in [true, false] {
        d.set_mode(true, pdl);
        for b in [16usize, 12, 8, 6, 4] {
            for append in [true, false] {
                let mut v = Vec::new();
                for i in 0..120 {
                    let t = Instant::now();
                    if append {
                        d.truncate(n - 5)?;
                        d.launch_draft(Some(taps.rows(n - 5, 5)), taps.seq[n] as u32, b)?;
                    } else {
                        d.launch_draft(None, taps.seq[n] as u32, b)?;
                    }
                    d.read()?;
                    if i >= 20 {
                        v.push(t.elapsed().as_secs_f64() * 1e3);
                    }
                }
                v.sort_by(f64::total_cmp);
                println!("pdl {pdl} rows {b:2} append {append}: median {:.3} ms, p90 {:.3} ms", v[50], v[90]);
            }
        }
    }
    Ok(())
}
