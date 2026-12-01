//! The cuda-oxide DSpark draft kernels (`grout::inkling::simt_draft`,
//! `oxide-kernels/src/draft.rs`) against the tile kernels they replace, on
//! random data (skipped without a GPU or the embedded PTX).

use anyhow::Result;
use cutile::api;
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{Context, Stream};
use cutile::tensor::{Reshape, Tensor, ToHostVec};
use cutile::tile_kernel::TileKernel;
use grout::inkling::dspark_kernels::{
    add_rms_norm, argmax_final, markov_conf, markov_logits_argmax, markov_step, mix_rmsnorm,
};
use grout::inkling::simt_draft::{self, MarkovArgs};
use std::sync::Arc;

fn ready() -> Option<(Arc<Stream>, ExecutionContext)> {
    if grout::inkling::simt::ptx().is_none() {
        eprintln!("skipping: no cuda-oxide PTX");
        return None;
    }
    let s = match Context::device_count() {
        Ok(n) if n > 0 => Context::new(0).ok()?.new_stream().ok()?,
        _ => {
            eprintln!("skipping: no CUDA device");
            return None;
        }
    };
    let ctx = ExecutionContext::new(s.clone());
    Some((s, ctx))
}

fn lcg(seed: u32, n: usize, scale: f32) -> Vec<f32> {
    let mut x = seed.wrapping_mul(2654435761).wrapping_add(12345);
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            ((x >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0) * scale
        })
        .collect()
}

fn up<T: cutile::DType + Send + Sync + Clone + 'static>(s: &Arc<Stream>, v: Vec<T>, shape: &[usize]) -> Result<Arc<Tensor<T>>> {
    let t = api::copy_host_vec_to_device(&Arc::new(v)).sync_on(s)?;
    Ok(Arc::new(t.reshape(shape).map_err(|e| anyhow::anyhow!("{e:?}"))?))
}

fn host<T: cutile::DType + Send + Sync + Clone + 'static>(s: &Arc<Stream>, t: &Arc<Tensor<T>>) -> Result<Vec<T>> {
    Ok(t.clone().to_host_vec().sync_on(s)?)
}

fn p<T: cutile::DType>(t: &Tensor<T>) -> u64 {
    t.device_pointer().cu_deviceptr()
}

fn f16v(v: &[f32]) -> Vec<f16> {
    v.iter().map(|&x| f16::from_f32(x)).collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

const R: usize = 256;

#[test]
fn markov_step_matches_tile() -> Result<()> {
    let Some((s, ctx)) = ready() else { return Ok(()) };
    let vocab = 3000usize;
    let wa = up(&s, f16v(&lcg(1, 3 * R * 2 * R, 0.08)), &[3 * R, 2 * R])?;
    let w1 = up(&s, f16v(&lcg(2, vocab * R, 1.0)), &[vocab, R])?;
    let bias = up(&s, lcg(3, 3 * R, 0.5), &[3 * R])?;
    let rctx = up(&s, lcg(4, 7 * 3 * R, 1.0), &[7, 3 * R])?;
    let ids = up(&s, vec![17u32, 2999, 5, 1234, 0, 0, 0, 0], &[8])?;
    let mk = |seed| -> Result<(Arc<Tensor<f32>>, Arc<Tensor<f32>>)> {
        Ok((up(&s, lcg(seed, 2 * R, 1.0), &[2, R])?, up(&s, vec![0f32; R], &[1, R])?))
    };
    let (st_t, lat_t) = mk(9)?;
    let (st_s, lat_s) = mk(9)?;
    for step in 0..4usize {
        unsafe {
            markov_step(&*st_t, &*lat_t, &*rctx, &*bias, &*wa, &*w1, &*ids, step as i32, (step % 2) as i32, ((step + 1) % 2) as i32)
                .generics(vec!["8".to_string()])
                .grid(((R / 8) as u32, 1, 1))
                .execute(&ctx)?;
            simt_draft::markov_step(&ctx, p(&st_s), p(&lat_s), p(&rctx), p(&bias), p(&wa), p(&w1), p(&ids), step, true)?;
        }
        s.synchronize()?;
        let (a, b) = (host(&s, &lat_t)?, host(&s, &lat_s)?);
        let d = max_abs_diff(&a, &b);
        assert!(d < 2e-5, "step {step}: latent differs by {d}");
        let (a, b) = (host(&s, &st_t)?, host(&s, &st_s)?);
        let row = ((step + 1) % 2) * R;
        let d = max_abs_diff(&a[row..row + R], &b[row..row + R]);
        assert!(d < 2e-5, "step {step}: state differs by {d}");
    }
    Ok(())
}

/// The tile chain (`markov_logits_argmax` + `argmax_final` + `markov_conf`)
/// and `markov_logits_k` on the same int8 head: same argmax, close
/// confidence, for greedy, Gumbel (T = 0.7) and forced steps.
#[test]
fn markov_logits_matches_tile() -> Result<()> {
    let Some((s, ctx)) = ready() else { return Ok(()) };
    // GROUT_TEST_VOCAB: a full-size vocab (200058) for timing under nsys.
    let vocab: usize = std::env::var("GROUT_TEST_VOCAB").ok().and_then(|v| v.parse().ok()).unwrap_or(20_011);
    let nb = vocab.div_ceil(64);
    let wq_f = lcg(11, vocab * R, 127.0);
    let wq: Vec<i8> = wq_f.iter().map(|&x| x.round().clamp(-127.0, 127.0) as i8).collect();
    let wq = up(&s, wq, &[vocab, R])?;
    let wqs = up(&s, lcg(12, vocab, 0.01).iter().map(|x| x.abs() + 1e-3).collect(), &[vocab])?;
    let wf = up(&s, vec![f16::from_f32(0.0); vocab * R], &[vocab, R])?;
    let bf = up(&s, lcg(13, vocab, 1.0), &[vocab])?;
    let base = up(&s, lcg(14, 8 * vocab, 4.0), &[8, vocab])?;
    let cap = 30.0f32;
    for (case, (inv_t, forced)) in [(0.0f32, 0i32), (1.0 / 0.7, 0), (0.0, 3)].into_iter().enumerate() {
        let samp = up(&s, vec![inv_t.to_bits() as i32, 1234567], &[2])?;
        let spec = up(&s, vec![0, 0, 4321, 0, forced, 0, 0, 0], &[8])?;
        let ids_t = up(&s, vec![7u32, 11, 13, 17, 19, 23, 29, 31], &[8])?;
        let ids_s = up(&s, vec![7u32, 11, 13, 17, 19, 23, 29, 31], &[8])?;
        let conf_t = up(&s, vec![0f32; 16], &[16])?;
        let conf_s = up(&s, vec![0f32; 16], &[16])?;
        let part = up(&s, vec![0f32; simt_draft::MARKOV_PART * simt_draft::markov_blocks(vocab)], &[simt_draft::MARKOV_PART * simt_draft::markov_blocks(vocab)])?;
        let cnt = up(&s, vec![0i32; 1], &[1])?;
        let mp_v = up(&s, vec![0f32; nb], &[1, nb])?;
        let mp_i = up(&s, vec![0i32; nb], &[1, nb])?;
        let mp_c = up(&s, vec![0f32; 4 * nb], &[4, nb])?;
        for step in 0..7usize {
            let latent = up(&s, lcg(100 + step as u32, R, 1.0), &[1, R])?;
            unsafe {
                markov_logits_argmax(
                    &*mp_v, &*mp_i, &*mp_c, &*wf, &*wq, &*wqs, 1i32, &*latent, &*base, &*bf, &*ids_t, &*spec, &*samp,
                    step as i32, vocab as i32, cap, 1i32,
                )
                .generics(vec!["64".to_string()])
                .grid((nb as u32, 1, 1))
                .execute(&ctx)?;
                argmax_final(&*ids_t, &*mp_v, &*mp_i, nb as i32, (step + 1) as i32)
                    .generics(vec!["1024".to_string()])
                    .grid((1, 1, 1))
                    .execute(&ctx)?;
                markov_conf(&*conf_t, &*mp_v, &*mp_c, nb as i32, step as i32)
                    .generics(vec![nb.next_power_of_two().to_string()])
                    .grid((1, 1, 1))
                    .execute(&ctx)?;
                let a = MarkovArgs {
                    ids: p(&ids_s),
                    conf: p(&conf_s),
                    part: p(&part),
                    cnt: p(&cnt),
                    wq: p(&wq),
                    wqs: p(&wqs),
                    latent: p(&latent),
                    base: p(&base),
                    bf: p(&bf),
                    spec: p(&spec),
                    samp: p(&samp),
                    vocab,
                    cap,
                    gumbel: true,
                };
                simt_draft::markov_logits(&ctx, &a, step, true)?;
            }
            s.synchronize()?;
        }
        let (it, is) = (host(&s, &ids_t)?, host(&s, &ids_s)?);
        assert_eq!(it, is, "case {case}: draft ids differ");
        let (ct, cs) = (host(&s, &conf_t)?, host(&s, &conf_s)?);
        for k in 0..7 {
            let (qt, qs) = (ct[k], cs[k]);
            assert!((qt - qs).abs() <= 1e-3 * qt.abs().max(1e-3), "case {case} step {k}: q {qt} vs {qs}");
            let (mt, ms) = (ct[8 + k], cs[8 + k]);
            if mt.is_finite() || ms.is_finite() {
                assert!((mt - ms).abs() <= 2e-3 * mt.abs().max(1.0), "case {case} step {k}: margin {mt} vs {ms}");
            }
        }
        eprintln!("case {case}: ids {is:?} conf {:?}", &cs[..7]);
        assert_eq!(host(&s, &cnt)?, vec![0], "counter not reset");
    }
    Ok(())
}

#[test]
fn draft_norms_match_tile() -> Result<()> {
    let Some((s, ctx)) = ready() else { return Ok(()) };
    const H: usize = 2304;
    let rows = 8usize;
    let w = up(&s, f16v(&lcg(21, H, 1.0).iter().map(|x| 1.0 + 0.5 * x).collect::<Vec<_>>()), &[H])?;
    let d = up(&s, lcg(22, rows * H, 2.0), &[rows, H])?;
    let ld = 2 * H;
    for add in [false, true] {
        let xt = up(&s, lcg(23, rows * H, 3.0), &[rows, H])?;
        let xs = up(&s, lcg(23, rows * H, 3.0), &[rows, H])?;
        let ot = up(&s, vec![f16::from_f32(0.0); rows * ld], &[rows, ld])?;
        let os = up(&s, vec![f16::from_f32(0.0); rows * ld], &[rows, ld])?;
        unsafe {
            add_rms_norm(&*xt, &*d, &*w, &*ot, add as i32, 0i32, (H / 256) as i32, (H / 256) as i32, 1.0 / H as f32, 1e-6)
                .generics(vec!["256".to_string()])
                .grid((rows as u32, 1, 1))
                .execute(&ctx)?;
            simt_draft::add_norm(&ctx, p(&xs), p(&d), p(&w), p(&os), add, 0, ld, H, rows, 1e-6, true)?;
        }
        s.synchronize()?;
        assert_eq!(max_abs_diff(&host(&s, &xt)?, &host(&s, &xs)?), 0.0, "add: x differs");
        let (a, b) = (host(&s, &ot)?, host(&s, &os)?);
        let (a, b): (Vec<f32>, Vec<f32>) = (a.iter().map(|x| x.to_f32()).collect(), b.iter().map(|x| x.to_f32()).collect());
        let dd = max_abs_diff(&a, &b);
        assert!(dd < 4e-3, "add_norm (add {add}) differs by {dd}");
    }
    // mix: taps [4, t_max, H], rows from src_row0 + t (and the spec-offset row).
    let t_max = 16usize;
    let taps = up(&s, lcg(31, 4 * t_max * H, 2.0), &[4, t_max, H])?;
    let spec = up(&s, vec![0, 5, 0, 0, 0, 0, 0, 0], &[8])?;
    let alpha = [0.3f32, -0.2, 0.7, 0.1];
    for (row_idx, src_row0, step) in [(-1i32, 2usize, 1i32), (1, 0, 0)] {
        let ot = up(&s, vec![f16::from_f32(0.0); rows * ld], &[rows, ld])?;
        let os = up(&s, vec![f16::from_f32(0.0); rows * ld], &[rows, ld])?;
        unsafe {
            mix_rmsnorm(
                &*ot, &*taps, &*w, alpha[0], alpha[1], alpha[2], alpha[3], &*spec, row_idx, src_row0 as f32, step, 0i32,
                (H / 256) as i32, (H / 256) as i32, 1.0 / H as f32, 1e-6,
            )
            .generics(vec!["256".to_string()])
            .grid((rows as u32, 1, 1))
            .execute(&ctx)?;
            simt_draft::mix_norm(&ctx, p(&os), p(&taps), p(&w), alpha, p(&spec), row_idx, src_row0, step, t_max, ld, H, rows, 1e-6, true)?;
        }
        s.synchronize()?;
        let (a, b) = (host(&s, &ot)?, host(&s, &os)?);
        let (a, b): (Vec<f32>, Vec<f32>) = (a.iter().map(|x| x.to_f32()).collect(), b.iter().map(|x| x.to_f32()).collect());
        let dd = max_abs_diff(&a, &b);
        assert!(dd < 4e-3, "mix_norm (row_idx {row_idx}) differs by {dd}");
        assert!(a.iter().any(|&x| x != 0.0), "nothing written");
    }
    Ok(())
}

/// `q8_from_f16_k` against the host `weights::quantize_q8_0`: bit-identical.
#[test]
fn q8_from_f16_matches_host() -> Result<()> {
    let Some((s, ctx)) = ready() else { return Ok(()) };
    let (rows, cols) = (37usize, 2304usize);
    let mut v = lcg(41, rows * cols, 3.0);
    v[5] = 0.0;
    for x in v.iter_mut().take(64) {
        *x = 0.0; // an all-zero block
    }
    let h = f16v(&v);
    let x = up(&s, h.clone(), &[rows, cols])?;
    let q = up(&s, vec![0i8; rows * cols], &[rows, cols])?;
    let sc = up(&s, vec![f16::from_f32(0.0); rows * cols / 32], &[rows, cols / 32])?;
    unsafe { simt_draft::q8_from_f16(&ctx, p(&q), p(&sc), p(&x), rows * cols / 32)? };
    s.synchronize()?;
    let f: Vec<f32> = h.iter().map(|x| x.to_f32()).collect();
    let (hq, hs) = grout::inkling::weights::quantize_q8_0(&f, cols);
    assert_eq!(host(&s, &q)?, hq, "codes");
    let ds: Vec<u16> = host(&s, &sc)?.iter().map(|x| x.to_bits()).collect();
    let hs: Vec<u16> = hs.iter().map(|x| x.to_bits()).collect();
    assert_eq!(ds, hs, "scales");
    Ok(())
}
