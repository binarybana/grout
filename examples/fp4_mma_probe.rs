//! Probe: does cuTile's block-scaled NVFP4 MMA work on this GPU, and how fast is it?
use anyhow::{Result, anyhow};
use cutile::api;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{Context, f4e2m1fnx2, f8e4m3fn, memcpy_dtoh_async};
use cutile::tensor::Tensor;
use cutile::tile_kernel::TileKernel;
use std::sync::Arc;

#[cutile::module]
mod probe {
    use cutile::core::*;

    /// out[m, n] = sum_k W[m, k] X[n, k] with NVFP4 W and X (scale per 16 along k).
    #[cutile::entry(print_ir = false)]
    unsafe fn fp4_gemm<const BM: i32, const BN: i32, const BK: i32, const BKP: i32, const BKS: i32>(
        out: &Tensor<f32, { [-1, -1] }>,
        w: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        ws: &Tensor<f8e4m3fn, { [-1, -1] }>,
        x: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        xs: &Tensor<f8e4m3fn, { [-1, -1] }>,
        k_tiles: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let wp = w.partition(const_shape![BM, BKP]);
        let wsp = ws.partition(const_shape![BM, BKS]);
        let xp = x.partition(const_shape![BN, BKP]);
        let xsp = xs.partition(const_shape![BN, BKS]);
        let mut acc: Tile<f32, { [BM, BN] }> = constant(0.0f32, const_shape![BM, BN]);
        for kk in 0i32..k_tiles {
            let wr: Tile<f4e2m1fnx2, { [BM, BKP] }> = wp.load([pid.0, kk]);
            let wv: Tile<f4e2m1fn, { [BM, BK] }> = wr.unpack(const_shape![BM, BK]);
            let xr: Tile<f4e2m1fnx2, { [BN, BKP] }> = xp.load([pid.1, kk]);
            let xv: Tile<f4e2m1fn, { [BN, BK] }> = xr.unpack(const_shape![BN, BK]);
            let s1: Tile<f8e4m3fn, { [BM, BKS] }> = wsp.load([pid.0, kk]);
            let s2: Tile<f8e4m3fn, { [BN, BKS] }> = xsp.load([pid.1, kk]);
            let xt: Tile<f4e2m1fn, { [BK, BN] }> = xv.transpose();
            let s2t: Tile<f8e4m3fn, { [BKS, BN] }> = s2.transpose();
            acc = mmaf_scaled(wv, xt, acc, s1, s2t);
        }
        let mut op = unsafe { out.partition_full_mut(const_shape![BM, BN]) };
        op.store(acc, [pid.0, pid.1]);
    }
    /// Two-term FP4 rounding of one row per CTA (K = 128 * nch): writes codes,
    /// e4m3 block scales and the per-row f32 scale; also the reconstruction.
    #[cutile::entry(print_ir = false)]
    unsafe fn quant2(
        q1: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        s1: &Tensor<f8e4m3fn, { [-1, -1] }>,
        q2: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        s2: &Tensor<f8e4m3fn, { [-1, -1] }>,
        gs: &Tensor<f32, { [-1] }>,
        recon: &Tensor<f32, { [-1, -1] }>,
        x: &Tensor<f32, { [-1, -1] }>,
        nch: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let r: i32 = pid.0;
        let xp = x.partition(const_shape![1, 128]);
        let mut amax: Tile<f32, { [1] }> = constant(0.0f32, const_shape![1]);
        for c in 0i32..nch {
            let v: Tile<f32, { [1, 128] }> = xp.load([r, c]);
            let a: Tile<f32, { [1] }> = reduce_max(absf(v), 1i32);
            amax = max_tile(amax, a);
        }
        let amax_s: f32 = tile_to_scalar(amax.reshape(const_shape![]));
        let mut g: f32 = amax_s / (6.0f32 * 448.0f32);
        if amax_s == 0.0f32 {
            g = 1.0f32;
        }
        let inv_g: f32 = 1.0f32 / g;
        let mut q1p = unsafe { q1.partition_full_mut(const_shape![1, 64]) };
        let mut q2p = unsafe { q2.partition_full_mut(const_shape![1, 64]) };
        let mut s1p = unsafe { s1.partition_full_mut(const_shape![1, 8]) };
        let mut s2p = unsafe { s2.partition_full_mut(const_shape![1, 8]) };
        let mut rp = unsafe { recon.partition_full_mut(const_shape![1, 128]) };
        let invg8: Tile<f32, { [8, 16] }> = broadcast_scalar(inv_g, const_shape![8, 16]);
        let g8: Tile<f32, { [8, 16] }> = broadcast_scalar(g, const_shape![8, 16]);
        let sixth: Tile<f32, { [8, 1] }> = constant(0.16666667f32, const_shape![8, 1]);
        let zero_s: Tile<f32, { [8, 1] }> = constant(0.0f32, const_shape![8, 1]);
        let one_s: Tile<f32, { [8, 1] }> = constant(1.0f32, const_shape![8, 1]);
        let lim: Tile<f32, { [8, 16] }> = constant(6.0f32, const_shape![8, 16]);
        let nlim: Tile<f32, { [8, 16] }> = constant(-6.0f32, const_shape![8, 16]);
        for c in 0i32..nch {
            let v: Tile<f32, { [1, 128] }> = xp.load([r, c]);
            let v: Tile<f32, { [8, 16] }> = v.reshape(const_shape![8, 16]) * invg8;
            // term 1
            let bm: Tile<f32, { [8] }> = reduce_max(absf(v), 1i32);
            let sc: Tile<f32, { [8, 1] }> = bm.reshape(const_shape![8, 1]) * sixth;
            let sc8: Tile<f8e4m3fn, { [8, 1] }> = convert_tile(sc);
            let scf: Tile<f32, { [8, 1] }> = convert_tile(sc8);
            let nz: Tile<bool, { [8, 1] }> = gt_tile(scf, zero_s);
            let inv: Tile<f32, { [8, 1] }> = select(nz, true_div(one_s, scf), zero_s);
            let y: Tile<f32, { [8, 16] }> = v * inv.broadcast(const_shape![8, 16]);
            let y: Tile<f32, { [8, 16] }> = min_tile(max_tile(y, nlim), lim);
            let c1: Tile<f4e2m1fn, { [8, 16] }> = convert_tile(y);
            let c1f: Tile<f32, { [8, 16] }> = convert_tile(c1);
            let res: Tile<f32, { [8, 16] }> = v - c1f * scf.broadcast(const_shape![8, 16]);
            // term 2
            let bm2: Tile<f32, { [8] }> = reduce_max(absf(res), 1i32);
            let sc2: Tile<f32, { [8, 1] }> = bm2.reshape(const_shape![8, 1]) * sixth;
            let sc28: Tile<f8e4m3fn, { [8, 1] }> = convert_tile(sc2);
            let sc2f: Tile<f32, { [8, 1] }> = convert_tile(sc28);
            let nz2: Tile<bool, { [8, 1] }> = gt_tile(sc2f, zero_s);
            let inv2: Tile<f32, { [8, 1] }> = select(nz2, true_div(one_s, sc2f), zero_s);
            let y2: Tile<f32, { [8, 16] }> = res * inv2.broadcast(const_shape![8, 16]);
            let y2: Tile<f32, { [8, 16] }> = min_tile(max_tile(y2, nlim), lim);
            let c2: Tile<f4e2m1fn, { [8, 16] }> = convert_tile(y2);
            let c2f: Tile<f32, { [8, 16] }> = convert_tile(c2);
            let rec: Tile<f32, { [8, 16] }> = (c1f * scf.broadcast(const_shape![8, 16]) + c2f * sc2f.broadcast(const_shape![8, 16])) * g8;
            rp.store(rec.reshape(const_shape![1, 128]), [r, c]);
            let c1r: Tile<f4e2m1fn, { [1, 128] }> = c1.reshape(const_shape![1, 128]);
            let c2r: Tile<f4e2m1fn, { [1, 128] }> = c2.reshape(const_shape![1, 128]);
            q1p.store(c1r.pack(const_shape![1, 64]), [r, c]);
            q2p.store(c2r.pack(const_shape![1, 64]), [r, c]);
            s1p.store(sc8.reshape(const_shape![1, 8]), [r, c]);
            s2p.store(sc28.reshape(const_shape![1, 8]), [r, c]);
        }
        let mut gp = unsafe { gs.partition_full_mut(const_shape![1]) };
        gp.store(scalar_to_tile(g).reshape(const_shape![1]), [r]);
    }
}

const E2M1: [f32; 16] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];

fn e4m3_to_f32(b: u8) -> f32 {
    let s = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let e = ((b >> 3) & 0xF) as i32;
    let m = (b & 7) as f32;
    if e == 0 { s * m / 8.0 * 2f32.powi(-6) } else { s * (1.0 + m / 8.0) * 2f32.powi(e - 7) }
}

fn main() -> Result<()> {
    let args: Vec<usize> = std::env::args().skip(1).map(|s| s.parse().unwrap()).collect();
    let (m, n, k) = (args.first().copied().unwrap_or(128), args.get(1).copied().unwrap_or(128), args.get(2).copied().unwrap_or(256));
    let (bm, bn, bk) = (args.get(3).copied().unwrap_or(128), args.get(4).copied().unwrap_or(128), args.get(5).copied().unwrap_or(128));
    let dev = Context::new(0).map_err(|e| anyhow!("{e:?}"))?;
    let stream = dev.new_stream().map_err(|e| anyhow!("{e:?}"))?;
    let ctx = ExecutionContext::new(stream.clone());
    let mut seed = 12345u64;
    let mut rnd = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
    let mut mk = |rows: usize| -> (Vec<u8>, Vec<u8>) {
        let codes: Vec<u8> = (0..rows * k / 2).map(|_| rnd() as u8).collect();
        // scales: e4m3 in [0.25, 4]
        let sc: Vec<u8> = (0..rows * k / 16).map(|_| 0x30 + (rnd() % 24) as u8).collect();
        (codes, sc)
    };
    let (wc, wsc) = mk(m);
    let (xc, xsc) = mk(n);
    let up = |v: Vec<u8>, shape: &[usize]| -> Result<Arc<Tensor<u8>>> {
        let t = api::copy_host_vec_to_device(&Arc::new(v)).sync_on(&stream).map_err(|e| anyhow!("{e:?}"))?;
        use cutile::tensor::Reshape;
        Ok(Arc::new(t.reshape(shape).map_err(|e| anyhow!("{e:?}"))?))
    };
    let w = up(wc.clone(), &[m, k / 2])?.reinterpret::<f4e2m1fnx2>(&[m, k / 2]).map_err(|e| anyhow!("{e:?}"))?;
    let ws = up(wsc.clone(), &[m, k / 16])?.reinterpret::<f8e4m3fn>(&[m, k / 16]).map_err(|e| anyhow!("{e:?}"))?;
    let x = up(xc.clone(), &[n, k / 2])?.reinterpret::<f4e2m1fnx2>(&[n, k / 2]).map_err(|e| anyhow!("{e:?}"))?;
    let xs = up(xsc.clone(), &[n, k / 16])?.reinterpret::<f8e4m3fn>(&[n, k / 16]).map_err(|e| anyhow!("{e:?}"))?;
    let out = Arc::new(api::zeros::<f32>(&[m, n]).sync_on(&stream).map_err(|e| anyhow!("{e:?}"))?);
    let launch = || -> Result<()> {
        unsafe {
            probe::fp4_gemm(&*out, &*w, &*ws, &*x, &*xs, (k / bk) as i32)
                .generics(vec![bm.to_string(), bn.to_string(), bk.to_string(), (bk / 2).to_string(), (bk / 16).to_string()])
                .grid(((m / bm) as u32, (n / bn) as u32, 1))
                .execute(&ctx)
        }
        .map_err(|e| anyhow!("{e:?}"))?;
        Ok(())
    };
    launch()?;
    stream.synchronize().map_err(|e| anyhow!("{e:?}"))?;
    let mut got = vec![0f32; m * n];
    unsafe { memcpy_dtoh_async(got.as_mut_ptr(), out.device_pointer().cu_deviceptr(), m * n, &stream).map_err(|e| anyhow!("{e:?}"))? };
    stream.synchronize().map_err(|e| anyhow!("{e:?}"))?;
    let deq = |c: &[u8], s: &[u8], r: usize, j: usize| -> f32 {
        let byte = c[r * k / 2 + j / 2];
        let code = if j % 2 == 0 { byte & 0xF } else { byte >> 4 };
        E2M1[code as usize] * e4m3_to_f32(s[r * k / 16 + j / 16])
    };
    let mut maxerr = 0f32;
    let mut maxref = 0f32;
    for i in (0..m).step_by(7) {
        for jn in (0..n).step_by(5) {
            let mut r = 0f32;
            for j in 0..k { r += deq(&wc, &wsc, i, j) * deq(&xc, &xsc, jn, j); }
            maxerr = maxerr.max((r - got[i * n + jn]).abs());
            maxref = maxref.max(r.abs());
        }
    }
    println!("max abs err {maxerr} (max |ref| {maxref})");

    // quantization probe
    {
        let rows = 64usize; let kq = 2304usize;
        let mut xs_h = vec![0f32; rows * kq];
        let mut st = 777u64;
        for v in xs_h.iter_mut() { st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); let u = ((st >> 33) as f32) / (1u64 << 31) as f32; *v = (u - 0.5) * 4.0 * if st % 97 == 0 { 30.0 } else { 1.0 }; }
        let xd = api::copy_host_vec_to_device(&Arc::new(xs_h.clone())).sync_on(&stream).map_err(|e| anyhow!("{e:?}"))?;
        use cutile::tensor::Reshape;
        let xd = Arc::new(xd.reshape(&[rows, kq]).map_err(|e| anyhow!("{e:?}"))?);
        let z8 = |n: usize, c: usize| -> Result<Arc<Tensor<u8>>> { Ok(Arc::new(api::zeros::<u8>(&[n, c]).sync_on(&stream).map_err(|e| anyhow!("{e:?}"))?)) };
        let q1 = z8(rows, kq / 2)?.reinterpret::<f4e2m1fnx2>(&[rows, kq / 2]).map_err(|e| anyhow!("{e:?}"))?;
        let q2 = z8(rows, kq / 2)?.reinterpret::<f4e2m1fnx2>(&[rows, kq / 2]).map_err(|e| anyhow!("{e:?}"))?;
        let s1 = z8(rows, kq / 16)?.reinterpret::<f8e4m3fn>(&[rows, kq / 16]).map_err(|e| anyhow!("{e:?}"))?;
        let s2 = z8(rows, kq / 16)?.reinterpret::<f8e4m3fn>(&[rows, kq / 16]).map_err(|e| anyhow!("{e:?}"))?;
        let gs = Arc::new(api::zeros::<f32>(&[rows]).sync_on(&stream).map_err(|e| anyhow!("{e:?}"))?);
        let rec = Arc::new(api::zeros::<f32>(&[rows, kq]).sync_on(&stream).map_err(|e| anyhow!("{e:?}"))?);
        unsafe { probe::quant2(&*q1, &*s1, &*q2, &*s2, &*gs, &*rec, &*xd, (kq / 128) as i32).grid((rows as u32, 1, 1)).execute(&ctx) }.map_err(|e| anyhow!("{e:?}"))?;
        stream.synchronize().map_err(|e| anyhow!("{e:?}"))?;
        let mut rh = vec![0f32; rows * kq];
        unsafe { memcpy_dtoh_async(rh.as_mut_ptr(), rec.device_pointer().cu_deviceptr(), rows * kq, &stream).map_err(|e| anyhow!("{e:?}"))? };
        let mut c1h = vec![0u8; rows * kq / 2];
        let mut s1h = vec![0u8; rows * kq / 16];
        let mut gh = vec![0f32; rows];
        unsafe {
            memcpy_dtoh_async(c1h.as_mut_ptr(), q1.device_pointer().cu_deviceptr(), rows * kq / 2, &stream).map_err(|e| anyhow!("{e:?}"))?;
            memcpy_dtoh_async(s1h.as_mut_ptr(), s1.device_pointer().cu_deviceptr(), rows * kq / 16, &stream).map_err(|e| anyhow!("{e:?}"))?;
            memcpy_dtoh_async(gh.as_mut_ptr(), gs.device_pointer().cu_deviceptr(), rows, &stream).map_err(|e| anyhow!("{e:?}"))?;
        }
        stream.synchronize().map_err(|e| anyhow!("{e:?}"))?;
        let (mut num, mut den, mut num1) = (0f64, 0f64, 0f64);
        for r in 0..rows { for j in 0..kq {
            let x = xs_h[r * kq + j] as f64;
            num += (rh[r * kq + j] as f64 - x).powi(2); den += x * x;
            let b = c1h[(r * kq + j) / 2]; let code = if j % 2 == 0 { b & 0xF } else { b >> 4 };
            let t1 = E2M1[code as usize] as f64 * e4m3_to_f32(s1h[(r * kq + j) / 16]) as f64 * gh[r] as f64;
            num1 += (t1 - x).powi(2);
        } }
        println!("two-term rel rms err {:.3e}; first term (from packed codes) {:.3e}", (num / den).sqrt(), (num1 / den).sqrt());
    }
    let iters = 50;
    let t0 = std::time::Instant::now();
    for _ in 0..iters { launch()?; }
    stream.synchronize().map_err(|e| anyhow!("{e:?}"))?;
    let dt = t0.elapsed().as_secs_f64() / iters as f64;
    println!("{m}x{n}x{k} tiles {bm}x{bn}x{bk}: {:.1} us, {:.1} TFLOP/s", dt * 1e6, 2.0 * (m * n * k) as f64 / dt / 1e12);
    Ok(())
}
