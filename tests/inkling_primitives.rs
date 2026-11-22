//! Probes for the cuTile primitives the Inkling-2-Mini kernels rely on: FP4
//! unpack order and conversion, FP8 (E4M3 / E8M0) conversion, transcendental
//! ops, and pointer-tile gathers. Each one is checked against a host value.

use anyhow::Result;
use cutile::api;
use cutile::cuda_async::device_operation::DeviceOp;
use cutile::cuda_core::{Context, f4e2m1fnx2, f8e4m3fn, f8e8m0fnu};
use cutile::tensor::{IntoPartition, Tensor, ToHostVec};
use std::sync::Arc;

#[cutile::module]
mod probes {
    use cutile::core::*;

    #[cutile::entry()]
    fn unpack_fp4(out: &mut Tensor<f32, { [8] }>, packed: &Tensor<f4e2m1fnx2, { [-1] }>) {
        let p: Tile<f4e2m1fnx2, { [4] }> = packed.partition(const_shape![4]).load([0i32]);
        let v: Tile<f4e2m1fn, { [8] }> = p.unpack(const_shape![8]);
        let f: Tile<f32, { [8] }> = convert_tile(v);
        out.store(f);
    }

    #[cutile::entry()]
    fn convert_fp8(
        out_e4m3: &mut Tensor<f32, { [4] }>,
        e4m3: &Tensor<f8e4m3fn, { [-1] }>,
        e8m0: &Tensor<f8e8m0fnu, { [-1] }>,
        out_e8m0: &Tensor<f32, { [-1] }>,
    ) {
        let a: Tile<f8e4m3fn, { [4] }> = e4m3.partition(const_shape![4]).load([0i32]);
        let af: Tile<f32, { [4] }> = convert_tile(a);
        out_e4m3.store(af);
        let b: Tile<f8e8m0fnu, { [4] }> = e8m0.partition(const_shape![4]).load([0i32]);
        let bf: Tile<f32, { [4] }> = convert_tile(b);
        let mut o = unsafe { out_e8m0.partition_full_mut(const_shape![4]) };
        o.store(bf, [0i32]);
    }

    #[cutile::entry()]
    fn transcendental(out: &mut Tensor<f32, { [12] }>, x: &Tensor<f32, { [-1] }>) {
        let t: Tile<f32, { [4] }> = x.partition(const_shape![4]).load([0i32]);
        let a: Tile<f32, { [4] }> = tanh(t);
        let b: Tile<f32, { [4] }> = log(t * t + constant(1.0f32, const_shape![4]));
        let c: Tile<f32, { [4] }> = exp(t);
        let mut o = out.partition_mut(const_shape![4]);
        o.store(a, [0i32]);
        o.store(b, [1i32]);
        o.store(c, [2i32]);
    }

    /// Masked gather with zero padding: out[i] = x[base - i] when in range.
    #[cutile::entry()]
    unsafe fn masked_gather(
        out: &mut Tensor<f32, { [8] }>,
        x: &Tensor<f32, { [-1] }>,
        base: i32,
        len: i32,
    ) {
        let ptr: PointerTile<*const f32, { [] }> = pointer_to_tile(x.as_ptr());
        let ptr: PointerTile<*const f32, { [1] }> = ptr.reshape(const_shape![1]);
        let ptr: PointerTile<*const f32, { [8] }> = ptr.broadcast(const_shape![8]);
        let base_t: Tile<i32, { [8] }> = broadcast_scalar(base, const_shape![8]);
        let lane: Tile<i32, { [8] }> = iota(const_shape![8]);
        let idx: Tile<i32, { [8] }> = base_t - lane;
        let zero_i: Tile<i32, { [8] }> = constant(0i32, const_shape![8]);
        let len_t: Tile<i32, { [8] }> = broadcast_scalar(len, const_shape![8]);
        let valid: Tile<bool, { [8] }> = ge_tile(idx, zero_i) & lt_tile(idx, len_t);
        let safe: Tile<i32, { [8] }> = select(valid, idx, zero_i);
        let addrs: PointerTile<*const f32, { [8] }> = addptr_tile(ptr, safe);
        // SAFETY: only lanes with 0 <= idx < len (inside `x`) are dereferenced.
        let (v, _tok): (Tile<f32, { [8] }>, Token) = unsafe {
            load_ptr_tko(
                addrs,
                ordering::Relaxed,
                Some(scope::Device),
                Some(valid),
                Some(0.0f32),
                None,
                Latency::<0>,
            )
        };
        out.store(v);
    }
}

fn gpu_available() -> bool {
    matches!(Context::device_count(), Ok(n) if n > 0)
}

#[test]
fn fp4_unpack_is_low_nibble_first_and_converts() -> Result<()> {
    if !gpu_available() {
        eprintln!("skipping: no CUDA device");
        return Ok(());
    }
    let ctx = Context::new(0)?;
    let stream = ctx.new_stream()?;
    // codes: 0x1=0.5 0x2=1.0 0x3=1.5 0x4=2.0 0x5=3.0 0x6=4.0 0x7=6.0 0xA=-1.0
    let bytes = vec![
        f4e2m1fnx2::from_nibbles(0x1, 0x2),
        f4e2m1fnx2::from_nibbles(0x3, 0x4),
        f4e2m1fnx2::from_nibbles(0x5, 0x6),
        f4e2m1fnx2::from_nibbles(0x7, 0xA),
    ];
    let packed: Arc<Tensor<f4e2m1fnx2>> = api::copy_host_vec_to_device(&Arc::new(bytes.clone()))
        .sync_on(&stream)?
        .into();
    let out = api::zeros::<f32>(&[8]).sync_on(&stream)?.partition([8]);
    let (out, _) = probes::unpack_fp4(out, packed).sync_on(&stream)?;
    let host = out.unpartition().to_host_vec().sync_on(&stream)?;
    // from_nibbles(lo, hi): figure out which nibble lands first.
    let lo_first = vec![0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -1.0];
    assert_eq!(
        host,
        lo_first,
        "expected low nibble first; raw byte 0 = {:#04x}",
        bytes[0].to_bits()
    );
    Ok(())
}

#[test]
fn fp8_e4m3_and_e8m0_convert() -> Result<()> {
    if !gpu_available() {
        eprintln!("skipping: no CUDA device");
        return Ok(());
    }
    let ctx = Context::new(0)?;
    let stream = ctx.new_stream()?;
    // e4m3: 0x38 = 1.0, 0x40 = 2.0, 0xB8 = -1.0, 0x34 = 0.75
    let e4m3: Arc<Tensor<f8e4m3fn>> = api::copy_host_vec_to_device(&Arc::new(vec![
        f8e4m3fn(0x38),
        f8e4m3fn(0x40),
        f8e4m3fn(0xB8),
        f8e4m3fn(0x34),
    ]))
    .sync_on(&stream)?
    .into();
    // e8m0: 2^(b - 127)
    let e8m0: Arc<Tensor<f8e8m0fnu>> = api::copy_host_vec_to_device(&Arc::new(vec![
        f8e8m0fnu(127),
        f8e8m0fnu(128),
        f8e8m0fnu(120),
        f8e8m0fnu(130),
    ]))
    .sync_on(&stream)?
    .into();
    let out_e8m0: Arc<Tensor<f32>> = api::zeros::<f32>(&[4]).sync_on(&stream)?.into();
    let out = api::zeros::<f32>(&[4]).sync_on(&stream)?.partition([4]);
    let (out, _, _, out_e8m0) =
        probes::convert_fp8(out, e4m3, e8m0, out_e8m0).sync_on(&stream)?;
    let a = out.unpartition().to_host_vec().sync_on(&stream)?;
    let b = out_e8m0.to_host_vec().sync_on(&stream)?;
    assert_eq!(a, vec![1.0, 2.0, -1.0, 0.75]);
    assert_eq!(b, vec![1.0, 2.0, 2f32.powi(-7), 8.0]);
    Ok(())
}

#[test]
fn transcendental_ops_match_host() -> Result<()> {
    if !gpu_available() {
        eprintln!("skipping: no CUDA device");
        return Ok(());
    }
    let ctx = Context::new(0)?;
    let stream = ctx.new_stream()?;
    let xs = vec![-2.0f32, -0.25, 0.5, 3.0];
    let x: Arc<Tensor<f32>> = api::copy_host_vec_to_device(&Arc::new(xs.clone()))
        .sync_on(&stream)?
        .into();
    let out = api::zeros::<f32>(&[12]).sync_on(&stream)?.partition([12]);
    let (out, _) = probes::transcendental(out, x).sync_on(&stream)?;
    let host = out.unpartition().to_host_vec().sync_on(&stream)?;
    for (i, &v) in xs.iter().enumerate() {
        assert!((host[i] - v.tanh()).abs() < 1e-5, "tanh({v})={}", host[i]);
        assert!((host[4 + i] - (v * v + 1.0).ln()).abs() < 1e-5, "log");
        assert!(
            (host[8 + i] - v.exp()).abs() < 1e-4 * v.exp().max(1.0),
            "exp"
        );
    }
    Ok(())
}

#[test]
fn masked_pointer_gather_pads_with_zero() -> Result<()> {
    if !gpu_available() {
        eprintln!("skipping: no CUDA device");
        return Ok(());
    }
    let ctx = Context::new(0)?;
    let stream = ctx.new_stream()?;
    let xs: Vec<f32> = (0..6).map(|i| 10.0 + i as f32).collect();
    let x: Arc<Tensor<f32>> = api::copy_host_vec_to_device(&Arc::new(xs))
        .sync_on(&stream)?
        .into();
    let out = api::zeros::<f32>(&[8]).sync_on(&stream)?.partition([8]);
    // base 7, len 6: indices 7,6 out of range; 5..0 valid; then -1 out of range.
    let (out, _, _, _) = unsafe { probes::masked_gather(out, x, 7, 6) }.sync_on(&stream)?;
    let host = out.unpartition().to_host_vec().sync_on(&stream)?;
    assert_eq!(host, vec![0.0, 0.0, 15.0, 14.0, 13.0, 12.0, 11.0, 10.0]);
    Ok(())
}
