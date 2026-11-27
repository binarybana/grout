//! grout SIMT tile library: cuda-oxide `#[tile_export]` device functions
//! called from cuTile Rust kernels through `#[cutile::foreign]`.
//!
//! Build: `cargo oxide tilelib --arch sm_120` (CUDA 13.5 tileiras).

use cuda_device::{tile_export, warp};

/// Elementwise relu: the smallest possible export (sanity check).
#[tile_export(tile_shape = 128)]
pub fn relu128(x: f32) -> f32 {
    if x > 0.0 { x } else { 0.0 }
}

/// Butterfly sum over each warp's 32 lanes (warp shuffles inside a tile kernel).
#[tile_export(tile_shape = 128, sync = "warp")]
pub fn warp_sum128(x: f32) -> f32 {
    let mut total = x;
    let mut offset = 16;
    while offset > 0 {
        total += warp::shuffle_xor_f32_sync(u32::MAX, total, offset);
        offset /= 2;
    }
    total
}

/// Order-preserving map of an f32 to u32 (larger float -> larger key).
/// Never 0 for a finite or infinite float, so 0 marks "taken".
#[inline(always)]
fn key(x: f32) -> u32 {
    let b = x.to_bits();
    if b & 0x8000_0000 != 0 { !b } else { b | 0x8000_0000 }
}

/// Warp max of a u32 (all lanes get it). `redux.sync.max.u32` when the
/// backend allows it, else a 5-step xor butterfly.
#[inline(always)]
fn warp_max_u32(v: u32) -> u32 {
    #[cfg(feature = "redux")]
    {
        warp::redux_sync_max_u32(u32::MAX, v)
    }
    #[cfg(not(feature = "redux"))]
    {
        let mut m = v;
        let mut off = 16u32;
        while off > 0 {
            let o = warp::shuffle_xor_sync(u32::MAX, m, off);
            if o > m { m = o; }
            off /= 2;
        }
        m
    }
}

/// Top-8 of 128 for `route_topk`, on one warp: lane `l` holds elements
/// `4l .. 4l+4` of `sel` (selection scores) and `sc` (sigmoid weights).
/// Eight rounds of warp `redux.sync.max` on order-preserving keys; ties go
/// to the lower expert index (lowest lane, then lowest slot), like the tile
/// version's `reduce_max` + `reduce_min(index)`. Round `k` writes expert id
/// and weight to element `k` (lane `k / 4`, slot `k % 4`); elements 8.. are 0.
#[tile_export(tile_shape = 128, sync = "warp")]
pub fn topk8_128(sel: &[f32; 4], sc: &[f32; 4], ids: &mut [i32; 4], ws: &mut [f32; 4]) {
    let lane = warp::lane_id();
    let mut k0 = key(sel[0]);
    let mut k1 = key(sel[1]);
    let mut k2 = key(sel[2]);
    let mut k3 = key(sel[3]);
    let mut oid = [0i32; 4];
    let mut ow = [0.0f32; 4];
    let mut k = 0u32;
    while k < 8 {
        // Local best, ties to the lower slot.
        let mut best = k0;
        let mut slot = 0u32;
        if k1 > best { best = k1; slot = 1; }
        if k2 > best { best = k2; slot = 2; }
        if k3 > best { best = k3; slot = 3; }
        let m = warp_max_u32(best);
        let winners = warp::ballot_sync(u32::MAX, best == m);
        let wl = winners.trailing_zeros();
        let mine = lane == wl;
        let w_local = if slot == 0 { sc[0] } else if slot == 1 { sc[1] } else if slot == 2 { sc[2] } else { sc[3] };
        let slot_w = warp::shuffle_sync(u32::MAX, slot, wl);
        let w = warp::shuffle_f32_sync(u32::MAX, w_local, wl);
        if mine {
            if slot == 0 { k0 = 0; } else if slot == 1 { k1 = 0; } else if slot == 2 { k2 = 0; } else { k3 = 0; }
        }
        let id = (wl * 4 + slot_w) as i32;
        if lane == k / 4 {
            let j = (k % 4) as usize;
            oid[j] = id;
            ow[j] = w;
        }
        k += 1;
    }
    ids[0] = oid[0]; ids[1] = oid[1]; ids[2] = oid[2]; ids[3] = oid[3];
    ws[0] = ow[0]; ws[1] = ow[1]; ws[2] = ow[2]; ws[3] = ow[3];
}

fn main() {}
