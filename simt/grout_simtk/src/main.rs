//! grout whole SIMT kernels (cuda-oxide `#[kernel]`), loaded from PTX by
//! `grout::inkling::simt` and launched on the engine's stream between cuTile
//! kernels. Build: `simt/build.sh` (`cargo oxide build --arch sm_120`).

use cuda_device::{kernel, thread, warp};
use cuda_host::cuda_module;

mod gemv;

#[cuda_module]
mod kernels {
    use super::*;

    #[inline(always)]
    fn key(x: f32) -> u32 {
        let b = x.to_bits();
        if b & 0x8000_0000 != 0 { !b } else { b | 0x8000_0000 }
    }

    /// Whole-kernel `route_topk`: one warp per token, 4 tokens per 128-thread
    /// block. Lane `l` owns experts `4l .. 4l+4`. Sigmoid, top-8 (ties to
    /// the lower index) and renormalized weights, as `inkling_kernels::route_topk`.
    #[kernel]
    pub unsafe fn route_topk_warp(
        idx_out: *mut i32,
        w_out: *mut f32,
        logits: *const f32,
        bias: *const f32,
        route_scale: f32,
        t_len: u32,
    ) {
        let tid = thread::threadIdx_x();
        let t = thread::blockIdx_x() * 4 + tid / 32;
        if t >= t_len {
            return;
        }
        let lane = tid % 32;
        let base = (t * 128 + lane * 4) as usize;
        let mut sc = [0.0f32; 4];
        let mut k = [0u32; 4];
        let mut j = 0usize;
        while j < 4 {
            let lg = unsafe { *logits.add(base + j) };
            let s = 1.0f32 / (1.0f32 + (0.0f32 - lg).exp());
            sc[j] = s;
            k[j] = key(s + unsafe { *bias.add((lane * 4) as usize + j) });
            j += 1;
        }
        let mut my_id = 0i32;
        let mut my_w = 0.0f32;
        let mut wsum = 0.0f32;
        let mut r = 0u32;
        while r < 8 {
            let mut best = k[0];
            let mut slot = 0u32;
            if k[1] > best { best = k[1]; slot = 1; }
            if k[2] > best { best = k[2]; slot = 2; }
            if k[3] > best { best = k[3]; slot = 3; }
            let m = warp::redux_sync_max_u32(u32::MAX, best);
            let wl = warp::ballot_sync(u32::MAX, best == m).trailing_zeros();
            let w_local = if slot == 0 { sc[0] } else if slot == 1 { sc[1] } else if slot == 2 { sc[2] } else { sc[3] };
            let slot_w = warp::shuffle_sync(u32::MAX, slot, wl);
            let w = warp::shuffle_f32_sync(u32::MAX, w_local, wl);
            if lane == wl {
                if slot == 0 { k[0] = 0; } else if slot == 1 { k[1] = 0; } else if slot == 2 { k[2] = 0; } else { k[3] = 0; }
            }
            if lane == r {
                my_id = (wl * 4 + slot_w) as i32;
                my_w = w;
            }
            wsum += w;
            r += 1;
        }
        if lane < 8 {
            let f = route_scale / (wsum + 1.0e-20f32);
            unsafe {
                *idx_out.add((t * 8 + lane) as usize) = my_id;
                *w_out.add((t * 8 + lane) as usize) = my_w * f;
            }
        }
    }
}

fn main() {}
