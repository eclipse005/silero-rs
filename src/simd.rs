//! 硬件通用、零依赖的 f32 SIMD 微内核。
//!
//! 权重按 `[oc_blk][k][i][16]` 打包：16 个 oc 连续存放，向量 lane 直接对应
//! 不同输出通道。因此 GEMV/GEMM 不做水平归约，每个 lane 的乘加顺序固定为
//! `k=0..K-1`、`i=0..D-1`。AVX2 为 8 lane，SSE2/NEON/wasm128 为 4 lane。

#![allow(unsafe_op_in_unsafe_fn)]

use crate::transcendental;

pub const OC_BLOCK: usize = 16;
pub const LANE_BLOCK: usize = 16;

/// `SILERO_SIMD=0` 强制标量。
pub fn simd_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        let allowed = std::env::var("SILERO_SIMD")
            .map(|v| v != "0")
            .unwrap_or(true);
        if !allowed {
            return false;
        }
        #[cfg(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            all(target_arch = "wasm32", target_feature = "simd128")
        ))]
        {
            true
        }
        #[cfg(not(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        {
            false
        }
    })
}

pub fn avx2_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            simd_enabled()
                && std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    })
}

// ---------------------------------------------------------------------------
//  Activations
// ---------------------------------------------------------------------------

pub fn sigmoid_n(src: &[f32], dst: &mut [f32]) {
    debug_assert_eq!(src.len(), dst.len());
    if !simd_enabled() {
        return sigmoid_scalar(src, dst);
    }
    #[cfg(target_arch = "x86_64")]
    {
        if avx2_enabled() {
            unsafe { sigmoid_avx2(src, dst) };
        } else {
            unsafe { sigmoid_sse2(src, dst) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { sigmoid_neon(src, dst) };
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        unsafe { sigmoid_wasm(src, dst) };
        return;
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    sigmoid_scalar(src, dst);
}

pub fn tanh_n(src: &[f32], dst: &mut [f32]) {
    debug_assert_eq!(src.len(), dst.len());
    if !simd_enabled() {
        return tanh_scalar(src, dst);
    }
    #[cfg(target_arch = "x86_64")]
    {
        if avx2_enabled() {
            unsafe { tanh_avx2(src, dst) };
        } else {
            unsafe { tanh_sse2(src, dst) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { tanh_neon(src, dst) };
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        unsafe { tanh_wasm(src, dst) };
        return;
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    tanh_scalar(src, dst);
}

#[inline]
fn sigmoid_scalar(src: &[f32], dst: &mut [f32]) {
    for (d, s) in dst.iter_mut().zip(src) {
        *d = transcendental::sigmoid(*s);
    }
}

#[inline]
fn tanh_scalar(src: &[f32], dst: &mut [f32]) {
    for (d, s) in dst.iter_mut().zip(src) {
        *d = transcendental::tanh(*s);
    }
}

// ---------------------------------------------------------------------------
//  Packed GEMM
// ---------------------------------------------------------------------------

pub fn packed_gemm(
    w: &[f32],
    x: &[f32],
    bias: &[f32],
    t: usize,
    k: usize,
    d: usize,
    n: usize,
    out: &mut [f32],
) {
    packed_gemm_act(w, x, bias, t, k, d, n, false, out);
}

/// [`packed_gemm`] + 可选 ReLU 融合到写回（批量 conv3/conv4 免二次遍历）。
pub fn packed_gemm_act(
    w: &[f32],
    x: &[f32],
    bias: &[f32],
    t: usize,
    k: usize,
    d: usize,
    n: usize,
    relu: bool,
    out: &mut [f32],
) {
    debug_assert_eq!(w.len(), (n / OC_BLOCK) * k * d * LANE_BLOCK);
    debug_assert_eq!(x.len(), t * k * d);
    debug_assert_eq!(out.len(), t * n);
    debug_assert_eq!(bias.len(), n);
    if !simd_enabled() {
        return packed_gemm_scalar(w, x, bias, t, k, d, n, relu, out);
    }
    #[cfg(target_arch = "x86_64")]
    {
        if avx2_enabled() {
            unsafe { packed_gemm_avx2(w, x, bias, t, k, d, n, relu, out) };
        } else {
            unsafe { packed_gemm_sse2(w, x, bias, t, k, d, n, relu, out) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { packed_gemm_neon(w, x, bias, t, k, d, n, relu, out) };
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        unsafe { packed_gemm_wasm(w, x, bias, t, k, d, n, relu, out) };
        return;
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    packed_gemm_scalar(w, x, bias, t, k, d, n, relu, out);
}

#[inline]
fn packed_gemm_scalar(
    w: &[f32],
    x: &[f32],
    bias: &[f32],
    t: usize,
    k: usize,
    d: usize,
    n: usize,
    relu: bool,
    out: &mut [f32],
) {
    let blocks = n / OC_BLOCK;
    for ti in 0..t {
        for cb in 0..blocks {
            for lane in 0..OC_BLOCK {
                let j = cb * OC_BLOCK + lane;
                let mut sum = 0.0f32;
                for kk in 0..k {
                    let base = (cb * k * d + kk * d) * LANE_BLOCK;
                    for i in 0..d {
                        sum += w[base + lane + i * LANE_BLOCK] * x[ti * k * d + kk * d + i];
                    }
                }
                let v = bias[j] + sum;
                out[ti * n + j] = if relu && v < 0.0 { 0.0 } else { v };
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn packed_gemm_avx2(
    w: &[f32],
    x: &[f32],
    bias: &[f32],
    t: usize,
    k: usize,
    d: usize,
    n: usize,
    relu: bool,
    out: &mut [f32],
) {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_broadcast_ss, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_max_ps,
        _mm256_setzero_ps, _mm256_storeu_ps,
    };
    let zero = _mm256_setzero_ps();
    let blocks = n / OC_BLOCK;
    let (wp, xp, bp, op) = (w.as_ptr(), x.as_ptr(), bias.as_ptr(), out.as_mut_ptr());
    if t == 1 {
        // 单帧（wih/whh/conv3/conv4）：一次吃 4 个 oc 块 = 64 通道 = 8 条独立 FMA 链
        // （lo/hi × 4 块），1 次 x 广播喂 8 条链，打破单链 4-5 拍 FMA 延迟。
        // n 恒为 64 的倍数（blocks 是 4 的倍数）；其余规模走下方通用路径。
        if blocks % 4 == 0 {
            for cb0 in (0..blocks).step_by(4) {
                let mut acc_lo = [zero; 4];
                let mut acc_hi = [zero; 4];
                for kk in 0..k {
                    for i in 0..d {
                        let xv = _mm256_broadcast_ss(&*xp.add(kk * d + i));
                        let off = (kk * d + i) * LANE_BLOCK;
                        for b in 0..4 {
                            let wrow = wp.add((cb0 + b) * k * d * LANE_BLOCK + off);
                            acc_lo[b] = _mm256_fmadd_ps(_mm256_loadu_ps(wrow), xv, acc_lo[b]);
                            acc_hi[b] =
                                _mm256_fmadd_ps(_mm256_loadu_ps(wrow.add(8)), xv, acc_hi[b]);
                        }
                    }
                }
                for b in 0..4 {
                    let j0 = (cb0 + b) * OC_BLOCK;
                    let mut r_lo = _mm256_add_ps(acc_lo[b], _mm256_loadu_ps(bp.add(j0)));
                    let mut r_hi = _mm256_add_ps(acc_hi[b], _mm256_loadu_ps(bp.add(j0 + 8)));
                    if relu {
                        r_lo = _mm256_max_ps(r_lo, zero);
                        r_hi = _mm256_max_ps(r_hi, zero);
                    }
                    _mm256_storeu_ps(op.add(j0), r_lo);
                    _mm256_storeu_ps(op.add(j0 + 8), r_hi);
                }
            }
            return;
        }
    }
    // 通用路径（批量 stream）：MR=4 帧 × lo/hi 两半 = 8 条独立 FMA 链，w 每列只
    // 加载一次，同一帧的 x 广播一次喂 lo+hi 两半。t == 1 时 m == 1，仍有 lo/hi
    // 两条链。每输出累加顺序固定 kk 外、i 内，与标量/t==1 路径逐位一致。
    const MR: usize = 4;
    for cb in 0..blocks {
        let wb = wp.add(cb * k * d * LANE_BLOCK);
        let j0 = cb * OC_BLOCK;
        let bv_lo = _mm256_loadu_ps(bp.add(j0));
        let bv_hi = _mm256_loadu_ps(bp.add(j0 + 8));
        for ti0 in (0..t).step_by(MR) {
            let m = (t - ti0).min(MR);
            let mut acc_lo = [zero; 4];
            let mut acc_hi = [zero; 4];
            if m == MR {
                for kk in 0..k {
                    let wrow = wb.add((kk * d) * LANE_BLOCK);
                    let x0 = xp.add((ti0) * k * d + kk * d);
                    let x1 = xp.add((ti0 + 1) * k * d + kk * d);
                    let x2 = xp.add((ti0 + 2) * k * d + kk * d);
                    let x3 = xp.add((ti0 + 3) * k * d + kk * d);
                    for i in 0..d {
                        let w_lo = _mm256_loadu_ps(wrow.add(i * LANE_BLOCK));
                        let w_hi = _mm256_loadu_ps(wrow.add(i * LANE_BLOCK + 8));
                        let xv0 = _mm256_broadcast_ss(&*x0.add(i));
                        let xv1 = _mm256_broadcast_ss(&*x1.add(i));
                        let xv2 = _mm256_broadcast_ss(&*x2.add(i));
                        let xv3 = _mm256_broadcast_ss(&*x3.add(i));
                        acc_lo[0] = _mm256_fmadd_ps(w_lo, xv0, acc_lo[0]);
                        acc_hi[0] = _mm256_fmadd_ps(w_hi, xv0, acc_hi[0]);
                        acc_lo[1] = _mm256_fmadd_ps(w_lo, xv1, acc_lo[1]);
                        acc_hi[1] = _mm256_fmadd_ps(w_hi, xv1, acc_hi[1]);
                        acc_lo[2] = _mm256_fmadd_ps(w_lo, xv2, acc_lo[2]);
                        acc_hi[2] = _mm256_fmadd_ps(w_hi, xv2, acc_hi[2]);
                        acc_lo[3] = _mm256_fmadd_ps(w_lo, xv3, acc_lo[3]);
                        acc_hi[3] = _mm256_fmadd_ps(w_hi, xv3, acc_hi[3]);
                    }
                }
            } else {
                for kk in 0..k {
                    let wrow = wb.add((kk * d) * LANE_BLOCK);
                    for i in 0..d {
                        let w_lo = _mm256_loadu_ps(wrow.add(i * LANE_BLOCK));
                        let w_hi = _mm256_loadu_ps(wrow.add(i * LANE_BLOCK + 8));
                        for u in 0..m {
                            let xv =
                                _mm256_broadcast_ss(&*xp.add((ti0 + u) * k * d + kk * d + i));
                            acc_lo[u] = _mm256_fmadd_ps(w_lo, xv, acc_lo[u]);
                            acc_hi[u] = _mm256_fmadd_ps(w_hi, xv, acc_hi[u]);
                        }
                    }
                }
            }
            for u in 0..m {
                let mut r_lo = _mm256_add_ps(acc_lo[u], bv_lo);
                let mut r_hi = _mm256_add_ps(acc_hi[u], bv_hi);
                if relu {
                    r_lo = _mm256_max_ps(r_lo, zero);
                    r_hi = _mm256_max_ps(r_hi, zero);
                }
                _mm256_storeu_ps(op.add((ti0 + u) * n + j0), r_lo);
                _mm256_storeu_ps(op.add((ti0 + u) * n + j0 + 8), r_hi);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn packed_gemm_sse2(
    w: &[f32],
    x: &[f32],
    bias: &[f32],
    t: usize,
    k: usize,
    d: usize,
    n: usize,
    relu: bool,
    out: &mut [f32],
) {
    use std::arch::x86_64::{
        _mm_add_ps, _mm_loadu_ps, _mm_max_ps, _mm_mul_ps, _mm_set1_ps, _mm_storeu_ps, _mm_xor_ps,
    };
    let zero = _mm_xor_ps(_mm_set1_ps(0.0), _mm_set1_ps(0.0));
    let blocks = n / OC_BLOCK;
    let (wp, xp, bp, op) = (w.as_ptr(), x.as_ptr(), bias.as_ptr(), out.as_mut_ptr());
    if t == 1 {
        // 单帧：一次吃 2 个 oc 块 = 32 通道 = 8 条独立 FMA 链（XMM 寄存器预算内）。
        if blocks % 2 == 0 {
            for cb0 in (0..blocks).step_by(2) {
                let mut acc = [[zero; 4]; 2]; // [b][q]：2 块 × 4 quad
                for kk in 0..k {
                    for i in 0..d {
                        let xv = _mm_set1_ps(*xp.add(kk * d + i));
                        let off = (kk * d + i) * LANE_BLOCK;
                        for b in 0..2 {
                            let wrow = wp.add((cb0 + b) * k * d * LANE_BLOCK + off);
                            for q in 0..4 {
                                acc[b][q] = _mm_add_ps(
                                    _mm_mul_ps(_mm_loadu_ps(wrow.add(q * 4)), xv),
                                    acc[b][q],
                                );
                            }
                        }
                    }
                }
                for b in 0..2 {
                    let j0 = (cb0 + b) * OC_BLOCK;
                    for q in 0..4 {
                        let mut r = _mm_add_ps(acc[b][q], _mm_loadu_ps(bp.add(j0 + q * 4)));
                        if relu {
                            r = _mm_max_ps(r, zero);
                        }
                        _mm_storeu_ps(op.add(j0 + q * 4), r);
                    }
                }
            }
            return;
        }
    }
    // 通用路径：MR=4 帧 × 8 通道 = 8 条独立 FMA 链，w 每列只加载一次，同帧 x
    // 广播一次喂两个 quad。
    const MR: usize = 4;
    for ti0 in (0..t).step_by(MR) {
        let m = (t - ti0).min(MR);
        for cb in 0..blocks {
            let wb = wp.add(cb * k * d * LANE_BLOCK);
            for g in 0..2 {
                let mut acc_a = [zero; 4];
                let mut acc_b = [zero; 4];
                for kk in 0..k {
                    let wrow = wb.add((kk * d) * LANE_BLOCK + g * 8);
                    for i in 0..d {
                        let wa = _mm_loadu_ps(wrow.add(i * LANE_BLOCK));
                        let wbv = _mm_loadu_ps(wrow.add(i * LANE_BLOCK + 4));
                        for u in 0..4 {
                            if u < m {
                                let xv = _mm_set1_ps(*xp.add((ti0 + u) * k * d + kk * d + i));
                                acc_a[u] = _mm_add_ps(_mm_mul_ps(wa, xv), acc_a[u]);
                                acc_b[u] = _mm_add_ps(_mm_mul_ps(wbv, xv), acc_b[u]);
                            }
                        }
                    }
                }
                let j0 = cb * OC_BLOCK + g * 8;
                let ba = _mm_loadu_ps(bp.add(j0));
                let bb = _mm_loadu_ps(bp.add(j0 + 4));
                for u in 0..4 {
                    if u < m {
                        let mut ra = _mm_add_ps(acc_a[u], ba);
                        let mut rb = _mm_add_ps(acc_b[u], bb);
                        if relu {
                            ra = _mm_max_ps(ra, zero);
                            rb = _mm_max_ps(rb, zero);
                        }
                        _mm_storeu_ps(op.add((ti0 + u) * n + j0), ra);
                        _mm_storeu_ps(op.add((ti0 + u) * n + j0 + 4), rb);
                    }
                }
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn packed_gemm_neon(
    w: &[f32],
    x: &[f32],
    bias: &[f32],
    t: usize,
    k: usize,
    d: usize,
    n: usize,
    relu: bool,
    out: &mut [f32],
) {
    use std::arch::aarch64::{
        vaddq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32, vmaxq_f32, vst1q_f32,
    };
    let zero = vdupq_n_f32(0.0);
    let blocks = n / OC_BLOCK;
    let (wp, xp, bp, op) = (w.as_ptr(), x.as_ptr(), bias.as_ptr(), out.as_mut_ptr());
    if t == 1 {
        // 单帧：一次吃 2 个 oc 块 = 32 通道 = 8 条独立 FMA 链。
        if blocks % 2 == 0 {
            for cb0 in (0..blocks).step_by(2) {
                let mut acc = [[zero; 4]; 2]; // [b][q]：2 块 × 4 quad
                for kk in 0..k {
                    for i in 0..d {
                        let xv = vdupq_n_f32(*xp.add(kk * d + i));
                        let off = (kk * d + i) * LANE_BLOCK;
                        for b in 0..2 {
                            let wrow = wp.add((cb0 + b) * k * d * LANE_BLOCK + off);
                            for q in 0..4 {
                                acc[b][q] = vfmaq_f32(acc[b][q], vld1q_f32(wrow.add(q * 4)), xv);
                            }
                        }
                    }
                }
                for b in 0..2 {
                    let j0 = (cb0 + b) * OC_BLOCK;
                    for q in 0..4 {
                        let mut r = vaddq_f32(acc[b][q], vld1q_f32(bp.add(j0 + q * 4)));
                        if relu {
                            r = vmaxq_f32(r, zero);
                        }
                        vst1q_f32(op.add(j0 + q * 4), r);
                    }
                }
            }
            return;
        }
    }
    // 通用路径：MR=4 帧 × 8 通道 = 8 条独立 FMA 链，w 每列只加载一次，同帧 x
    // 广播一次喂两个 quad。
    const MR: usize = 4;
    for ti0 in (0..t).step_by(MR) {
        let m = (t - ti0).min(MR);
        for cb in 0..blocks {
            let wb = wp.add(cb * k * d * LANE_BLOCK);
            for g in 0..2 {
                let mut acc_a = [zero; 4];
                let mut acc_b = [zero; 4];
                for kk in 0..k {
                    let wrow = wb.add((kk * d) * LANE_BLOCK + g * 8);
                    for i in 0..d {
                        let wa = vld1q_f32(wrow.add(i * LANE_BLOCK));
                        let wbv = vld1q_f32(wrow.add(i * LANE_BLOCK + 4));
                        for u in 0..4 {
                            if u < m {
                                let xv = vdupq_n_f32(*xp.add((ti0 + u) * k * d + kk * d + i));
                                acc_a[u] = vfmaq_f32(acc_a[u], wa, xv);
                                acc_b[u] = vfmaq_f32(acc_b[u], wbv, xv);
                            }
                        }
                    }
                }
                let j0 = cb * OC_BLOCK + g * 8;
                let ba = vld1q_f32(bp.add(j0));
                let bb = vld1q_f32(bp.add(j0 + 4));
                for u in 0..4 {
                    if u < m {
                        let mut ra = vaddq_f32(acc_a[u], ba);
                        let mut rb = vaddq_f32(acc_b[u], bb);
                        if relu {
                            ra = vmaxq_f32(ra, zero);
                            rb = vmaxq_f32(rb, zero);
                        }
                        vst1q_f32(op.add((ti0 + u) * n + j0), ra);
                        vst1q_f32(op.add((ti0 + u) * n + j0 + 4), rb);
                    }
                }
            }
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
unsafe fn packed_gemm_wasm(
    w: &[f32],
    x: &[f32],
    bias: &[f32],
    t: usize,
    k: usize,
    d: usize,
    n: usize,
    relu: bool,
    out: &mut [f32],
) {
    use std::arch::wasm32::{f32x4_add, f32x4_max, f32x4_mul, f32x4_splat, v128, v128_load, v128_store};
    let zero = f32x4_splat(0.0);
    let blocks = n / OC_BLOCK;
    let (wp, xp, bp, op) = (w.as_ptr(), x.as_ptr(), bias.as_ptr(), out.as_mut_ptr());
    if t == 1 {
        // 单帧：一次吃 2 个 oc 块 = 32 通道 = 8 条独立 FMA 链。
        if blocks % 2 == 0 {
            for cb0 in (0..blocks).step_by(2) {
                let mut acc = [[zero; 4]; 2]; // [b][q]：2 块 × 4 quad
                for kk in 0..k {
                    for i in 0..d {
                        let xv = f32x4_splat(*xp.add(kk * d + i));
                        let off = (kk * d + i) * LANE_BLOCK;
                        for b in 0..2 {
                            let wrow = wp.add((cb0 + b) * k * d * LANE_BLOCK + off);
                            for q in 0..4 {
                                let wv = v128_load(wrow.add(q * 4) as *const v128);
                                acc[b][q] = f32x4_add(f32x4_mul(wv, xv), acc[b][q]);
                            }
                        }
                    }
                }
                for b in 0..2 {
                    let j0 = (cb0 + b) * OC_BLOCK;
                    for q in 0..4 {
                        let mut r = f32x4_add(
                            acc[b][q],
                            v128_load(bp.add(j0 + q * 4) as *const v128),
                        );
                        if relu {
                            r = f32x4_max(r, zero);
                        }
                        v128_store(op.add(j0 + q * 4) as *mut v128, r);
                    }
                }
            }
            return;
        }
    }
    // 通用路径：MR=4 帧 × 8 通道 = 8 条独立 FMA 链，w 每列只加载一次，同帧 x
    // 广播一次喂两个 quad。
    const MR: usize = 4;
    for ti0 in (0..t).step_by(MR) {
        let m = (t - ti0).min(MR);
        for cb in 0..blocks {
            let wb = wp.add(cb * k * d * LANE_BLOCK);
            for g in 0..2 {
                let mut acc_a = [zero; 4];
                let mut acc_b = [zero; 4];
                for kk in 0..k {
                    let wrow = wb.add((kk * d) * LANE_BLOCK + g * 8);
                    for i in 0..d {
                        let wa = v128_load(wrow.add(i * LANE_BLOCK) as *const v128);
                        let wbv = v128_load(wrow.add(i * LANE_BLOCK + 4) as *const v128);
                        for u in 0..4 {
                            if u < m {
                                let xv = f32x4_splat(*xp.add((ti0 + u) * k * d + kk * d + i));
                                acc_a[u] = f32x4_add(f32x4_mul(wa, xv), acc_a[u]);
                                acc_b[u] = f32x4_add(f32x4_mul(wbv, xv), acc_b[u]);
                            }
                        }
                    }
                }
                let j0 = cb * OC_BLOCK + g * 8;
                let ba = v128_load(bp.add(j0) as *const v128);
                let bb = v128_load(bp.add(j0 + 4) as *const v128);
                for u in 0..4 {
                    if u < m {
                        let mut ra = f32x4_add(acc_a[u], ba);
                        let mut rb = f32x4_add(acc_b[u], bb);
                        if relu {
                            ra = f32x4_max(ra, zero);
                            rb = f32x4_max(rb, zero);
                        }
                        v128_store(op.add((ti0 + u) * n + j0) as *mut v128, ra);
                        v128_store(op.add((ti0 + u) * n + j0 + 4) as *mut v128, rb);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
//  Packed convolution (taps=2 or 3, t_out <= 4)
// ---------------------------------------------------------------------------

pub fn packed_conv(
    input: &[f32],
    t_in: usize,
    d: usize,
    stride: usize,
    taps: usize,
    k0: usize,
    w: &[f32],
    bias: &[f32],
    n: usize,
    relu: bool,
    out: &mut [f32],
) {
    let t_out = (t_in - 1) / stride + 1;
    debug_assert_eq!(input.len(), t_in * d);
    debug_assert_eq!(w.len(), taps * (n / OC_BLOCK) * d * LANE_BLOCK);
    debug_assert_eq!(out.len(), t_out * n);
    if !simd_enabled() || t_out > 4 {
        return packed_conv_scalar(input, t_in, d, stride, taps, k0, w, bias, n, relu, out);
    }
    #[cfg(target_arch = "x86_64")]
    {
        if avx2_enabled() {
            unsafe { packed_conv_avx2(input, t_in, d, stride, taps, k0, w, bias, n, relu, out) };
        } else {
            unsafe { packed_conv_sse2(input, t_in, d, stride, taps, k0, w, bias, n, relu, out) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { packed_conv_neon(input, t_in, d, stride, taps, k0, w, bias, n, relu, out) };
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        unsafe { packed_conv_wasm(input, t_in, d, stride, taps, k0, w, bias, n, relu, out) };
        return;
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    packed_conv_scalar(input, t_in, d, stride, taps, k0, w, bias, n, relu, out);
}

/// 每 tap 的合法 ti 区间：row = ti·stride + k0 + kk 必须落在 [1, t_in]。
/// 返回 (ti_lo, ti_hi_excl)；行随 ti 单调 → 区间连续，可安全提出 i 循环。
#[inline]
fn conv_ti_window(t_in: usize, stride: usize, k0: usize, kk: usize, t_out: usize) -> (usize, usize) {
    let base = k0 + kk;
    if base > t_in {
        return (0, 0); // 整个 tap 越界
    }
    let ti_lo = if base == 0 { 1 } else { 0 }; // row == 0 仅当 base == 0 且 ti == 0
    let ti_hi = (((t_in - base) / stride) + 1).min(t_out);
    (ti_lo, ti_hi)
}

#[inline]
fn packed_conv_scalar(
    input: &[f32],
    t_in: usize,
    d: usize,
    stride: usize,
    taps: usize,
    k0: usize,
    w: &[f32],
    bias: &[f32],
    n: usize,
    relu: bool,
    out: &mut [f32],
) {
    let t_out = (t_in - 1) / stride + 1;
    let blocks = n / OC_BLOCK;
    for cb in 0..blocks {
        // 按 4 位置分块驻留栈数组：支持任意 t_out 且零堆分配，
        // 每输出累加顺序仍是 kk 外、i 内（与 SIMD 逐位一致）。
        for ti_base in (0..t_out).step_by(4) {
            let ti_end = (ti_base + 4).min(t_out);
            let mut acc = [[0.0f32; 4]; OC_BLOCK];
            for kk in 0..taps {
                let (w_lo, w_hi) = conv_ti_window(t_in, stride, k0, kk, t_out);
                let ti_lo = w_lo.max(ti_base);
                let ti_hi = w_hi.min(ti_end);
                if ti_lo >= ti_hi {
                    continue;
                }
                let wrow = &w[(cb * taps + kk) * d * LANE_BLOCK..];
                for ti in ti_lo..ti_hi {
                    let slot = ti - ti_base;
                    let xrow = (ti * stride + k0 + kk - 1) * d;
                    for i in 0..d {
                        let xv = input[xrow + i];
                        let wb = &wrow[i * LANE_BLOCK..];
                        for lane in 0..OC_BLOCK {
                            acc[lane][slot] += wb[lane] * xv;
                        }
                    }
                }
            }
            for lane in 0..OC_BLOCK {
                let j = cb * OC_BLOCK + lane;
                for ti in ti_base..ti_end {
                    let v = bias[j] + acc[lane][ti - ti_base];
                    out[ti * n + j] = if relu && v < 0.0 { 0.0 } else { v };
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn packed_conv_avx2(
    input: &[f32],
    t_in: usize,
    d: usize,
    stride: usize,
    taps: usize,
    k0: usize,
    w: &[f32],
    bias: &[f32],
    n: usize,
    relu: bool,
    out: &mut [f32],
) {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_broadcast_ss, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_max_ps,
        _mm256_setzero_ps, _mm256_storeu_ps,
    };
    let t_out = (t_in - 1) / stride + 1;
    debug_assert!(t_out <= 4);
    let zero = _mm256_setzero_ps();
    let blocks = n / OC_BLOCK;
    let (ip, wp, bp, op) = (input.as_ptr(), w.as_ptr(), bias.as_ptr(), out.as_mut_ptr());
    for cb in 0..blocks {
        let j0 = cb * OC_BLOCK;
        // 16 通道 × t_out(<=4) 全在寄存器（8 条 YMM），无堆分配。
        let mut acc_lo = [zero; 4];
        let mut acc_hi = [zero; 4];
        for kk in 0..taps {
            let (ti_lo, ti_hi) = conv_ti_window(t_in, stride, k0, kk, t_out);
            if ti_lo >= ti_hi {
                continue;
            }
            let wrow = wp.add((cb * taps + kk) * d * LANE_BLOCK);
            // i 外层：w_lo/w_hi 每 i 只加载一次；ti 内层为独立 FMA 链
            //（conv1: kk=1 时 8 条独立 FMA / 2 次加载）。
            for i in 0..d {
                let w_lo = _mm256_loadu_ps(wrow.add(i * LANE_BLOCK));
                let w_hi = _mm256_loadu_ps(wrow.add(i * LANE_BLOCK + 8));
                for ti in ti_lo..ti_hi {
                    let xv = _mm256_broadcast_ss(&*ip.add((ti * stride + k0 + kk - 1) * d + i));
                    acc_lo[ti] = _mm256_fmadd_ps(w_lo, xv, acc_lo[ti]);
                    acc_hi[ti] = _mm256_fmadd_ps(w_hi, xv, acc_hi[ti]);
                }
            }
        }
        let bv_lo = _mm256_loadu_ps(bp.add(j0));
        let bv_hi = _mm256_loadu_ps(bp.add(j0 + 8));
        for ti in 0..t_out {
            let mut r_lo = _mm256_add_ps(acc_lo[ti], bv_lo);
            let mut r_hi = _mm256_add_ps(acc_hi[ti], bv_hi);
            if relu {
                r_lo = _mm256_max_ps(r_lo, zero);
                r_hi = _mm256_max_ps(r_hi, zero);
            }
            _mm256_storeu_ps(op.add(ti * n + j0), r_lo);
            _mm256_storeu_ps(op.add(ti * n + j0 + 8), r_hi);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn packed_conv_sse2(
    input: &[f32],
    t_in: usize,
    d: usize,
    stride: usize,
    taps: usize,
    k0: usize,
    w: &[f32],
    bias: &[f32],
    n: usize,
    relu: bool,
    out: &mut [f32],
) {
    use std::arch::x86_64::{
        _mm_add_ps, _mm_loadu_ps, _mm_max_ps, _mm_mul_ps, _mm_set1_ps, _mm_storeu_ps, _mm_xor_ps,
    };
    let t_out = (t_in - 1) / stride + 1;
    let zero = _mm_xor_ps(_mm_set1_ps(0.0), _mm_set1_ps(0.0));
    let blocks = n / OC_BLOCK;
    let (ip, wp, bp, op) = (input.as_ptr(), w.as_ptr(), bias.as_ptr(), out.as_mut_ptr());
    for cb in 0..blocks {
        let j0 = cb * OC_BLOCK;
        for g in 0..2 {
            // 8 通道 × t_out(<=4) = 8 条独立 XMM 链，无堆分配。
            let mut acc_a = [zero; 4];
            let mut acc_b = [zero; 4];
            for kk in 0..taps {
                let (ti_lo, ti_hi) = conv_ti_window(t_in, stride, k0, kk, t_out);
                if ti_lo >= ti_hi {
                    continue;
                }
                let wrow = wp.add((cb * taps + kk) * d * LANE_BLOCK + g * 8);
                // i 外层：wa/wb 每 i 只加载一次；ti 内层为独立 FMA 链。
                for i in 0..d {
                    let wa = _mm_loadu_ps(wrow.add(i * LANE_BLOCK));
                    let wbv = _mm_loadu_ps(wrow.add(i * LANE_BLOCK + 4));
                    for ti in ti_lo..ti_hi {
                        let xv = _mm_set1_ps(*ip.add((ti * stride + k0 + kk - 1) * d + i));
                        acc_a[ti] = _mm_add_ps(_mm_mul_ps(wa, xv), acc_a[ti]);
                        acc_b[ti] = _mm_add_ps(_mm_mul_ps(wbv, xv), acc_b[ti]);
                    }
                }
            }
            let ba = _mm_loadu_ps(bp.add(j0 + g * 8));
            let bb = _mm_loadu_ps(bp.add(j0 + g * 8 + 4));
            for ti in 0..t_out {
                let mut ra = _mm_add_ps(acc_a[ti], ba);
                let mut rb = _mm_add_ps(acc_b[ti], bb);
                if relu {
                    ra = _mm_max_ps(ra, zero);
                    rb = _mm_max_ps(rb, zero);
                }
                _mm_storeu_ps(op.add(ti * n + j0 + g * 8), ra);
                _mm_storeu_ps(op.add(ti * n + j0 + g * 8 + 4), rb);
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn packed_conv_neon(
    input: &[f32],
    t_in: usize,
    d: usize,
    stride: usize,
    taps: usize,
    k0: usize,
    w: &[f32],
    bias: &[f32],
    n: usize,
    relu: bool,
    out: &mut [f32],
) {
    use std::arch::aarch64::{
        vaddq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32, vmaxq_f32, vst1q_f32,
    };
    let t_out = (t_in - 1) / stride + 1;
    let zero = vdupq_n_f32(0.0);
    let blocks = n / OC_BLOCK;
    let (ip, wp, bp, op) = (input.as_ptr(), w.as_ptr(), bias.as_ptr(), out.as_mut_ptr());
    for cb in 0..blocks {
        let j0 = cb * OC_BLOCK;
        for g in 0..2 {
            // 8 通道 × t_out(<=4) = 8 条独立 NEON 链，无堆分配。
            let mut acc_a = [zero; 4];
            let mut acc_b = [zero; 4];
            for kk in 0..taps {
                let (ti_lo, ti_hi) = conv_ti_window(t_in, stride, k0, kk, t_out);
                if ti_lo >= ti_hi {
                    continue;
                }
                let wrow = wp.add((cb * taps + kk) * d * LANE_BLOCK + g * 8);
                for i in 0..d {
                    let wa = vld1q_f32(wrow.add(i * LANE_BLOCK));
                    let wbv = vld1q_f32(wrow.add(i * LANE_BLOCK + 4));
                    for ti in ti_lo..ti_hi {
                        let xv = vdupq_n_f32(*ip.add((ti * stride + k0 + kk - 1) * d + i));
                        acc_a[ti] = vfmaq_f32(acc_a[ti], wa, xv);
                        acc_b[ti] = vfmaq_f32(acc_b[ti], wbv, xv);
                    }
                }
            }
            let ba = vld1q_f32(bp.add(j0 + g * 8));
            let bb = vld1q_f32(bp.add(j0 + g * 8 + 4));
            for ti in 0..t_out {
                let mut ra = vaddq_f32(acc_a[ti], ba);
                let mut rb = vaddq_f32(acc_b[ti], bb);
                if relu {
                    ra = vmaxq_f32(ra, zero);
                    rb = vmaxq_f32(rb, zero);
                }
                vst1q_f32(op.add(ti * n + j0 + g * 8), ra);
                vst1q_f32(op.add(ti * n + j0 + g * 8 + 4), rb);
            }
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
unsafe fn packed_conv_wasm(
    input: &[f32],
    t_in: usize,
    d: usize,
    stride: usize,
    taps: usize,
    k0: usize,
    w: &[f32],
    bias: &[f32],
    n: usize,
    relu: bool,
    out: &mut [f32],
) {
    use std::arch::wasm32::{
        f32x4_add, f32x4_max, f32x4_mul, f32x4_splat, v128, v128_load, v128_store,
    };
    let t_out = (t_in - 1) / stride + 1;
    let zero = f32x4_splat(0.0);
    let blocks = n / OC_BLOCK;
    let (ip, wp, bp, op) = (input.as_ptr(), w.as_ptr(), bias.as_ptr(), out.as_mut_ptr());
    for cb in 0..blocks {
        let j0 = cb * OC_BLOCK;
        for g in 0..2 {
            // 8 通道 × t_out(<=4) = 8 条独立 v128 链，无堆分配。
            let mut acc_a = [zero; 4];
            let mut acc_b = [zero; 4];
            for kk in 0..taps {
                let (ti_lo, ti_hi) = conv_ti_window(t_in, stride, k0, kk, t_out);
                if ti_lo >= ti_hi {
                    continue;
                }
                let wrow = wp.add((cb * taps + kk) * d * LANE_BLOCK + g * 8);
                for i in 0..d {
                    let wa = v128_load(wrow.add(i * LANE_BLOCK) as *const v128);
                    let wbv = v128_load(wrow.add(i * LANE_BLOCK + 4) as *const v128);
                    for ti in ti_lo..ti_hi {
                        let xv = f32x4_splat(*ip.add((ti * stride + k0 + kk - 1) * d + i));
                        acc_a[ti] = f32x4_add(f32x4_mul(wa, xv), acc_a[ti]);
                        acc_b[ti] = f32x4_add(f32x4_mul(wbv, xv), acc_b[ti]);
                    }
                }
            }
            let ba = v128_load(bp.add(j0 + g * 8) as *const v128);
            let bb = v128_load(bp.add(j0 + g * 8 + 4) as *const v128);
            for ti in 0..t_out {
                let mut ra = f32x4_add(acc_a[ti], ba);
                let mut rb = f32x4_add(acc_b[ti], bb);
                if relu {
                    ra = f32x4_max(ra, zero);
                    rb = f32x4_max(rb, zero);
                }
                v128_store(op.add(ti * n + j0 + g * 8) as *mut v128, ra);
                v128_store(op.add(ti * n + j0 + g * 8 + 4) as *mut v128, rb);
            }
        }
    }
}

// ---------------------------------------------------------------------------
//  Batched packed convolution (B 帧共享同一份打包权重，每输出与 packed_conv 逐位一致)
// ---------------------------------------------------------------------------

pub fn packed_conv_batch(
    input: &[f32],
    batch: usize,
    t_in: usize,
    d: usize,
    stride: usize,
    taps: usize,
    k0: usize,
    w: &[f32],
    bias: &[f32],
    n: usize,
    relu: bool,
    out: &mut [f32],
) {
    let t_out = (t_in - 1) / stride + 1;
    debug_assert_eq!(input.len(), batch * t_in * d);
    debug_assert_eq!(w.len(), taps * (n / OC_BLOCK) * d * LANE_BLOCK);
    debug_assert_eq!(out.len(), batch * t_out * n);
    if !simd_enabled() {
        return packed_conv_batch_scalar(
            input, batch, t_in, d, stride, taps, k0, w, bias, n, relu, out,
        );
    }
    #[cfg(target_arch = "x86_64")]
    {
        if avx2_enabled() {
            unsafe {
                packed_conv_batch_avx2(
                    input, batch, t_in, d, stride, taps, k0, w, bias, n, relu, out,
                )
            };
        } else {
            unsafe {
                packed_conv_batch_sse2(
                    input, batch, t_in, d, stride, taps, k0, w, bias, n, relu, out,
                )
            };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe {
            packed_conv_batch_neon(
                input, batch, t_in, d, stride, taps, k0, w, bias, n, relu, out,
            )
        };
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        unsafe {
            packed_conv_batch_wasm(
                input, batch, t_in, d, stride, taps, k0, w, bias, n, relu, out,
            )
        };
        return;
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    packed_conv_batch_scalar(
        input, batch, t_in, d, stride, taps, k0, w, bias, n, relu, out,
    );
}

fn packed_conv_batch_scalar(
    input: &[f32],
    batch: usize,
    t_in: usize,
    d: usize,
    stride: usize,
    taps: usize,
    k0: usize,
    w: &[f32],
    bias: &[f32],
    n: usize,
    relu: bool,
    out: &mut [f32],
) {
    let t_out = (t_in - 1) / stride + 1;
    let in_frame = t_in * d;
    let out_frame = t_out * n;
    for f in 0..batch {
        packed_conv_scalar(
            &input[f * in_frame..(f + 1) * in_frame],
            t_in,
            d,
            stride,
            taps,
            k0,
            w,
            bias,
            n,
            relu,
            &mut out[f * out_frame..(f + 1) * out_frame],
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn packed_conv_batch_avx2(
    input: &[f32],
    batch: usize,
    t_in: usize,
    d: usize,
    stride: usize,
    taps: usize,
    k0: usize,
    w: &[f32],
    bias: &[f32],
    n: usize,
    relu: bool,
    out: &mut [f32],
) {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_broadcast_ss, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_max_ps,
        _mm256_setzero_ps, _mm256_storeu_ps,
    };
    const MR: usize = 4;
    let t_out = (t_in - 1) / stride + 1;
    let in_frame = t_in * d;
    let out_frame = t_out * n;
    let blocks = n / OC_BLOCK;
    let zero = _mm256_setzero_ps();
    let (ip, wp, bp, op) = (input.as_ptr(), w.as_ptr(), bias.as_ptr(), out.as_mut_ptr());
    // cb 外层：同一权重块留在 L1D 供整批 B 帧×所有位置复用；每输出严格按 kk→i 顺序与 packed_conv_avx2 逐位一致。
    for cb in 0..blocks {
        let j0 = cb * OC_BLOCK;
        let bv_lo = _mm256_loadu_ps(bp.add(j0));
        let bv_hi = _mm256_loadu_ps(bp.add(j0 + 8));
        for ti in 0..t_out {
            for f0 in (0..batch).step_by(MR) {
                let m = (batch - f0).min(MR);
                let mut acc_lo = [zero; 4];
                let mut acc_hi = [zero; 4];
                if m == MR {
                    for kk in 0..taps {
                        let row = ti * stride + k0 + kk;
                        if row == 0 || row > t_in {
                            continue;
                        }
                        let row_off = (row - 1) * d;
                        let wrow = wp.add((cb * taps + kk) * d * LANE_BLOCK);
                        let x0 = ip.add(f0 * in_frame + row_off);
                        let x1 = ip.add((f0 + 1) * in_frame + row_off);
                        let x2 = ip.add((f0 + 2) * in_frame + row_off);
                        let x3 = ip.add((f0 + 3) * in_frame + row_off);
                        for i in 0..d {
                            let w_lo = _mm256_loadu_ps(wrow.add(i * LANE_BLOCK));
                            let w_hi = _mm256_loadu_ps(wrow.add(i * LANE_BLOCK + 8));
                            let xv0 = _mm256_broadcast_ss(&*x0.add(i));
                            let xv1 = _mm256_broadcast_ss(&*x1.add(i));
                            let xv2 = _mm256_broadcast_ss(&*x2.add(i));
                            let xv3 = _mm256_broadcast_ss(&*x3.add(i));
                            acc_lo[0] = _mm256_fmadd_ps(w_lo, xv0, acc_lo[0]);
                            acc_hi[0] = _mm256_fmadd_ps(w_hi, xv0, acc_hi[0]);
                            acc_lo[1] = _mm256_fmadd_ps(w_lo, xv1, acc_lo[1]);
                            acc_hi[1] = _mm256_fmadd_ps(w_hi, xv1, acc_hi[1]);
                            acc_lo[2] = _mm256_fmadd_ps(w_lo, xv2, acc_lo[2]);
                            acc_hi[2] = _mm256_fmadd_ps(w_hi, xv2, acc_hi[2]);
                            acc_lo[3] = _mm256_fmadd_ps(w_lo, xv3, acc_lo[3]);
                            acc_hi[3] = _mm256_fmadd_ps(w_hi, xv3, acc_hi[3]);
                        }
                    }
                } else {
                    for kk in 0..taps {
                        let row = ti * stride + k0 + kk;
                        if row == 0 || row > t_in {
                            continue;
                        }
                        let row_off = (row - 1) * d;
                        let wrow = wp.add((cb * taps + kk) * d * LANE_BLOCK);
                        for i in 0..d {
                            let w_lo = _mm256_loadu_ps(wrow.add(i * LANE_BLOCK));
                            let w_hi = _mm256_loadu_ps(wrow.add(i * LANE_BLOCK + 8));
                            for u in 0..m {
                                let xv = _mm256_broadcast_ss(
                                    &*ip.add((f0 + u) * in_frame + row_off + i),
                                );
                                acc_lo[u] = _mm256_fmadd_ps(w_lo, xv, acc_lo[u]);
                                acc_hi[u] = _mm256_fmadd_ps(w_hi, xv, acc_hi[u]);
                            }
                        }
                    }
                }
                for u in 0..m {
                    let mut r_lo = _mm256_add_ps(acc_lo[u], bv_lo);
                    let mut r_hi = _mm256_add_ps(acc_hi[u], bv_hi);
                    if relu {
                        r_lo = _mm256_max_ps(r_lo, zero);
                        r_hi = _mm256_max_ps(r_hi, zero);
                    }
                    let dst = op.add((f0 + u) * out_frame + ti * n + j0);
                    _mm256_storeu_ps(dst, r_lo);
                    _mm256_storeu_ps(dst.add(8), r_hi);
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn packed_conv_batch_sse2(
    input: &[f32],
    batch: usize,
    t_in: usize,
    d: usize,
    stride: usize,
    taps: usize,
    k0: usize,
    w: &[f32],
    bias: &[f32],
    n: usize,
    relu: bool,
    out: &mut [f32],
) {
    use std::arch::x86_64::{
        _mm_add_ps, _mm_loadu_ps, _mm_max_ps, _mm_mul_ps, _mm_set1_ps, _mm_storeu_ps, _mm_xor_ps,
    };
    const MR: usize = 4;
    let t_out = (t_in - 1) / stride + 1;
    let in_frame = t_in * d;
    let out_frame = t_out * n;
    let blocks = n / OC_BLOCK;
    let zero = _mm_xor_ps(_mm_set1_ps(0.0), _mm_set1_ps(0.0));
    let (ip, wp, bp, op) = (input.as_ptr(), w.as_ptr(), bias.as_ptr(), out.as_mut_ptr());
    for cb in 0..blocks {
        let j0 = cb * OC_BLOCK;
        for g in 0..2 {
            let ba = _mm_loadu_ps(bp.add(j0 + g * 8));
            let bb = _mm_loadu_ps(bp.add(j0 + g * 8 + 4));
            for ti in 0..t_out {
                for f0 in (0..batch).step_by(MR) {
                    let m = (batch - f0).min(MR);
                    let mut acc_a = [zero; 4];
                    let mut acc_b = [zero; 4];
                    for kk in 0..taps {
                        let row = ti * stride + k0 + kk;
                        if row == 0 || row > t_in {
                            continue;
                        }
                        let row_off = (row - 1) * d;
                        let wrow = wp.add((cb * taps + kk) * d * LANE_BLOCK + g * 8);
                        for i in 0..d {
                            let wa = _mm_loadu_ps(wrow.add(i * LANE_BLOCK));
                            let wbv = _mm_loadu_ps(wrow.add(i * LANE_BLOCK + 4));
                            for u in 0..m {
                                let xv = _mm_set1_ps(*ip.add((f0 + u) * in_frame + row_off + i));
                                acc_a[u] = _mm_add_ps(_mm_mul_ps(wa, xv), acc_a[u]);
                                acc_b[u] = _mm_add_ps(_mm_mul_ps(wbv, xv), acc_b[u]);
                            }
                        }
                    }
                    for u in 0..m {
                        let mut ra = _mm_add_ps(acc_a[u], ba);
                        let mut rb = _mm_add_ps(acc_b[u], bb);
                        if relu {
                            ra = _mm_max_ps(ra, zero);
                            rb = _mm_max_ps(rb, zero);
                        }
                        let dst = op.add((f0 + u) * out_frame + ti * n + j0 + g * 8);
                        _mm_storeu_ps(dst, ra);
                        _mm_storeu_ps(dst.add(4), rb);
                    }
                }
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn packed_conv_batch_neon(
    input: &[f32],
    batch: usize,
    t_in: usize,
    d: usize,
    stride: usize,
    taps: usize,
    k0: usize,
    w: &[f32],
    bias: &[f32],
    n: usize,
    relu: bool,
    out: &mut [f32],
) {
    use std::arch::aarch64::{
        vaddq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32, vmaxq_f32, vst1q_f32,
    };
    const MR: usize = 4;
    let t_out = (t_in - 1) / stride + 1;
    let in_frame = t_in * d;
    let out_frame = t_out * n;
    let blocks = n / OC_BLOCK;
    let zero = vdupq_n_f32(0.0);
    let (ip, wp, bp, op) = (input.as_ptr(), w.as_ptr(), bias.as_ptr(), out.as_mut_ptr());
    for cb in 0..blocks {
        let j0 = cb * OC_BLOCK;
        for g in 0..2 {
            let ba = vld1q_f32(bp.add(j0 + g * 8));
            let bb = vld1q_f32(bp.add(j0 + g * 8 + 4));
            for ti in 0..t_out {
                for f0 in (0..batch).step_by(MR) {
                    let m = (batch - f0).min(MR);
                    let mut acc_a = [zero; 4];
                    let mut acc_b = [zero; 4];
                    for kk in 0..taps {
                        let row = ti * stride + k0 + kk;
                        if row == 0 || row > t_in {
                            continue;
                        }
                        let row_off = (row - 1) * d;
                        let wrow = wp.add((cb * taps + kk) * d * LANE_BLOCK + g * 8);
                        for i in 0..d {
                            let wa = vld1q_f32(wrow.add(i * LANE_BLOCK));
                            let wbv = vld1q_f32(wrow.add(i * LANE_BLOCK + 4));
                            for u in 0..m {
                                let xv = vdupq_n_f32(*ip.add((f0 + u) * in_frame + row_off + i));
                                acc_a[u] = vfmaq_f32(acc_a[u], wa, xv);
                                acc_b[u] = vfmaq_f32(acc_b[u], wbv, xv);
                            }
                        }
                    }
                    for u in 0..m {
                        let mut ra = vaddq_f32(acc_a[u], ba);
                        let mut rb = vaddq_f32(acc_b[u], bb);
                        if relu {
                            ra = vmaxq_f32(ra, zero);
                            rb = vmaxq_f32(rb, zero);
                        }
                        let dst = op.add((f0 + u) * out_frame + ti * n + j0 + g * 8);
                        vst1q_f32(dst, ra);
                        vst1q_f32(dst.add(4), rb);
                    }
                }
            }
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
unsafe fn packed_conv_batch_wasm(
    input: &[f32],
    batch: usize,
    t_in: usize,
    d: usize,
    stride: usize,
    taps: usize,
    k0: usize,
    w: &[f32],
    bias: &[f32],
    n: usize,
    relu: bool,
    out: &mut [f32],
) {
    use std::arch::wasm32::{
        f32x4_add, f32x4_max, f32x4_mul, f32x4_splat, v128, v128_load, v128_store,
    };
    const MR: usize = 4;
    let t_out = (t_in - 1) / stride + 1;
    let in_frame = t_in * d;
    let out_frame = t_out * n;
    let blocks = n / OC_BLOCK;
    let zero = f32x4_splat(0.0);
    let (ip, wp, bp, op) = (input.as_ptr(), w.as_ptr(), bias.as_ptr(), out.as_mut_ptr());
    for cb in 0..blocks {
        let j0 = cb * OC_BLOCK;
        for g in 0..2 {
            let ba = v128_load(bp.add(j0 + g * 8) as *const v128);
            let bb = v128_load(bp.add(j0 + g * 8 + 4) as *const v128);
            for ti in 0..t_out {
                for f0 in (0..batch).step_by(MR) {
                    let m = (batch - f0).min(MR);
                    let mut acc_a = [zero; 4];
                    let mut acc_b = [zero; 4];
                    for kk in 0..taps {
                        let row = ti * stride + k0 + kk;
                        if row == 0 || row > t_in {
                            continue;
                        }
                        let row_off = (row - 1) * d;
                        let wrow = wp.add((cb * taps + kk) * d * LANE_BLOCK + g * 8);
                        for i in 0..d {
                            let wa = v128_load(wrow.add(i * LANE_BLOCK) as *const v128);
                            let wbv = v128_load(wrow.add(i * LANE_BLOCK + 4) as *const v128);
                            for u in 0..m {
                                let xv = f32x4_splat(*ip.add((f0 + u) * in_frame + row_off + i));
                                acc_a[u] = f32x4_add(f32x4_mul(wa, xv), acc_a[u]);
                                acc_b[u] = f32x4_add(f32x4_mul(wbv, xv), acc_b[u]);
                            }
                        }
                    }
                    for u in 0..m {
                        let mut ra = f32x4_add(acc_a[u], ba);
                        let mut rb = f32x4_add(acc_b[u], bb);
                        if relu {
                            ra = f32x4_max(ra, zero);
                            rb = f32x4_max(rb, zero);
                        }
                        let dst = op.add((f0 + u) * out_frame + ti * n + j0 + g * 8);
                        v128_store(dst as *mut v128, ra);
                        v128_store(dst.add(4) as *mut v128, rb);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
//  AVX2 activations
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn sigmoid_avx2(src: &[f32], dst: &mut [f32]) {
    use std::arch::x86_64::*;
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0);
    let sign = _mm256_set1_ps(-0.0);
    let hi = _mm256_set1_ps(transcendental::TF_LN2_HI);
    let lo = _mm256_set1_ps(transcendental::TF_LN2_LO);
    let inv = _mm256_set1_ps(transcendental::TF_INV_LN2);
    let clamp = _mm256_set1_ps(60.0);
    let mut i = 0;
    while i + 8 <= src.len() {
        let x = _mm256_loadu_ps(src.as_ptr().add(i));
        let ax = _mm256_andnot_ps(sign, x);
        let xc = _mm256_sub_ps(zero, _mm256_min_ps(ax, clamp));
        let nf = _mm256_round_ps(
            _mm256_mul_ps(xc, inv),
            _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
        );
        let r = _mm256_sub_ps(
            _mm256_sub_ps(xc, _mm256_mul_ps(nf, hi)),
            _mm256_mul_ps(nf, lo),
        );
        let r2 = _mm256_mul_ps(r, r);
        let mut q = _mm256_set1_ps(transcendental::TF_Q6);
        q = _mm256_fmadd_ps(r, q, _mm256_set1_ps(transcendental::TF_Q5));
        q = _mm256_fmadd_ps(r, q, _mm256_set1_ps(transcendental::TF_Q4));
        q = _mm256_fmadd_ps(r, q, _mm256_set1_ps(transcendental::TF_Q3));
        q = _mm256_fmadd_ps(r, q, _mm256_set1_ps(transcendental::TF_Q2));
        q = _mm256_fmadd_ps(r, q, _mm256_set1_ps(transcendental::TF_Q1));
        q = _mm256_fmadd_ps(r, q, _mm256_set1_ps(transcendental::TF_Q0));
        let y = _mm256_add_ps(one, _mm256_add_ps(r, _mm256_mul_ps(r2, q)));
        let ni = _mm256_cvtps_epi32(nf);
        let scale = _mm256_castsi256_ps(_mm256_slli_epi32(
            _mm256_add_epi32(ni, _mm256_set1_epi32(127)),
            23,
        ));
        let e = _mm256_mul_ps(y, scale);
        let denom = _mm256_add_ps(one, e);
        let pos = _mm256_div_ps(one, denom);
        let neg = _mm256_div_ps(e, denom);
        let out = _mm256_blendv_ps(pos, neg, _mm256_cmp_ps(x, zero, _CMP_LT_OQ));
        let out = _mm256_blendv_ps(out, x, _mm256_cmp_ps(x, x, _CMP_UNORD_Q));
        _mm256_storeu_ps(dst.as_mut_ptr().add(i), out);
        if _mm256_movemask_ps(_mm256_cmp_ps(ax, clamp, _CMP_GT_OQ)) != 0 {
            for l in 0..8 {
                dst[i + l] = transcendental::sigmoid(src[i + l]);
            }
        }
        i += 8;
    }
    while i < src.len() {
        dst[i] = transcendental::sigmoid(src[i]);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn tanh_avx2(src: &[f32], dst: &mut [f32]) {
    use std::arch::x86_64::*;
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0);
    let two = _mm256_set1_ps(2.0);
    let sign = _mm256_set1_ps(-0.0);
    let hi = _mm256_set1_ps(transcendental::TF_LN2_HI);
    let lo = _mm256_set1_ps(transcendental::TF_LN2_LO);
    let inv = _mm256_set1_ps(transcendental::TF_INV_LN2);
    let cap = _mm256_set1_ps(20.0);
    let mut i = 0;
    while i + 8 <= src.len() {
        let x = _mm256_loadu_ps(src.as_ptr().add(i));
        let ax = _mm256_andnot_ps(sign, x);
        let xc = _mm256_mul_ps(_mm256_sub_ps(zero, _mm256_min_ps(ax, cap)), two);
        let nf = _mm256_round_ps(
            _mm256_mul_ps(xc, inv),
            _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
        );
        let r = _mm256_sub_ps(
            _mm256_sub_ps(xc, _mm256_mul_ps(nf, hi)),
            _mm256_mul_ps(nf, lo),
        );
        let r2 = _mm256_mul_ps(r, r);
        let mut q = _mm256_set1_ps(transcendental::TF_Q6);
        q = _mm256_fmadd_ps(r, q, _mm256_set1_ps(transcendental::TF_Q5));
        q = _mm256_fmadd_ps(r, q, _mm256_set1_ps(transcendental::TF_Q4));
        q = _mm256_fmadd_ps(r, q, _mm256_set1_ps(transcendental::TF_Q3));
        q = _mm256_fmadd_ps(r, q, _mm256_set1_ps(transcendental::TF_Q2));
        q = _mm256_fmadd_ps(r, q, _mm256_set1_ps(transcendental::TF_Q1));
        q = _mm256_fmadd_ps(r, q, _mm256_set1_ps(transcendental::TF_Q0));
        let m1 = _mm256_add_ps(r, _mm256_mul_ps(r2, q));
        let ni = _mm256_cvtps_epi32(nf);
        let s = _mm256_castsi256_ps(_mm256_slli_epi32(
            _mm256_add_epi32(ni, _mm256_set1_epi32(127)),
            23,
        ));
        let u = _mm256_add_ps(_mm256_mul_ps(s, m1), _mm256_sub_ps(s, one));
        let mag0 = _mm256_div_ps(_mm256_andnot_ps(sign, u), _mm256_add_ps(u, two));
        let mag = _mm256_blendv_ps(mag0, one, _mm256_cmp_ps(ax, cap, _CMP_GE_OQ));
        let out = _mm256_blendv_ps(
            mag,
            _mm256_sub_ps(zero, mag),
            _mm256_cmp_ps(x, zero, _CMP_LT_OQ),
        );
        let out = _mm256_blendv_ps(out, x, _mm256_cmp_ps(x, x, _CMP_UNORD_Q));
        _mm256_storeu_ps(dst.as_mut_ptr().add(i), out);
        i += 8;
    }
    while i < src.len() {
        dst[i] = transcendental::tanh(src[i]);
        i += 1;
    }
}

// ---------------------------------------------------------------------------
//  SSE2 activations (SSE2-only x86_64)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn sigmoid_sse2(src: &[f32], dst: &mut [f32]) {
    use std::arch::x86_64::*;
    let zero = _mm_setzero_ps();
    let one = _mm_set1_ps(1.0);
    let sign = _mm_set1_ps(-0.0);
    let hi = _mm_set1_ps(transcendental::TF_LN2_HI);
    let lo = _mm_set1_ps(transcendental::TF_LN2_LO);
    let inv = _mm_set1_ps(transcendental::TF_INV_LN2);
    let clamp = _mm_set1_ps(60.0);
    let mut i = 0;
    while i + 4 <= src.len() {
        let x = _mm_loadu_ps(src.as_ptr().add(i));
        let ax = _mm_andnot_ps(sign, x);
        let xc = _mm_sub_ps(zero, _mm_min_ps(ax, clamp));
        let nf = _mm_cvtepi32_ps(_mm_cvtps_epi32(_mm_mul_ps(xc, inv)));
        let r = _mm_sub_ps(_mm_sub_ps(xc, _mm_mul_ps(nf, hi)), _mm_mul_ps(nf, lo));
        let r2 = _mm_mul_ps(r, r);
        let mut q = _mm_set1_ps(transcendental::TF_Q6);
        q = _mm_add_ps(_mm_mul_ps(r, q), _mm_set1_ps(transcendental::TF_Q5));
        q = _mm_add_ps(_mm_mul_ps(r, q), _mm_set1_ps(transcendental::TF_Q4));
        q = _mm_add_ps(_mm_mul_ps(r, q), _mm_set1_ps(transcendental::TF_Q3));
        q = _mm_add_ps(_mm_mul_ps(r, q), _mm_set1_ps(transcendental::TF_Q2));
        q = _mm_add_ps(_mm_mul_ps(r, q), _mm_set1_ps(transcendental::TF_Q1));
        q = _mm_add_ps(_mm_mul_ps(r, q), _mm_set1_ps(transcendental::TF_Q0));
        let y = _mm_add_ps(one, _mm_add_ps(r, _mm_mul_ps(r2, q)));
        let ni = _mm_cvtps_epi32(nf);
        let scale = _mm_castsi128_ps(_mm_slli_epi32(_mm_add_epi32(ni, _mm_set1_epi32(127)), 23));
        let e = _mm_mul_ps(y, scale);
        let denom = _mm_add_ps(one, e);
        let pos = _mm_div_ps(one, denom);
        let neg = _mm_div_ps(e, denom);
        let lt = _mm_cmplt_ps(x, zero);
        let mut out = _mm_or_ps(_mm_and_ps(lt, neg), _mm_andnot_ps(lt, pos));
        let nan = _mm_cmpunord_ps(x, x);
        out = _mm_or_ps(_mm_and_ps(nan, x), _mm_andnot_ps(nan, out));
        _mm_storeu_ps(dst.as_mut_ptr().add(i), out);
        if _mm_movemask_ps(_mm_cmpgt_ps(ax, clamp)) != 0 {
            for l in 0..4 {
                dst[i + l] = transcendental::sigmoid(src[i + l]);
            }
        }
        i += 4;
    }
    while i < src.len() {
        dst[i] = transcendental::sigmoid(src[i]);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn tanh_sse2(src: &[f32], dst: &mut [f32]) {
    use std::arch::x86_64::*;
    let zero = _mm_setzero_ps();
    let one = _mm_set1_ps(1.0);
    let two = _mm_set1_ps(2.0);
    let sign = _mm_set1_ps(-0.0);
    let hi = _mm_set1_ps(transcendental::TF_LN2_HI);
    let lo = _mm_set1_ps(transcendental::TF_LN2_LO);
    let inv = _mm_set1_ps(transcendental::TF_INV_LN2);
    let cap = _mm_set1_ps(20.0);
    let mut i = 0;
    while i + 4 <= src.len() {
        let x = _mm_loadu_ps(src.as_ptr().add(i));
        let ax = _mm_andnot_ps(sign, x);
        let xc = _mm_mul_ps(_mm_sub_ps(zero, _mm_min_ps(ax, cap)), two);
        let nf = _mm_cvtepi32_ps(_mm_cvtps_epi32(_mm_mul_ps(xc, inv)));
        let r = _mm_sub_ps(_mm_sub_ps(xc, _mm_mul_ps(nf, hi)), _mm_mul_ps(nf, lo));
        let r2 = _mm_mul_ps(r, r);
        let mut q = _mm_set1_ps(transcendental::TF_Q6);
        q = _mm_add_ps(_mm_mul_ps(r, q), _mm_set1_ps(transcendental::TF_Q5));
        q = _mm_add_ps(_mm_mul_ps(r, q), _mm_set1_ps(transcendental::TF_Q4));
        q = _mm_add_ps(_mm_mul_ps(r, q), _mm_set1_ps(transcendental::TF_Q3));
        q = _mm_add_ps(_mm_mul_ps(r, q), _mm_set1_ps(transcendental::TF_Q2));
        q = _mm_add_ps(_mm_mul_ps(r, q), _mm_set1_ps(transcendental::TF_Q1));
        q = _mm_add_ps(_mm_mul_ps(r, q), _mm_set1_ps(transcendental::TF_Q0));
        let m1 = _mm_add_ps(r, _mm_mul_ps(r2, q));
        let ni = _mm_cvtps_epi32(nf);
        let s = _mm_castsi128_ps(_mm_slli_epi32(_mm_add_epi32(ni, _mm_set1_epi32(127)), 23));
        let u = _mm_add_ps(_mm_mul_ps(s, m1), _mm_sub_ps(s, one));
        let mag0 = _mm_div_ps(_mm_andnot_ps(sign, u), _mm_add_ps(u, two));
        let ge = _mm_cmpge_ps(ax, cap);
        let mag = _mm_or_ps(_mm_and_ps(ge, one), _mm_andnot_ps(ge, mag0));
        let lt = _mm_cmplt_ps(x, zero);
        let mut out = _mm_or_ps(
            _mm_and_ps(lt, _mm_sub_ps(zero, mag)),
            _mm_andnot_ps(lt, mag),
        );
        let nan = _mm_cmpunord_ps(x, x);
        out = _mm_or_ps(_mm_and_ps(nan, x), _mm_andnot_ps(nan, out));
        _mm_storeu_ps(dst.as_mut_ptr().add(i), out);
        i += 4;
    }
    while i < src.len() {
        dst[i] = transcendental::tanh(src[i]);
        i += 1;
    }
}

// ---------------------------------------------------------------------------
//  NEON activations
// ---------------------------------------------------------------------------

#[cfg(target_arch = "aarch64")]
unsafe fn sigmoid_neon(src: &[f32], dst: &mut [f32]) {
    use std::arch::aarch64::*;
    let zero = vdupq_n_f32(0.0);
    let one = vdupq_n_f32(1.0);
    let hi = vdupq_n_f32(transcendental::TF_LN2_HI);
    let lo = vdupq_n_f32(transcendental::TF_LN2_LO);
    let inv = vdupq_n_f32(transcendental::TF_INV_LN2);
    let clamp = vdupq_n_f32(60.0);
    let mut i = 0;
    while i + 4 <= src.len() {
        let x = vld1q_f32(src.as_ptr().add(i));
        let ax = vabsq_f32(x);
        let xc = vsubq_f32(zero, vminq_f32(ax, clamp));
        let nf = vrndnq_f32(vmulq_f32(xc, inv));
        let r = vsubq_f32(vsubq_f32(xc, vmulq_f32(nf, hi)), vmulq_f32(nf, lo));
        let r2 = vmulq_f32(r, r);
        let mut q = vdupq_n_f32(transcendental::TF_Q6);
        q = vfmaq_f32(vdupq_n_f32(transcendental::TF_Q5), r, q);
        q = vfmaq_f32(vdupq_n_f32(transcendental::TF_Q4), r, q);
        q = vfmaq_f32(vdupq_n_f32(transcendental::TF_Q3), r, q);
        q = vfmaq_f32(vdupq_n_f32(transcendental::TF_Q2), r, q);
        q = vfmaq_f32(vdupq_n_f32(transcendental::TF_Q1), r, q);
        q = vfmaq_f32(vdupq_n_f32(transcendental::TF_Q0), r, q);
        let y = vaddq_f32(one, vaddq_f32(r, vmulq_f32(r2, q)));
        let ni = vcvtq_s32_f32(nf);
        let scale = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(ni, vdupq_n_s32(127)), 23));
        let e = vmulq_f32(y, scale);
        let denom = vaddq_f32(one, e);
        let pos = vdivq_f32(one, denom);
        let neg = vdivq_f32(e, denom);
        let out = vbslq_f32(vcltq_f32(x, zero), neg, pos);
        vst1q_f32(dst.as_mut_ptr().add(i), out);
        if vmaxvq_f32(ax) > 60.0 {
            for l in 0..4 {
                dst[i + l] = transcendental::sigmoid(src[i + l]);
            }
        }
        i += 4;
    }
    while i < src.len() {
        dst[i] = transcendental::sigmoid(src[i]);
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn tanh_neon(src: &[f32], dst: &mut [f32]) {
    use std::arch::aarch64::*;
    let zero = vdupq_n_f32(0.0);
    let one = vdupq_n_f32(1.0);
    let two = vdupq_n_f32(2.0);
    let hi = vdupq_n_f32(transcendental::TF_LN2_HI);
    let lo = vdupq_n_f32(transcendental::TF_LN2_LO);
    let inv = vdupq_n_f32(transcendental::TF_INV_LN2);
    let cap = vdupq_n_f32(20.0);
    let mut i = 0;
    while i + 4 <= src.len() {
        let x = vld1q_f32(src.as_ptr().add(i));
        let ax = vabsq_f32(x);
        let xc = vmulq_f32(vsubq_f32(zero, vminq_f32(ax, cap)), two);
        let nf = vrndnq_f32(vmulq_f32(xc, inv));
        let r = vsubq_f32(vsubq_f32(xc, vmulq_f32(nf, hi)), vmulq_f32(nf, lo));
        let r2 = vmulq_f32(r, r);
        let mut q = vdupq_n_f32(transcendental::TF_Q6);
        q = vfmaq_f32(vdupq_n_f32(transcendental::TF_Q5), r, q);
        q = vfmaq_f32(vdupq_n_f32(transcendental::TF_Q4), r, q);
        q = vfmaq_f32(vdupq_n_f32(transcendental::TF_Q3), r, q);
        q = vfmaq_f32(vdupq_n_f32(transcendental::TF_Q2), r, q);
        q = vfmaq_f32(vdupq_n_f32(transcendental::TF_Q1), r, q);
        q = vfmaq_f32(vdupq_n_f32(transcendental::TF_Q0), r, q);
        let m1 = vaddq_f32(r, vmulq_f32(r2, q));
        let ni = vcvtq_s32_f32(nf);
        let s = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(ni, vdupq_n_s32(127)), 23));
        let u = vaddq_f32(vmulq_f32(s, m1), vsubq_f32(s, one));
        let mag0 = vdivq_f32(vabsq_f32(u), vaddq_f32(u, two));
        let mag = vbslq_f32(vcgeq_f32(ax, cap), one, mag0);
        let out = vbslq_f32(vcltq_f32(x, zero), vnegq_f32(mag), mag);
        vst1q_f32(dst.as_mut_ptr().add(i), out);
        i += 4;
    }
    while i < src.len() {
        dst[i] = transcendental::tanh(src[i]);
        i += 1;
    }
}

// ---------------------------------------------------------------------------
//  wasm32 simd128 activations
// ---------------------------------------------------------------------------

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
unsafe fn sigmoid_wasm(src: &[f32], dst: &mut [f32]) {
    use std::arch::wasm32::*;
    let zero = f32x4_splat(0.0);
    let one = f32x4_splat(1.0);
    let hi = f32x4_splat(transcendental::TF_LN2_HI);
    let lo = f32x4_splat(transcendental::TF_LN2_LO);
    let inv = f32x4_splat(transcendental::TF_INV_LN2);
    let clamp = f32x4_splat(60.0);
    let mut i = 0;
    while i + 4 <= src.len() {
        let x = v128_load(src.as_ptr().add(i) as *const v128);
        let ax = f32x4_abs(x);
        let xc = f32x4_sub(zero, f32x4_min(ax, clamp));
        let nf = f32x4_nearest(f32x4_mul(xc, inv));
        let r = f32x4_sub(f32x4_sub(xc, f32x4_mul(nf, hi)), f32x4_mul(nf, lo));
        let r2 = f32x4_mul(r, r);
        let mut q = f32x4_splat(transcendental::TF_Q6);
        q = f32x4_add(f32x4_mul(r, q), f32x4_splat(transcendental::TF_Q5));
        q = f32x4_add(f32x4_mul(r, q), f32x4_splat(transcendental::TF_Q4));
        q = f32x4_add(f32x4_mul(r, q), f32x4_splat(transcendental::TF_Q3));
        q = f32x4_add(f32x4_mul(r, q), f32x4_splat(transcendental::TF_Q2));
        q = f32x4_add(f32x4_mul(r, q), f32x4_splat(transcendental::TF_Q1));
        q = f32x4_add(f32x4_mul(r, q), f32x4_splat(transcendental::TF_Q0));
        let y = f32x4_add(one, f32x4_add(r, f32x4_mul(r2, q)));
        let ni = i32x4_trunc_sat_f32x4(nf);
        let scale = i32x4_reinterpret_f32x4(i32x4_shl(i32x4_add(ni, i32x4_splat(127)), 23));
        let e = f32x4_mul(y, scale);
        let denom = f32x4_add(one, e);
        let pos = f32x4_div(one, denom);
        let neg = f32x4_div(e, denom);
        let out = v128_bitselect(neg, pos, f32x4_lt(x, zero));
        v128_store(dst.as_mut_ptr().add(i) as *mut v128, out);
        if f32x4_bitmask(f32x4_gt(ax, clamp)) != 0 {
            for l in 0..4 {
                dst[i + l] = transcendental::sigmoid(src[i + l]);
            }
        }
        i += 4;
    }
    while i < src.len() {
        dst[i] = transcendental::sigmoid(src[i]);
        i += 1;
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
unsafe fn tanh_wasm(src: &[f32], dst: &mut [f32]) {
    use std::arch::wasm32::*;
    let zero = f32x4_splat(0.0);
    let one = f32x4_splat(1.0);
    let two = f32x4_splat(2.0);
    let hi = f32x4_splat(transcendental::TF_LN2_HI);
    let lo = f32x4_splat(transcendental::TF_LN2_LO);
    let inv = f32x4_splat(transcendental::TF_INV_LN2);
    let cap = f32x4_splat(20.0);
    let mut i = 0;
    while i + 4 <= src.len() {
        let x = v128_load(src.as_ptr().add(i) as *const v128);
        let ax = f32x4_abs(x);
        let xc = f32x4_mul(f32x4_sub(zero, f32x4_min(ax, cap)), two);
        let nf = f32x4_nearest(f32x4_mul(xc, inv));
        let r = f32x4_sub(f32x4_sub(xc, f32x4_mul(nf, hi)), f32x4_mul(nf, lo));
        let r2 = f32x4_mul(r, r);
        let mut q = f32x4_splat(transcendental::TF_Q6);
        q = f32x4_add(f32x4_mul(r, q), f32x4_splat(transcendental::TF_Q5));
        q = f32x4_add(f32x4_mul(r, q), f32x4_splat(transcendental::TF_Q4));
        q = f32x4_add(f32x4_mul(r, q), f32x4_splat(transcendental::TF_Q3));
        q = f32x4_add(f32x4_mul(r, q), f32x4_splat(transcendental::TF_Q2));
        q = f32x4_add(f32x4_mul(r, q), f32x4_splat(transcendental::TF_Q1));
        q = f32x4_add(f32x4_mul(r, q), f32x4_splat(transcendental::TF_Q0));
        let m1 = f32x4_add(r, f32x4_mul(r2, q));
        let ni = i32x4_trunc_sat_f32x4(nf);
        let s = i32x4_reinterpret_f32x4(i32x4_shl(i32x4_add(ni, i32x4_splat(127)), 23));
        let u = f32x4_add(f32x4_mul(s, m1), f32x4_sub(s, one));
        let mag0 = f32x4_div(f32x4_abs(u), f32x4_add(u, two));
        let mag = v128_bitselect(one, mag0, f32x4_ge(ax, cap));
        let out = v128_bitselect(f32x4_neg(mag), mag, f32x4_lt(x, zero));
        v128_store(dst.as_mut_ptr().add(i) as *mut v128, out);
        i += 4;
    }
    while i < src.len() {
        dst[i] = transcendental::tanh(src[i]);
        i += 1;
    }
}

// ---------------------------------------------------------------------------
//  Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn ulp(a: f32, b: f32) -> i64 {
        if a == b {
            return 0;
        }
        (a.to_bits() as i64 - b.to_bits() as i64).abs()
    }

    #[test]
    fn vector_activations_match_scalar_within_four_ulp() {
        let mut xs: Vec<f32> = Vec::new();
        let mut x = -30.0f32;
        while x <= 30.0 {
            xs.push(x);
            x += 0.00037;
        }
        xs.extend([0.0, -0.0, -20.0, 20.0, -100.0, 100.0]);
        let mut sg = vec![0.0; xs.len()];
        let mut th = vec![0.0; xs.len()];
        sigmoid_n(&xs, &mut sg);
        tanh_n(&xs, &mut th);
        for (i, x) in xs.iter().enumerate() {
            let w = transcendental::sigmoid(*x);
            let u = ulp(sg[i], w);
            assert!(
                u <= 4,
                "sigmoid({x}) SIMD={} scalar={w} diff={u} ULP",
                sg[i]
            );
            let w = transcendental::tanh(*x);
            let u = ulp(th[i], w);
            assert!(u <= 4, "tanh({x}) SIMD={} scalar={w} diff={u} ULP", th[i]);
        }
    }

    #[test]
    fn packed_gemm_matches_scalar() {
        let (k, d, n, t) = (5usize, 3usize, 64usize, 3usize);
        let mut w = vec![0.0f32; (n / OC_BLOCK) * k * d * LANE_BLOCK];
        for (i, v) in w.iter_mut().enumerate() {
            *v = ((i * 37) % 101) as f32 / 100.0 - 0.5;
        }
        let x: Vec<f32> = (0..t * k * d)
            .map(|i| ((i * 17) % 53) as f32 / 25.0 - 1.0)
            .collect();
        let bias: Vec<f32> = (0..n).map(|i| i as f32 * 0.01).collect();
        let mut a = vec![0.0; t * n];
        let mut b = vec![0.0; t * n];
        packed_gemm_scalar(&w, &x, &bias, t, k, d, n, false, &mut a);
        packed_gemm(&w, &x, &bias, t, k, d, n, &mut b);
        for (i, (p, q)) in a.iter().zip(&b).enumerate() {
            assert!((p - q).abs() <= 1e-5, "gemm[{i}]: scalar={p} simd={q}");
        }
    }

    #[test]
    fn packed_conv_matches_scalar() {
        for (t_in, stride, taps) in [
            (4usize, 1usize, 3usize),
            (5, 1, 3),
            (4, 2, 3),
            (2, 2, 2),
            (1, 1, 2),
        ] {
            let (d, n) = (8usize, 64usize);
            let t_out = (t_in - 1) / stride + 1;
            let mut w = vec![0.0f32; taps * (n / OC_BLOCK) * d * LANE_BLOCK];
            for (i, v) in w.iter_mut().enumerate() {
                *v = ((i * 29) % 71) as f32 / 20.0 - 1.5;
            }
            let input: Vec<f32> = (0..t_in * d).map(|i| i as f32 * 0.01).collect();
            let bias: Vec<f32> = (0..n).map(|i| i as f32 * 0.001).collect();
            let mut a = vec![0.0; t_out * n];
            let mut b = vec![0.0; t_out * n];
            packed_conv_scalar(&input, t_in, d, stride, taps, 0, &w, &bias, n, true, &mut a);
            packed_conv(&input, t_in, d, stride, taps, 0, &w, &bias, n, true, &mut b);
            for (i, (p, q)) in a.iter().zip(&b).enumerate() {
                assert!(
                    (p - q).abs() <= 1e-5,
                    "conv[{i}] t_in={t_in} stride={stride} taps={taps}: scalar={p} simd={q}"
                );
            }
        }
    }

    #[test]
    fn packed_conv_batch_matches_scalar() {
        for batch in [1usize, 5, 8] {
            for (t_in, stride, taps) in [(4usize, 1usize, 3usize), (4, 2, 3)] {
                let (d, n) = (8usize, 64usize);
                let t_out = (t_in - 1) / stride + 1;
                let mut w = vec![0.0f32; taps * (n / OC_BLOCK) * d * LANE_BLOCK];
                for (i, v) in w.iter_mut().enumerate() {
                    *v = ((i * 31) % 73) as f32 / 20.0 - 1.5;
                }
                let input: Vec<f32> = (0..batch * t_in * d)
                    .map(|i| ((i * 19) % 59) as f32 * 0.01 - 0.3)
                    .collect();
                let bias: Vec<f32> = (0..n).map(|i| i as f32 * 0.001).collect();
                let mut a = vec![0.0; batch * t_out * n];
                let mut b = vec![0.0; batch * t_out * n];
                packed_conv_batch_scalar(
                    &input, batch, t_in, d, stride, taps, 0, &w, &bias, n, true, &mut a,
                );
                packed_conv_batch(
                    &input, batch, t_in, d, stride, taps, 0, &w, &bias, n, true, &mut b,
                );
                for (i, (p, q)) in a.iter().zip(&b).enumerate() {
                    assert!(
                        (p - q).abs() <= 1e-5,
                        "conv_batch[{i}] batch={batch} t_in={t_in}: scalar={p} simd={q}"
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod integration_tests {
    use super::*;
    use crate::{Weights, CFG_16K};

    fn original_transpose(w: &[f32], oc: usize, ic: usize) -> Vec<f32> {
        let mut out = vec![0.0; oc * 3 * ic];
        for co in 0..oc {
            for k in 0..3 {
                for i in 0..ic {
                    out[co * 3 * ic + k * ic + i] = w[co * ic * 3 + i * 3 + k];
                }
            }
        }
        out
    }

    #[test]
    fn debug_real_conv1() {
        let w = Weights::embedded_16k().unwrap();
        let d = CFG_16K.cutoff;
        let n = 128usize;
        // manually pack c1
        let mut p = vec![0.0f32; (n / 16) * 3 * d * 16];
        for cb in 0..n / 16 {
            for k in 0..3 {
                for i in 0..d {
                    for lane in 0..16 {
                        let co = cb * 16 + lane;
                        p[((cb * 3 + k) * d + i) * 16 + lane] = w.c1w[(co * d + i) * 3 + k];
                    }
                }
            }
        }
        let input: Vec<f32> = (0..4 * d).map(|i| i as f32 * 0.001).collect();
        let mut a = vec![0.0; 4 * n];
        let mut b = vec![0.0; 4 * n];
        // old reference per lane
        let wt = original_transpose(&w.c1w, n, d);
        for t in 0..4 {
            for co in 0..n {
                let mut acc = w.c1b[co];
                for k in 0..3 {
                    let row = t + k;
                    if row >= 1 && row <= 4 {
                        for i in 0..d {
                            acc += wt[co * 3 * d + k * d + i] * input[(row - 1) * d + i];
                        }
                    }
                }
                a[t * n + co] = acc.max(0.0);
            }
        }
        packed_conv(&input, 4, d, 1, 3, 0, &p, &w.c1b, n, true, &mut b);
        for (i, (x, y)) in a.iter().zip(&b).enumerate() {
            assert!((x - y).abs() < 1e-5, "i={i} ref={x} got={y}");
        }
    }
}
