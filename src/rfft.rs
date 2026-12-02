//! 零依赖、硬件无关的 2 的幂次实数 FFT（RFFT-256 / RFFT-128），用于加速 STFT。
//!
//! 原理：Silero VAD 官方 16k/8k 权重的 `stft_conv.weight` 是精确的周期 Hann 窗实数 DFT 基
//! （`basis[f, k] = win[k]·cos(2πfk/N)`，`basis[cutoff+f, k] = -win[k]·sin(2πfk/N)`，
//! 误差 ~5.7e-8 即 f32 1 ULP）。
//!
//! 构造模型时由 [`detect_dft_window`] 自动校验权重：
//! - 匹配解析加窗 DFT 基时启用 RFFT（256 点从 132K FLOP 降至 ~5.6K FLOP，算量降 ~24×，
//!   同时免去 264 KB 基矩阵反复流式读取）；
//! - 若加载自定义学习型 STFT 权重则自动回退到通用 GEMV，保证 100% 通用性。
//!
//! 全部旋转因子在初始化时用 f64 预计算并转 f32，确保跨 CPU/GPU 厂商完全确定、无硬件三角函数漂移。

use std::f64::consts::PI;

/// 校验 `basis`（形状 `(2*cutoff, n_fft)`）是否为加窗实数 DFT 基。
/// 若匹配返回窗函数 `win[0..n_fft]`（即 DC 实部行 `basis[0..n_fft]`），否则返回 `None`。
pub fn detect_dft_window(basis: &[f32], n_fft: usize) -> Option<Vec<f32>> {
    if !n_fft.is_power_of_two() || n_fft < 16 {
        return None;
    }
    let cutoff = n_fft / 2 + 1;
    if basis.len() != 2 * cutoff * n_fft {
        return None;
    }
    let win = &basis[..n_fft];
    const TOL: f32 = 1e-5;
    let inv_n = 2.0 * PI / (n_fft as f64);
    for f in 0..cutoff {
        let re_row = &basis[f * n_fft..(f + 1) * n_fft];
        let im_row = &basis[(cutoff + f) * n_fft..(cutoff + f + 1) * n_fft];
        let freq = (f as f64) * inv_n;
        for k in 0..n_fft {
            let ang = freq * (k as f64);
            let w = win[k] as f64;
            let exp_re = (w * ang.cos()) as f32;
            let exp_im = (-w * ang.sin()) as f32;
            if (re_row[k] - exp_re).abs() > TOL || (im_row[k] - exp_im).abs() > TOL {
                return None;
            }
        }
    }
    Some(win.to_vec())
}

/// 生成 M 点（M = n_fft / 2）复数 FFT 所需的逐级旋转因子与实数解包旋转因子（f64→f32 预计算）。
/// 返回 `(stage_tw_re, stage_tw_im, unpack_re, unpack_im)`：
/// - `stage_tw_*` 长度为 `M`：偏移 `half`（1, 2, 4, ..., M/2）起存储该级 `half` 个因子 `e^{-2πi·p/(2·half)}`；
/// - `unpack_*` 长度为 `M/2`：索引 `k`（1..M/2）存 `e^{-2πi·k/n_fft}`。
pub fn precompute_twiddles(n_fft: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    assert!(n_fft.is_power_of_two() && n_fft >= 16);
    let m = n_fft / 2;
    let mut stage_re = vec![0.0f32; m];
    let mut stage_im = vec![0.0f32; m];
    let mut half = 1usize;
    while half < m {
        let len = half * 2;
        for p in 0..half {
            let ang = -2.0 * PI * (p as f64) / (len as f64);
            stage_re[half + p] = ang.cos() as f32;
            stage_im[half + p] = ang.sin() as f32;
        }
        half *= 2;
    }
    let mut unpack_re = vec![0.0f32; m / 2];
    let mut unpack_im = vec![0.0f32; m / 2];
    for k in 0..m / 2 {
        let ang = -2.0 * PI * (k as f64) / (n_fft as f64);
        unpack_re[k] = ang.cos() as f32;
        unpack_im[k] = ang.sin() as f32;
    }
    (stage_re, stage_im, unpack_re, unpack_im)
}

/// CPU 侧 RFFT 计划：支持任意 2 的幂 `n_fft <= 256`（16k=256 / 8k=128），推理热路径零堆分配。
pub struct RfftPlan {
    n_fft: usize,
    m: usize,
    win: Vec<f32>,
    bitrev: Vec<u16>,
    stage_re: Vec<f32>,
    stage_im: Vec<f32>,
    unpack_re: Vec<f32>,
    unpack_im: Vec<f32>,
}

impl RfftPlan {
    pub fn from_basis(basis: &[f32], n_fft: usize) -> Option<Self> {
        if n_fft > 256 {
            return None;
        }
        let win = detect_dft_window(basis, n_fft)?;
        let m = n_fft / 2;
        let bits = m.trailing_zeros();
        let bitrev: Vec<u16> = (0..m)
            .map(|i| ((i as u32).reverse_bits() >> (32 - bits)) as u16)
            .collect();
        let (stage_re, stage_im, unpack_re, unpack_im) = precompute_twiddles(n_fft);
        Some(Self {
            n_fft,
            m,
            win,
            bitrev,
            stage_re,
            stage_im,
            unpack_re,
            unpack_im,
        })
    }

    /// 计算单个加窗帧 `x[0..n_fft]` 的幅度谱 `mag[0..n_fft/2+1]`。
    #[inline]
    pub fn magnitude(&self, x: &[f32], mag: &mut [f32]) {
        let n = self.n_fft;
        let m = self.m;
        debug_assert_eq!(x.len(), n);
        debug_assert_eq!(mag.len(), m + 1);

        let mut re = [0.0f32; 128];
        let mut im = [0.0f32; 128];

        // 1) 加窗并按奇偶打包为 M 点复序列 + 位逆序置换
        for j in 0..m {
            let dst = self.bitrev[j] as usize;
            let k = j * 2;
            re[dst] = x[k] * self.win[k];
            im[dst] = x[k + 1] * self.win[k + 1];
        }

        // 2) M 点原位基-2 蝶形：前两级免乘法，后续各级查表连续计算
        // Stage 0 (half = 1): W = 1
        let mut i = 0;
        while i < m {
            let (ur, ui) = (re[i], im[i]);
            let (vr, vi) = (re[i + 1], im[i + 1]);
            re[i] = ur + vr;
            im[i] = ui + vi;
            re[i + 1] = ur - vr;
            im[i + 1] = ui - vi;
            i += 2;
        }

        // Stage 1 (half = 2): W_0 = 1, W_1 = -i
        let mut i = 0;
        while i < m {
            let (ur0, ui0) = (re[i], im[i]);
            let (vr0, vi0) = (re[i + 2], im[i + 2]);
            re[i] = ur0 + vr0;
            im[i] = ui0 + vi0;
            re[i + 2] = ur0 - vr0;
            im[i + 2] = ui0 - vi0;

            let (ur1, ui1) = (re[i + 1], im[i + 1]);
            let (vr1, vi1) = (re[i + 3], im[i + 3]);
            // (vr1 + i*vi1) * (-i) = vi1 - i*vr1
            re[i + 1] = ur1 + vi1;
            im[i + 1] = ui1 - vr1;
            re[i + 3] = ur1 - vi1;
            im[i + 3] = ui1 + vr1;
            i += 4;
        }

        // Stages 2..log2(M) (half = 4, 8, ..., M/2)
        let mut half = 4usize;
        while half < m {
            let step = half * 2;
            let tw_r = &self.stage_re[half..step];
            let tw_i = &self.stage_im[half..step];
            let mut base = 0;
            while base < m {
                for p in 0..half {
                    let wr = tw_r[p];
                    let wi = tw_i[p];
                    let a = base + p;
                    let b = a + half;
                    let (ur, ui) = (re[a], im[a]);
                    let (vr, vi) = (re[b], im[b]);
                    let tr = vr * wr - vi * wi;
                    let ti = vr * wi + vi * wr;
                    re[a] = ur + tr;
                    im[a] = ui + ti;
                    re[b] = ur - tr;
                    im[b] = ui - ti;
                }
                base += step;
            }
            half = step;
        }

        // 3) 实数解包：M 点复数 FFT → M+1 点实数幅度谱
        mag[0] = (re[0] + im[0]).abs();
        mag[m] = (re[0] - im[0]).abs();
        let q = m / 2;
        mag[q] = (re[q] * re[q] + im[q] * im[q]).sqrt();
        for k in 1..q {
            let nk = m - k;
            let (ar, ai) = (re[k], im[k]);
            let (br, bi) = (re[nk], im[nk]);
            let ev_r = 0.5 * (ar + br);
            let ev_i = 0.5 * (ai - bi);
            let od_r = 0.5 * (ai + bi);
            let od_i = -0.5 * (ar - br);
            let wr = self.unpack_re[k];
            let wi = self.unpack_im[k];
            let tr = wr * od_r - wi * od_i;
            let ti = wr * od_i + wi * od_r;
            let r1 = ev_r + tr;
            let i1 = ev_i + ti;
            let r2 = ev_r - tr;
            let i2 = ev_i - ti; // 幅度只关心平方和，符号不影响
            mag[k] = (r1 * r1 + i1 * i1).sqrt();
            mag[nk] = (r2 * r2 + i2 * i2).sqrt();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CFG_16K, Weights};

    #[test]
    fn embedded_16k_basis_matches_rfft() {
        let w = Weights::embedded_16k().expect("embedded weights");
        let plan = RfftPlan::from_basis(&w.basis, CFG_16K.n_fft)
            .expect("embedded 16k STFT basis should match periodic Hann DFT");
        // 生成合成测试信号（混合多频率 + 直流）
        let x: Vec<f32> = (0..256)
            .map(|i| {
                let t = i as f32 / 256.0;
                0.3 + 0.5 * (2.0 * std::f32::consts::PI * 7.0 * t).sin()
                    - 0.4 * (2.0 * std::f32::consts::PI * 31.5 * t).cos()
            })
            .collect();
        let mut mag_fft = vec![0.0f32; 129];
        plan.magnitude(&x, &mut mag_fft);

        let mut max_diff = 0.0f32;
        for f in 0..129 {
            let re: f32 = x
                .iter()
                .zip(&w.basis[f * 256..(f + 1) * 256])
                .map(|(a, b)| a * b)
                .sum();
            let im: f32 = x
                .iter()
                .zip(&w.basis[(129 + f) * 256..(129 + f + 1) * 256])
                .map(|(a, b)| a * b)
                .sum();
            let mag_ref = (re * re + im * im).sqrt();
            max_diff = max_diff.max((mag_fft[f] - mag_ref).abs());
        }
        assert!(max_diff < 1e-5, "RFFT vs direct DFT diff too large: {max_diff:e}");
    }

    #[test]
    fn custom_non_dft_basis_falls_back() {
        let mut bad = vec![0.123f32; 2 * 129 * 256];
        bad[10] = 9.0;
        assert!(RfftPlan::from_basis(&bad, 256).is_none());
    }
}
