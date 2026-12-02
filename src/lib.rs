//! Silero VAD（v6.3 包内置 jit 模型）纯 Rust 移植 —— host CPU 路径，16k/8k 双配置。
//!
//! 语义来源：`silero_vad.jit` 的 TorchScript 反编译（phase0 阶段逐模块 dump 确认）。
//! ONNX 变体（op15/op16/sequence）与 jit 逐位同权重（已验证），
//! 仅 context/state 的管理位置不同（外部 vs 内部），逐帧数学一致。
//!
//! 权重来源（export_for_rust.py）：
//! - W_A `ref/silero_vad_16k_jit.safetensors`：jit16k + 全部 ONNX 变体共享
//! - W_C `src/silero_vad/data/silero_vad_16k.safetensors`：tinygrad 权重（键名即规范格式）
//! - W_8k `ref/weights_jit8k.safetensors`：jit 8k 分支

pub mod chunk;
pub mod rfft;
pub mod simd;
pub mod timestamps;
pub mod transcendental;
pub mod vad_iterator;

#[cfg(feature = "gpu")]
pub mod gpu;

#[cfg(feature = "gpu")]
pub mod gpu_batch;

/// 全部 f32 权重（行主序，与 safetensors 存储一致）。
pub struct Weights {
    pub basis: Vec<f32>, // (2*cutoff, n_fft)
    pub c1w: Vec<f32>,   // (128, cutoff*3)
    pub c1b: Vec<f32>,   // (128,)
    pub c2w: Vec<f32>,   // (64, 128*3)
    pub c2b: Vec<f32>,   // (64,)
    pub c3w: Vec<f32>,   // (64, 64*3)
    pub c3b: Vec<f32>,   // (64,)
    pub c4w: Vec<f32>,   // (128, 64*3)
    pub c4b: Vec<f32>,   // (128,)
    pub wih: Vec<f32>,   // (512, 128)
    pub whh: Vec<f32>,   // (512, 128)
    pub bih: Vec<f32>,   // (512,)
    pub bhh: Vec<f32>,   // (512,)
    pub fw: Vec<f32>,    // (128,)
    pub fb: Vec<f32>,    // (1,)
}

/// 采样率配置（jit 的 _model / _model_8k 两分支）。
#[derive(Clone, Copy, Debug)]
pub struct ModelCfg {
    pub sr: u32,
    pub frame: usize,  // 512@16k / 256@8k
    pub ctx: usize,    // 64@16k / 32@8k
    pub pad: usize,    // reflect pad（= n_fft/4）
    pub n_fft: usize,  // 256@16k / 128@8k
    pub hop: usize,    // 128@16k / 64@8k
    pub cutoff: usize, // 129@16k / 65@8k
}

pub const CFG_16K: ModelCfg = ModelCfg {
    sr: 16000,
    frame: 512,
    ctx: 64,
    pad: 64,
    n_fft: 256,
    hop: 128,
    cutoff: 129,
};

pub const CFG_8K: ModelCfg = ModelCfg {
    sr: 8000,
    frame: 256,
    ctx: 32,
    pad: 32,
    n_fft: 128,
    hop: 64,
    cutoff: 65,
};

impl ModelCfg {
    pub fn x_len(&self) -> usize {
        self.ctx + self.frame + self.pad // 640 / 320
    }
    pub fn frames_t(&self) -> usize {
        (self.ctx + self.frame + self.pad - self.n_fft) / self.hop + 1 // 4
    }
}

impl Weights {
    /// 从 safetensors 文件加载（数据 f32 LE）。
    pub fn load(path: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let raw = std::fs::read(path)?;
        Self::from_bytes(&raw)
    }

    /// 从内存字节加载（crate 内嵌权重用）。
    pub fn from_bytes(raw: &[u8]) -> Result<Self, Box<dyn std::error::Error>> {
        let st = safetensors::SafeTensors::deserialize(raw)?;

        fn take(
            st: &safetensors::SafeTensors,
            name: &str,
            expect: Option<usize>,
        ) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
            let t = st.tensor(name)?;
            if t.dtype() != safetensors::Dtype::F32 {
                return Err(format!("{name}: dtype != F32").into());
            }
            let data = t.data();
            if let Some(expect) = expect {
                if data.len() != expect * 4 {
                    return Err(format!("{name}: {} bytes, expect {expect} f32", data.len()).into());
                }
            }
            Ok(data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        }

        Ok(Self {
            basis: take(&st, "stft_conv.weight", None)?, // 长度由 cfg 校验（16k/8k 不同）
            c1w: take(&st, "conv1.weight", None)?,
            c1b: take(&st, "conv1.bias", Some(128))?,
            c2w: take(&st, "conv2.weight", Some(64 * 128 * 3))?,
            c2b: take(&st, "conv2.bias", Some(64))?,
            c3w: take(&st, "conv3.weight", Some(64 * 64 * 3))?,
            c3b: take(&st, "conv3.bias", Some(64))?,
            c4w: take(&st, "conv4.weight", Some(128 * 64 * 3))?,
            c4b: take(&st, "conv4.bias", Some(128))?,
            wih: take(&st, "lstm_cell.weight_ih", Some(512 * 128))?,
            whh: take(&st, "lstm_cell.weight_hh", Some(512 * 128))?,
            bih: take(&st, "lstm_cell.bias_ih", Some(512))?,
            bhh: take(&st, "lstm_cell.bias_hh", Some(512))?,
            fw: take(&st, "final_conv.weight", Some(128))?,
            fb: take(&st, "final_conv.bias", Some(1))?,
        })
    }

    /// 内嵌官方 16k 权重（crate 开箱即用；由 wgpu/export_for_rust.py 从
    /// 上游 src/silero_vad/data/silero_vad.jit 导出，与 Python 原版逐位同权重）。
    pub fn embedded_16k() -> Result<Self, Box<dyn std::error::Error>> {
        Self::from_bytes(include_bytes!("../assets/silero_vad_16k_jit.safetensors"))
    }
}

/// 定点 dot：AVX2+FMA（8 lane 累加，固定水平归约顺序），SILERO_SIMD=0 强制标量。
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if simd::avx2_enabled() {
            // SAFETY: simd::avx2_enabled 已确认 avx2+fma 且 SILERO_SIMD!=0
            return unsafe { dot_avx2(a, b) };
        }
    }
    dot_scalar(a, b)
}

/// # Safety
/// 调用方必须保证 CPU 支持 `avx2` + `fma`，且 `a.len() <= b.len()`。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_avx2(a: &[f32], b: &[f32]) -> f32 {
    // SAFETY: 函数体全在 unsafe 边界内，下面的 intrinsic 调用即其用途。
    unsafe {
        use std::arch::x86_64::{_mm256_fmadd_ps, _mm256_loadu_ps, _mm256_setzero_ps};
        let n = a.len();
        // 4 路独立累加器：打破单链 FMA 延迟（256 点积从 32 拍串行降为 8 拍×4 路并行）。
        // 累加顺序改变（ULP 级），与 GPU 路径同理需长音频对齐验证。
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut i = 0;
        while i + 32 <= n {
            a0 = _mm256_fmadd_ps(
                _mm256_loadu_ps(a.as_ptr().add(i)),
                _mm256_loadu_ps(b.as_ptr().add(i)),
                a0,
            );
            a1 = _mm256_fmadd_ps(
                _mm256_loadu_ps(a.as_ptr().add(i + 8)),
                _mm256_loadu_ps(b.as_ptr().add(i + 8)),
                a1,
            );
            a2 = _mm256_fmadd_ps(
                _mm256_loadu_ps(a.as_ptr().add(i + 16)),
                _mm256_loadu_ps(b.as_ptr().add(i + 16)),
                a2,
            );
            a3 = _mm256_fmadd_ps(
                _mm256_loadu_ps(a.as_ptr().add(i + 24)),
                _mm256_loadu_ps(b.as_ptr().add(i + 24)),
                a3,
            );
            i += 32;
        }
        while i + 8 <= n {
            a0 = _mm256_fmadd_ps(
                _mm256_loadu_ps(a.as_ptr().add(i)),
                _mm256_loadu_ps(b.as_ptr().add(i)),
                a0,
            );
            i += 8;
        }
        let hsum = |v: std::arch::x86_64::__m256| -> f32 {
            let arr: [f32; 8] = std::mem::transmute(v);
            (arr[0] + arr[1]) + (arr[2] + arr[3]) + ((arr[4] + arr[5]) + (arr[6] + arr[7]))
        };
        let mut s = hsum(a0);
        s = (s + hsum(a1)) + (hsum(a2) + hsum(a3));
        let mut tail = 0.0f32;
        while i < n {
            tail += a[i] * b[i];
            i += 1;
        }
        s + tail
    }
}

/// STFT 专用：re/im 两输出共享 win 加载（3 load/拍代替 4），各自 4 路累加链，
/// 分块与 [`dot_avx2`] 完全一致 → 每个输出的累加顺序与单独调用 dot 相同。
///
/// # Safety
/// 调用方必须保证 CPU 支持 `avx2` + `fma`，且 `bre.len() >= win.len()`、`bim.len() >= win.len()`。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot2_avx2(win: &[f32], bre: &[f32], bim: &[f32]) -> (f32, f32) {
    // SAFETY: 同上，intrinsic 调用全在本函数 unsafe 边界内。
    unsafe {
        use std::arch::x86_64::{_mm256_fmadd_ps, _mm256_loadu_ps, _mm256_setzero_ps};
        let n = win.len();
        let (mut r0, mut r1, mut r2, mut r3) = (
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
        );
        let (mut i0, mut i1, mut i2, mut i3) = (
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
        );
        let mut k = 0;
        while k + 32 <= n {
            let x0 = _mm256_loadu_ps(win.as_ptr().add(k));
            let x1 = _mm256_loadu_ps(win.as_ptr().add(k + 8));
            let x2 = _mm256_loadu_ps(win.as_ptr().add(k + 16));
            let x3 = _mm256_loadu_ps(win.as_ptr().add(k + 24));
            r0 = _mm256_fmadd_ps(_mm256_loadu_ps(bre.as_ptr().add(k)), x0, r0);
            r1 = _mm256_fmadd_ps(_mm256_loadu_ps(bre.as_ptr().add(k + 8)), x1, r1);
            r2 = _mm256_fmadd_ps(_mm256_loadu_ps(bre.as_ptr().add(k + 16)), x2, r2);
            r3 = _mm256_fmadd_ps(_mm256_loadu_ps(bre.as_ptr().add(k + 24)), x3, r3);
            i0 = _mm256_fmadd_ps(_mm256_loadu_ps(bim.as_ptr().add(k)), x0, i0);
            i1 = _mm256_fmadd_ps(_mm256_loadu_ps(bim.as_ptr().add(k + 8)), x1, i1);
            i2 = _mm256_fmadd_ps(_mm256_loadu_ps(bim.as_ptr().add(k + 16)), x2, i2);
            i3 = _mm256_fmadd_ps(_mm256_loadu_ps(bim.as_ptr().add(k + 24)), x3, i3);
            k += 32;
        }
        while k + 8 <= n {
            let x = _mm256_loadu_ps(win.as_ptr().add(k));
            r0 = _mm256_fmadd_ps(_mm256_loadu_ps(bre.as_ptr().add(k)), x, r0);
            i0 = _mm256_fmadd_ps(_mm256_loadu_ps(bim.as_ptr().add(k)), x, i0);
            k += 8;
        }
        let hsum = |v: std::arch::x86_64::__m256| -> f32 {
            let arr: [f32; 8] = std::mem::transmute(v);
            (arr[0] + arr[1]) + (arr[2] + arr[3]) + ((arr[4] + arr[5]) + (arr[6] + arr[7]))
        };
        let mut re = hsum(r0);
        re = (re + hsum(r1)) + (hsum(r2) + hsum(r3));
        let mut im = hsum(i0);
        im = (im + hsum(i1)) + (hsum(i2) + hsum(i3));
        let mut tre = 0.0f32;
        let mut tim = 0.0f32;
        while k < n {
            tre += win[k] * bre[k];
            tim += win[k] * bim[k];
            k += 1;
        }
        (re + tre, im + tim)
    }
}

fn dot_scalar(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// 单流 / 批量 CPU VAD：wrapper（context/state）+ 模型前向，16k/8k 通用。
/// 权重在构造时打包为 `[oc_blk][k][ic][16]`，[`SileroVad::frame`] 与 [`SileroVad::stream`] 共享。
pub struct SileroVad {
    w: Weights,
    cfg: ModelCfg,
    rfft: Option<rfft::RfftPlan>,
    // 打包权重：[oc_blk][k][ic][16]；frame 与 stream 批处理共享，每输出累加序逐位一致。
    p1: Vec<f32>,
    p2: Vec<f32>,
    p3: Vec<f32>,
    p4: Vec<f32>,
    pwih: Vec<f32>,
    pwhh: Vec<f32>,
    ctx: Vec<f32>,
    h: Vec<f32>,
    c: Vec<f32>,
    x: Vec<f32>,
    mag_t: Vec<f32>, // (t, cutoff)
    e1_t: Vec<f32>,  // (t, 128)
    e2_t: Vec<f32>,  // (2, 64)
    e3_t: Vec<f32>,  // (1, 64)
    e4_t: Vec<f32>,  // (1, 128)
    gates: Vec<f32>,
    wh_out: Vec<f32>,
    si: Vec<f32>,
    sf: Vec<f32>,
    sg: Vec<f32>,
    so: Vec<f32>,
    hn: Vec<f32>,
    cn: Vec<f32>,
}

impl SileroVad {
    pub fn new(w: Weights, cfg: ModelCfg) -> Result<Self, String> {
        let t = cfg.frames_t();
        let basis_len = 2 * cfg.cutoff * cfg.n_fft;
        if w.basis.len() != basis_len {
            return Err(format!(
                "basis len {} != 2*cutoff*n_fft = {}",
                w.basis.len(),
                basis_len
            ));
        }
        let c1_len = 128 * cfg.cutoff * 3;
        if w.c1w.len() != c1_len {
            return Err(format!("conv1.weight len {} != {c1_len}", w.c1w.len()));
        }
        // [oc][ic][k] -> [oc_blk][k][ic][16]；conv3/4 的 k 由调用端选活 tap。
        let pack = |w: &[f32], oc: usize, ic: usize, ks: &[usize]| -> Vec<f32> {
            let mut out = vec![0.0f32; (oc / 16) * ks.len() * ic * 16];
            for cb in 0..oc / 16 {
                for (kk, k) in ks.iter().enumerate() {
                    for i in 0..ic {
                        for lane in 0..16 {
                            let co = cb * 16 + lane;
                            out[((cb * ks.len() + kk) * ic + i) * 16 + lane] =
                                w[(co * ic + i) * 3 + k];
                        }
                    }
                }
            }
            out
        };
        let pack_gate = |w: &[f32], oc: usize, ic: usize| -> Vec<f32> {
            let mut out = vec![0.0f32; (oc / 16) * ic * 16];
            for cb in 0..oc / 16 {
                for i in 0..ic {
                    for lane in 0..16 {
                        let co = cb * 16 + lane;
                        out[(cb * ic + i) * 16 + lane] = w[co * ic + i];
                    }
                }
            }
            out
        };
        let rfft = rfft::RfftPlan::from_basis(&w.basis, cfg.n_fft);
        Ok(Self {
            p1: pack(&w.c1w, 128, cfg.cutoff, &[0, 1, 2]),
            p2: pack(&w.c2w, 64, 128, &[0, 1, 2]),
            p3: pack(&w.c3w, 64, 64, &[1, 2]),
            p4: pack(&w.c4w, 128, 64, &[1]),
            pwih: pack_gate(&w.wih, 512, 128),
            pwhh: pack_gate(&w.whh, 512, 128),
            rfft,
            w,
            cfg,
            ctx: vec![0.0; cfg.ctx],
            h: vec![0.0; 128],
            c: vec![0.0; 128],
            x: vec![0.0; cfg.x_len()],
            mag_t: vec![0.0; t * cfg.cutoff],
            e1_t: vec![0.0; t * 128],
            e2_t: vec![0.0; 2 * 64],
            e3_t: vec![0.0; 64],
            e4_t: vec![0.0; 128],
            gates: vec![0.0; 512],
            wh_out: vec![0.0; 512],
            si: vec![0.0; 128],
            sf: vec![0.0; 128],
            sg: vec![0.0; 128],
            so: vec![0.0; 128],
            hn: vec![0.0; 128],
            cn: vec![0.0; 128],
        })
    }

    /// 等效 wrapper.reset_states()。
    pub fn reset(&mut self) {
        self.ctx.iter_mut().for_each(|v| *v = 0.0);
        self.h.iter_mut().for_each(|v| *v = 0.0);
        self.c.iter_mut().for_each(|v| *v = 0.0);
    }

    pub fn cfg(&self) -> ModelCfg {
        self.cfg
    }

    /// 一帧（cfg.frame 样本），返回语音概率。
    pub fn frame(&mut self, chunk: &[f32]) -> f32 {
        let cfg = self.cfg;
        assert_eq!(chunk.len(), cfg.frame, "wrong frame size for cfg");
        let t = cfg.frames_t();
        let head = cfg.ctx + cfg.frame; // 576 / 288
        let x = &mut self.x;
        x[..cfg.ctx].copy_from_slice(&self.ctx);
        x[cfg.ctx..head].copy_from_slice(chunk);
        for i in 0..cfg.pad {
            x[head + i] = x[head - 2 - i];
        }

        // STFT → magnitude (t, cutoff) 行主序（t 主序直接喂 conv）
        Self::stft_into(&self.w.basis, &self.rfft, cfg, &self.x, &mut self.mag_t);

        simd::packed_conv(
            &self.mag_t,
            t,
            cfg.cutoff,
            1,
            3,
            0,
            &self.p1,
            &self.w.c1b,
            128,
            true,
            &mut self.e1_t,
        );
        simd::packed_conv(
            &self.e1_t,
            t,
            128,
            2,
            3,
            0,
            &self.p2,
            &self.w.c2b,
            64,
            true,
            &mut self.e2_t,
        );
        simd::packed_gemm_act(
            &self.p3,
            &self.e2_t,
            &self.w.c3b,
            1,
            2,
            64,
            64,
            true,
            &mut self.e3_t,
        );
        simd::packed_gemm_act(
            &self.p4,
            &self.e3_t,
            &self.w.c4b,
            1,
            1,
            64,
            128,
            true,
            &mut self.e4_t,
        );
        simd::packed_gemm(
            &self.pwih,
            &self.e4_t,
            &self.w.bih,
            1,
            1,
            128,
            512,
            &mut self.gates,
        );
        simd::packed_gemm(
            &self.pwhh,
            &self.h,
            &self.w.bhh,
            1,
            1,
            128,
            512,
            &mut self.wh_out,
        );
        for r in 0..512 {
            self.gates[r] += self.wh_out[r];
        }
        simd::sigmoid_n(&self.gates[..128], &mut self.si);
        simd::sigmoid_n(&self.gates[128..256], &mut self.sf);
        simd::tanh_n(&self.gates[256..384], &mut self.sg);
        simd::sigmoid_n(&self.gates[384..512], &mut self.so);
        for j in 0..128 {
            self.cn[j] = self.sf[j] * self.c[j] + self.si[j] * self.sg[j];
        }
        simd::tanh_n(&self.cn, &mut self.hn);
        for j in 0..128 {
            self.hn[j] *= self.so[j];
        }
        std::mem::swap(&mut self.h, &mut self.hn);
        std::mem::swap(&mut self.c, &mut self.cn);

        // ReLU → conv1x1 → sigmoid → mean(T=1)
        let mut z = self.w.fb[0];
        for j in 0..128 {
            let a = if self.h[j] > 0.0 { self.h[j] } else { 0.0 };
            z += self.w.fw[j] * a;
        }
        let p = sigmoid(z);

        // context = (ctx+chunk)[−ctx:] = chunk 尾部
        let tail = cfg.frame - cfg.ctx;
        self.ctx.copy_from_slice(&chunk[tail..]);
        p
    }

    fn stft_into(
        basis: &[f32],
        rfft: &Option<rfft::RfftPlan>,
        cfg: ModelCfg,
        x: &[f32],
        mag_t: &mut [f32],
    ) {
        let t = cfg.frames_t();
        if let Some(ref plan) = rfft {
            for p in 0..t {
                let w0 = p * cfg.hop;
                plan.magnitude(
                    &x[w0..w0 + cfg.n_fft],
                    &mut mag_t[p * cfg.cutoff..(p + 1) * cfg.cutoff],
                );
            }
        } else {
            let use_avx2 = simd::avx2_enabled();
            for p in 0..t {
                let w0 = p * cfg.hop;
                let win = &x[w0..w0 + cfg.n_fft];
                if use_avx2 {
                    #[cfg(target_arch = "x86_64")]
                    unsafe {
                        for f in 0..cfg.cutoff {
                            let bre = &basis[f * cfg.n_fft..(f + 1) * cfg.n_fft];
                            let bim = &basis
                                [(cfg.cutoff + f) * cfg.n_fft..(cfg.cutoff + f + 1) * cfg.n_fft];
                            let (re, im) = dot2_avx2(win, bre, bim);
                            mag_t[p * cfg.cutoff + f] = (re * re + im * im).sqrt();
                        }
                    }
                } else {
                    for f in 0..cfg.cutoff {
                        let re = dot(win, &basis[f * cfg.n_fft..(f + 1) * cfg.n_fft]);
                        let im = dot(
                            win,
                            &basis[(cfg.cutoff + f) * cfg.n_fft..(cfg.cutoff + f + 1) * cfg.n_fft],
                        );
                        mag_t[p * cfg.cutoff + f] = (re * re + im * im).sqrt();
                    }
                }
            }
        }
    }

    /// 离线批量整段音频推理（单线程，每批最多 64 帧；等价逐帧 [`SileroVad::frame`] 循环，
    /// 对标原版 `SileroVADSequence`）：
    /// 1. 前端 STFT → conv1–4 → `W_ih` 按批做分块 GEMM，权重读取降 ~64×；
    /// 2. 随后连续执行批内 LSTM 递归，256 KB `W_hh` 100% 驻留 L2 缓存；
    /// 3. 每输出累加序与 [`SileroVad::frame`] 完全一致，逐帧概率逐位相同。
    pub fn stream(&mut self, audio: &[f32]) -> Vec<f32> {
        const BATCH_B: usize = 64;
        self.reset();
        let cfg = self.cfg;
        let frame = cfg.frame;
        let n_frames = audio.len().div_ceil(frame);
        if n_frames == 0 {
            return Vec::new();
        }
        let t = cfg.frames_t();
        let head = cfg.ctx + frame;
        let mag_stride = t * cfg.cutoff;
        let mut probs = Vec::with_capacity(n_frames);
        let mut frame_buf = vec![0.0f32; frame];
        let mut mag_b = vec![0.0f32; BATCH_B * mag_stride];
        let mut e1_b = vec![0.0f32; BATCH_B * t * 128];
        let mut e2_b = vec![0.0f32; BATCH_B * 2 * 64];
        let mut e3_b = vec![0.0f32; BATCH_B * 64];
        let mut e4_b = vec![0.0f32; BATCH_B * 128];
        let mut gin_b = vec![0.0f32; BATCH_B * 512];

        for batch_start in (0..n_frames).step_by(BATCH_B) {
            let b = BATCH_B.min(n_frames - batch_start);
            // 1) 构建各帧输入并批量 STFT
            for f in 0..b {
                let fi = batch_start + f;
                let s = fi * frame;
                let e = (s + frame).min(audio.len());
                frame_buf[..e - s].copy_from_slice(&audio[s..e]);
                frame_buf[e - s..].fill(0.0);
                self.x[..cfg.ctx].copy_from_slice(&self.ctx);
                self.x[cfg.ctx..head].copy_from_slice(&frame_buf);
                for i in 0..cfg.pad {
                    self.x[head + i] = self.x[head - 2 - i];
                }
                let tail = frame - cfg.ctx;
                self.ctx.copy_from_slice(&frame_buf[tail..]);
                Self::stft_into(
                    &self.w.basis,
                    &self.rfft,
                    cfg,
                    &self.x,
                    &mut mag_b[f * mag_stride..(f + 1) * mag_stride],
                );
            }

            // 2) 批量前端：conv1..4 + W_ih（每权重块只加载进 L1 一次供 b 帧复用）
            simd::packed_conv_batch(
                &mag_b[..b * mag_stride],
                b,
                t,
                cfg.cutoff,
                1,
                3,
                0,
                &self.p1,
                &self.w.c1b,
                128,
                true,
                &mut e1_b[..b * t * 128],
            );
            simd::packed_conv_batch(
                &e1_b[..b * t * 128],
                b,
                t,
                128,
                2,
                3,
                0,
                &self.p2,
                &self.w.c2b,
                64,
                true,
                &mut e2_b[..b * 2 * 64],
            );
            simd::packed_gemm_act(
                &self.p3,
                &e2_b[..b * 2 * 64],
                &self.w.c3b,
                b,
                2,
                64,
                64,
                true,
                &mut e3_b[..b * 64],
            );
            simd::packed_gemm_act(
                &self.p4,
                &e3_b[..b * 64],
                &self.w.c4b,
                b,
                1,
                64,
                128,
                true,
                &mut e4_b[..b * 128],
            );
            simd::packed_gemm(
                &self.pwih,
                &e4_b[..b * 128],
                &self.w.bih,
                b,
                1,
                128,
                512,
                &mut gin_b[..b * 512],
            );

            // 3) 连续 b 帧 LSTM 递归：只触碰 pwhh（256 KB 常驻 L2）+ gin_b + h/c
            for f in 0..b {
                let gin = &gin_b[f * 512..(f + 1) * 512];
                simd::packed_gemm(
                    &self.pwhh,
                    &self.h,
                    &self.w.bhh,
                    1,
                    1,
                    128,
                    512,
                    &mut self.wh_out,
                );
                for r in 0..512 {
                    self.gates[r] = gin[r] + self.wh_out[r];
                }
                simd::sigmoid_n(&self.gates[..128], &mut self.si);
                simd::sigmoid_n(&self.gates[128..256], &mut self.sf);
                simd::tanh_n(&self.gates[256..384], &mut self.sg);
                simd::sigmoid_n(&self.gates[384..512], &mut self.so);
                for j in 0..128 {
                    self.cn[j] = self.sf[j] * self.c[j] + self.si[j] * self.sg[j];
                }
                simd::tanh_n(&self.cn, &mut self.hn);
                for j in 0..128 {
                    self.hn[j] *= self.so[j];
                }
                std::mem::swap(&mut self.h, &mut self.hn);
                std::mem::swap(&mut self.c, &mut self.cn);

                let mut z = self.w.fb[0];
                for j in 0..128 {
                    let a = if self.h[j] > 0.0 { self.h[j] } else { 0.0 };
                    z += self.w.fw[j] * a;
                }
                probs.push(sigmoid(z));
            }
        }
        probs
    }
}

/// 概率激活。用 [`transcendental`] 的厂商无关实现而非 `f32::exp`：
/// 硬件 `exp` 跨厂商差 1–2 ULP，会被 LSTM 递归指数放大（见 transcendental 模块文档）。
#[inline]
fn sigmoid(x: f32) -> f32 {
    transcendental::sigmoid(x)
}

// ---------- API 对齐层（对应原版 silero_vad.utils_vad 的顶层函数） ----------

/// 一步式：整段音频 → 语音段时间戳（样本对），等价原版
/// `get_speech_timestamps(audio, model, ...)`（默认参数组合见 [`TsParams`]）。
/// 内部走 [`SileroVad::stream`] 批量单线程路径，与逐帧 `frame()` 逐位一致。
pub fn get_speech_timestamps(
    vad: &mut SileroVad,
    audio: &[f32],
    params: &timestamps::TsParams,
) -> Vec<(i64, i64)> {
    let cfg = vad.cfg();
    let probs = vad.stream(audio);
    timestamps::speech_timestamps_from_probs(
        &probs,
        cfg.sr as i64,
        cfg.frame as i64,
        Some(audio.len() as i64),
        params,
    )
}

/// 样本 → 秒（等价原版 `return_seconds=True` 的 `round(x / sr, time_resolution)`；
/// Python round 是 ties-even，与 f64::round（half-away）不同，用 round_ties_even 对齐）。
pub fn to_seconds(x: i64, sr: i64, time_resolution: u32) -> f64 {
    let p = 10f64.powi(time_resolution as i32);
    let v = x as f64 / sr as f64 * p;
    v.round_ties_even() / p
}

/// 等价原版 `collect_chunks(tss, wav)`：按时间戳（样本对）拼接语音段。
pub fn collect_chunks(tss: &[(i64, i64)], audio: &[f32]) -> Vec<f32> {
    let mut out = Vec::new();
    for (s, e) in tss {
        let s = (*s as usize).min(audio.len());
        let e = (*e as usize).min(audio.len());
        if e > s {
            out.extend_from_slice(&audio[s..e]);
        }
    }
    out
}

#[cfg(test)]
mod stream_parity_tests {
    use super::*;

    #[test]
    fn stream_matches_frame_loop_bit_exact() {
        // 含非整批（137 帧）且末帧非 512 对齐的合成信号
        let n_samples = 137 * 512 - 173;
        let audio: Vec<f32> = (0..n_samples)
            .map(|i| {
                let t = i as f32 / 16000.0;
                0.25 * (2.0 * std::f32::consts::PI * 220.0 * t).sin()
                    + 0.15 * (2.0 * std::f32::consts::PI * 880.0 * t).cos()
            })
            .collect();
        let mut vad = SileroVad::new(Weights::embedded_16k().unwrap(), CFG_16K).unwrap();
        let batched = vad.stream(&audio);

        vad.reset();
        let n_frames = audio.len().div_ceil(512);
        let mut buf = vec![0.0f32; 512];
        let mut per_frame = Vec::with_capacity(n_frames);
        for f in 0..n_frames {
            let s = f * 512;
            let e = (s + 512).min(audio.len());
            buf[..e - s].copy_from_slice(&audio[s..e]);
            buf[e - s..].fill(0.0);
            per_frame.push(vad.frame(&buf));
        }
        assert_eq!(batched.len(), per_frame.len());
        for (i, (a, b)) in batched.iter().zip(&per_frame).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "frame {i}: stream={a} ({:08x}) != frame={b} ({:08x})",
                a.to_bits(),
                b.to_bits()
            );
        }
    }
}
