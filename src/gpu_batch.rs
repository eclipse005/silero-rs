//! 批量 GPU 路径（Vulkan/Metal/DX12/WebGPU）：硬件通用、单一 pipeline 集合。
//!
//! - 批大小经 16B uniform `u_params.x` 传入，pipeline 只在 `new` 编译一次。
//! - conv1..conv4 / gates_in 用 32x32x16 共享内存分块 GEMM（保持 bit-exact K 序）。
//! - LSTM 单 dispatch / 128 线程 / 每帧 1 barrier（h 双缓冲、c 与 bhh 常驻寄存器）。
//! - 每批 8 个 dispatch / 1 次 submit / 1 次 map(t*4B)。

use crate::Weights;
use std::sync::mpsc;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

const WGSL_TEMPLATE: &str = include_str!("gpu_batch.wgsl");
/// 厂商无关超越函数层，见 `wgsl_math.wgsl` 头注。
const WGSL_MATH: &str = include_str!("wgsl_math.wgsl");
pub const MAX_T: usize = 512;

// W 区域（f32 元素偏移/长度）；末尾 384 f32 是 RFFT-256 预计算旋转因子。
const W_SIZES: [u64; 14] = [
    258 * 256,     // 0 basis
    3 * 132 * 128, // 1 c1w [k][ic=132][co=128]
    128,           // 2 c1b
    3 * 128 * 64,  // 3 c2w [k][ic=128][co=64]
    64,            // 4 c2b
    128 * 64,      // 5 c3w [128][64]
    64,            // 6 c3b
    64 * 128,      // 7 c4w [64][128]
    128,           // 8 c4b
    512 * 128,     // 9 wih [k=128][j*4+g]
    512,           // 10 bih [j*4+g]
    128,           // 11 fw
    1,             // 12 fb
    384,           // 13 rfft twiddles
];

const OFF_NAMES: [&str; 13] = [
    "OFF_C1W",
    "OFF_C1B",
    "OFF_C2W",
    "OFF_C2B",
    "OFF_C3W",
    "OFF_C3B",
    "OFF_C4W",
    "OFF_C4B",
    "OFF_WIH",
    "OFF_BIH",
    "OFF_FW",
    "OFF_FB",
    "OFF_RFFT_TW",
];
const OFF_IDX: [usize; 13] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13];

// 0=x 1=W 2=mag 3=e1 4=e2 5=e3 6=e4 7=h 8=c 9=h_all
// 10=prob 11=w_whh_v4 12=gin_v4 13=b_bhh_v4
const BUF_X: usize = 0;
const BUF_W: usize = 1;
const BUF_MAG: usize = 2;
const BUF_E1: usize = 3;
const BUF_E2: usize = 4;
const BUF_E3: usize = 5;
const BUF_E4: usize = 6;
const BUF_H_IN: usize = 7;
const BUF_C_IN: usize = 8;
const BUF_H_ALL: usize = 9;
const BUF_PROB: usize = 10;
const BUF_WHH_V4: usize = 11;
const BUF_GIN_V4: usize = 12;
const BUF_BHH_V4: usize = 13;

const PARAMS_BINDING: u32 = 0;
const UNUSED_BUF: usize = usize::MAX;
/// (binding, buffer index, read_only)
type BindSpec = (u32, usize, bool);

fn w_offsets() -> Vec<u64> {
    let mut offs = Vec::with_capacity(W_SIZES.len());
    let mut acc = 0u64;
    for &n in &W_SIZES {
        offs.push(acc);
        acc += n;
    }
    offs
}

/// GEMM 绑定：0=u_params, 1=A, 2=B(W), 3=bias(W), 4=out。
fn gemm_binds(a: usize, bias: usize, out: usize) -> Vec<BindSpec> {
    vec![
        (PARAMS_BINDING, UNUSED_BUF, true),
        (1, a, true),
        (2, BUF_W, true),
        (3, bias, true),
        (4, out, false),
    ]
}

fn stft_binds() -> Vec<BindSpec> {
    vec![
        (PARAMS_BINDING, UNUSED_BUF, true),
        (1, BUF_X, true),
        (2, BUF_W, true),
        (4, BUF_MAG, false),
    ]
}

fn lstm_binds() -> Vec<BindSpec> {
    vec![
        (PARAMS_BINDING, UNUSED_BUF, true),
        (5, BUF_GIN_V4, true),
        (6, BUF_WHH_V4, true),
        (7, BUF_BHH_V4, true),
        (8, BUF_H_IN, false),
        (9, BUF_C_IN, false),
        (12, BUF_H_ALL, false),
    ]
}

/// GEMM 输出缓冲：`gates_in` 写 gin[f32]，LSTM 按 `vec4<f32>` 读同一 buffer。
/// 双缓冲避免尾批写 gin 与上一批 LSTM 读 gin 竞争。
fn gin_binds() -> Vec<BindSpec> {
    vec![
        (PARAMS_BINDING, UNUSED_BUF, true),
        (1, BUF_E4, true),
        (2, BUF_W, true),
        (3, BUF_W, true),
        (4, BUF_GIN_V4, false),
    ]
}

fn prob_binds() -> Vec<BindSpec> {
    vec![
        (PARAMS_BINDING, UNUSED_BUF, true),
        (13, BUF_H_ALL, true),
        (14, BUF_W, true),
        (16, BUF_PROB, false),
    ]
}

/// pipeline 索引常量（单套 pipeline，编译一次）。
const P_STFT_RFFT: usize = 0;
const P_CONV1: usize = 1;
const P_CONV2: usize = 2;
const P_CONV3: usize = 3;
const P_CONV4: usize = 4;
const P_GATES: usize = 5;
const P_LSTM: usize = 6;
const P_PROB: usize = 7;
const P_STFT_FALLBACK: usize = 8;
const PIPELINE_COUNT: usize = 9;

/// GEMM dispatch 网格：x=帧 tile(BM=32)，y=输出通道 tile(BN=32)，z=k/p 专用维。
fn gemm_grid(pi: usize, frames: u32) -> (u32, u32, u32) {
    match pi {
        P_CONV1 => (frames.div_ceil(32), 4, 4), // co=128 → 4 tiles, p4=4
        P_CONV2 => (frames.div_ceil(32), 2, 2), // co=64 → 2 tiles, p2=2
        P_CONV3 => (frames.div_ceil(32), 2, 1), // co=64
        P_CONV4 => (frames.div_ceil(32), 4, 1), // co=128
        P_GATES => (frames.div_ceil(32), 16, 1), // 512 gate 行 → 16 tiles
        _ => unreachable!(),
    }
}

pub struct GpuBatch {
    device: wgpu::Device,
    queue: wgpu::Queue,
    buffers: Vec<wgpu::Buffer>,
    /// x 与 u_params 双缓冲：slot = flip，slot^1 是上一批 inflight。
    x_alt: wgpu::Buffer,
    _gin_alt: wgpu::Buffer,
    params: [wgpu::Buffer; 2],
    staging: [wgpu::Buffer; 2],
    pipelines: Vec<wgpu::ComputePipeline>,
    /// [pipeline] → [slot 0 / slot 1] 两套 bind group。
    bgs: Vec<[wgpu::BindGroup; 2]>,
    /// 一层深流水线：已提交未读回的批。
    inflight: Option<Inflight>,
    flip: usize,
    /// 调试计时（TIMESTAMP_QUERY 按适配器能力可选启用）。
    ts: Option<TimestampResources>,
    /// STFT 基是否匹配解析加窗 DFT：true 走共享内存 RFFT-256，false 回退暴力 DFT。
    use_rfft: bool,
}

struct TimestampResources {
    query: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    map: wgpu::Buffer,
}

struct Inflight {
    slot: usize,
    bytes: u64,
}

impl GpuBatch {
    pub fn new(w: &Weights) -> Self {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: crate::gpu::backend_from_env(),
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter = crate::gpu::pick_adapter(&instance);
        crate::gpu::maybe_log_adapter(&adapter);
        let has_ts = adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let required_features = if has_ts {
            wgpu::Features::TIMESTAMP_QUERY
        } else {
            wgpu::Features::empty()
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("silero-batch"),
            required_features,
            required_limits: wgpu::Limits::default(),
            memory_hints: Default::default(),
            ..Default::default()
        }))
        .expect("request_device failed");

        use wgpu::util::DeviceExt;

        // ---- host 权重重排（纯重排 + 零填充，点积累加序不变） ----
        let c1w = pack_c1w(&w.c1w);
        let c2w = pack_c2w(&w.c2w);
        let c3w = pack_c3w(&w.c3w);
        let c4w = pack_c4w(&w.c4w);
        let wih4 = pack_wih(&w.wih);
        let whh4 = pack_whh(&w.whh);
        let bhh4 = pack_bhh(&w.bhh);
        let bih4 = pack_bhh(&w.bih);

        let use_rfft = crate::rfft::detect_dft_window(&w.basis, 256).is_some();
        let (st_re, st_im, un_re, un_im) = crate::rfft::precompute_twiddles(256);
        let mut rfft_tw = Vec::with_capacity(384);
        rfft_tw.extend_from_slice(&st_re);
        rfft_tw.extend_from_slice(&st_im);
        rfft_tw.extend_from_slice(&un_re);
        rfft_tw.extend_from_slice(&un_im);
        let w_all: Vec<f32> = [
            &w.basis, &c1w, &w.c1b, &c2w, &w.c2b, &c3w, &w.c3b, &c4w, &w.c4b, &wih4, &bih4, &w.fw,
            &w.fb, &rfft_tw,
        ]
        .into_iter()
        .flatten()
        .copied()
        .collect();
        assert_eq!(w_all.len() as u64, W_SIZES.iter().sum::<u64>());

        let t = MAX_T as u64;
        let st = wgpu::BufferUsages::STORAGE;
        let st_dbg = st | wgpu::BufferUsages::COPY_SRC;
        let create = |label: &'static str, size: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let buffers: Vec<wgpu::Buffer> = vec![
            create("x", t * 640 * 4, st | wgpu::BufferUsages::COPY_DST),
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("W"),
                contents: bytemuck_f32(&w_all),
                usage: st,
            }),
            create("mag", t * 528 * 4, st_dbg),
            create("e1", t * 512 * 4, st_dbg),
            create("e2", t * 128 * 4, st_dbg),
            create("e3", t * 64 * 4, st_dbg),
            create("e4", t * 128 * 4, st_dbg),
            create("h", 128 * 4, st | wgpu::BufferUsages::COPY_DST),
            create("c", 128 * 4, st | wgpu::BufferUsages::COPY_DST),
            create("h_all", t * 128 * 4, st_dbg),
            create("prob", t * 4, st | wgpu::BufferUsages::COPY_SRC),
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("w_whh_v4"),
                contents: bytemuck_f32(&whh4),
                usage: st,
            }),
            create(
                "gin_v4",
                t * 128 * 16,
                st_dbg | wgpu::BufferUsages::COPY_DST,
            ),
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("b_bhh_v4"),
                contents: bytemuck_f32(&bhh4),
                usage: st,
            }),
        ];

        let staging: [wgpu::Buffer; 2] = [0, 1].map(|_| {
            create(
                "staging",
                t * 4,
                wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            )
        });
        let x_alt = create("x_alt", t * 640 * 4, st | wgpu::BufferUsages::COPY_DST);
        let gin_alt = create("gin_alt", t * 128 * 16, st_dbg);
        let params: [wgpu::Buffer; 2] = [0, 1].map(|_| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("params"),
                contents: &[MAX_T as u32, 0, 0, 0]
                    .into_iter()
                    .flat_map(u32::to_le_bytes)
                    .collect::<Vec<_>>(),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
        });

        // ---- shader + pipelines（编译一次） ----
        let offs = w_offsets();
        let mut src = format!("{}\n{}", WGSL_MATH, WGSL_TEMPLATE);
        for (name, &idx) in OFF_NAMES.iter().zip(OFF_IDX.iter()) {
            src = src.replace(&format!("{{{}}}", name), &(offs[idx] as u32).to_string());
        }
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gpu_batch"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });

        let make_bgl = |spec: &[BindSpec]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: None,
                entries: &spec
                    .iter()
                    .map(|(b, _, ro)| wgpu::BindGroupLayoutEntry {
                        binding: *b,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: if *b == PARAMS_BINDING {
                            wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Uniform,
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            }
                        } else {
                            wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Storage { read_only: *ro },
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            }
                        },
                        count: None,
                    })
                    .collect::<Vec<_>>(),
            })
        };

        let specs: Vec<(String, Vec<BindSpec>)> = vec![
            ("main_stft_rfft".into(), stft_binds()),
            ("main_conv1".into(), gemm_binds(BUF_MAG, BUF_W, BUF_E1)),
            ("main_conv2".into(), gemm_binds(BUF_E1, BUF_W, BUF_E2)),
            ("main_conv3".into(), gemm_binds(BUF_E2, BUF_W, BUF_E3)),
            ("main_conv4".into(), gemm_binds(BUF_E3, BUF_W, BUF_E4)),
            ("main_gates_in".into(), gin_binds()),
            ("main_lstm".into(), lstm_binds()),
            ("main_prob".into(), prob_binds()),
            ("main_stft".into(), stft_binds()),
        ];
        assert_eq!(specs.len(), PIPELINE_COUNT);

        let mut pipelines = Vec::with_capacity(specs.len());
        for (ep, spec) in &specs {
            let bgl = make_bgl(spec);
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(ep),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
            pipelines.push(
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(ep),
                    layout: Some(&pl),
                    module: &shader,
                    entry_point: Some(ep),
                    compilation_options: Default::default(),
                    cache: None,
                }),
            );
        }

        // bind groups：GEMM/STFT 按 slot（x / x_alt + params）两套；lstm/prob 固定。
        let make_entries = |spec: &[BindSpec], slot: usize| {
            spec.iter()
                .map(|(b, kind, _)| {
                    let buf = if *kind == UNUSED_BUF {
                        &params[slot]
                    } else if *kind == BUF_GIN_V4 && slot == 1 {
                        &gin_alt
                    } else if *kind == BUF_X && slot == 1 {
                        &x_alt
                    } else {
                        &buffers[*kind]
                    };
                    wgpu::BindGroupEntry {
                        binding: *b,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: buf,
                            offset: 0,
                            size: None,
                        }),
                    }
                })
                .collect::<Vec<_>>()
        };
        let mut bgs: Vec<[wgpu::BindGroup; 2]> = Vec::with_capacity(specs.len());
        for (_, spec) in specs.iter().enumerate() {
            let bgl = make_bgl(&spec.1);
            bgs.push([0, 1].map(|slot| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &bgl,
                    entries: &make_entries(&spec.1, slot),
                })
            }));
        }

        let ts = if has_ts {
            Some(TimestampResources {
                query: device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("ts"),
                    ty: wgpu::QueryType::Timestamp,
                    count: 18,
                }),
                resolve: create(
                    "ts_resolve",
                    18 * 8,
                    wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                ),
                map: create(
                    "ts_map",
                    18 * 8,
                    wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                ),
            })
        } else {
            None
        };

        Self {
            device,
            queue,
            buffers,
            x_alt,
            _gin_alt: gin_alt,
            params,
            staging,
            pipelines,
            bgs,
            inflight: None,
            flip: 0,
            ts,
            use_rfft,
        }
    }

    /// 处理一批 t 帧（x_all: t*640 f32）。返回上一批的 1 f32/帧 概率。
    pub fn frame_batch(&mut self, x_all: &[f32], t: usize) -> Option<Vec<f32>> {
        assert!(t >= 1 && t <= MAX_T);
        assert_eq!(x_all.len(), t * 640);
        // 1) 注册上一批读回（fence 截止本批提交之前）
        let pending = self.inflight.take().map(|p| {
            let done = Arc::new(AtomicBool::new(false));
            let flag = done.clone();
            self.staging[p.slot]
                .slice(..p.bytes)
                .map_async(wgpu::MapMode::Read, move |r| {
                    r.expect("map failed");
                    flag.store(true, Ordering::SeqCst);
                });
            (p, done)
        });
        let slot = self.flip;
        // 2) 上传 x + 参数（双缓冲，slot^1 的 inflight 不受影响）
        upload_le(
            &self.queue,
            if slot == 0 {
                &self.buffers[BUF_X]
            } else {
                &self.x_alt
            },
            x_all,
        );
        self.queue
            .write_buffer(&self.params[slot], 0, &(t as u32).to_le_bytes());

        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("batch"),
            });
        self.encode(&mut enc, slot, t, None);
        let copy_bytes = (t as u64) * 4;
        enc.copy_buffer_to_buffer(
            &self.buffers[BUF_PROB],
            0,
            &self.staging[slot],
            0,
            copy_bytes,
        );
        self.queue.submit(Some(enc.finish()));
        self.inflight = Some(Inflight {
            slot,
            bytes: copy_bytes,
        });
        self.flip ^= 1;

        pending.map(|(p, done)| self.finish_read(p.slot, p.bytes, done))
    }

    /// 编码一批的 8 个 dispatch；`ts` 为 Some 时每个 pass 记录时间戳。
    fn encode(
        &self,
        enc: &mut wgpu::CommandEncoder,
        slot: usize,
        t: usize,
        mut ts: Option<(
            &TimestampResources,
            &mut u32,
            &mut Vec<(&'static str, u32, u32)>,
        )>,
    ) {
        let tt = t as u32;
        let stages: [(&'static str, usize); 8] = [
            (
                "stft",
                if self.use_rfft {
                    P_STFT_RFFT
                } else {
                    P_STFT_FALLBACK
                },
            ),
            ("conv1", P_CONV1),
            ("conv2", P_CONV2),
            ("conv3", P_CONV3),
            ("conv4", P_CONV4),
            ("gates_in", P_GATES),
            ("lstm", P_LSTM),
            ("prob", P_PROB),
        ];
        let dispatch = |pass: &mut wgpu::ComputePass<'_>, pi: usize| {
            pass.set_pipeline(&self.pipelines[pi]);
            pass.set_bind_group(0, &self.bgs[pi][slot], &[]);
            if pi == P_LSTM {
                pass.dispatch_workgroups(1, 1, 1);
            } else if pi == P_PROB {
                pass.dispatch_workgroups(tt.div_ceil(64), 1, 1);
            } else if pi == P_STFT_RFFT {
                pass.dispatch_workgroups(tt * 4, 1, 1);
            } else if pi == P_STFT_FALLBACK {
                let n = tt * 516;
                let nx = n.div_ceil(64).min(65535);
                pass.dispatch_workgroups(nx, n.div_ceil(64).div_ceil(nx), 1);
            } else {
                let (gx, gy, gz) = gemm_grid(pi, tt);
                pass.dispatch_workgroups(gx, gy, gz);
            }
        };
        if ts.is_none() {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("batch"),
                timestamp_writes: None,
            });
            for &(_, pi) in &stages {
                dispatch(&mut pass, pi);
            }
            return;
        }
        for (name, pi) in stages {
            let desc = wgpu::ComputePassDescriptor {
                label: Some(name),
                timestamp_writes: ts
                    .as_ref()
                    .map(|(tr, i, _)| wgpu::ComputePassTimestampWrites {
                        query_set: &tr.query,
                        beginning_of_pass_write_index: Some(**i),
                        end_of_pass_write_index: Some(**i + 1),
                    }),
            };
            let mut pass = enc.begin_compute_pass(&desc);
            dispatch(&mut pass, pi);
            drop(pass);
            if let Some((_, i, marks)) = ts.as_mut() {
                marks.push((name, **i, **i + 1));
                **i += 2;
            }
        }
    }

    /// 读回最后一批的概率（流水线收尾）。
    pub fn flush(&mut self) -> Option<Vec<f32>> {
        let p = self.inflight.take()?;
        let done = Arc::new(AtomicBool::new(false));
        let flag = done.clone();
        self.staging[p.slot]
            .slice(..p.bytes)
            .map_async(wgpu::MapMode::Read, move |r| {
                r.expect("map failed");
                flag.store(true, Ordering::SeqCst);
            });
        Some(self.finish_read(p.slot, p.bytes, done))
    }

    /// 一步式：整段 16k 音频 → 逐帧概率。
    pub fn stream(&mut self, audio: &[f32]) -> Vec<f32> {
        self.reset();
        const FRAME: usize = 512;
        const CTX: usize = 64;
        const PAD: usize = 64;
        let row = CTX + FRAME + PAD;
        let n_frames = audio.len().div_ceil(FRAME);
        let mut ctx = vec![0.0f32; CTX];
        let mut x_all = vec![0.0f32; MAX_T * row];
        let mut frame_buf = vec![0.0f32; FRAME];
        let mut probs = Vec::with_capacity(n_frames);
        for batch_start in (0..n_frames).step_by(MAX_T) {
            let t = MAX_T.min(n_frames - batch_start);
            for f in 0..t {
                let fi = batch_start + f;
                let s = fi * FRAME;
                let e = (s + FRAME).min(audio.len());
                frame_buf[..e - s].copy_from_slice(&audio[s..e]);
                frame_buf[e - s..].fill(0.0);
                let base = f * row;
                x_all[base..base + CTX].copy_from_slice(&ctx);
                x_all[base + CTX..base + CTX + FRAME].copy_from_slice(&frame_buf);
                for i in 0..PAD {
                    x_all[base + CTX + FRAME + i] = x_all[base + CTX + FRAME - 2 - i];
                }
                ctx.copy_from_slice(&frame_buf[FRAME - CTX..]);
            }
            probs.extend(self.frame_batch(&x_all[..t * row], t).unwrap_or_default());
        }
        if let Some(p) = self.flush() {
            probs.extend(p);
        }
        probs
    }

    fn finish_read(&self, slot: usize, copy_bytes: u64, done: Arc<AtomicBool>) -> Vec<f32> {
        while !done.load(Ordering::SeqCst) {
            let _ = self.device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            });
        }
        let view = self.staging[slot]
            .slice(..copy_bytes)
            .get_mapped_range()
            .expect("map view");
        let probs: Vec<f32> = view
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        drop(view);
        self.staging[slot].unmap();
        probs
    }

    /// 调试：GPU 时间戳逐 kernel 计时（跑一个满 MAX_T=512 批，x 全填同一行）。
    /// 返回 (阶段名, 毫秒)，使用 `queue.get_timestamp_period()` 按适配器真实周期换算。
    pub fn debug_timing(&mut self, x_row: &[f32]) -> Vec<(String, f64)> {
        let Some(ts) = self.ts.as_ref() else {
            return Vec::new();
        };
        let t = MAX_T;
        let mut x_all = vec![0.0f32; t * 640];
        for r in 0..t {
            x_all[r * 640..(r + 1) * 640].copy_from_slice(x_row);
        }
        upload_le(&self.queue, &self.buffers[BUF_X], &x_all);
        self.queue
            .write_buffer(&self.params[0], 0, &(t as u32).to_le_bytes());

        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("ts") });
        let mut ts_i = 0u32;
        let mut marks: Vec<(&'static str, u32, u32)> = Vec::new();
        self.encode(&mut enc, 0, t, Some((ts, &mut ts_i, &mut marks)));
        enc.resolve_query_set(&ts.query, 0..ts_i, &ts.resolve, 0);
        enc.copy_buffer_to_buffer(&ts.resolve, 0, &ts.map, 0, ts_i as u64 * 8);
        self.queue.submit(Some(enc.finish()));

        let done = Arc::new(AtomicBool::new(false));
        let flag = done.clone();
        ts.map
            .slice(..ts_i as u64 * 8)
            .map_async(wgpu::MapMode::Read, move |r| {
                r.expect("map failed");
                flag.store(true, Ordering::SeqCst);
            });
        while !done.load(Ordering::SeqCst) {
            let _ = self.device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            });
        }
        let view = ts
            .map
            .slice(..ts_i as u64 * 8)
            .get_mapped_range()
            .expect("map view");
        let raw: Vec<u64> = view
            .chunks_exact(8)
            .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        drop(view);
        ts.map.unmap();
        let period_ns = self.queue.get_timestamp_period() as f64;
        marks
            .iter()
            .map(|(name, b, e)| {
                (
                    (*name).to_string(),
                    raw[*e as usize].saturating_sub(raw[*b as usize]) as f64 * period_ns / 1e6,
                )
            })
            .collect()
    }

    /// 调试：单帧逐 kernel dispatch + 立即读回，定位不写入的 kernel。
    pub fn debug_intermediates(&mut self, x_row: &[f32]) -> Vec<(String, Vec<f32>)> {
        upload_le(&self.queue, &self.buffers[BUF_X], x_row);
        self.queue
            .write_buffer(&self.params[0], 0, &1u32.to_le_bytes());
        let stages: [(&str, usize, usize, usize); 6] = [
            (
                "stft",
                if self.use_rfft {
                    P_STFT_RFFT
                } else {
                    P_STFT_FALLBACK
                },
                BUF_MAG,
                8,
            ),
            ("conv1", P_CONV1, BUF_E1, 512),
            ("conv2", P_CONV2, BUF_E2, 8),
            ("conv3", P_CONV3, BUF_E3, 8),
            ("conv4", P_CONV4, BUF_E4, 8),
            ("gates_in", P_GATES, BUF_GIN_V4, 32),
        ];
        let mut out = Vec::new();
        for (name, pi, bi, rn) in stages {
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("dbg") });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("dbg"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipelines[pi]);
                pass.set_bind_group(0, &self.bgs[pi][0], &[]);
                if pi == P_STFT_RFFT {
                    pass.dispatch_workgroups(4, 1, 1);
                } else if pi == P_STFT_FALLBACK {
                    pass.dispatch_workgroups(9, 1, 1);
                } else {
                    let (gx, gy, gz) = gemm_grid(pi, 1);
                    pass.dispatch_workgroups(gx, gy, gz);
                }
            }
            let dbg = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("dbg"),
                size: (rn * 4) as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            enc.copy_buffer_to_buffer(&self.buffers[bi], 0, &dbg, 0, (rn * 4) as u64);
            self.queue.submit(Some(enc.finish()));
            let (tx, rx) = mpsc::channel();
            dbg.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                tx.send(r).unwrap();
            });
            loop {
                match rx.try_recv() {
                    Ok(r) => {
                        r.expect("map failed");
                        break;
                    }
                    Err(_) => {
                        let _ = self.device.poll(wgpu::PollType::Wait {
                            submission_index: None,
                            timeout: None,
                        });
                    }
                }
            }
            let view = dbg.slice(..).get_mapped_range().expect("map view");
            let vals: Vec<f32> = view
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            drop(view);
            dbg.unmap();
            dbg.destroy();
            out.push((name.to_string(), vals));
        }
        out
    }

    pub fn reset(&mut self) {
        self.inflight = None;
        self.queue
            .write_buffer(&self.buffers[BUF_H_IN], 0, &[0u8; 512]);
        self.queue
            .write_buffer(&self.buffers[BUF_C_IN], 0, &[0u8; 512]);
    }
}

// ---------- helpers ----------

fn upload_le(queue: &wgpu::Queue, buf: &wgpu::Buffer, data: &[f32]) {
    #[cfg(target_endian = "little")]
    queue.write_buffer(buf, 0, bytemuck_f32(data));
    #[cfg(not(target_endian = "little"))]
    {
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        queue.write_buffer(buf, 0, &bytes);
    }
}

fn bytemuck_f32(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

// 权重打包 --------

fn pack_c1w(w: &[f32]) -> Vec<f32> {
    // w[co][ic=129][k=3] → out[k][ic=132][co=128]，ic=129..131 全零
    let mut out = vec![0.0f32; 3 * 132 * 128];
    for co in 0..128 {
        for ic in 0..129 {
            for k in 0..3 {
                out[k * 132 * 128 + ic * 128 + co] = w[co * 129 * 3 + ic * 3 + k];
            }
        }
    }
    out
}

fn pack_c2w(w: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; 3 * 128 * 64];
    for co in 0..64 {
        for ic in 0..128 {
            for k in 0..3 {
                out[k * 128 * 64 + ic * 64 + co] = w[co * 128 * 3 + ic * 3 + k];
            }
        }
    }
    out
}

fn pack_c3w(w: &[f32]) -> Vec<f32> {
    // conv3 只用 k=1 (e2[0]) 与 k=2 (e2[1]) → 拼成 [ic=128][co=64]
    let mut out = vec![0.0f32; 128 * 64];
    for co in 0..64 {
        for ic in 0..64 {
            out[ic * 64 + co] = w[co * 64 * 3 + ic * 3 + 1];
            out[(64 + ic) * 64 + co] = w[co * 64 * 3 + ic * 3 + 2];
        }
    }
    out
}

fn pack_c4w(w: &[f32]) -> Vec<f32> {
    // conv4 只用 k=1 (e3[0]) → [ic=64][co=128]
    let mut out = vec![0.0f32; 64 * 128];
    for co in 0..128 {
        for ic in 0..64 {
            out[ic * 128 + co] = w[co * 64 * 3 + ic * 3 + 1];
        }
    }
    out
}

fn pack_wih(wih: &[f32]) -> Vec<f32> {
    // wih[(g*128+j)*128+k] → out[k*512 + j*4 + g]，匹配 LSTM 的 vec4(i,f,g,o)
    let mut out = vec![0.0f32; 128 * 512];
    for k in 0..128 {
        for j in 0..128 {
            for g in 0..4 {
                out[k * 512 + j * 4 + g] = wih[(g * 128 + j) * 128 + k];
            }
        }
    }
    out
}

fn pack_whh(w: &[f32]) -> Vec<f32> {
    // whh[r][k] → [k][j] of vec4(i,f,g,o)
    let mut out = vec![0.0f32; 128 * 128 * 4];
    for k in 0..128 {
        for j in 0..128 {
            for g in 0..4 {
                out[(k * 128 + j) * 4 + g] = w[(g * 128 + j) * 128 + k];
            }
        }
    }
    out
}

fn pack_bhh(w: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; 128 * 4];
    for j in 0..128 {
        for g in 0..4 {
            out[j * 4 + g] = w[g * 128 + j];
        }
    }
    out
}
