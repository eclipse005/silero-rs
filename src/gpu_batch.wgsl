// Silero VAD 16k 批量 GPU kernels（硬件通用，单一 pipeline 集合）。
//
// 批大小不再是 shader 常量：`u_params.x = batch_t`（16B uniform，双缓冲）。
// 所有 kernel 只使用 <=128 线程/workgroup、<=4.2KB 共享内存，兼容 WebGPU 默认 limits。
//
// 数值契约：每个点积的 k/ic 累加序保持升序；conv1 的 ic 补零 129..132 只增加
// 0*0 项（不改变 f32 累加值）；LSTM 8 路展开链归属与合并序不变；超越函数全部
// 走 wgsl_math.wgsl（跨厂商固定算法）。

@group(0) @binding(0) var<uniform> u_params: vec4<u32>;

// ---- GEMM / STFT 通用绑定（每个 pipeline 用自己的 BGL 绑定不同 buffer） ----
@group(0) @binding(1) var<storage, read> b_a: array<f32>;       // A 输入 / STFT 的 x
@group(0) @binding(2) var<storage, read> b_b: array<f32>;       // B 权重 / STFT 的 W
@group(0) @binding(3) var<storage, read> b_bias: array<f32>;    // GEMM bias
@group(0) @binding(4) var<storage, read_write> b_out: array<f32>; // GEMM 输出 / STFT 的 mag

// ---- LSTM（vec4 门布局） ----
@group(0) @binding(5) var<storage, read> b_gin_v4: array<vec4<f32>>;   // [t][128] gates (i,f,g,o)
@group(0) @binding(6) var<storage, read> b_whh_v4: array<vec4<f32>>;   // [k=128][j=128] vec4
@group(0) @binding(7) var<storage, read> b_bhh_v4: array<vec4<f32>>;   // [j=128] vec4
@group(0) @binding(8) var<storage, read_write> b_h: array<f32>;
@group(0) @binding(9) var<storage, read_write> b_c: array<f32>;
@group(0) @binding(12) var<storage, read_write> b_h_all_w: array<f32>;

// ---- prob ----
@group(0) @binding(13) var<storage, read> b_h_all_r: array<f32>;
@group(0) @binding(14) var<storage, read> b_w_prob: array<f32>;
@group(0) @binding(16) var<storage, read_write> b_prob: array<f32>;

const OFF_C1W: u32 = {OFF_C1W}u;
const OFF_C1B: u32 = {OFF_C1B}u;
const OFF_C2W: u32 = {OFF_C2W}u;
const OFF_C2B: u32 = {OFF_C2B}u;
const OFF_C3W: u32 = {OFF_C3W}u;
const OFF_C3B: u32 = {OFF_C3B}u;
const OFF_C4W: u32 = {OFF_C4W}u;
const OFF_C4B: u32 = {OFF_C4B}u;
const OFF_WIH: u32 = {OFF_WIH}u;
const OFF_BIH: u32 = {OFF_BIH}u;
const OFF_FW: u32 = {OFF_FW}u;
const OFF_FB: u32 = {OFF_FB}u;
const OFF_RFFT_TW: u32 = {OFF_RFFT_TW}u;

// ---------- 共享内存分块 GEMM：BM=32, BN=32, BK=16 ----------
// 64 线程 (8x8)，每线程 4 帧 x 4 输出通道的寄存器子块。
// wg_a 行距 17（消除 bank conflict），wg_b 列距 32；合计 4.2KB。
var<workgroup> wg_a: array<f32, 32 * 17>;
var<workgroup> wg_b: array<f32, 16 * 32>;

fn init_acc(bias_base: u32, col0: u32, lx: u32) -> array<f32, 16> {
    var a: array<f32, 16>;
    for (var m = 0u; m < 4u; m = m + 1u) {
        for (var n = 0u; n < 4u; n = n + 1u) {
            a[m * 4u + n] = b_bias[bias_base + col0 + lx * 4u + n];
        }
    }
    return a;
}

// 一个 BK=16 的 K 块：合作加载到共享内存 → 按 kk 升序累加 → 释放共享内存。
// frame0/col0 为 tile 起点；a_frame_stride 是帧距，a_pos_offset 是帧内位置偏移，
// b_stride 是 B 的列距（B[k][ic][co]）。
fn gemm_kblock(
    kb: u32, frame0: u32, a_frame_stride: u32, a_pos_offset: u32,
    ic_limit: u32, col0: u32,
    b_base: u32, b_stride: u32,
    lx: u32, ly: u32,
    acc_in: array<f32, 16>,
) -> array<f32, 16> {
    // A tile: 32 rows x 16 K, wg_a row stride 17. 64 threads: each loads 8 elements.
    for (var q = 0u; q < 8u; q = q + 1u) {
        let idx = (ly * 8u + lx) + q * 64u;
        let r = idx / 16u;
        let kk = idx % 16u;
        let ic = kb * 16u + kk;
        let frame = frame0 + r;
        var v = 0.0;
        if (ic < ic_limit && frame < u_params.x) {
            v = b_a[frame * a_frame_stride + a_pos_offset + ic];
        }
        wg_a[r * 17u + kk] = v;
    }
    // B tile: 16 K x 32 cols (column-major store), 64 threads x 8 elements.
    for (var q = 0u; q < 8u; q = q + 1u) {
        let idx = (ly * 8u + lx) + q * 64u;
        let k = idx / 32u;
        let col = idx % 32u;
        let ic = kb * 16u + k;
        var v = 0.0;
        if (ic < ic_limit) {
            v = b_b[b_base + ic * b_stride + col0 + col];
        }
        wg_b[k * 32u + col] = v;
    }
    workgroupBarrier();
    var acc = acc_in;
    for (var kk = 0u; kk < 16u; kk = kk + 1u) {
        let a0 = wg_a[(ly * 4u) * 17u + kk];
        let a1 = wg_a[(ly * 4u + 1u) * 17u + kk];
        let a2 = wg_a[(ly * 4u + 2u) * 17u + kk];
        let a3 = wg_a[(ly * 4u + 3u) * 17u + kk];
        let b0 = wg_b[kk * 32u + lx * 4u];
        let b1 = wg_b[kk * 32u + lx * 4u + 1u];
        let b2 = wg_b[kk * 32u + lx * 4u + 2u];
        let b3 = wg_b[kk * 32u + lx * 4u + 3u];
        acc[0] = acc[0] + a0 * b0;
        acc[1] = acc[1] + a0 * b1;
        acc[2] = acc[2] + a0 * b2;
        acc[3] = acc[3] + a0 * b3;
        acc[4] = acc[4] + a1 * b0;
        acc[5] = acc[5] + a1 * b1;
        acc[6] = acc[6] + a1 * b2;
        acc[7] = acc[7] + a1 * b3;
        acc[8] = acc[8] + a2 * b0;
        acc[9] = acc[9] + a2 * b1;
        acc[10] = acc[10] + a2 * b2;
        acc[11] = acc[11] + a2 * b3;
        acc[12] = acc[12] + a3 * b0;
        acc[13] = acc[13] + a3 * b1;
        acc[14] = acc[14] + a3 * b2;
        acc[15] = acc[15] + a3 * b3;
    }
    workgroupBarrier();
    return acc;
}

fn store_relu(
    acc: array<f32, 16>, frame0: u32, col0: u32, lx: u32, ly: u32,
    out_frame_stride: u32, out_pos_offset: u32,
) {
    for (var m = 0u; m < 4u; m = m + 1u) {
        for (var n = 0u; n < 4u; n = n + 1u) {
            let frame = frame0 + ly * 4u + m;
            if (frame < u_params.x) {
                let co = col0 + lx * 4u + n;
                b_out[frame * out_frame_stride + out_pos_offset + co] = max(acc[m * 4u + n], 0.0);
            }
        }
    }
}

fn store_gates(acc: array<f32, 16>, frame0: u32, col0: u32, lx: u32, ly: u32) {
    for (var m = 0u; m < 4u; m = m + 1u) {
        for (var n = 0u; n < 4u; n = n + 1u) {
            let frame = frame0 + ly * 4u + m;
            if (frame < u_params.x) {
                let c = col0 + lx * 4u + n;
                b_out[frame * 512u + c] = acc[m * 4u + n];
            }
        }
    }
}

// ---------- STFT（RFFT-256 快路径） ----------
// mag 每行 132 f32（129 个频率 + 3 个零垫片），每帧 4 行 = 528 f32。
var<workgroup> fft_r: array<f32, 128>;
var<workgroup> fft_i: array<f32, 128>;

fn rev7(x: u32) -> u32 {
    return reverseBits(x) >> 25u;
}

@compute @workgroup_size(64)
fn main_stft_rfft(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let win_idx = wgid.x;
    if (win_idx >= u_params.x * 4u) { return; }
    let t = win_idx / 4u;
    let p = win_idx % 4u;
    let lid = lid_v.x;
    let w0 = t * 640u + p * 128u;

    let j0 = lid;
    let d0 = rev7(j0);
    fft_r[d0] = b_a[w0 + j0 * 2u] * b_b[j0 * 2u];
    fft_i[d0] = b_a[w0 + j0 * 2u + 1u] * b_b[j0 * 2u + 1u];
    let j1 = lid + 64u;
    let d1 = rev7(j1);
    fft_r[d1] = b_a[w0 + j1 * 2u] * b_b[j1 * 2u];
    fft_i[d1] = b_a[w0 + j1 * 2u + 1u] * b_b[j1 * 2u + 1u];
    workgroupBarrier();

    for (var s = 0u; s < 7u; s = s + 1u) {
        let half = 1u << s;
        let group = lid >> s;
        let pos = lid & (half - 1u);
        let ia = (group << (s + 1u)) + pos;
        let ib = ia + half;
        let ur = fft_r[ia]; let ui = fft_i[ia];
        let vr = fft_r[ib]; let vi = fft_i[ib];
        let wr = b_b[OFF_RFFT_TW + half + pos];
        let wi = b_b[OFF_RFFT_TW + 128u + half + pos];
        let tr = vr * wr - vi * wi;
        let ti = vr * wi + vi * wr;
        fft_r[ia] = ur + tr; fft_i[ia] = ui + ti;
        fft_r[ib] = ur - tr; fft_i[ib] = ui - ti;
        workgroupBarrier();
    }

    let out_base = t * 528u + p * 132u;
    if (lid == 0u) {
        let r0 = fft_r[0]; let i0 = fft_i[0];
        b_out[out_base] = abs(r0 + i0);
        b_out[out_base + 128u] = abs(r0 - i0);
        let rq = fft_r[64]; let iq = fft_i[64];
        b_out[out_base + 64u] = sqrt(rq * rq + iq * iq);
    } else {
        let k = lid;
        let nk = 128u - k;
        let ar = fft_r[k];  let ai = fft_i[k];
        let br = fft_r[nk]; let bi = fft_i[nk];
        let ev_r = 0.5 * (ar + br);
        let ev_i = 0.5 * (ai - bi);
        let od_r = 0.5 * (ai + bi);
        let od_i = -0.5 * (ar - br);
        let wr = b_b[OFF_RFFT_TW + 256u + k];
        let wi = b_b[OFF_RFFT_TW + 320u + k];
        let tr = wr * od_r - wi * od_i;
        let ti = wr * od_i + wi * od_r;
        let r1 = ev_r + tr; let i1 = ev_i + ti;
        let r2 = ev_r - tr; let i2 = ev_i - ti;
        b_out[out_base + k] = sqrt(r1 * r1 + i1 * i1);
        b_out[out_base + nk] = sqrt(r2 * r2 + i2 * i2);
    }
    if (lid < 3u) {
        b_out[out_base + 129u + lid] = 0.0;
    }
}

// ---------- STFT（通用回退：自定义非 DFT 基） ----------
@compute @workgroup_size(64)
fn main_stft(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let idx = gid.y * nw.x * 64u + gid.x;
    if (idx >= u_params.x * 516u) { return; }
    let t = idx / 516u;
    let r = idx % 516u;
    let f = r / 4u;
    let p = r % 4u;
    let w0 = t * 640u + p * 128u;
    var xn0 = b_a[w0]; var wrn0 = b_b[f * 256u]; var win0 = b_b[(129u + f) * 256u];
    var xn1 = b_a[w0 + 1u]; var wrn1 = b_b[f * 256u + 1u]; var win1 = b_b[(129u + f) * 256u + 1u];
    var xn2 = b_a[w0 + 2u]; var wrn2 = b_b[f * 256u + 2u]; var win2 = b_b[(129u + f) * 256u + 2u];
    var xn3 = b_a[w0 + 3u]; var wrn3 = b_b[f * 256u + 3u]; var win3 = b_b[(129u + f) * 256u + 3u];
    var re = 0.0;
    var im = 0.0;
    for (var k = 0u; k < 256u; k = k + 4u) {
        let g0 = min(k + 4u, 255u);
        let g1 = min(k + 5u, 255u);
        let g2 = min(k + 6u, 255u);
        let x4 = b_a[w0 + g0]; let w4 = b_b[f * 256u + g0]; let v4 = b_b[(129u + f) * 256u + g0];
        let x5 = b_a[w0 + g1]; let w5 = b_b[f * 256u + g1]; let v5 = b_b[(129u + f) * 256u + g1];
        let x6 = b_a[w0 + g2]; let w6 = b_b[f * 256u + g2]; let v6 = b_b[(129u + f) * 256u + g2];
        re = re + wrn0 * xn0; im = im + win0 * xn0;
        re = re + wrn1 * xn1; im = im + win1 * xn1;
        re = re + wrn2 * xn2; im = im + win2 * xn2;
        re = re + wrn3 * xn3; im = im + win3 * xn3;
        xn0 = x4; wrn0 = w4; win0 = v4;
        xn1 = x5; wrn1 = w5; win1 = v5;
        xn2 = x6; wrn2 = w6; win2 = v6;
        xn3 = b_a[w0 + min(k + 7u, 255u)];
        wrn3 = b_b[f * 256u + min(k + 7u, 255u)];
        win3 = b_b[(129u + f) * 256u + min(k + 7u, 255u)];
    }
    let out_base = t * 528u + p * 132u;
    b_out[out_base + f] = sqrt(re * re + im * im);
    if (f == 0u) {
        for (var z = 0u; z < 3u; z = z + 1u) {
            b_out[out_base + 129u + z] = 0.0;
        }
    }
}

// ---------- conv1: mag[t, 4, 132] → e1[t, 4, 128] ----------
// z = p4 (0..3)，每个 workgroup 的 k 范围统一，无分歧。
@compute @workgroup_size(8, 8, 1)
fn main_conv1(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let lx = lid_v.x; let ly = lid_v.y;
    var acc: array<f32, 16>;
    acc = init_acc(OFF_C1B, wgid.y * 32u, lx);
    for (var k = 0u; k < 3u; k = k + 1u) {
        let p = wgid.z + k;
        if (p >= 1u && p <= 4u) {
            // A 行 = frame*4 + (p-1)，帧距 528；B = c1w[k][ic][co]，列距 128
            for (var kb = 0u; kb < 9u; kb = kb + 1u) {
                acc = gemm_kblock(kb, wgid.x * 32u, 528u, (p - 1u) * 132u,
                            132u, wgid.y * 32u, OFF_C1W + k * 132u * 128u, 128u, lx, ly, acc);
            }
        }
    }
    store_relu(acc, wgid.x * 32u, wgid.y * 32u, lx, ly, 512u, wgid.z * 128u);
}

// ---------- conv2: e1[t, 4, 128] → e2[t, 2, 64]（stride 2） ----------
@compute @workgroup_size(8, 8, 1)
fn main_conv2(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let lx = lid_v.x; let ly = lid_v.y;
    var acc: array<f32, 16>;
    acc = init_acc(OFF_C2B, wgid.y * 32u, lx);
    for (var k = 0u; k < 3u; k = k + 1u) {
        let p = wgid.z * 2u + k;
        if (p >= 1u && p <= 4u) {
            for (var kb = 0u; kb < 8u; kb = kb + 1u) {
                acc = gemm_kblock(kb, wgid.x * 32u, 512u, (p - 1u) * 128u,
                            128u, wgid.y * 32u, OFF_C2W + k * 128u * 64u, 64u, lx, ly, acc);
            }
        }
    }
    store_relu(acc, wgid.x * 32u, wgid.y * 32u, lx, ly, 128u, wgid.z * 64u);
}

// ---------- conv3: e2[t, 128] → e3[t, 64]（k=0 死，prune） ----------
@compute @workgroup_size(8, 8, 1)
fn main_conv3(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let lx = lid_v.x; let ly = lid_v.y;
    var acc: array<f32, 16>;
    acc = init_acc(OFF_C3B, wgid.y * 32u, lx);
    for (var kb = 0u; kb < 8u; kb = kb + 1u) {
        acc = gemm_kblock(kb, wgid.x * 32u, 128u, 0u,
                    128u, wgid.y * 32u, OFF_C3W, 64u, lx, ly, acc);
    }
    store_relu(acc, wgid.x * 32u, wgid.y * 32u, lx, ly, 64u, 0u);
}

// ---------- conv4: e3[t, 64] → e4[t, 128]（仅 k=1 有效） ----------
@compute @workgroup_size(8, 8, 1)
fn main_conv4(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let lx = lid_v.x; let ly = lid_v.y;
    var acc: array<f32, 16>;
    acc = init_acc(OFF_C4B, wgid.y * 32u, lx);
    for (var kb = 0u; kb < 4u; kb = kb + 1u) {
        acc = gemm_kblock(kb, wgid.x * 32u, 64u, 0u,
                    64u, wgid.y * 32u, OFF_C4W, 128u, lx, ly, acc);
    }
    store_relu(acc, wgid.x * 32u, wgid.y * 32u, lx, ly, 128u, 0u);
}

// ---------- gates_in: Wih@e4 + bih → gin[t][128] of vec4(i,f,g,o) ----------
// 权重已按 [k][r=j*4+g] 打包，输出行距 512 f32 = 128 vec4（LSTM 直接按 vec4 读）。
@compute @workgroup_size(8, 8, 1)
fn main_gates_in(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let lx = lid_v.x; let ly = lid_v.y;
    var acc: array<f32, 16>;
    acc = init_acc(OFF_BIH, wgid.y * 32u, lx);
    for (var kb = 0u; kb < 8u; kb = kb + 1u) {
        acc = gemm_kblock(kb, wgid.x * 32u, 128u, 0u,
                    128u, wgid.y * 32u, OFF_WIH, 512u, lx, ly, acc);
    }
    store_gates(acc, wgid.x * 32u, wgid.y * 32u, lx, ly);
}

// ---------- LSTM：单 dispatch / 128 线程 / 每帧 1 barrier ----------
// cj 与 bhh4 常驻私有寄存器；wg_h 双缓冲（ping/pong）消除 WAR 冒险。
var<workgroup> wg_h: array<f32, 256>;

@compute @workgroup_size(128)
fn main_lstm(@builtin(local_invocation_id) lid_v: vec3<u32>) {
    let j = lid_v.x;
    let batch_t = u_params.x;
    var cj = b_c[j];
    let bhh4 = b_bhh_v4[j];
    wg_h[j] = b_h[j];
    workgroupBarrier();

    for (var d = 0u; d < batch_t; d = d + 1u) {
        let ping = (d & 1u) * 128u;
        let pong = ((d + 1u) & 1u) * 128u;
        var a0 = vec4<f32>(0.0);
        var a1 = vec4<f32>(0.0);
        var a2 = vec4<f32>(0.0);
        var a3 = vec4<f32>(0.0);
        var a4 = vec4<f32>(0.0);
        var a5 = vec4<f32>(0.0);
        var a6 = vec4<f32>(0.0);
        var a7 = vec4<f32>(0.0);
        for (var k = 0u; k < 128u; k = k + 8u) {
            a0 = a0 + vec4<f32>(wg_h[ping + k]) * b_whh_v4[(k) * 128u + j];
            a1 = a1 + vec4<f32>(wg_h[ping + k + 1u]) * b_whh_v4[(k + 1u) * 128u + j];
            a2 = a2 + vec4<f32>(wg_h[ping + k + 2u]) * b_whh_v4[(k + 2u) * 128u + j];
            a3 = a3 + vec4<f32>(wg_h[ping + k + 3u]) * b_whh_v4[(k + 3u) * 128u + j];
            a4 = a4 + vec4<f32>(wg_h[ping + k + 4u]) * b_whh_v4[(k + 4u) * 128u + j];
            a5 = a5 + vec4<f32>(wg_h[ping + k + 5u]) * b_whh_v4[(k + 5u) * 128u + j];
            a6 = a6 + vec4<f32>(wg_h[ping + k + 6u]) * b_whh_v4[(k + 6u) * 128u + j];
            a7 = a7 + vec4<f32>(wg_h[ping + k + 7u]) * b_whh_v4[(k + 7u) * 128u + j];
        }
        let gh = bhh4 + a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
        let g4 = b_gin_v4[d * 128u + j] + gh;
        let i = tf_sigmoid(g4.x);
        let f = tf_sigmoid(g4.y);
        let g = tf_tanh(g4.z);
        let o = tf_sigmoid(g4.w);
        cj = f * cj + i * g;
        let hn = o * tf_tanh(cj);
        wg_h[pong + j] = hn;
        b_h_all_w[d * 128u + j] = hn;
        workgroupBarrier();
    }
    b_h[j] = wg_h[(batch_t & 1u) * 128u + j];
    b_c[j] = cj;
}

// ---------- prob：每帧 1 线程，顺序 k 归约 + sigmoid（零 barrier） ----------
@compute @workgroup_size(64)
fn main_prob(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d = gid.x;
    if (d >= u_params.x) { return; }
    var z = b_w_prob[OFF_FB];
    for (var k = 0u; k < 128u; k = k + 1u) {
        z = z + b_w_prob[OFF_FW + k] * max(b_h_all_r[d * 128u + k], 0.0);
    }
    b_prob[d] = tf_sigmoid(z);
}
