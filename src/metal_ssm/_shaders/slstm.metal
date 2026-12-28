#include "common/traits.h"

// =============================================================================
// slstm.metal
//   xLSTM sLSTM cell (scalar memory, exponential gating, memory mixing inside
//   each head), forward and backward.  Beck et al., "xLSTM: Extended Long
//   Short-Term Memory" (arXiv:2405.04517).
//
// Per (batch b, head h), hidden units j in [0, D), with the previous hidden
// vector y_{t-1} of the head and gates g in (i, f, z, o):
//   raw_g[j] = x_t[g, h, j] + bias[g, h, j] + sum_l R[g, h, j, l] y_{t-1}[l]
//   lf       = m_{t-1} + logsigmoid(raw_f)
//   m_t      = raw_i                 if n_{t-1} == 0
//              max(raw_i, lf)        otherwise
//   ig = exp(raw_i - m_t),  fg = exp(lf - m_t)          (both <= 1)
//   c_t = fg c_{t-1} + ig tanh(raw_z),   n_t = fg n_{t-1} + ig
//   y_t = sigmoid(raw_o) c_t / n_t
// (c, n) are the stabilized cell and normalizer: the true ones times e^{-m}.
// y only depends on their ratio, so m is a free stabilizer and the backward
// treats it as a constant (as the reference CUDA kernel does).
//
// Layouts (row-major):
//   x: (B, T, 4, H, D) IO dtype, gate order (i, f, z, o);  y, dy: (B, T, H, D)
//   rk:  (H, D out j, D in l, 4) fp32 -- R re-laid out so thread j reads float4s
//   rtk: (H, D in l, D out j, 4) fp32 -- its transpose, for the backward
//   bias: (4, H, D) fp32
//   states: (B, 4, H, D) fp32 rows (y, c, n, m)
//   ckpt: (B, n_chunks, 4, H, D) fp32, the state before every SLSTM_CHUNK steps
//
// Work split: one threadgroup per (h, b) with D == HEAD_DIM threads, thread j
// owns hidden unit j (its c, n, m live in registers).  The head's hidden vector
// is shared through threadgroup memory, double-buffered so one barrier per step
// is enough.  The recurrence is sequential in time.
//
// Backward, per chunk in reverse: replay the chunk from its checkpoint, storing
// each step's (ig, fg, z, og, 1 - sigmoid(raw_f), c_{t-1}, n_{t-1}) in `scratch`
// and y_{t-1} in `hprev`; then walk it backwards.  With gy the gradient reaching
// y_t (the output cotangent plus R^T delta_{t+1}) and (gc, gn) those of the state:
//   gc += gy og / n_t,          gn -= gy y_t / n_t
//   delta_o = gy y_t (1 - og),  delta_z = gc ig (1 - z^2)
//   delta_i = ig (gc z + gn),   delta_f = fg (gc c_{t-1} + gn n_{t-1}) (1 - sigmoid(raw_f))
//   gc *= fg,  gn *= fg,        gy_{t-1} = sum_{g, j} R[g, h, j, l] delta_g[j]
// delta (B, T, 4, H, D) fp32 is the gradient of x (and of the bias, summed); the
// host forms dR = sum delta (x) y_{t-1} from `hprev` with one matmul.  No gradient
// flows into the initial state.
// =============================================================================

#define SLSTM_D HEAD_DIM

constant constexpr uint SLSTM_CHUNK = 32u;
constant constexpr uint SLSTM_SCR = 7u;

static_assert(SLSTM_D >= 1 && SLSTM_D <= 1024, "slstm kernels support head_dim in [1, 1024]");

// params: [0] B, [1] T, [2] H, [3] flags, [4] n_chunks
//   flags: 1 has_init_state, 2 save_ckpt, 4 has_bias
constant constexpr uint SLSTM_HAS_STATE = 1u;
constant constexpr uint SLSTM_SAVE_CKPT = 2u;
constant constexpr uint SLSTM_HAS_BIAS = 4u;

// log(1 + e) without the cancellation of log(1.0f + tiny).
inline float slstm_log1p(float e) {
    return (e < 1e-2f)
        ? e * (1.0f + e * (-0.5f + e * (0.33333334f - 0.25f * e)))
        : metal::log(1.0f + e);
}

inline float slstm_logsigmoid(float x) {
    return metal::min(x, 0.0f) - slstm_log1p(metal::exp(-metal::abs(x)));
}

inline float slstm_tanh(float x) {
    return metal::precise::tanh(metal::clamp(x, -20.0f, 20.0f));
}

struct SlstmGates {
    float ig;
    float fg;
    float z;
    float og;
    float sf;  // 1 - sigmoid(raw_f)
    float m;
};

inline SlstmGates slstm_gates(float4 raw, float n_prev, float m_prev) {
    SlstmGates g;
    const float lf = m_prev + slstm_logsigmoid(raw.y);
    g.m = (n_prev == 0.0f) ? raw.x : metal::max(raw.x, lf);
    g.ig = metal::min(metal::exp(raw.x - g.m), 1.0f);
    g.fg = metal::min(metal::exp(lf - g.m), 1.0f);
    g.z = slstm_tanh(raw.z);
    g.og = sigmoid_f32(raw.w);
    g.sf = sigmoid_f32(-raw.y);
    return g;
}

// raw gate pre-activations of unit j at step t: x + bias + R y_{t-1}
template <typename InPtr, typename F32Ptr>
inline float4 slstm_raw(
    InPtr x,
    F32Ptr rk,
    float4 bias4,
    ulong xbase,
    ulong rbase,
    ulong gstride,
    threadgroup float* yprev)
{
    float4 acc = bias4 + float4(
        io_to_float(x[xbase]),
        io_to_float(x[xbase + gstride]),
        io_to_float(x[xbase + 2u * gstride]),
        io_to_float(x[xbase + 3u * gstride]));
    for (uint l = 0; l < SLSTM_D; ++l) {
        const ulong o = rbase + 4u * l;
        acc += float4(rk[o], rk[o + 1u], rk[o + 2u], rk[o + 3u]) * yprev[l];
    }
    return acc;
}

template <typename InPtr, typename F32Ptr, typename ParamsPtr>
inline void slstm_fwd_impl(
    InPtr x,
    F32Ptr rk,
    F32Ptr bias,
    F32Ptr init_state,
    ParamsPtr params,
    device IOStorageT* y,
    device float* final_state,
    device float* ckpt,
    uint h,
    uint b,
    uint j,
    threadgroup float* ybuf)
{
    const uint T = params[1];
    const uint H = params[2];
    const uint flags = params[3];
    const uint n_chunks = params[4];
    const ulong HD = ulong(H) * SLSTM_D;
    const ulong hj = ulong(h) * SLSTM_D + j;

    float yv = 0.0f;
    float c = 0.0f;
    float n = 0.0f;
    float m = 0.0f;
    const ulong sbase = ulong(b) * 4u * HD + hj;
    if ((flags & SLSTM_HAS_STATE) != 0u) {
        yv = init_state[sbase];
        c = init_state[sbase + HD];
        n = init_state[sbase + 2u * HD];
        m = init_state[sbase + 3u * HD];
    }
    float4 bias4 = float4(0.0f);
    if ((flags & SLSTM_HAS_BIAS) != 0u) {
        bias4 = float4(bias[hj], bias[HD + hj], bias[2u * HD + hj], bias[3u * HD + hj]);
    }
    const bool save = (flags & SLSTM_SAVE_CKPT) != 0u;
    const ulong rbase = hj * SLSTM_D * 4u;

    uint cur = 0u;
    ybuf[j] = yv;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = 0; t < T; ++t) {
        if (save && t % SLSTM_CHUNK == 0u) {
            const ulong cb = (ulong(b) * n_chunks + t / SLSTM_CHUNK) * 4u * HD + hj;
            ckpt[cb] = yv;
            ckpt[cb + HD] = c;
            ckpt[cb + 2u * HD] = n;
            ckpt[cb + 3u * HD] = m;
        }
        const ulong xbase = (ulong(b) * T + t) * 4u * HD + hj;
        const float4 raw = slstm_raw(x, rk, bias4, xbase, rbase, HD, ybuf + cur * SLSTM_D);
        const SlstmGates g = slstm_gates(raw, n, m);
        c = g.fg * c + g.ig * g.z;
        n = g.fg * n + g.ig;
        m = g.m;
        yv = g.og * c / n;
        y[(ulong(b) * T + t) * HD + hj] = float_to_io(yv);
        cur ^= 1u;
        ybuf[cur * SLSTM_D + j] = yv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    final_state[sbase] = yv;
    final_state[sbase + HD] = c;
    final_state[sbase + 2u * HD] = n;
    final_state[sbase + 3u * HD] = m;
}

template <typename InPtr, typename F32Ptr, typename ParamsPtr>
inline void slstm_bwd_impl(
    InPtr x,
    InPtr dy,
    F32Ptr rk,
    F32Ptr rtk,
    F32Ptr bias,
    F32Ptr ckpt,
    ParamsPtr params,
    device float* delta,
    device float* hprev,
    device float* scratch,
    uint h,
    uint b,
    uint j,
    threadgroup float* ybuf,
    threadgroup float* dbuf)
{
    const uint T = params[1];
    const uint H = params[2];
    const uint flags = params[3];
    const uint n_chunks = params[4];
    const ulong HD = ulong(H) * SLSTM_D;
    const ulong hj = ulong(h) * SLSTM_D + j;

    float4 bias4 = float4(0.0f);
    if ((flags & SLSTM_HAS_BIAS) != 0u) {
        bias4 = float4(bias[hj], bias[HD + hj], bias[2u * HD + hj], bias[3u * HD + hj]);
    }
    const ulong rbase = hj * SLSTM_D * 4u;
    // scratch: [(b, h)][step in chunk][j][SLSTM_SCR]
    device float* scr = scratch
        + ((ulong(b) * H + h) * SLSTM_CHUNK * SLSTM_D + j) * SLSTM_SCR;
    const ulong scr_step = ulong(SLSTM_D) * SLSTM_SCR;

    float gy_rec = 0.0f;
    float gc = 0.0f;
    float gn = 0.0f;

    for (uint jj = n_chunks; jj > 0u; --jj) {
        const uint ch = jj - 1u;
        const uint t0 = ch * SLSTM_CHUNK;
        const uint nt = metal::min(SLSTM_CHUNK, T - t0);
        const ulong cb = (ulong(b) * n_chunks + ch) * 4u * HD + hj;
        float yv = ckpt[cb];
        float c = ckpt[cb + HD];
        float n = ckpt[cb + 2u * HD];
        float m = ckpt[cb + 3u * HD];

        uint cur = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ybuf[j] = yv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < nt; ++i) {
            const uint t = t0 + i;
            const ulong xbase = (ulong(b) * T + t) * 4u * HD + hj;
            const float4 raw = slstm_raw(x, rk, bias4, xbase, rbase, HD, ybuf + cur * SLSTM_D);
            const SlstmGates g = slstm_gates(raw, n, m);
            hprev[(ulong(b) * T + t) * HD + hj] = yv;
            device float* s = scr + ulong(i) * scr_step;
            s[0] = g.ig;
            s[1] = g.fg;
            s[2] = g.z;
            s[3] = g.og;
            s[4] = g.sf;
            s[5] = c;
            s[6] = n;
            c = g.fg * c + g.ig * g.z;
            n = g.fg * n + g.ig;
            m = g.m;
            yv = g.og * c / n;
            cur ^= 1u;
            ybuf[cur * SLSTM_D + j] = yv;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint ii = nt; ii > 0u; --ii) {
            const uint i = ii - 1u;
            const uint t = t0 + i;
            device float* s = scr + ulong(i) * scr_step;
            const float ig = s[0];
            const float fg = s[1];
            const float z = s[2];
            const float og = s[3];
            const float sf = s[4];
            const float c_prev = s[5];
            const float n_prev = s[6];
            const float c_new = fg * c_prev + ig * z;
            const float n_new = fg * n_prev + ig;
            const float y_new = og * c_new / n_new;

            const float gy = io_to_float(dy[(ulong(b) * T + t) * HD + hj]) + gy_rec;
            gc += gy * og / n_new;
            gn -= gy * y_new / n_new;
            const float4 d = float4(
                ig * (gc * z + gn),
                fg * (gc * c_prev + gn * n_prev) * sf,
                gc * ig * (1.0f - z * z),
                gy * y_new * (1.0f - og));
            gc *= fg;
            gn *= fg;

            const ulong dbase = (ulong(b) * T + t) * 4u * HD + hj;
            delta[dbase] = d.x;
            delta[dbase + HD] = d.y;
            delta[dbase + 2u * HD] = d.z;
            delta[dbase + 3u * HD] = d.w;
            dbuf[4u * j] = d.x;
            dbuf[4u * j + 1u] = d.y;
            dbuf[4u * j + 2u] = d.z;
            dbuf[4u * j + 3u] = d.w;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float4 acc = float4(0.0f);
            for (uint o = 0; o < SLSTM_D; ++o) {
                const ulong ro = rbase + 4u * o;
                acc += float4(rtk[ro], rtk[ro + 1u], rtk[ro + 2u], rtk[ro + 3u])
                    * float4(dbuf[4u * o], dbuf[4u * o + 1u], dbuf[4u * o + 2u], dbuf[4u * o + 3u]);
            }
            gy_rec = acc.x + acc.y + acc.z + acc.w;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// -----------------------------------------------------------------------------
// PyTorch MPS Kernel Entry Wrappers (METAL_SSM_TORCH_KERNEL == 1)
//   grid (D * H, B), threadgroups of D threads: group x = head, thread x = unit.
// -----------------------------------------------------------------------------

#if METAL_SSM_TORCH_KERNEL

kernel void slstm_fwd(
    const device IOStorageT* x [[buffer(0)]],
    const device float* rk [[buffer(1)]],
    const device float* bias [[buffer(2)]],
    const device float* init_state [[buffer(3)]],
    const device uint* params [[buffer(4)]],
    device IOStorageT* y [[buffer(5)]],
    device float* final_state [[buffer(6)]],
    device float* ckpt [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    threadgroup float ybuf[2 * SLSTM_D];
    slstm_fwd_impl(
        x, rk, bias, init_state, params, y, final_state, ckpt, tgid.x, tgid.y, tid.x, ybuf);
}

kernel void slstm_bwd(
    const device IOStorageT* x [[buffer(0)]],
    const device IOStorageT* dy [[buffer(1)]],
    const device float* rk [[buffer(2)]],
    const device float* rtk [[buffer(3)]],
    const device float* bias [[buffer(4)]],
    const device float* ckpt [[buffer(5)]],
    const device uint* params [[buffer(6)]],
    device float* delta [[buffer(7)]],
    device float* hprev [[buffer(8)]],
    device float* scratch [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    threadgroup float ybuf[2 * SLSTM_D];
    threadgroup float dbuf[4 * SLSTM_D];
    slstm_bwd_impl(
        x, dy, rk, rtk, bias, ckpt, params, delta, hprev, scratch,
        tgid.x, tgid.y, tid.x, ybuf, dbuf);
}

#endif  // METAL_SSM_TORCH_KERNEL
