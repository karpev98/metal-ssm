#include "common/traits.h"

// =============================================================================
// rwkv4.metal
//   RWKV-4 WKV (time-mixing) recurrence, forward and backward.
//
// Per (batch b, channel c), with w = -exp(time_decay[c]) and u = time_first[c]:
//   y_t = (A_{t-1} + e^{u + k_t} v_t) / (B_{t-1} + e^{u + k_t})
//   A_t = e^w A_{t-1} + e^{k_t} v_t,   B_t = e^w B_{t-1} + e^{k_t}
// The state is kept as (num, den, max) with A = num * e^max, B = den * e^max,
// exactly as Hugging Face ``transformers`` (and the reference RWKV-4 CUDA kernel)
// carry it, so cached states pass through unchanged.
//
// Layouts (row-major):
//   k, v, y, dy: (Bt, T, C) IO dtype;  time_decay, time_first: (C) fp32
//   states: (Bt, 3, C) fp32 rows (num, den, max)
//   ckpt: (Bt, n_chunks, 3, C) fp32, the state before every RK4_CHUNK tokens.
//
// Work split: one thread per (c, b), grid (C, Bt); consecutive threads read
// consecutive channels (coalesced).  The recurrence runs sequentially in time.
//
// Backward, per chunk in reverse: replay the chunk's states from its checkpoint
// into registers, then walk it backwards with the adjoints (gA, gB) of the
// state after each token, kept as (ga, gb) * e^r so no exponent overflows:
//   q_t       = dy_t / D_t,  D_t = B_{t-1} + e^{u + k_t}
//   dv_t      = q_t e^{u+k_t} + gA_t e^{k_t}
//   dk_t      = q_t e^{u+k_t} (v_t - y_t) + e^{k_t} (gA_t v_t + gB_t)
//   du       += q_t e^{u+k_t} (v_t - y_t)
//   dw       += e^w (gA_t A_{t-1} + gB_t B_{t-1})
//   gA_{t-1}  = q_t + e^w gA_t,   gB_{t-1} = -q_t y_t + e^w gB_t
// The scaled products (k_t + r_t, w + r_t + max_{t-1}) are <= 0 by the same
// induction that bounds the forward exponent.  d(time_decay) = dw * w; du and dw
// are per-(b, c) partials summed over the batch on the host.  No gradient flows
// into the initial state (as with the CUDA kernel).
// =============================================================================

constant constexpr uint RK4_CHUNK = 16u;
constant constexpr float RK4_NEG = -1e38f;

// params: [0] Bt, [1] T, [2] C, [3] flags, [4] n_chunks
//   flags: 1 has_init_state, 2 save_ckpt
constant constexpr uint RK4_HAS_STATE = 1u;
constant constexpr uint RK4_SAVE_CKPT = 2u;

template <typename InPtr, typename F32Ptr, typename ParamsPtr>
inline void rwkv4_fwd_impl(
    InPtr k,
    InPtr v,
    F32Ptr time_decay,
    F32Ptr time_first,
    F32Ptr init_state,
    ParamsPtr params,
    device IOStorageT* y,
    device float* final_state,
    device float* ckpt,
    uint2 gid)
{
    const uint Bt = params[0];
    const uint T = params[1];
    const uint C = params[2];
    const uint flags = params[3];
    const uint n_chunks = params[4];
    const uint c = gid.x;
    const uint b = gid.y;
    if (c >= C || b >= Bt) {
        return;
    }
    const float w = -metal::exp(time_decay[c]);
    const float u = time_first[c];
    const ulong sbase = ulong(b) * 3u * C + c;
    float aa = 0.0f;
    float bb = 0.0f;
    float pp = RK4_NEG;
    if ((flags & RK4_HAS_STATE) != 0u) {
        aa = init_state[sbase];
        bb = init_state[sbase + C];
        pp = init_state[sbase + 2u * C];
    }
    const bool save = (flags & RK4_SAVE_CKPT) != 0u;
    ulong idx = ulong(b) * T * C + c;
    for (uint t = 0; t < T; ++t, idx += C) {
        if (save && t % RK4_CHUNK == 0u) {
            const ulong cb = (ulong(b) * n_chunks + t / RK4_CHUNK) * 3u * C + c;
            ckpt[cb] = aa;
            ckpt[cb + C] = bb;
            ckpt[cb + 2u * C] = pp;
        }
        const float kk = io_to_float(k[idx]);
        const float vv = io_to_float(v[idx]);
        float ww = u + kk;
        float p = metal::max(pp, ww);
        float e1 = metal::exp(pp - p);
        float e2 = metal::exp(ww - p);
        y[idx] = float_to_io((e1 * aa + e2 * vv) / (e1 * bb + e2));
        ww = w + pp;
        p = metal::max(ww, kk);
        e1 = metal::exp(ww - p);
        e2 = metal::exp(kk - p);
        aa = e1 * aa + e2 * vv;
        bb = e1 * bb + e2;
        pp = p;
    }
    final_state[sbase] = aa;
    final_state[sbase + C] = bb;
    final_state[sbase + 2u * C] = pp;
}

template <typename InPtr, typename F32Ptr, typename ParamsPtr>
inline void rwkv4_bwd_impl(
    InPtr k,
    InPtr v,
    InPtr dy,
    F32Ptr time_decay,
    F32Ptr time_first,
    F32Ptr ckpt,
    ParamsPtr params,
    device float* dk,
    device float* dv,
    device float* dtd_part,
    device float* dtf_part,
    uint2 gid)
{
    const uint Bt = params[0];
    const uint T = params[1];
    const uint C = params[2];
    const uint n_chunks = params[4];
    const uint c = gid.x;
    const uint b = gid.y;
    if (c >= C || b >= Bt) {
        return;
    }
    const float w = -metal::exp(time_decay[c]);
    const float u = time_first[c];
    const ulong row = ulong(b) * T * C + c;

    float gw = 0.0f;
    float gu = 0.0f;
    float ga = 0.0f;
    float gb = 0.0f;
    float r = RK4_NEG;
    float sa[RK4_CHUNK];
    float sb[RK4_CHUNK];
    float sp[RK4_CHUNK];

    for (uint jj = n_chunks; jj > 0u; --jj) {
        const uint j = jj - 1u;
        const uint t0 = j * RK4_CHUNK;
        const uint n = metal::min(RK4_CHUNK, T - t0);
        const ulong cb = (ulong(b) * n_chunks + j) * 3u * C + c;
        float aa = ckpt[cb];
        float bb = ckpt[cb + C];
        float pp = ckpt[cb + 2u * C];
        for (uint i = 0; i < n; ++i) {
            sa[i] = aa;
            sb[i] = bb;
            sp[i] = pp;
            const ulong idx = row + ulong(t0 + i) * C;
            const float kk = io_to_float(k[idx]);
            const float vv = io_to_float(v[idx]);
            const float ww = w + pp;
            const float p = metal::max(ww, kk);
            const float e1 = metal::exp(ww - p);
            const float e2 = metal::exp(kk - p);
            aa = e1 * aa + e2 * vv;
            bb = e1 * bb + e2;
            pp = p;
        }
        for (uint ii = n; ii > 0u; --ii) {
            const uint i = ii - 1u;
            const ulong idx = row + ulong(t0 + i) * C;
            const float kk = io_to_float(k[idx]);
            const float vv = io_to_float(v[idx]);
            const float gy = io_to_float(dy[idx]);
            const float a_prev = sa[i];
            const float b_prev = sb[i];
            const float p_prev = sp[i];

            const float ww = u + kk;
            const float P = metal::max(p_prev, ww);
            const float e1 = metal::exp(p_prev - P);
            const float e2 = metal::exp(ww - P);
            const float den = e1 * b_prev + e2;
            const float yv = (e1 * a_prev + e2 * vv) / den;
            const float gq = gy / den;  // q_t = gq * e^{-P}
            const float tq = gq * e2;   // q_t e^{u + k_t}

            const float s = metal::exp(r + kk);  // e^{k_t} times the adjoint scale
            dv[idx] = tq + ga * s;
            dk[idx] = tq * (vv - yv) + s * (ga * vv + gb);
            gu += tq * (vv - yv);
            gw += metal::exp(w + r + p_prev) * (ga * a_prev + gb * b_prev);

            const float rn = metal::max(r + w, -P);
            const float f1 = metal::exp(r + w - rn);
            const float f2 = metal::exp(-P - rn);
            ga = f1 * ga + f2 * gq;
            gb = f1 * gb - f2 * gq * yv;
            r = rn;
        }
    }
    dtd_part[ulong(b) * C + c] = gw * w;
    dtf_part[ulong(b) * C + c] = gu;
}

// -----------------------------------------------------------------------------
// PyTorch MPS Kernel Entry Wrappers (METAL_SSM_TORCH_KERNEL == 1)
// -----------------------------------------------------------------------------

#if METAL_SSM_TORCH_KERNEL

kernel void rwkv4_fwd(
    const device IOStorageT* k [[buffer(0)]],
    const device IOStorageT* v [[buffer(1)]],
    const device float* time_decay [[buffer(2)]],
    const device float* time_first [[buffer(3)]],
    const device float* init_state [[buffer(4)]],
    const device uint* params [[buffer(5)]],
    device IOStorageT* y [[buffer(6)]],
    device float* final_state [[buffer(7)]],
    device float* ckpt [[buffer(8)]],
    uint3 gid [[thread_position_in_grid]])
{
    rwkv4_fwd_impl(
        k, v, time_decay, time_first, init_state, params, y, final_state, ckpt, gid.xy);
}

kernel void rwkv4_bwd(
    const device IOStorageT* k [[buffer(0)]],
    const device IOStorageT* v [[buffer(1)]],
    const device IOStorageT* dy [[buffer(2)]],
    const device float* time_decay [[buffer(3)]],
    const device float* time_first [[buffer(4)]],
    const device float* ckpt [[buffer(5)]],
    const device uint* params [[buffer(6)]],
    device float* dk [[buffer(7)]],
    device float* dv [[buffer(8)]],
    device float* dtd_part [[buffer(9)]],
    device float* dtf_part [[buffer(10)]],
    uint3 gid [[thread_position_in_grid]])
{
    rwkv4_bwd_impl(
        k, v, dy, time_decay, time_first, ckpt, params, dk, dv, dtd_part, dtf_part, gid.xy);
}

#endif  // METAL_SSM_TORCH_KERNEL
