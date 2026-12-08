#include "common/traits.h"

// =============================================================================
// selective_scan.metal
//   Mamba-1 selective scan (S6), forward, backward and single-step decode.
//
// Per (batch b, channel d), fp32 state h of N = D_STATE entries:
//   delta_t = softplus(dt_t + dt_bias)            (or dt_t + dt_bias)
//   h_t[n]  = exp(delta_t A[d, n]) h_{t-1}[n] + delta_t B_t[g, n] x_t
//   y_t     = sum_n C_t[g, n] h_t[n] + D[d] x_t,   then y_t *= silu(z_t) if z
// with group g = d / (Dm / G) (G = 1 in Mamba-1 models).
//
// Layouts (row-major, sequence-first):
//   x, dt, z, y, dy: (Bt, T, Dm) IO dtype;  B, C: (Bt, T, G, N) IO dtype
//   A: (Dm, N) fp32;  D, dt_bias: (Dm) fp32;  states: (Bt, Dm, N) fp32
//   ckpt: (Bt, n_chunks, Dm, N) fp32, the state before every chunk.
//
// Work split: one simdgroup per (b, d); a threadgroup holds nsg <= SS_MAX_SGS
// channels of one group g (the host picks nsg dividing Dm / G), grid
// (Dm / nsg, Bt).  The 32 lanes of a simdgroup own SS_CHUNK = 32 * SS_ITEMS
// consecutive tokens, SS_ITEMS per lane; each state entry n is a first-order
// linear recurrence h = a h + b, solved for the chunk with an affine simd scan.
// The state carried between chunks lives in registers (D_STATE is compile-time).
// B and C of the chunk are staged once per threadgroup in threadgroup memory as
// [n][item][lane] (conflict-free reads in the scan loops).
//
// Backward: chunks in reverse.  Each chunk replays its forward scan from the
// checkpoint, then runs the adjoint g_t = C_t dy'_t + a_{t+1} g_{t+1} as a
// suffix scan.  dB and dC are summed over the threadgroup's channels in
// threadgroup memory, then added with fp32 atomics into one of `slots` zeroed
// partial buffers (slot = threadgroup x % slots) that the host sums; dA, dD and
// d(dt_bias) are per-(b, d) partials summed over the batch on the host.
// =============================================================================

#define SS_N D_STATE

constant constexpr uint SS_ITEMS = 4u;
constant constexpr uint SS_CHUNK = 32u * SS_ITEMS;
constant constexpr uint SS_MAX_SGS = 8u;
constant constexpr uint SS_STAGE = SS_CHUNK * SS_N;

// params: [0] Bt, [1] T, [2] Dm, [3] G, [4] flags, [5] n_chunks, [6] slots
//   flags: 1 has_D, 2 has_z, 4 has_dt_bias, 8 dt_softplus, 16 has_init / has_dfinal,
//          32 save_ckpt
constant constexpr uint SS_HAS_D = 1u;
constant constexpr uint SS_HAS_Z = 2u;
constant constexpr uint SS_HAS_BIAS = 4u;
constant constexpr uint SS_SOFTPLUS = 8u;
constant constexpr uint SS_HAS_STATE = 16u;
constant constexpr uint SS_SAVE_CKPT = 32u;

inline float ss_softplus(float x) {
    return x > 20.0f ? x : metal::log(1.0f + metal::exp(x));
}

// exp(delta * A) with delta >= 0 and A <= 0 in exact arithmetic; clamp for safety.
// fast::exp2 is a few ulp in fp32 and about twice as fast overall as metal::exp here.
inline float ss_decay(float delta, float a) {
    return metal::fast::exp2(metal::clamp(delta * a, -88.0f, 0.0f) * M_LOG2E_F);
}

// Native fp32 atomic add (Metal 3, all Apple-silicon GPUs); no CAS round trip.
inline void ss_atomic_add(device float* addr, float val) {
    atomic_fetch_add_explicit(
        reinterpret_cast<device atomic_float*>(addr), val, memory_order_relaxed);
}

// Index of (n, token) in the staged [n][item][lane] chunk layout.
inline uint ss_stage_idx(uint n, uint tok) {
    return (n * SS_ITEMS + tok % SS_ITEMS) * 32u + tok / SS_ITEMS;
}

// Exclusive prefix of the affine maps (a, b) over the lanes: lane l gets the map
// composed from lanes 0 .. l-1 (identity for lane 0).
inline float2 ss_exclusive_prefix(float2 ab, uint lane) {
    const float2 inc = simd_affine_inclusive_scan_f32(ab, lane);
    const float ea = simd_shuffle_up(inc.x, ushort(1));
    const float eb = simd_shuffle_up(inc.y, ushort(1));
    return lane == 0u ? float2(1.0f, 0.0f) : float2(ea, eb);
}

// Exclusive suffix for maps that compose right-to-left: R_{left} = a * R_{right} + b.
// Lane l gets the map composed from lanes l+1 .. 31 (identity for lane 31).
inline float2 ss_exclusive_suffix(float2 ab, uint lane) {
    for (ushort off = 1u; off < 32u; off <<= 1u) {
        const float a_r = simd_shuffle_down(ab.x, off);
        const float b_r = simd_shuffle_down(ab.y, off);
        if (lane + uint(off) < 32u) {
            ab = float2(ab.x * a_r, fma(ab.x, b_r, ab.y));
        }
    }
    const float ea = simd_shuffle_down(ab.x, ushort(1));
    const float eb = simd_shuffle_down(ab.y, ushort(1));
    return lane == 31u ? float2(1.0f, 0.0f) : float2(ea, eb);
}

// Stage the chunk's B and C rows of group g (zero past T).
template <typename InPtr>
inline void ss_stage_bc(
    InPtr Bm,
    InPtr Cm,
    uint b,
    uint g,
    uint T,
    uint G,
    uint chunk_t0,
    uint tid,
    uint nthreads,
    threadgroup float* sB,
    threadgroup float* sC)
{
    for (uint idx = tid; idx < SS_STAGE; idx += nthreads) {
        const uint tok = idx / SS_N;
        const uint n = idx % SS_N;
        const uint t = chunk_t0 + tok;
        float bv = 0.0f;
        float cv = 0.0f;
        if (t < T) {
            const ulong bc = ((ulong(b) * T + t) * G + g) * SS_N + n;
            bv = io_to_float(Bm[bc]);
            cv = io_to_float(Cm[bc]);
        }
        sB[ss_stage_idx(n, tok)] = bv;
        sC[ss_stage_idx(n, tok)] = cv;
    }
}

// -----------------------------------------------------------------------------
// 1. Forward
// -----------------------------------------------------------------------------

template <typename InPtr, typename F32Ptr, typename ParamsPtr>
inline void selective_scan_fwd_impl(
    InPtr x,
    InPtr dt,
    InPtr Bm,
    InPtr Cm,
    InPtr z,
    F32Ptr A,
    F32Ptr Dv,
    F32Ptr dt_bias,
    F32Ptr init_state,
    ParamsPtr params,
    device IOStorageT* y,
    device float* final_state,
    device float* ckpt,
    uint2 tgid,
    uint lane,
    uint sg,
    uint nsg,
    threadgroup float* sB,
    threadgroup float* sC)
{
    const uint T = params[1];
    const uint Dm = params[2];
    const uint G = params[3];
    const uint flags = params[4];
    const uint n_chunks = params[5];
    const uint b = tgid.y;
    const uint d = tgid.x * nsg + sg;
    const uint tid = sg * 32u + lane;
    const uint g = (tgid.x * nsg) / (Dm / G);
    const float Dd = (flags & SS_HAS_D) != 0u ? Dv[d] : 0.0f;
    const float bias = (flags & SS_HAS_BIAS) != 0u ? dt_bias[d] : 0.0f;
    const bool softplus = (flags & SS_SOFTPLUS) != 0u;
    const bool has_z = (flags & SS_HAS_Z) != 0u;
    const bool save_ckpt = (flags & SS_SAVE_CKPT) != 0u;
    const ulong state_base = (ulong(b) * Dm + d) * SS_N;

    float An[SS_N];
    float carry[SS_N];
#pragma unroll
    for (uint n = 0; n < SS_N; ++n) {
        An[n] = A[ulong(d) * SS_N + n];
        carry[n] = (flags & SS_HAS_STATE) != 0u ? init_state[state_base + n] : 0.0f;
    }

    for (uint c = 0; c < n_chunks; ++c) {
        const uint chunk_t0 = c * SS_CHUNK;
        const uint t0 = chunk_t0 + lane * SS_ITEMS;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ss_stage_bc(Bm, Cm, b, g, T, G, chunk_t0, tid, nsg * 32u, sB, sC);
        float xv[SS_ITEMS];
        float delta[SS_ITEMS];
        float yacc[SS_ITEMS];
#pragma unroll
        for (uint i = 0; i < SS_ITEMS; ++i) {
            const uint t = t0 + i;
            yacc[i] = 0.0f;
            if (t < T) {
                const ulong idx = (ulong(b) * T + t) * Dm + d;
                xv[i] = io_to_float(x[idx]);
                const float pre = io_to_float(dt[idx]) + bias;
                delta[i] = softplus ? ss_softplus(pre) : pre;
            } else {
                xv[i] = 0.0f;
                delta[i] = 0.0f;  // a = 1, b = 0: padding passes the state through
            }
        }
        if (save_ckpt && lane == 0u) {
            const ulong cbase = ((ulong(b) * n_chunks + c) * Dm + d) * SS_N;
#pragma unroll
            for (uint n = 0; n < SS_N; ++n) {
                ckpt[cbase + n] = carry[n];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (uint n = 0; n < SS_N; ++n) {
            float av[SS_ITEMS];
            float bv[SS_ITEMS];
            float2 agg = float2(1.0f, 0.0f);
#pragma unroll
            for (uint i = 0; i < SS_ITEMS; ++i) {
                av[i] = ss_decay(delta[i], An[n]);
                bv[i] = delta[i] * sB[(n * SS_ITEMS + i) * 32u + lane] * xv[i];
                agg = float2(av[i] * agg.x, fma(av[i], agg.y, bv[i]));
            }
            const float2 pre = ss_exclusive_prefix(agg, lane);
            float h = fma(pre.x, carry[n], pre.y);
#pragma unroll
            for (uint i = 0; i < SS_ITEMS; ++i) {
                h = fma(av[i], h, bv[i]);
                yacc[i] = fma(sC[(n * SS_ITEMS + i) * 32u + lane], h, yacc[i]);
            }
            carry[n] = simd_broadcast(h, ushort(31));
        }
#pragma unroll
        for (uint i = 0; i < SS_ITEMS; ++i) {
            const uint t = t0 + i;
            if (t >= T) {
                continue;
            }
            const ulong idx = (ulong(b) * T + t) * Dm + d;
            float out = fma(Dd, xv[i], yacc[i]);
            if (has_z) {
                out *= silu_f32(io_to_float(z[idx]));
            }
            y[idx] = float_to_io(out);
        }
    }
    if (lane == 0u) {
#pragma unroll
        for (uint n = 0; n < SS_N; ++n) {
            final_state[state_base + n] = carry[n];
        }
    }
}

// -----------------------------------------------------------------------------
// 2. Backward
//   Outputs (fp32): dx, ddt, dz (Bt, T, Dm); dB, dC (slots, Bt, T, G, N) added
//   into zeroed buffers; dA_part (Bt, Dm, N); dD_part, dbias_part (Bt, Dm);
//   dinit (Bt, Dm, N).  SS_HAS_STATE in flags marks a dfinal input.
//   red: 2 * SS_MAX_SGS * SS_CHUNK floats, per-channel dB / dC terms of one n.
// -----------------------------------------------------------------------------

template <typename InPtr, typename F32Ptr, typename ParamsPtr>
inline void selective_scan_bwd_impl(
    InPtr x,
    InPtr dt,
    InPtr Bm,
    InPtr Cm,
    InPtr z,
    InPtr dy,
    F32Ptr A,
    F32Ptr Dv,
    F32Ptr dt_bias,
    F32Ptr dfinal,
    F32Ptr ckpt,
    ParamsPtr params,
    device float* dx,
    device float* ddt,
    device float* dz,
    device float* dB,
    device float* dC,
    device float* dA_part,
    device float* dD_part,
    device float* dbias_part,
    device float* dinit,
    uint2 tgid,
    uint lane,
    uint sg,
    uint nsg,
    threadgroup float* sB,
    threadgroup float* sC,
    threadgroup float* red)
{
    const uint Bt = params[0];
    const uint T = params[1];
    const uint Dm = params[2];
    const uint G = params[3];
    const uint flags = params[4];
    const uint n_chunks = params[5];
    const uint slots = params[6];
    const uint b = tgid.y;
    const uint d = tgid.x * nsg + sg;
    const uint tid = sg * 32u + lane;
    const uint nthreads = nsg * 32u;
    const uint g = (tgid.x * nsg) / (Dm / G);
    const float Dd = (flags & SS_HAS_D) != 0u ? Dv[d] : 0.0f;
    const float bias = (flags & SS_HAS_BIAS) != 0u ? dt_bias[d] : 0.0f;
    const bool softplus = (flags & SS_SOFTPLUS) != 0u;
    const bool has_z = (flags & SS_HAS_Z) != 0u;
    const ulong state_base = (ulong(b) * Dm + d) * SS_N;
    const ulong slot_off = ulong(tgid.x % slots) * Bt * T * G * SS_N;
    device float* dB_slot = dB + slot_off;
    device float* dC_slot = dC + slot_off;
    threadgroup float* redB = red;
    threadgroup float* redC = red + SS_MAX_SGS * SS_CHUNK;

    float An[SS_N];
    float gcarry[SS_N];
    float dA_acc[SS_N];
#pragma unroll
    for (uint n = 0; n < SS_N; ++n) {
        An[n] = A[ulong(d) * SS_N + n];
        gcarry[n] = (flags & SS_HAS_STATE) != 0u ? dfinal[state_base + n] : 0.0f;
        dA_acc[n] = 0.0f;
    }
    float dD_acc = 0.0f;
    float dbias_acc = 0.0f;

    for (uint cc = n_chunks; cc > 0u; --cc) {
        const uint c = cc - 1u;
        const uint chunk_t0 = c * SS_CHUNK;
        const uint t0 = chunk_t0 + lane * SS_ITEMS;
        const ulong cbase = ((ulong(b) * n_chunks + c) * Dm + d) * SS_N;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ss_stage_bc(Bm, Cm, b, g, T, G, chunk_t0, tid, nthreads, sB, sC);
        float xv[SS_ITEMS];
        float delta[SS_ITEMS];
        float pre_dt[SS_ITEMS];
        float dyv[SS_ITEMS];
        float dyp[SS_ITEMS];
        float zv[SS_ITEMS];
        float dxv[SS_ITEMS];
        float ddel[SS_ITEMS];
        float ypre[SS_ITEMS];
#pragma unroll
        for (uint i = 0; i < SS_ITEMS; ++i) {
            const uint t = t0 + i;
            dxv[i] = 0.0f;
            ddel[i] = 0.0f;
            ypre[i] = 0.0f;
            if (t < T) {
                const ulong idx = (ulong(b) * T + t) * Dm + d;
                xv[i] = io_to_float(x[idx]);
                pre_dt[i] = io_to_float(dt[idx]) + bias;
                delta[i] = softplus ? ss_softplus(pre_dt[i]) : pre_dt[i];
                dyv[i] = io_to_float(dy[idx]);
                zv[i] = has_z ? io_to_float(z[idx]) : 0.0f;
                dyp[i] = has_z ? dyv[i] * silu_f32(zv[i]) : dyv[i];
            } else {
                xv[i] = 0.0f;
                pre_dt[i] = 0.0f;
                delta[i] = 0.0f;
                dyv[i] = 0.0f;
                zv[i] = 0.0f;
                dyp[i] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (uint n = 0; n < SS_N; ++n) {
            float av[SS_ITEMS];
            float bm[SS_ITEMS];
            float cm[SS_ITEMS];
            float hprev[SS_ITEMS];
            float2 agg = float2(1.0f, 0.0f);
#pragma unroll
            for (uint i = 0; i < SS_ITEMS; ++i) {
                bm[i] = sB[(n * SS_ITEMS + i) * 32u + lane];
                cm[i] = sC[(n * SS_ITEMS + i) * 32u + lane];
                av[i] = ss_decay(delta[i], An[n]);
                agg = float2(av[i] * agg.x, fma(av[i], agg.y, delta[i] * bm[i] * xv[i]));
            }
            // forward replay from the checkpointed chunk-start state; dC terms
            const float2 pre = ss_exclusive_prefix(agg, lane);
            float h = fma(pre.x, ckpt[cbase + n], pre.y);
#pragma unroll
            for (uint i = 0; i < SS_ITEMS; ++i) {
                hprev[i] = h;
                h = fma(av[i], h, delta[i] * bm[i] * xv[i]);
                ypre[i] = fma(cm[i], h, ypre[i]);
                redC[(sg * SS_ITEMS + i) * 32u + lane] = dyp[i] * h;
            }
            // adjoint: R_{t-1} = a_t (C_t dy'_t + R_t), g_t = C_t dy'_t + R_t
            float2 sagg = float2(1.0f, 0.0f);
#pragma unroll
            for (uint ii = SS_ITEMS; ii > 0u; --ii) {
                const uint i = ii - 1u;
                sagg = float2(av[i] * sagg.x, av[i] * fma(cm[i], dyp[i], sagg.y));
            }
            const float2 suf = ss_exclusive_suffix(sagg, lane);
            float R = fma(suf.x, gcarry[n], suf.y);
            float dA_loc = 0.0f;
#pragma unroll
            for (uint ii = SS_ITEMS; ii > 0u; --ii) {
                const uint i = ii - 1u;
                const float gt = fma(cm[i], dyp[i], R);
                R = av[i] * gt;
                const float dah = gt * av[i] * hprev[i];
                dxv[i] = fma(gt * delta[i], bm[i], dxv[i]);
                ddel[i] += fma(An[n], dah, gt * bm[i] * xv[i]);
                dA_loc = fma(delta[i], dah, dA_loc);
                redB[(sg * SS_ITEMS + i) * 32u + lane] = gt * delta[i] * xv[i];
            }
            dA_acc[n] += dA_loc;
            gcarry[n] = simd_broadcast(R, ushort(0));
            // sum the dB / dC terms over the threadgroup's channels, then one atomic each
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint w = tid; w < 2u * SS_CHUNK; w += nthreads) {
                const uint tok = w % SS_CHUNK;
                const uint t = chunk_t0 + tok;
                if (t >= T) {
                    continue;
                }
                threadgroup float* src = w < SS_CHUNK ? redB : redC;
                const uint off = (tok % SS_ITEMS) * 32u + tok / SS_ITEMS;
                float s = 0.0f;
                for (uint q = 0; q < nsg; ++q) {
                    s += src[q * SS_CHUNK + off];
                }
                const ulong bc = ((ulong(b) * T + t) * G + g) * SS_N + n;
                ss_atomic_add((w < SS_CHUNK ? dB_slot : dC_slot) + bc, s);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
#pragma unroll
        for (uint i = 0; i < SS_ITEMS; ++i) {
            const uint t = t0 + i;
            if (t >= T) {
                continue;
            }
            const ulong idx = (ulong(b) * T + t) * Dm + d;
            const float yp = fma(Dd, xv[i], ypre[i]);
            dz[idx] = has_z ? silu_bwd_f32(zv[i], dyv[i] * yp) : 0.0f;
            dx[idx] = fma(Dd, dyp[i], dxv[i]);
            dD_acc = fma(dyp[i], xv[i], dD_acc);
            const float gdt = softplus ? ddel[i] * sigmoid_f32(pre_dt[i]) : ddel[i];
            ddt[idx] = gdt;
            dbias_acc += gdt;
        }
    }
#pragma unroll
    for (uint n = 0; n < SS_N; ++n) {
        const float s = simd_sum(dA_acc[n]);
        if (lane == 0u) {
            dA_part[state_base + n] = s;
            dinit[state_base + n] = gcarry[n];
        }
    }
    const float sD = simd_sum(dD_acc);
    const float sb = simd_sum(dbias_acc);
    if (lane == 0u) {
        dD_part[ulong(b) * Dm + d] = sD;
        dbias_part[ulong(b) * Dm + d] = sb;
    }
}

// -----------------------------------------------------------------------------
// 3. Single-step decode: one thread per (b, d); state updated out of place.
//   x, dt, z, y: (Bt, Dm);  B, C: (Bt, G, N);  state_in / state_out: (Bt, Dm, N) fp32
// -----------------------------------------------------------------------------

template <typename InPtr, typename F32Ptr, typename ParamsPtr>
inline void selective_scan_step_impl(
    InPtr x,
    InPtr dt,
    InPtr Bm,
    InPtr Cm,
    InPtr z,
    F32Ptr A,
    F32Ptr Dv,
    F32Ptr dt_bias,
    F32Ptr state_in,
    ParamsPtr params,
    device IOStorageT* y,
    device float* state_out,
    uint gid)
{
    const uint Bt = params[0];
    const uint Dm = params[2];
    const uint G = params[3];
    const uint flags = params[4];
    if (gid >= Bt * Dm) {
        return;
    }
    const uint b = gid / Dm;
    const uint d = gid % Dm;
    const uint g = d / (Dm / G);
    const float xv = io_to_float(x[gid]);
    const float pre = io_to_float(dt[gid]) + ((flags & SS_HAS_BIAS) != 0u ? dt_bias[d] : 0.0f);
    const float delta = (flags & SS_SOFTPLUS) != 0u ? ss_softplus(pre) : pre;
    const ulong sbase = ulong(gid) * SS_N;
    const ulong bcb = (ulong(b) * G + g) * SS_N;
    float acc = 0.0f;
#pragma unroll
    for (uint n = 0; n < SS_N; ++n) {
        const float a = ss_decay(delta, A[ulong(d) * SS_N + n]);
        const float h = fma(a, state_in[sbase + n], delta * io_to_float(Bm[bcb + n]) * xv);
        state_out[sbase + n] = h;
        acc = fma(io_to_float(Cm[bcb + n]), h, acc);
    }
    float out = fma((flags & SS_HAS_D) != 0u ? Dv[d] : 0.0f, xv, acc);
    if ((flags & SS_HAS_Z) != 0u) {
        out *= silu_f32(io_to_float(z[gid]));
    }
    y[gid] = float_to_io(out);
}

// -----------------------------------------------------------------------------
// PyTorch MPS Kernel Entry Wrappers (METAL_SSM_TORCH_KERNEL == 1)
// -----------------------------------------------------------------------------

#if METAL_SSM_TORCH_KERNEL

kernel void selective_scan_fwd(
    const device IOStorageT* x [[buffer(0)]],
    const device IOStorageT* dt [[buffer(1)]],
    const device IOStorageT* Bm [[buffer(2)]],
    const device IOStorageT* Cm [[buffer(3)]],
    const device IOStorageT* z [[buffer(4)]],
    const device float* A [[buffer(5)]],
    const device float* Dv [[buffer(6)]],
    const device float* dt_bias [[buffer(7)]],
    const device float* init_state [[buffer(8)]],
    const device uint* params [[buffer(9)]],
    device IOStorageT* y [[buffer(10)]],
    device float* final_state [[buffer(11)]],
    device float* ckpt [[buffer(12)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    threadgroup float sB[SS_STAGE];
    threadgroup float sC[SS_STAGE];
    selective_scan_fwd_impl(
        x, dt, Bm, Cm, z, A, Dv, dt_bias, init_state, params, y, final_state, ckpt,
        tgid.xy, lane, sg, nsg, sB, sC);
}

kernel void selective_scan_bwd(
    const device IOStorageT* x [[buffer(0)]],
    const device IOStorageT* dt [[buffer(1)]],
    const device IOStorageT* Bm [[buffer(2)]],
    const device IOStorageT* Cm [[buffer(3)]],
    const device IOStorageT* z [[buffer(4)]],
    const device IOStorageT* dy [[buffer(5)]],
    const device float* A [[buffer(6)]],
    const device float* Dv [[buffer(7)]],
    const device float* dt_bias [[buffer(8)]],
    const device float* dfinal [[buffer(9)]],
    const device float* ckpt [[buffer(10)]],
    const device uint* params [[buffer(11)]],
    device float* dx [[buffer(12)]],
    device float* ddt [[buffer(13)]],
    device float* dz [[buffer(14)]],
    device float* dB [[buffer(15)]],
    device float* dC [[buffer(16)]],
    device float* dA_part [[buffer(17)]],
    device float* dD_part [[buffer(18)]],
    device float* dbias_part [[buffer(19)]],
    device float* dinit [[buffer(20)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    threadgroup float sB[SS_STAGE];
    threadgroup float sC[SS_STAGE];
    threadgroup float red[2u * SS_MAX_SGS * SS_CHUNK];
    selective_scan_bwd_impl(
        x, dt, Bm, Cm, z, dy, A, Dv, dt_bias, dfinal, ckpt, params,
        dx, ddt, dz, dB, dC, dA_part, dD_part, dbias_part, dinit, tgid.xy, lane, sg, nsg,
        sB, sC, red);
}

kernel void selective_scan_step(
    const device IOStorageT* x [[buffer(0)]],
    const device IOStorageT* dt [[buffer(1)]],
    const device IOStorageT* Bm [[buffer(2)]],
    const device IOStorageT* Cm [[buffer(3)]],
    const device IOStorageT* z [[buffer(4)]],
    const device float* A [[buffer(5)]],
    const device float* Dv [[buffer(6)]],
    const device float* dt_bias [[buffer(7)]],
    const device float* state_in [[buffer(8)]],
    const device uint* params [[buffer(9)]],
    device IOStorageT* y [[buffer(10)]],
    device float* state_out [[buffer(11)]],
    uint gid [[thread_position_in_grid]])
{
    selective_scan_step_impl(
        x, dt, Bm, Cm, z, A, Dv, dt_bias, state_in, params, y, state_out, gid);
}

#endif  // METAL_SSM_TORCH_KERNEL
