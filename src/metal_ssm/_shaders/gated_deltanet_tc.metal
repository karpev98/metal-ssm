// =============================================================================
// gated_deltanet_tc.metal
//   Chunk-parallel Gated DeltaNet forward and backward on Metal 4 tensor ops (MLX; dense
//   batches, or cu_seqlens batches packed into whole chunks per sequence).
//   K = D_STATE = head_k_dim (64 or 128), V = HEAD_DIM = head_v_dim (64 or 128).
//
//   Per 64-token chunk c of value head h (q^ = scale * q, gamma = cumsum(g),
//   d_j = exp(Gamma - gamma_j), Gamma = gamma_63, S0 = S_{c-1}, dS1 = dS_c):
//     A   = (beta_i k_i.k_j e^{gamma_i - gamma_j})_{i > j},   T = (I + A)^{-1}
//     W   = T diag(beta e^gamma) K,   U = T diag(beta) V,   v_new = U - W S0
//     P   = (q^_i.k_j e^{gamma_i - gamma_j})_{i >= j},   Qt = diag(e^gamma) Q^
//     o   = Qt S0 + P v_new,          S1 = e^Gamma S0 + (diag(d) K)^T v_new
//   Backward co-state:  dS0 = M_c dS1 + R_c with
//     M_c = e^Gamma I - W^T diag(d) K,   R_c = (Qt - P W)^T dO
//
//   Kernels:
//     1) deltanet_tc_bwd_prep       T, M_c, R_c per chunk (threadgroups (nc, H_k, b))
//     2) deltanet_tc_costate_scan   reverse scan dS_{c-1} = M_c dS_c + R_c
//                                   (threadgroups (V / VT, H_v, b))
//     3) deltanet_tc_bwd_grad       dq, dk, dv, dg, dbeta  (threadgroups (nc, H_k, b))
//   Forward (S1 = Mf_c S0 + Rf_c, o = E_c S0 + PU_c with Mf_c = e^Gamma I - (diag(d) K)^T W,
//   Rf_c = (diag(d) K)^T U, E_c = Qt - P W, PU_c = P U):
//     4) deltanet_tc_fwd_prep       Mf_c, Rf_c, E_c, PU_c per chunk (threadgroups (nc, H_k, b))
//     5) deltanet_tc_fwd_scan       state scan + outputs + checkpoints ((V / VT, H_v, b))
//   Kernels 1, 3 and 4 walk the value heads of one key head in turn so dq / dk add up
//   without atomics. params: [0] batch [1] t_pad [2] num_chunks [3] H_v [4] H_k
//   [5] scale bits. Threadgroup memory: 64 * 64 + 12 * 64 floats (19 KB).
// =============================================================================

#include "common/traits.h"
#include "common/state_codec.h"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

namespace ma_dn_tc {

using namespace metal;
using namespace mpp::tensor_ops;

template <typename T>
using dten_t = tensor<device T, dextents<int32_t, 2>, tensor_inline>;
typedef tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tten_t;

// Row-major (rows x cols) device view with a row stride; extents are (cols, rows).
template <typename T>
inline dten_t<T> dmat(const device T* ptr, int rows, int cols, int row_stride) {
    return dten_t<T>(
        const_cast<device T*>(ptr),
        dextents<int32_t, 2>(cols, rows),
        array<int32_t, 2>({1, row_stride}));
}

inline tten_t tmat64(threadgroup float* ptr) {
    return tten_t(ptr, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, 64}));
}

template <int M_, int N_, int K_, bool TL, bool TR, bool RLX, typename LT, typename RT>
inline auto mm(thread LT& l, thread RT& r) {
    constexpr auto d = matmul2d_descriptor(M_, N_, K_, TL, TR, RLX);
    matmul2d<d, execution_simdgroups<4>> op;
    auto ct = op.template get_destination_cooperative_tensor<LT, RT, float>();
    op.run(l, r, ct);
    return ct;
}

// dst += op(l) op(r), dst a device or threadgroup tensor.
template <int M_, int N_, int K_, bool TL, bool TR, bool RLX, typename LT, typename RT, typename DT>
inline void mm_acc(thread LT& l, thread RT& r, thread DT& dst) {
    constexpr auto d = matmul2d_descriptor(
        M_, N_, K_, TL, TR, RLX, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d, execution_simdgroups<4>> op;
    op.run(l, r, dst);
}

// fn(row, col, thread float& value) over the valid elements of a cooperative tensor.
template <typename CT, typename Fn>
inline void coop_each(thread CT& ct, Fn fn) {
    for (uint16_t e = 0; e < ct.get_capacity(); ++e) {
        if (ct.is_valid_element(e)) {
            auto ix = ct.get_multidimensional_index(e);
            fn(int(ix[1]), int(ix[0]), ct[e]);
        }
    }
}

inline void tg_atomic_add(threadgroup float* addr, float val) {
    threadgroup atomic_uint* u = reinterpret_cast<threadgroup atomic_uint*>(addr);
    uint expected = atomic_load_explicit(u, memory_order_relaxed);
    while (!atomic_compare_exchange_weak_explicit(
        u, &expected, as_type<uint>(as_type<float>(expected) + val),
        memory_order_relaxed, memory_order_relaxed)) {
    }
}

// s_row[row] += sum over the row of fn(row, col, value); folds runs of one row first.
template <typename CT, typename Fn>
inline void coop_row_reduce(thread CT& ct, threadgroup float* s_row, Fn fn) {
    int cur = -1;
    float acc = 0.0f;
    for (uint16_t e = 0; e < ct.get_capacity(); ++e) {
        if (!ct.is_valid_element(e)) {
            continue;
        }
        auto ix = ct.get_multidimensional_index(e);
        const int row = int(ix[1]);
        if (row != cur) {
            if (cur >= 0) {
                tg_atomic_add(&s_row[cur], acc);
            }
            cur = row;
            acc = 0.0f;
        }
        acc += fn(row, int(ix[0]), ct[e]);
    }
    if (cur >= 0) {
        tg_atomic_add(&s_row[cur], acc);
    }
}

inline float decay_exp(float v) {
    return metal::exp(metal::clamp(v, -88.0f, 0.0f));
}

// Row / column sums of the 64 x 64 tile: s_row[i] += sum_j, s_col[j] += sum_i.
inline void tile_row_col_sums(threadgroup float* sT, threadgroup float* s_row,
                              threadgroup float* s_col, uint tid) {
    if (tid < 64u) {
        float acc = 0.0f;
        for (int j = 0; j < 64; ++j) {
            acc += sT[int(tid) * 64 + j];
        }
        s_row[tid] += acc;
    } else {
        const int j = int(tid) - 64;
        float acc = 0.0f;
        for (int i = 0; i < 64; ++i) {
            acc += sT[i * 64 + j];
        }
        s_col[j] += acc;
    }
}

struct ChunkVecs {
    threadgroup float* gam;   // gamma (in-chunk cumsum of clipped g)
    threadgroup float* eg;    // e^gamma
    threadgroup float* d;     // e^{Gamma - gamma}
    threadgroup float* b;     // beta
    threadgroup float* be;    // beta e^gamma
    threadgroup float* row;   // dgamma row terms
    threadgroup float* col;   // dgamma column terms
    threadgroup float* kdk;   // d_j k_j . (v_new dS1^T)_j
    threadgroup float* kdyw;  // k_j . dY_W_j
    threadgroup float* vdyu;  // v_j . dY_U_j
    threadgroup float* dba;   // sum_j dA_ij L_ij (k_i . k_j)
    threadgroup float* misc;  // [0] sum(S0 * dS1)
};

inline ChunkVecs chunk_vecs(threadgroup float* sv) {
    return ChunkVecs{sv, sv + 64, sv + 128, sv + 192, sv + 256, sv + 320,
                     sv + 384, sv + 448, sv + 512, sv + 576, sv + 640, sv + 704};
}

// Loads gamma / decays / beta for (b, chunk t0, head h) and zeroes the accumulators.
template <typename GPtr, typename BPtr>
inline void load_chunk_vecs(thread const ChunkVecs& cv, GPtr g, BPtr beta, ulong tok0,
                            uint H, uint h, uint tid) {
    if (tid < 64u) {
        const ulong off = (tok0 + tid) * H + h;
        const float gv = metal::clamp(float(g[off]), -88.0f, 0.0f);
        cv.gam[tid] = simd_prefix_inclusive_sum(gv);
        cv.b[tid] = float(beta[off]);
        cv.row[tid] = 0.0f;
        cv.col[tid] = 0.0f;
        cv.kdk[tid] = 0.0f;
        cv.kdyw[tid] = 0.0f;
        cv.vdyu[tid] = 0.0f;
        cv.dba[tid] = 0.0f;
    }
    if (tid == 64u) {
        cv.misc[0] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= 32u && tid < 64u) {
        cv.gam[tid] += cv.gam[31];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        const float ge = cv.gam[tid];
        cv.eg[tid] = decay_exp(ge);
        cv.d[tid] = decay_exp(cv.gam[63] - ge);
        cv.be[tid] = cv.b[tid] * cv.eg[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// A = (beta_i k_i.k_j e^{gamma_i - gamma_j})_{i > j} into the tile, then
// T = (I + A)^{-1} into t_c (device, 64 x 64) by column-parallel forward substitution.
template <bool RLX, typename KT>
inline void compute_wy_inverse(thread const ChunkVecs& cv, thread KT& tK, threadgroup float* sT,
                               device float* t_c, uint tid) {
    constexpr int K = D_STATE;
    {
        auto ct = mm<64, 64, K, false, true, RLX>(tK, tK);
        coop_each(ct, [&](int i, int j, thread float& x) {
            sT[i * 64 + j] = (j < i) ? cv.b[i] * x * decay_exp(cv.gam[i] - cv.gam[j]) : 0.0f;
        });
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        const uint j = tid;
        for (uint m = 0; m < 64u; ++m) {
            t_c[m * 64u + j] = (m == j) ? 1.0f : 0.0f;
        }
        for (uint i = j + 1u; i < 64u; ++i) {
            float acc = 0.0f;
            for (uint m = j; m < i; ++m) {
                acc = fma(sT[i * 64u + m], t_c[m * 64u + j], acc);
            }
            t_c[i * 64u + j] = -acc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
}

// -----------------------------------------------------------------------------
// 1. Prep: T = (I + A)^{-1}, M_c, R_c.
//    Outputs: M (b, nc, H_v, K, K), R (b, nc, H_v, K, V); scratch per (b, nc, H_k)
//    slot: Ts (64 x 64), X (64 x K); all fp32.
// -----------------------------------------------------------------------------
template <bool RLX, typename TIO, typename GPtr, typename BPtr, typename ParamsPtr>
inline void bwd_prep_impl(
    const device TIO* q,
    const device TIO* k,
    GPtr g,
    BPtr beta,
    const device TIO* dout,
    ParamsPtr params,
    device float* Mo,
    device float* Ro,
    device float* Ts,
    device float* Xs,
    uint3 tgid,
    uint tid,
    threadgroup float* sT,
    threadgroup float* sv)
{
    constexpr int K = D_STATE;
    constexpr int V = HEAD_DIM;
    const uint batch = params[0];
    const uint t_pad = params[1];
    const uint nc = params[2];
    const uint HV = params[3];
    const uint HK = params[4];
    const float scale = as_type<float>(params[5]);
    const uint c = tgid.x;
    const uint hk = tgid.y;
    const uint b = tgid.z;
    if (c >= nc || hk >= HK || b >= batch) {
        return;
    }
    const uint hpg = HV / HK;
    const ulong tok0 = ulong(b) * t_pad + ulong(c) * 64ul;
    const ChunkVecs cv = chunk_vecs(sv);
    const device TIO* q_c = q + (tok0 * HK + hk) * K;
    const device TIO* k_c = k + (tok0 * HK + hk) * K;
    auto tQ = dmat(q_c, 64, K, int(HK * K));
    auto tK = dmat(k_c, 64, K, int(HK * K));
    auto tT = tmat64(sT);
    device float* x_c = Xs + ((ulong(b) * nc + c) * HK + hk) * 64ul * K;
    auto tX = dmat(x_c, 64, K, K);

    for (uint hh = 0; hh < hpg; ++hh) {
        const uint h = hk * hpg + hh;
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        load_chunk_vecs(cv, g, beta, tok0, HV, h, tid);
        const ulong ch = (ulong(b) * nc + c) * HV + h;
        device float* t_c = Ts + ((ulong(b) * nc + c) * HK + hk) * 4096ul;
        auto tTo = dmat(t_c, 64, 64, 64);
        compute_wy_inverse<RLX>(cv, tK, sT, t_c, tid);

        // X = (diag(d) T diag(beta e^gamma))^T K;  M = e^Gamma I - K^T X.
        for (uint idx = tid; idx < 4096u; idx += 128u) {
            sT[idx] = cv.d[idx >> 6] * t_c[idx] * cv.be[idx & 63u];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            auto ct = mm<64, K, 64, true, false, RLX>(tT, tK);
            ct.store(tX);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        const float e_end = decay_exp(cv.gam[63]);
        for (int r0 = 0; r0 < K; r0 += 64) {
            auto tKr = dmat(k_c + r0, 64, 64, int(HK * K));
            auto ct = mm<64, K, 64, true, false, RLX>(tKr, tX);
            coop_each(ct, [&](int i, int j, thread float& v) {
                v = ((i + r0) == j ? e_end : 0.0f) - v;
            });
            auto tM = dmat(Mo + ch * ulong(K) * K + ulong(r0) * K, 64, K, K);
            ct.store(tM);
        }

        // P = (q^ k^T) * L_incl into the tile; then tile = (P T) diag(beta e^gamma).
        {
            auto ct = mm<64, 64, K, false, true, RLX>(tQ, tK);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            coop_each(ct, [&](int i, int j, thread float& v) {
                sT[i * 64 + j] = (j <= i) ? scale * v * decay_exp(cv.gam[i] - cv.gam[j]) : 0.0f;
            });
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            auto ct = mm<64, 64, 64, false, false, RLX>(tT, tTo);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            coop_each(ct, [&](int i, int j, thread float& v) { sT[i * 64 + j] = v * cv.be[j]; });
        }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        // X = Qt - (P T') K = Qt - P W;  R = X^T dO.
        {
            auto ct = mm<64, K, 64, false, false, RLX>(tT, tK);
            coop_each(ct, [&](int i, int kk, thread float& v) {
                v = cv.eg[i] * scale * float(q_c[ulong(i) * HK * K + kk]) - v;
            });
            ct.store(tX);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        auto tDO = dmat(dout + (tok0 * HV + h) * V, 64, V, int(HV * V));
        for (int r0 = 0; r0 < K; r0 += 64) {
            auto tXr = dmat(x_c + r0, 64, 64, K);
            auto ct = mm<64, V, 64, true, false, RLX>(tXr, tDO);
            auto tR = dmat(Ro + ch * ulong(K) * V + ulong(r0) * V, 64, V, V);
            ct.store(tR);
        }
    }
}

// -----------------------------------------------------------------------------
// 2. Reverse co-state scan: dS_end[c] = dS_c; dS_{c-1} = M_c dS_c + R_c.
//    M: (b, nc, H, K, K) fp32, R: (b, nc, H, K, V) fp32, dfinal: (b, H, K, V).
//    Outputs dS_end: (b, nc, H, K, V) (IO dtype or fp32), dinit: (b, H, K, V) fp32.
//    params: [0] batch [1] num_chunks [2] nheads [3] has_dfinal
//            [4] num_seqs (0 = dense) [5] chunk offset of the block
//    Varlen (num_seqs > 0): b = 1 packed batch whose sequence s owns the global chunks
//    [seq_chunks[s], seq_chunks[s + 1]); threadgroup z is the sequence. dfinal / dinit /
//    carry are per sequence. A sequence ending in or before this block starts from its
//    dfinal, one ending after it from the carry of the later block.
// -----------------------------------------------------------------------------
constant constexpr int COSTATE_VT = 32;

template <bool RLX, typename DfPtr, typename CarryPtr, typename SeqPtr, typename OutT,
          typename ParamsPtr>
inline void costate_scan_impl(
    const device float* M,
    const device float* R,
    DfPtr dfinal,
    CarryPtr carry,
    SeqPtr seq_chunks,
    ParamsPtr params,
    device OutT* dS_end,
    device float* dinit,
    uint3 tgid,
    uint tid,
    threadgroup float* sS)
{
    constexpr int K = D_STATE;
    constexpr int V = HEAD_DIM;
    constexpr int VT = COSTATE_VT;
    const uint batch = params[0];
    const uint nc = params[1];
    const uint H = params[2];
    const bool has_dfinal = params[3] != 0u;
    const uint nseq = params[4];
    const int c_base = int(params[5]);
    const uint v0 = tgid.x * uint(VT);
    const uint h = tgid.y;
    const uint s = tgid.z;
    if (s >= (nseq > 0u ? nseq : batch) || h >= H || v0 >= uint(V)) {
        return;
    }
    const uint b = nseq > 0u ? 0u : s;
    int lo = 0;
    int hi = int(nc);
    bool from_final = true;
    if (nseq > 0u) {
        const int gs = int(seq_chunks[s]);
        const int ge = int(seq_chunks[s + 1u]);
        lo = clamp(gs - c_base, 0, int(nc));
        hi = clamp(ge - c_base, 0, int(nc));
        from_final = ge <= c_base + int(nc);
    }
    const ulong head_kv = (ulong(s) * H + h) * ulong(K) * ulong(V);
    for (uint idx = tid; idx < uint(K * VT); idx += 128u) {
        const uint kk = idx / uint(VT);
        const uint vv = idx % uint(VT);
        const ulong o = head_kv + ulong(kk) * V + v0 + vv;
        sS[idx] = from_final ? (has_dfinal ? float(dfinal[o]) : 0.0f) : float(carry[o]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tS = tten_t(sS, dextents<int32_t, 2>(VT, K), array<int32_t, 2>({1, VT}));
    constexpr auto desc = matmul2d_descriptor(
        K, VT, K, false, false, RLX, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    for (int c = hi - 1; c >= lo; --c) {
        const ulong ch = (ulong(b) * nc + uint(c)) * H + h;
        const ulong off_kv = ch * ulong(K) * ulong(V);
        for (uint idx = tid; idx < uint(K * VT); idx += 128u) {
            const uint kk = idx / uint(VT);
            const uint vv = idx % uint(VT);
            dS_end[off_kv + ulong(kk) * V + v0 + vv] = OutT(sS[idx]);
        }
        auto tM = dmat(M + ch * ulong(K) * ulong(K), K, K, K);
        auto tR = dmat(R + off_kv + v0, K, VT, V);
        auto ct = op.template get_destination_cooperative_tensor<decltype(tM), decltype(tS), float>();
        ct.load(tR);
        op.run(tM, tS, ct);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ct.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint idx = tid; idx < uint(K * VT); idx += 128u) {
        const uint kk = idx / uint(VT);
        const uint vv = idx % uint(VT);
        dinit[head_kv + ulong(kk) * V + v0 + vv] = sS[idx];
    }
}

// -----------------------------------------------------------------------------
// 3. Gradients. dq / dk (b, t, H_k, K) fp32 accumulate over the heads of the group
//    (dq without the final `scale`), dv (b, t, H_v, V) IO dtype, dg / dbeta
//    (b, t, H_v) fp32. Scratch (b, nc, H_k, 64, *) fp32: T, W, U, v_new, dv_new, dW.
// -----------------------------------------------------------------------------
template <
    bool RLX,
    typename TIO,
    typename GPtr,
    typename BPtr,
    typename TS0,
    typename TDS,
    typename ParamsPtr>
inline void bwd_grad_impl(
    const device TIO* q,
    const device TIO* k,
    const device TIO* v,
    GPtr g,
    BPtr beta,
    const device TIO* dout,
    const device TS0* S0,
    const device TDS* dS1,
    ParamsPtr params,
    device float* dq,
    device float* dk,
    device TIO* dv,
    device float* dg,
    device float* dbeta,
    device float* scT,
    device float* scW,
    device float* scU,
    device float* scVN,
    device float* scDVN,
    device float* scDW,
    uint3 tgid,
    uint tid,
    threadgroup float* sT,
    threadgroup float* sv)
{
    constexpr int K = D_STATE;
    constexpr int V = HEAD_DIM;
    const uint batch = params[0];
    const uint t_pad = params[1];
    const uint nc = params[2];
    const uint HV = params[3];
    const uint HK = params[4];
    const float scale = as_type<float>(params[5]);
    const uint c = tgid.x;
    const uint hk = tgid.y;
    const uint b = tgid.z;
    if (c >= nc || hk >= HK || b >= batch) {
        return;
    }
    const uint hpg = HV / HK;
    const ulong tok0 = ulong(b) * t_pad + ulong(c) * 64ul;
    const ChunkVecs cv = chunk_vecs(sv);
    const ulong qk_off = (tok0 * HK + hk) * K;
    const device TIO* q_c = q + qk_off;
    const device TIO* k_c = k + qk_off;
    auto tQ = dmat(q_c, 64, K, int(HK * K));
    auto tK = dmat(k_c, 64, K, int(HK * K));
    auto tDQ = dmat(dq + qk_off, 64, K, int(HK * K));
    auto tDK = dmat(dk + qk_off, 64, K, int(HK * K));
    auto tT = tmat64(sT);
    const ulong slot = (ulong(b) * nc + c) * HK + hk;
    auto tW = dmat(scW + slot * 64ul * K, 64, K, K);
    auto tDW = dmat(scDW + slot * 64ul * K, 64, K, K);
    auto tU = dmat(scU + slot * 64ul * V, 64, V, V);
    auto tVN = dmat(scVN + slot * 64ul * V, 64, V, V);
    auto tDVN = dmat(scDVN + slot * 64ul * V, 64, V, V);

    for (uint hh = 0; hh < hpg; ++hh) {
        const uint h = hk * hpg + hh;
        const bool first = hh == 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        load_chunk_vecs(cv, g, beta, tok0, HV, h, tid);
        const ulong ch = (ulong(b) * nc + c) * HV + h;
        device float* t_c = scT + slot * 4096ul;
        compute_wy_inverse<RLX>(cv, tK, sT, t_c, tid);
        const ulong vh_off = (tok0 * HV + h) * V;
        const device TIO* v_c = v + vh_off;
        auto tV = dmat(v_c, 64, V, int(HV * V));
        auto tDO = dmat(dout + vh_off, 64, V, int(HV * V));
        const device TS0* s0_c = S0 + ch * ulong(V) * K;
        const device TDS* ds_c = dS1 + ch * ulong(K) * V;
        auto tS0 = dmat(s0_c, V, K, K);   // S0^T (V x K)
        auto tDS = dmat(ds_c, K, V, V);   // dS1 (K x V)

        // ---- W = (T diag(beta e^gamma)) K; U = (T diag(beta)) V; v_new = U - W S0 ----
        for (uint idx = tid; idx < 4096u; idx += 128u) {
            sT[idx] = t_c[idx] * cv.be[idx & 63u];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            auto ct = mm<64, K, 64, false, false, RLX>(tT, tK);
            ct.store(tW);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 4096u; idx += 128u) {
            sT[idx] = t_c[idx] * cv.b[idx & 63u];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            auto ct = mm<64, V, 64, false, false, RLX>(tT, tV);
            ct.store(tU);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        {
            auto ws = mm<64, V, K, false, true, RLX>(tW, tS0);
            auto u = ws;
            u.load(tU);
            for (uint16_t e = 0; e < ws.get_capacity(); ++e) {
                if (ws.is_valid_element(e)) {
                    ws[e] = u[e] - ws[e];
                }
            }
            ws.store(tVN);
        }

        // ---- P into the tile; dv_new = P^T dO + diag(d) (K dS1) -------------------
        {
            auto ct = mm<64, 64, K, false, true, RLX>(tQ, tK);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            coop_each(ct, [&](int i, int j, thread float& x) {
                sT[i * 64 + j] = (j <= i) ? scale * x * decay_exp(cv.gam[i] - cv.gam[j]) : 0.0f;
            });
        }
        {
            auto ct = mm<64, V, K, false, false, RLX>(tK, tDS);
            coop_each(ct, [&](int j, int, thread float& x) { x *= cv.d[j]; });
            ct.store(tDVN);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        mm_acc<64, V, 64, true, false, RLX>(tT, tDO, tDVN);
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

        // ---- dP = dO v_new^T: WP = dP * P (row/col sums); tile = dP * L ------------
        {
            auto ct = mm<64, 64, V, false, true, RLX>(tDO, tVN);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            coop_each(ct, [&](int i, int j, thread float& x) {
                const int idx = i * 64 + j;
                const float pm = sT[idx];
                sT[idx] = x * pm;
                x = (j <= i) ? x * decay_exp(cv.gam[i] - cv.gam[j]) : 0.0f;
            });
            threadgroup_barrier(mem_flags::mem_threadgroup);
            tile_row_col_sums(sT, cv.row, cv.col, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            coop_each(ct, [&](int i, int j, thread float& x) { sT[i * 64 + j] = x; });
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ---- dq^ = diag(e^gamma) (dO S0^T) + dPm K ----------------------------------
        {
            auto ct = mm<64, K, V, false, false, RLX>(tDO, tS0);
            coop_row_reduce(ct, cv.row, [&](int i, int kk, float y) {
                return cv.eg[i] * scale * float(q_c[ulong(i) * HK * K + kk]) * y;
            });
            coop_each(ct, [&](int i, int, thread float& x) { x *= cv.eg[i]; });
            if (!first) {
                auto prev = ct;
                prev.load(tDQ);
                for (uint16_t e = 0; e < ct.get_capacity(); ++e) {
                    if (ct.is_valid_element(e)) {
                        ct[e] += prev[e];
                    }
                }
            }
            ct.store(tDQ);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        mm_acc<64, K, 64, false, false, RLX>(tT, tK, tDQ);

        // ---- dk += diag(d) (v_new dS1^T) + (scale dPm)^T q --------------------------
        {
            auto ct = mm<64, K, V, false, true, RLX>(tVN, tDS);
            coop_row_reduce(ct, cv.kdk, [&](int j, int kk, float z) {
                return cv.d[j] * float(k_c[ulong(j) * HK * K + kk]) * z;
            });
            coop_each(ct, [&](int j, int, thread float& x) { x *= cv.d[j]; });
            if (!first) {
                auto prev = ct;
                prev.load(tDK);
                for (uint16_t e = 0; e < ct.get_capacity(); ++e) {
                    if (ct.is_valid_element(e)) {
                        ct[e] += prev[e];
                    }
                }
            }
            ct.store(tDK);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        for (uint idx = tid; idx < 4096u; idx += 128u) {
            sT[idx] *= scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mm_acc<64, K, 64, true, false, RLX>(tT, tQ, tDK);
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

        // ---- dW = -dv_new S0^T; dY_W = T^T dW; dY_U = T^T dv_new -------------------
        {
            auto ct = mm<64, K, V, false, false, RLX>(tDVN, tS0);
            coop_each(ct, [&](int, int, thread float& x) { x = -x; });
            ct.store(tDW);
        }
        for (uint idx = tid; idx < 4096u; idx += 128u) {
            sT[idx] = t_c[idx];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        {
            auto ct = mm<64, K, 64, true, false, RLX>(tT, tDW);
            threadgroup_barrier(mem_flags::mem_device);
            ct.store(tDW);  // keep dY_W for dA
            coop_row_reduce(ct, cv.kdyw, [&](int j, int kk, float y) {
                return float(k_c[ulong(j) * HK * K + kk]) * y;
            });
            coop_each(ct, [&](int j, int, thread float& x) { x *= cv.be[j]; });
            auto prev = ct;
            prev.load(tDK);
            for (uint16_t e = 0; e < ct.get_capacity(); ++e) {
                if (ct.is_valid_element(e)) {
                    ct[e] += prev[e];
                }
            }
            ct.store(tDK);
        }
        {
            auto ct = mm<64, V, 64, true, false, RLX>(tT, tDVN);
            threadgroup_barrier(mem_flags::mem_device);
            ct.store(tDVN);  // keep dY_U for dA
            coop_row_reduce(ct, cv.vdyu, [&](int j, int vv, float y) {
                return float(v_c[ulong(j) * HV * V + vv]) * y;
            });
            device TIO* dv_c = dv + vh_off;
            coop_each(ct, [&](int j, int vv, thread float& x) {
                dv_c[ulong(j) * HV * V + vv] = TIO(cv.b[j] * x);
            });
        }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

        // ---- dA = -(dY_U U^T + dY_W W^T) (strict); WA; C = beta_i dA L -------------
        {
            auto ct = mm<64, 64, V, false, true, RLX>(tDVN, tU);
            coop_each(ct, [&](int i, int j, thread float& x) { sT[i * 64 + j] = x; });
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mm_acc<64, 64, K, false, true, RLX>(tDW, tW, tT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            auto ct = mm<64, 64, K, false, true, RLX>(tK, tK);  // k_i . k_j
            coop_row_reduce(ct, cv.dba, [&](int i, int j, float kkv) {
                if (j >= i) {
                    return 0.0f;
                }
                return -sT[i * 64 + j] * decay_exp(cv.gam[i] - cv.gam[j]) * kkv;
            });
            threadgroup_barrier(mem_flags::mem_threadgroup);
            coop_each(ct, [&](int i, int j, thread float& x) {
                const int idx = i * 64 + j;
                if (j < i) {
                    const float da = -sT[idx];
                    const float l = decay_exp(cv.gam[i] - cv.gam[j]);
                    sT[idx] = da * cv.b[i] * x * l;  // dA * A
                    x = cv.b[i] * da * l;           // C
                } else {
                    sT[idx] = 0.0f;
                    x = 0.0f;
                }
            });
            threadgroup_barrier(mem_flags::mem_threadgroup);
            tile_row_col_sums(sT, cv.row, cv.col, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            coop_each(ct, [&](int i, int j, thread float& x) { sT[i * 64 + j] = x; });
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mm_acc<64, K, 64, false, false, RLX>(tT, tK, tDK);
        threadgroup_barrier(mem_flags::mem_device);
        mm_acc<64, K, 64, true, false, RLX>(tT, tK, tDK);

        // ---- sum(S0 * dS1) for the chunk-end term ------------------------------------
        {
            float acc = 0.0f;
            for (uint idx = tid; idx < uint(K * V); idx += 128u) {
                const uint kk = idx / uint(V);
                const uint vv = idx % uint(V);
                acc += float(s0_c[ulong(vv) * K + kk]) * float(ds_c[idx]);
            }
            acc = simd_sum(acc);
            if ((tid & 31u) == 0u) {
                tg_atomic_add(&cv.misc[0], acc);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ---- dgamma -> dg (reverse cumsum), dbeta -----------------------------------
        if (tid == 0u) {
            float end_term = decay_exp(cv.gam[63]) * cv.misc[0];
            for (int j = 0; j < 64; ++j) {
                end_term += cv.kdk[j];
            }
            float run = 0.0f;
            for (int i = 63; i >= 0; --i) {
                float dgam = cv.row[i] - cv.col[i] - cv.kdk[i] + cv.be[i] * cv.kdyw[i];
                if (i == 63) {
                    dgam += end_term;
                }
                run += dgam;
                const ulong off = (tok0 + uint(i)) * HV + h;
                const float graw = float(g[off]);
                dg[off] = (graw >= -88.0f && graw <= 0.0f) ? run : 0.0f;
                dbeta[off] = cv.vdyu[i] + cv.eg[i] * cv.kdyw[i] + cv.dba[i];
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 4. Forward prep. Outputs Mf (b, nc, H_v, K, K), Rf (b, nc, H_v, K, V),
//    E (b, nc, H_v, 64, K), PU (b, nc, H_v, 64, V), all fp32; scratch per
//    (b, nc, H_k) slot: Ts (64 x 64), scW (64 x K), scU (64 x V).
// -----------------------------------------------------------------------------
template <bool RLX, typename TIO, typename GPtr, typename BPtr, typename ParamsPtr>
inline void fwd_prep_impl(
    const device TIO* q,
    const device TIO* k,
    const device TIO* v,
    GPtr g,
    BPtr beta,
    ParamsPtr params,
    device float* Mf,
    device float* Rf,
    device float* Eo,
    device float* PUo,
    device float* Ts,
    device float* scW,
    device float* scU,
    uint3 tgid,
    uint tid,
    threadgroup float* sT,
    threadgroup float* sv)
{
    constexpr int K = D_STATE;
    constexpr int V = HEAD_DIM;
    const uint batch = params[0];
    const uint t_pad = params[1];
    const uint nc = params[2];
    const uint HV = params[3];
    const uint HK = params[4];
    const float scale = as_type<float>(params[5]);
    const uint c = tgid.x;
    const uint hk = tgid.y;
    const uint b = tgid.z;
    if (c >= nc || hk >= HK || b >= batch) {
        return;
    }
    const uint hpg = HV / HK;
    const ulong tok0 = ulong(b) * t_pad + ulong(c) * 64ul;
    const ChunkVecs cv = chunk_vecs(sv);
    const device TIO* q_c = q + (tok0 * HK + hk) * K;
    const device TIO* k_c = k + (tok0 * HK + hk) * K;
    auto tQ = dmat(q_c, 64, K, int(HK * K));
    auto tK = dmat(k_c, 64, K, int(HK * K));
    auto tT = tmat64(sT);
    const ulong slot = (ulong(b) * nc + c) * HK + hk;
    device float* t_c = Ts + slot * 4096ul;
    device float* w_c = scW + slot * 64ul * K;
    device float* u_c = scU + slot * 64ul * V;
    auto tW = dmat(w_c, 64, K, K);
    auto tU = dmat(u_c, 64, V, V);

    for (uint hh = 0; hh < hpg; ++hh) {
        const uint h = hk * hpg + hh;
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        load_chunk_vecs(cv, g, beta, tok0, HV, h, tid);
        const ulong ch = (ulong(b) * nc + c) * HV + h;
        auto tV = dmat(v + (tok0 * HV + h) * V, 64, V, int(HV * V));
        compute_wy_inverse<RLX>(cv, tK, sT, t_c, tid);

        // W = T diag(beta e^gamma) K;  U = T diag(beta) V.
        for (uint idx = tid; idx < 4096u; idx += 128u) {
            sT[idx] = t_c[idx] * cv.be[idx & 63u];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            auto ct = mm<64, K, 64, false, false, RLX>(tT, tK);
            ct.store(tW);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 4096u; idx += 128u) {
            sT[idx] = t_c[idx] * cv.b[idx & 63u];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            auto ct = mm<64, V, 64, false, false, RLX>(tT, tV);
            ct.store(tU);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

        // P into the tile; E = Qt - P W; PU = P U.
        {
            auto ct = mm<64, 64, K, false, true, RLX>(tQ, tK);
            coop_each(ct, [&](int i, int j, thread float& x) {
                sT[i * 64 + j] = (j <= i) ? scale * x * decay_exp(cv.gam[i] - cv.gam[j]) : 0.0f;
            });
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            auto ct = mm<64, K, 64, false, false, RLX>(tT, tW);
            coop_each(ct, [&](int i, int kk, thread float& x) {
                x = cv.eg[i] * scale * float(q_c[ulong(i) * HK * K + kk]) - x;
            });
            auto tE = dmat(Eo + ch * 64ul * K, 64, K, K);
            ct.store(tE);
        }
        {
            auto ct = mm<64, V, 64, false, false, RLX>(tT, tU);
            auto tPU = dmat(PUo + ch * 64ul * V, 64, V, V);
            ct.store(tPU);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

        // Scale W, U rows by d = e^{Gamma - gamma}: Mf = e^Gamma I - K^T (dW), Rf = K^T (dU).
        for (uint idx = tid; idx < uint(64 * K); idx += 128u) {
            w_c[idx] *= cv.d[idx / uint(K)];
        }
        for (uint idx = tid; idx < uint(64 * V); idx += 128u) {
            u_c[idx] *= cv.d[idx / uint(V)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        const float e_end = decay_exp(cv.gam[63]);
        for (int r0 = 0; r0 < K; r0 += 64) {
            auto tKr = dmat(k_c + r0, 64, 64, int(HK * K));
            {
                auto ct = mm<64, K, 64, true, false, RLX>(tKr, tW);
                coop_each(ct, [&](int i, int j, thread float& x) {
                    x = ((i + r0) == j ? e_end : 0.0f) - x;
                });
                auto tM = dmat(Mf + ch * ulong(K) * K + ulong(r0) * K, 64, K, K);
                ct.store(tM);
            }
            {
                auto ct = mm<64, V, 64, true, false, RLX>(tKr, tU);
                auto tR = dmat(Rf + ch * ulong(K) * V + ulong(r0) * V, 64, V, V);
                ct.store(tR);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 5. Forward scan over chunks for one (V tile, head, batch): writes the chunk-start
//    checkpoint (lossless or int8_sym_g64 + fp32 anchors, layout (b, nc, H, V, K)),
//    the output tile o = E_c S + PU_c, then S = Mf_c S + Rf_c.
//    Runs on a block of chunks; init / final states are fp32 (b, H, K, V) so blocks
//    chain. params: [0] batch [1] t_pad (block) [2] num_chunks (block) [3] H
//    [4] has_init [5] chunk offset of the block [6] anchor_every [7] seed
//    [8] num_seqs (0 = dense)
//    Varlen (num_seqs > 0): b = 1 packed batch, sequence s = threadgroup z owns the
//    global chunks [seq_chunks[s], seq_chunks[s + 1]). init / final / carry are per
//    sequence; a sequence starting in or after this block starts from its init state,
//    one that started earlier from the carry (final state of the previous block).
//    int8 checkpoints of a sequence's first chunk (its exact init state, which the
//    backward reads from the init instead) and of the padding chunks after the real ones
//    (seq_chunks[num_seqs + 1], owned by the last sequence) do not feed the rounded
//    state back, so the packed layout adds no rounding over the dense one.
//    WITH_OUT = false (fwd_scan_state_impl): only the state recurrence and its
//    checkpoints; Eo / PUo / out are not touched (the RWKV-7 chunked backward, which
//    only needs the chunk start states).
// -----------------------------------------------------------------------------
template <bool RLX, bool WITH_OUT, typename InitPtr, typename CarryPtr, typename SeqPtr,
          typename ParamsPtr>
inline void fwd_scan_core(
    const device float* Mf,
    const device float* Rf,
    const device float* Eo,
    const device float* PUo,
    InitPtr init_state,
    CarryPtr carry,
    SeqPtr seq_chunks,
    ParamsPtr params,
    device IOStorageT* out,
    device float* final_state,
    device void* ckpt_state,
    device half* ckpt_scales,
    device float* ckpt_anchors,
    uint3 tgid,
    uint tid,
    threadgroup float* sS)
{
    constexpr int K = D_STATE;
    constexpr int V = HEAD_DIM;
    constexpr int VT = COSTATE_VT;
    const uint batch = params[0];
    const uint t_pad = params[1];
    const uint nc = params[2];
    const uint H = params[3];
    const bool has_init = params[4] != 0u;
    const uint c_base = params[5];
    const uint anchor_every = params[6];
    const uint seed = params[7];
    const uint nseq = params[8];
    const uint v0 = tgid.x * uint(VT);
    const uint h = tgid.y;
    const uint s = tgid.z;
    if (s >= (nseq > 0u ? nseq : batch) || h >= H || v0 >= uint(V)) {
        return;
    }
    (void)anchor_every;
    (void)seed;
    (void)ckpt_scales;
    (void)ckpt_anchors;
    const uint b = nseq > 0u ? 0u : s;
    uint lo = 0u;
    uint hi = nc;
    bool from_init = true;
    uint real_end = 0xFFFFFFFFu;
    uint seq_first = 0xFFFFFFFFu;
    if (nseq > 0u) {
        real_end = uint(seq_chunks[nseq + 1u]);
        seq_first = uint(seq_chunks[s]);
        const int gs = int(seq_chunks[s]);
        const int ge = int(seq_chunks[s + 1u]);
        lo = uint(clamp(gs - int(c_base), 0, int(nc)));
        hi = uint(clamp(ge - int(c_base), 0, int(nc)));
        from_init = gs >= int(c_base);
    }
    const ulong head_kv = (ulong(s) * H + h) * ulong(K) * ulong(V);
    for (uint idx = tid; idx < uint(K * VT); idx += 128u) {
        const uint kk = idx / uint(VT);
        const uint vv = idx % uint(VT);
        const ulong o = head_kv + ulong(kk) * V + v0 + vv;
        sS[idx] = from_init ? (has_init ? float(init_state[o]) : 0.0f) : float(carry[o]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tS = tten_t(sS, dextents<int32_t, 2>(VT, K), array<int32_t, 2>({1, VT}));
    constexpr auto d_state = matmul2d_descriptor(
        K, VT, K, false, false, RLX, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d_state, execution_simdgroups<4>> op_s;
    constexpr auto d_out = matmul2d_descriptor(
        64, VT, K, false, false, RLX, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d_out, execution_simdgroups<4>> op_o;

    for (uint c = lo; c < hi; ++c) {
        const ulong ch = (ulong(b) * nc + c) * H + h;
        const ulong ck_base = ch * ulong(V) * ulong(K);  // (V, K) checkpoint block
        // ---- checkpoint S_{c-1} ------------------------------------------------------
#if STATE_QUANT_ID == 1
        const uint safe_anchor = (anchor_every > 0u) ? anchor_every : 8u;
        if (((c_base + c) % safe_anchor) == 0u) {
            const uint num_anchors = (nc + safe_anchor - 1u) / safe_anchor;
            const ulong a_base =
                ((ulong(b) * num_anchors + c / safe_anchor) * H + h) * ulong(V) * ulong(K);
            for (uint idx = tid; idx < uint(K * VT); idx += 128u) {
                const uint kk = idx / uint(VT);
                const uint vv = idx % uint(VT);
                ckpt_anchors[a_base + ulong(v0 + vv) * K + kk] = sS[idx];
            }
        } else {
            device char* qdata = reinterpret_cast<device char*>(ckpt_state);
            constexpr uint gpv = uint(K) / 64u;
            const uint sg = tid >> 5u;
            const uint lane = tid & 31u;
            for (uint gi = sg; gi < uint(VT) * gpv; gi += 4u) {
                const uint vv = gi / gpv;
                const uint gs = gi % gpv;
                const uint m0 = gs * 64u + 2u * lane;
                const float2 vals = float2(sS[m0 * uint(VT) + vv], sS[(m0 + 1u) * uint(VT) + vv]);
                const float2 deq = encode_int8_sym_g64(
                    vals,
                    qdata + ck_base + ulong(v0 + vv) * K + gs * 64u,
                    ckpt_scales + ch * ulong(V) * gpv + ulong(v0 + vv) * gpv + gs,
                    lane, true, seed, (c_base + c) * H + h, (v0 + vv) * gpv + gs);
                if (c_base + c < real_end && c_base + c != seq_first) {
                    sS[m0 * uint(VT) + vv] = deq.x;
                    sS[(m0 + 1u) * uint(VT) + vv] = deq.y;
                }
            }
        }
#else
        {
            device IOStorageT* ck = reinterpret_cast<device IOStorageT*>(ckpt_state);
            for (uint idx = tid; idx < uint(K * VT); idx += 128u) {
                const uint kk = idx / uint(VT);
                const uint vv = idx % uint(VT);
                ck[ck_base + ulong(v0 + vv) * K + kk] = float_to_io(sS[idx]);
            }
        }
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

        // ---- o = E_c S + PU_c --------------------------------------------------------
        if (WITH_OUT) {
            auto tE = dmat(Eo + ch * 64ul * K, 64, K, K);
            auto tPU = dmat(PUo + ch * 64ul * V + v0, 64, VT, V);
            auto ct = op_o.template get_destination_cooperative_tensor<decltype(tE), decltype(tS), float>();
            ct.load(tPU);
            op_o.run(tE, tS, ct);
            device IOStorageT* o_c = out + ((ulong(b) * t_pad + ulong(c) * 64ul) * H + h) * V + v0;
            coop_each(ct, [&](int i, int vv, thread float& x) {
                o_c[ulong(i) * H * V + vv] = float_to_io(x);
            });
        }
        // ---- S = Mf_c S + Rf_c -------------------------------------------------------
        {
            auto tM = dmat(Mf + ch * ulong(K) * K, K, K, K);
            auto tR = dmat(Rf + ch * ulong(K) * V + v0, K, VT, V);
            auto ct = op_s.template get_destination_cooperative_tensor<decltype(tM), decltype(tS), float>();
            ct.load(tR);
            op_s.run(tM, tS, ct);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ct.store(tS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint idx = tid; idx < uint(K * VT); idx += 128u) {
        const uint kk = idx / uint(VT);
        const uint vv = idx % uint(VT);
        final_state[head_kv + ulong(kk) * V + v0 + vv] = sS[idx];
    }
}

template <bool RLX, typename InitPtr, typename CarryPtr, typename SeqPtr, typename ParamsPtr>
inline void fwd_scan_impl(
    const device float* Mf,
    const device float* Rf,
    const device float* Eo,
    const device float* PUo,
    InitPtr init_state,
    CarryPtr carry,
    SeqPtr seq_chunks,
    ParamsPtr params,
    device IOStorageT* out,
    device float* final_state,
    device void* ckpt_state,
    device half* ckpt_scales,
    device float* ckpt_anchors,
    uint3 tgid,
    uint tid,
    threadgroup float* sS)
{
    fwd_scan_core<RLX, true>(
        Mf, Rf, Eo, PUo, init_state, carry, seq_chunks, params, out, final_state,
        ckpt_state, ckpt_scales, ckpt_anchors, tgid, tid, sS);
}

// State-only scan (no outputs); lossless checkpoints only.
#if STATE_QUANT_ID != 1
template <bool RLX, typename InitPtr, typename CarryPtr, typename SeqPtr, typename ParamsPtr>
inline void fwd_scan_state_impl(
    const device float* Mf,
    const device float* Rf,
    InitPtr init_state,
    CarryPtr carry,
    SeqPtr seq_chunks,
    ParamsPtr params,
    device float* final_state,
    device void* ckpt_state,
    uint3 tgid,
    uint tid,
    threadgroup float* sS)
{
    fwd_scan_core<RLX, false>(
        Mf, Rf, Mf, Rf, init_state, carry, seq_chunks, params,
        static_cast<device IOStorageT*>(nullptr), final_state, ckpt_state,
        static_cast<device half*>(nullptr), static_cast<device float*>(nullptr),
        tgid, tid, sS);
}
#endif

}  // namespace ma_dn_tc
