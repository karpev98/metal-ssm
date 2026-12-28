// =============================================================================
// mlstm_tc.metal
//   Chunk-parallel xLSTM mLSTM forward for large heads on Metal 4 tensor ops
//   (MetalPerformancePrimitives matmul2d).  Beck et al., "xLSTM: Extended Long
//   Short-Term Memory" (arXiv:2405.04517).
//   K = D_STATE = query / key dim per head, V = HEAD_DIM = value dim per head.
//
//   The matrix memory C and the normalizer n are kept scaled by e^{-m}.  Per 64-token
//   chunk of one (batch, head), with the state (S, n, m_in) before the chunk,
//   b_t = sum_{r <= t} lf_r and the chunk-local stabilizer
//     mu_t = max(lf_t + mu_{t-1}, i_t)                (mu_{-1} = -1e30: nothing before)
//     D[t, u] = exp(b_t - b_u + i_u - mu_t), u <= t   (accumulated from its own start,
//                                                      not as a difference of sums)
//     P = scale * (Q K^T) * D                         (64 x 64, independent of the state)
//   the true stabilizer is m_t = max(b_t + m_in, mu_t), and with
//     a_t = exp(b_t + m_in - m_t),  rho_t = exp(mu_t - m_t)        (both <= 1)
//   the scaled outputs and the state after the chunk are
//     y_t  = a_t * scale * (Q S)_t + rho_t * (P V)_t
//     qn_t = a_t * scale * (Q n)_t + rho_t * rowsum(P)_t
//     S'   = a_63 S + rho_63 K^T diag(D[63, :]) V,     n' likewise with V = 1
//     h_t  = y_t / (max(|qn_t|, e^{-m_t}) + eps)
//
//   Kernels:
//     1) mlstm_tc_prep   P and (b, mu, D[63, :], rowsum(P)) per chunk; one threadgroup
//                        per (chunk, head, batch), all chunks at once.
//     2) mlstm_tc_scan   walks the chunks for one tile of VT value columns of one
//                        (head, batch) with the state tile in threadgroup memory:
//                        y (fp32, not yet divided) and the final C.  One more tile per
//                        (head, batch) carries n: it writes 1 / (max(|qn|, e^{-m}) + eps)
//                        per token and the final n and m.  (Carrying n in every tile
//                        instead costs more than the one multiply it saves: the tensor
//                        ops take widths in multiples of 8 only.)
//   A last partial chunk is read from separate 64-token buffers, padded with lf = 0 and
//   i = -1e30 (no decay, no input), so the state stays put over the padding.
//
//   Layouts: q, k (B, T, H, K) and v (B, T, H, V) in the IO dtype; lf, ig (B, T, H) fp32;
//   tails (B, 64, H, ...);  P (B, NC, H, 64, 64), gv (B, NC, H, 4, 64) fp32;
//   c0 / cfin (B, H, K, V), n0 / nfin (B, H, K), m0 / mfin (B, H), y (B, T, H, V),
//   rden (B, T, H) fp32;  h = y * rden.
//   params: [0] B [1] T [2] H [3] has_state [4] scale bits [5] eps bits [6] NC
//   Launch: threadgroup_size = (128, 1, 1); threadgroups (NC, H, B) for prep and
//   (V / VT + 1, H, B) for scan.  V must be a multiple of VT.
// =============================================================================

#include "common/traits.h"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

namespace ma_mlstm_tc {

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

inline tten_t tmat(threadgroup float* ptr, int rows, int cols) {
    return tten_t(ptr, dextents<int32_t, 2>(cols, rows), array<int32_t, 2>({1, cols}));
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

// exp for log weights that are <= 0 up to rounding; far below fp32 range it is 0.
inline float w_exp(float v) {
    return v < -87.0f ? 0.0f : metal::exp(metal::min(v, 0.0f));
}

// Value columns per scan threadgroup: (K + 128) * VT + 192 floats must fit in 32 KB of
// threadgroup memory (K <= 864 with VT = 8).
constant constexpr int SCAN_VT = (D_STATE <= 96) ? 32 : ((D_STATE <= 352) ? 16 : 8);

// -----------------------------------------------------------------------------
// 1. Chunk prep: P and the chunk vectors gv = (b, mu, D[63, :], rowsum(P)).
//    Threadgroup memory: sD 64 * 64, sv 2 * 64 floats.
// -----------------------------------------------------------------------------
template <bool RLX, typename TIO, typename F32Ptr, typename ParamsPtr>
inline void prep_impl(
    const device TIO* q,
    const device TIO* k,
    F32Ptr lf,
    F32Ptr ig,
    const device TIO* q_tail,
    const device TIO* k_tail,
    F32Ptr lf_tail,
    F32Ptr ig_tail,
    ParamsPtr params,
    device float* P,
    device float* gv,
    uint3 tgid,
    uint tid,
    threadgroup float* sD,
    threadgroup float* sv)
{
    constexpr int K = D_STATE;
    const uint B = params[0];
    const uint T = params[1];
    const uint H = params[2];
    const float scale = as_type<float>(params[4]);
    const uint nc = params[6];
    const uint c = tgid.x;
    const uint h = tgid.y;
    const uint b = tgid.z;
    if (c >= nc || h >= H || b >= B) {
        return;
    }
    const bool tail = (c + 1u) * 64u > T;
    const ulong tok0 = tail ? ulong(b) * 64ul : ulong(b) * T + ulong(c) * 64ul;
    const device TIO* q_c = (tail ? q_tail : q) + (tok0 * H + h) * K;
    const device TIO* k_c = (tail ? k_tail : k) + (tok0 * H + h) * K;
    const ulong slot = (ulong(b) * nc + c) * H + h;
    device float* p_c = P + slot * 4096ul;
    device float* gv_c = gv + slot * 256ul;
    threadgroup float* s_w = sv;
    threadgroup float* s_g = sv + 64;

    if (tid == 0u) {
        float bb = 0.0f;
        float mu = -1e30f;
        ulong g = tok0 * H + h;
        for (uint t = 0; t < 64u; ++t, g += H) {
            const float l = tail ? float(lf_tail[g]) : float(lf[g]);
            const float i = tail ? float(ig_tail[g]) : float(ig[g]);
            const float mu_new = metal::max(l + mu, i);
            bb += l;
            s_w[t] = l + mu - mu_new;
            s_g[t] = i - mu_new;
            gv_c[t] = bb;
            gv_c[64u + t] = mu_new;
            mu = mu_new;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        const uint u = tid;
        float ld = s_g[u];
        float d = 0.0f;
        for (uint t = 0; t < 64u; ++t) {
            if (t < u) {
                sD[t * 64u + u] = 0.0f;
                continue;
            }
            if (t > u) {
                ld += s_w[t];
            }
            d = w_exp(ld);
            sD[t * 64u + u] = d;
        }
        gv_c[128u + u] = d;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tQ = dmat(q_c, 64, K, int(H * K));
    auto tK = dmat(k_c, 64, K, int(H * K));
    constexpr auto d_qk = matmul2d_descriptor(64, 64, K, false, true, RLX);
    matmul2d<d_qk, execution_simdgroups<4>> op;
    auto ct = op.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
    op.run(tQ, tK, ct);
    coop_each(ct, [&](int i, int j, thread float& x) {
        const float p = scale * x * sD[i * 64 + j];
        p_c[i * 64 + j] = p;
        sD[i * 64 + j] = p;
    });
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        float rs = 0.0f;
        for (uint j = 0; j < 64u; ++j) {
            rs += sD[tid * 64u + j];
        }
        gv_c[192u + tid] = rs;
    }
}

// -----------------------------------------------------------------------------
// 2. Scan over the chunks for one (value tile, head, batch); tile V / VT carries n in
//    its first column.  The state tile is stored transposed, VT x K.
//    Threadgroup memory: sS VT * K, sVd 64 * VT, sO 64 * VT, sAR 3 * 64 floats.
// -----------------------------------------------------------------------------
template <bool RLX, int VT, int SG, typename TIO, typename F32Ptr, typename ParamsPtr>
inline void scan_impl(
    const device TIO* q,
    const device TIO* k,
    const device TIO* v,
    const device TIO* q_tail,
    const device TIO* k_tail,
    const device TIO* v_tail,
    const device float* P,
    const device float* gv,
    F32Ptr c0,
    F32Ptr n0,
    F32Ptr m0,
    ParamsPtr params,
    device float* y,
    device float* rden,
    device float* cfin,
    device float* nfin,
    device float* mfin,
    uint3 tgid,
    uint tid,
    threadgroup float* sS,
    threadgroup float* sVd,
    threadgroup float* sO,
    threadgroup float* sAR)
{
    constexpr int K = D_STATE;
    constexpr int V = HEAD_DIM;
    constexpr uint NT = uint(V / VT);
    constexpr uint NTH = uint(32 * SG);
    const uint B = params[0];
    const uint T = params[1];
    const uint H = params[2];
    const bool has_state = params[3] != 0u;
    const float scale = as_type<float>(params[4]);
    const float eps = as_type<float>(params[5]);
    const uint nc = params[6];
    const uint x = tgid.x;
    const uint h = tgid.y;
    const uint b = tgid.z;
    if (x > NT || h >= H || b >= B) {
        return;
    }
    const bool is_n = x == NT;
    const uint v0 = x * uint(VT);
    const ulong bh = ulong(b) * H + h;
    threadgroup float* sA = sAR;
    threadgroup float* sR = sAR + 64;
    threadgroup float* sM = sAR + 128;

    for (uint idx = tid; idx < uint(K * VT); idx += NTH) {
        const uint j = idx / uint(K);
        const uint kk = idx % uint(K);
        float s = 0.0f;
        if (has_state) {
            if (is_n) {
                s = (j == 0u) ? float(n0[bh * K + kk]) : 0.0f;
            } else {
                s = float(c0[(bh * K + kk) * V + v0 + j]);
            }
        }
        sS[idx] = s;
    }
    float m_in = has_state ? float(m0[bh]) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tS = tmat(sS, VT, K);
    auto tVd = tmat(sVd, 64, VT);
    auto tO = tmat(sO, 64, VT);
    constexpr auto d_qs = matmul2d_descriptor(64, VT, K, false, true, RLX);
    matmul2d<d_qs, execution_simdgroups<SG>> op_qs;
    constexpr auto d_pv = matmul2d_descriptor(64, VT, 64, false, false, RLX);
    matmul2d<d_pv, execution_simdgroups<SG>> op_pv;
    constexpr auto d_kv = matmul2d_descriptor(
        VT, K, 64, true, false, RLX, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d_kv, execution_simdgroups<SG>> op_kv;

    for (uint c = 0; c < nc; ++c) {
        const bool tail = (c + 1u) * 64u > T;
        const ulong tok0 = tail ? ulong(b) * 64ul : ulong(b) * T + ulong(c) * 64ul;
        const device TIO* q_c = (tail ? q_tail : q) + (tok0 * H + h) * K;
        const device TIO* k_c = (tail ? k_tail : k) + (tok0 * H + h) * K;
        const device TIO* v_c = (tail ? v_tail : v) + (tok0 * H + h) * V + (is_n ? 0u : v0);
        const ulong slot = (ulong(b) * nc + c) * H + h;
        const device float* p_c = P + slot * 4096ul;
        const device float* gv_c = gv + slot * 256ul;
        const ulong out_tok = ulong(b) * T + ulong(c) * 64ul;
        const uint valid = metal::min(64u, T - c * 64u);

        const float b_last = gv_c[63];
        const float mu_last = gv_c[127];
        const float m_last = metal::max(b_last + m_in, mu_last);
        const float a_last = w_exp(b_last + m_in - m_last);
        const float r_last = w_exp(mu_last - m_last);
        if (tid < 64u) {
            const float bt = gv_c[tid];
            const float mut = gv_c[64u + tid];
            const float mt = metal::max(bt + m_in, mut);
            sA[tid] = scale * w_exp(bt + m_in - mt);
            sR[tid] = w_exp(mut - mt);
            sM[tid] = mt;
        }
        for (uint idx = tid; idx < uint(64 * VT); idx += NTH) {
            const uint u = idx / uint(VT);
            const uint j = idx % uint(VT);
            const float wgt = r_last * gv_c[128u + u];
            if (is_n) {
                sVd[idx] = (j == 0u) ? wgt : 0.0f;
            } else {
                sVd[idx] = wgt * float(v_c[ulong(u) * H * V + j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ---- a_t * scale * (Q S)_t into sO ---------------------------------------------
        {
            auto tQ = dmat(q_c, 64, K, int(H * K));
            auto ct = op_qs.template get_destination_cooperative_tensor<
                decltype(tQ), decltype(tS), float>();
            op_qs.run(tQ, tS, ct);
            coop_each(ct, [&](int i, int j, thread float& val) {
                (void)j;
                val *= sA[i];
            });
            ct.store(tO);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ---- + rho_t * (P V)_t ----------------------------------------------------------
        if (!is_n) {
            auto tP = dmat(p_c, 64, 64, 64);
            auto tV = dmat(v_c, 64, VT, int(H * V));
            auto ct = op_pv.template get_destination_cooperative_tensor<
                decltype(tP), decltype(tV), float>();
            op_pv.run(tP, tV, ct);
            device float* y_c = y + (out_tok * H + h) * V + v0;
            coop_each(ct, [&](int i, int j, thread float& val) {
                if (uint(i) < valid) {
                    y_c[ulong(i) * H * V + j] = sR[i] * val + sO[i * VT + j];
                }
            });
        } else if (tid < valid) {
            const float qn = sR[tid] * gv_c[192u + tid] + sO[tid * uint(VT)];
            const float floor_m = metal::exp(metal::min(-sM[tid], 88.0f));
            rden[(out_tok + tid) * H + h] = 1.0f / (metal::max(metal::abs(qn), floor_m) + eps);
        }

        // ---- S = a_63 S + rho_63 (diag(D[63, :]) V)^T K  (S stored as VT x K) -----------
        {
            auto tK = dmat(k_c, 64, K, int(H * K));
            auto ct = op_kv.template get_destination_cooperative_tensor<
                decltype(tVd), decltype(tK), float>();
            ct.load(tS);
            coop_each(ct, [&](int i, int j, thread float& val) {
                (void)i;
                (void)j;
                val *= a_last;
            });
            op_kv.run(tVd, tK, ct);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ct.store(tS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        m_in = m_last;
    }

    for (uint idx = tid; idx < uint(K * VT); idx += NTH) {
        const uint j = idx / uint(K);
        const uint kk = idx % uint(K);
        if (!is_n) {
            cfin[(bh * K + kk) * V + v0 + j] = sS[idx];
        } else if (j == 0u) {
            nfin[bh * K + kk] = sS[idx];
        }
    }
    if (is_n && tid == 0u) {
        mfin[bh] = m_in;
    }
}

}  // namespace ma_mlstm_tc

// -----------------------------------------------------------------------------
// PyTorch MPS entry points (METAL_SSM_TORCH_KERNEL == 1).
// Suffix _r1 = relaxed (TF32) tensor ops, _r0 = full fp32.
// -----------------------------------------------------------------------------

#if METAL_SSM_TORCH_KERNEL

#define MA_MLSTM_TC_TORCH_ENTRIES(SUF, RLX)                                                  \
kernel void mlstm_tc_prep_##SUF(                                                             \
    const device IOStorageT* q [[buffer(0)]], const device IOStorageT* k [[buffer(1)]],      \
    const device float* lf [[buffer(2)]], const device float* ig [[buffer(3)]],              \
    const device IOStorageT* q_tail [[buffer(4)]],                                           \
    const device IOStorageT* k_tail [[buffer(5)]],                                           \
    const device float* lf_tail [[buffer(6)]], const device float* ig_tail [[buffer(7)]],    \
    const device uint* params [[buffer(8)]], device float* P [[buffer(9)]],                  \
    device float* gv [[buffer(10)]],                                                         \
    uint3 tgid [[threadgroup_position_in_grid]],                                             \
    uint tid [[thread_index_in_threadgroup]])                                                \
{                                                                                            \
    threadgroup float sD[64 * 64];                                                           \
    threadgroup float sv[2 * 64];                                                            \
    ma_mlstm_tc::prep_impl<RLX>(q, k, lf, ig, q_tail, k_tail, lf_tail, ig_tail, params,      \
                                P, gv, tgid, tid, sD, sv);                                   \
}                                                                                            \
kernel void mlstm_tc_scan_##SUF(                                                             \
    const device IOStorageT* q [[buffer(0)]], const device IOStorageT* k [[buffer(1)]],      \
    const device IOStorageT* v [[buffer(2)]], const device IOStorageT* q_tail [[buffer(3)]], \
    const device IOStorageT* k_tail [[buffer(4)]],                                           \
    const device IOStorageT* v_tail [[buffer(5)]],                                           \
    const device float* P [[buffer(6)]], const device float* gv [[buffer(7)]],               \
    const device float* c0 [[buffer(8)]], const device float* n0 [[buffer(9)]],              \
    const device float* m0 [[buffer(10)]], const device uint* params [[buffer(11)]],         \
    device float* y [[buffer(12)]], device float* rden [[buffer(13)]],                       \
    device float* cfin [[buffer(14)]], device float* nfin [[buffer(15)]],                    \
    device float* mfin [[buffer(16)]],                                                       \
    uint3 tgid [[threadgroup_position_in_grid]],                                             \
    uint tid [[thread_index_in_threadgroup]])                                                \
{                                                                                            \
    threadgroup float sS[D_STATE * ma_mlstm_tc::SCAN_VT];                                    \
    threadgroup float sVd[64 * ma_mlstm_tc::SCAN_VT];                                        \
    threadgroup float sO[64 * ma_mlstm_tc::SCAN_VT];                                         \
    threadgroup float sAR[3 * 64];                                                           \
    ma_mlstm_tc::scan_impl<RLX, ma_mlstm_tc::SCAN_VT, 4>(                                    \
        q, k, v, q_tail, k_tail, v_tail, P, gv, c0, n0, m0, params, y, rden, cfin, nfin,     \
        mfin, tgid, tid, sS, sVd, sO, sAR);                                                  \
}

MA_MLSTM_TC_TORCH_ENTRIES(r0, false)
MA_MLSTM_TC_TORCH_ENTRIES(r1, true)

#endif  // METAL_SSM_TORCH_KERNEL
