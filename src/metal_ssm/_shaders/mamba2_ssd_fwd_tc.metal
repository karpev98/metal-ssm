// =============================================================================
// mamba2_ssd_fwd_tc.metal
//   Chunk-parallel Mamba-2 SSD forward on Metal 4 tensor ops
//   (MetalPerformancePrimitives matmul2d), for calls that need no gradient.
//   N = D_STATE, P = HEAD_DIM; dense batches (no cu_seqlens / seq_idx).
//
//   Per head, with dt_t the effective step (bias, softplus, clamp) and
//   la_t = clamp(dt_t * A, -88, 0):
//     S_t = e^{la_t} S_{t-1} + dt_t x_t B_t^T          (P x N)
//     y_t = S_t C_t + D x_t                            (times silu(z_t) with z)
//   Per 64-token chunk, with S the state before the chunk:
//     L[t, u] = exp(la_{u+1} + ... + la_t) for u <= t  (accumulated, not a difference
//                                                       of prefix sums)
//     M       = (C B^T) * L * dt_u                     (64 x 64, independent of S)
//     a_t     = exp(la_0 + ... + la_t),   w_u = L[63, u] * dt_u
//     y_t     = a_t (C S^T)_t + (M X)_t
//     S'      = a_63 S + (diag(w) X)^T B
//
//   Kernels:
//     1) mamba2_tc_cb    C B^T per (chunk, group, batch).
//     2) mamba2_tc_prep  M and gv = (a, w) per (chunk, head, batch); thread u owns
//                        column u.
//     3) mamba2_tc_scan  walks the chunks for one tile of VT head channels of one
//                        (head, batch) with the state tile in threadgroup memory.
//   A last partial chunk is read from separate 64-token buffers; its padding has
//   dt = 0 (no decay, no input), so the state stays put.
//
//   Layouts: x, z, y (B, T, H, P), dt (B, T, H), Bm, Cm (B, T, G, N) in the IO dtype;
//   tails (B, 64, ...); A, dt_bias (H) and D (H) or (H, P) fp32;
//   cb (B, NC, G, 64, 64), M (B, NC, H, 64, 64), gv (B, NC, H, 2, 64) fp32;
//   init / fin (B, H, P, N) fp32.
//   params: [0] B [1] T [2] H [3] heads per group [4] d_mode [5] has_z
//           [6] has_dt_bias [7] dt_softplus [8] dt_min bits [9] dt_max bits
//           [10] has_init [11] NC
//   Launch: threadgroups (NC, G, B) x 128 threads for cb, (NC, H, B) x 64 for prep,
//   (P / VT, H, B) x 128 for scan.  P must be a multiple of VT, N of 16.
// =============================================================================

#include "common/traits.h"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

namespace ma_mamba2_fwd_tc {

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

// exp for log weights that are <= 0; far below fp32 range it is 0.
inline float w_exp(float v) {
    return v < -87.0f ? 0.0f : metal::exp(metal::min(v, 0.0f));
}

// Head channels per scan threadgroup: (N + 128) * VT + 64 floats of threadgroup memory.
constant constexpr int SCAN_VT = (D_STATE <= 96) ? 32 : ((D_STATE <= 352) ? 16 : 8);

// -----------------------------------------------------------------------------
// 1. C B^T per (chunk, group, batch).
// -----------------------------------------------------------------------------
template <bool RLX, typename TIO, typename ParamsPtr>
inline void cb_impl(
    const device TIO* Bm,
    const device TIO* Cm,
    const device TIO* B_tail,
    const device TIO* C_tail,
    ParamsPtr params,
    device float* cb,
    uint3 tgid)
{
    constexpr int N = D_STATE;
    const uint B = params[0];
    const uint T = params[1];
    const uint G = params[2] / params[3];
    const uint nc = params[11];
    const uint c = tgid.x;
    const uint g = tgid.y;
    const uint b = tgid.z;
    if (c >= nc || g >= G || b >= B) {
        return;
    }
    const bool tail = (c + 1u) * 64u > T;
    const ulong tok0 = tail ? ulong(b) * 64ul : ulong(b) * T + ulong(c) * 64ul;
    const device TIO* b_c = (tail ? B_tail : Bm) + (tok0 * G + g) * N;
    const device TIO* c_c = (tail ? C_tail : Cm) + (tok0 * G + g) * N;
    device float* cb_c = cb + ((ulong(b) * nc + c) * G + g) * 4096ul;

    auto tC = dmat(c_c, 64, N, int(G * N));
    auto tB = dmat(b_c, 64, N, int(G * N));
    constexpr auto d_cb = matmul2d_descriptor(64, 64, N, false, true, RLX);
    matmul2d<d_cb, execution_simdgroups<4>> op;
    auto ct = op.template get_destination_cooperative_tensor<decltype(tC), decltype(tB), float>();
    op.run(tC, tB, ct);
    coop_each(ct, [&](int i, int j, thread float& val) {
        cb_c[i * 64 + j] = val;
    });
}

// -----------------------------------------------------------------------------
// 2. M and gv = (a, w) per (chunk, head, batch); 64 threads, thread u owns column u.
//    Threadgroup memory: s_la 64 floats.
// -----------------------------------------------------------------------------
template <typename TIO, typename F32Ptr, typename ParamsPtr>
inline void prep_impl(
    const device TIO* dt,
    const device TIO* dt_tail,
    F32Ptr A,
    F32Ptr dt_bias,
    const device float* cb,
    ParamsPtr params,
    device float* M,
    device float* gv,
    uint3 tgid,
    uint tid,
    threadgroup float* s_la)
{
    const uint B = params[0];
    const uint T = params[1];
    const uint H = params[2];
    const uint hpg = params[3];
    const uint G = H / hpg;
    const bool has_bias = params[6] != 0u;
    const bool softplus = params[7] != 0u;
    const float dt_min = as_type<float>(params[8]);
    const float dt_max = as_type<float>(params[9]);
    const uint nc = params[11];
    const uint c = tgid.x;
    const uint h = tgid.y;
    const uint b = tgid.z;
    if (c >= nc || h >= H || b >= B || tid >= 64u) {
        return;
    }
    const bool tail = (c + 1u) * 64u > T;
    const uint valid = metal::min(64u, T - c * 64u);
    const ulong tok0 = tail ? ulong(b) * 64ul : ulong(b) * T + ulong(c) * 64ul;
    const device TIO* dt_c = (tail ? dt_tail : dt) + tok0 * H + h;
    const device float* cb_c = cb + ((ulong(b) * nc + c) * G + h / hpg) * 4096ul;
    const ulong slot = (ulong(b) * nc + c) * H + h;
    device float* m_c = M + slot * 4096ul;
    device float* gv_c = gv + slot * 128ul;

    const uint u = tid;
    float dtu = 0.0f;
    if (u < valid) {
        const float raw = float(dt_c[ulong(u) * H]) + (has_bias ? float(dt_bias[h]) : 0.0f);
        const float sp = softplus ? ((raw > 20.0f) ? raw : metal::log(1.0f + metal::exp(raw))) : raw;
        dtu = metal::clamp(sp, dt_min, dt_max);
    }
    s_la[u] = metal::clamp(dtu * float(A[h]), -88.0f, 0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float pre = 0.0f;
    for (uint t = 0; t <= u; ++t) {
        pre += s_la[t];
    }
    gv_c[u] = w_exp(pre);

    float ld = 0.0f;
    float wgt = dtu;
    for (uint t = 0; t < 64u; ++t) {
        if (t < u) {
            m_c[t * 64u + u] = 0.0f;
            continue;
        }
        if (t > u) {
            ld += s_la[t];
        }
        wgt = w_exp(ld) * dtu;
        m_c[t * 64u + u] = cb_c[t * 64u + u] * wgt;
    }
    gv_c[64u + u] = wgt;
}

inline float silu(float v) {
    return v / (1.0f + metal::exp(-v));
}

// -----------------------------------------------------------------------------
// 3. Scan over the chunks for one (channel tile, head, batch).  The state tile is
//    VT x N, a slice of the (P, N) state of the head.
//    Threadgroup memory: sS VT * N, sXd 64 * VT, sO 64 * VT, sA 64 floats.
// -----------------------------------------------------------------------------
template <bool RLX, int VT, int SG, typename TIO, typename F32Ptr, typename ParamsPtr>
inline void scan_impl(
    const device TIO* x,
    const device TIO* Bm,
    const device TIO* Cm,
    const device TIO* x_tail,
    const device TIO* B_tail,
    const device TIO* C_tail,
    const device TIO* z,
    F32Ptr D,
    const device float* M,
    const device float* gv,
    F32Ptr init,
    ParamsPtr params,
    device TIO* y,
    device float* fin,
    uint3 tgid,
    uint tid,
    threadgroup float* sS,
    threadgroup float* sXd,
    threadgroup float* sO,
    threadgroup float* sA)
{
    constexpr int N = D_STATE;
    constexpr int P = HEAD_DIM;
    constexpr uint NT = uint(P / VT);
    constexpr uint NTH = uint(32 * SG);
    const uint B = params[0];
    const uint T = params[1];
    const uint H = params[2];
    const uint hpg = params[3];
    const uint G = H / hpg;
    const uint d_mode = params[4];
    const bool has_z = params[5] != 0u;
    const bool has_init = params[10] != 0u;
    const uint nc = params[11];
    const uint xt = tgid.x;
    const uint h = tgid.y;
    const uint b = tgid.z;
    if (xt >= NT || h >= H || b >= B) {
        return;
    }
    const uint g = h / hpg;
    const uint v0 = xt * uint(VT);
    const ulong bh = ulong(b) * H + h;

    for (uint idx = tid; idx < uint(N * VT); idx += NTH) {
        const uint j = idx / uint(N);
        const uint kk = idx % uint(N);
        sS[idx] = has_init ? float(init[(bh * P + v0 + j) * N + kk]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tS = tmat(sS, VT, N);
    auto tXd = tmat(sXd, 64, VT);
    auto tO = tmat(sO, 64, VT);
    constexpr auto d_cs = matmul2d_descriptor(64, VT, N, false, true, RLX);
    matmul2d<d_cs, execution_simdgroups<SG>> op_cs;
    constexpr auto d_mx = matmul2d_descriptor(64, VT, 64, false, false, RLX);
    matmul2d<d_mx, execution_simdgroups<SG>> op_mx;
    constexpr auto d_xb = matmul2d_descriptor(
        VT, N, 64, true, false, RLX, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d_xb, execution_simdgroups<SG>> op_xb;

    for (uint c = 0; c < nc; ++c) {
        const bool tail = (c + 1u) * 64u > T;
        const ulong tok0 = tail ? ulong(b) * 64ul : ulong(b) * T + ulong(c) * 64ul;
        const device TIO* b_c = (tail ? B_tail : Bm) + (tok0 * G + g) * N;
        const device TIO* c_c = (tail ? C_tail : Cm) + (tok0 * G + g) * N;
        const device TIO* x_c = (tail ? x_tail : x) + (tok0 * H + h) * P + v0;
        const ulong slot = (ulong(b) * nc + c) * H + h;
        const device float* m_c = M + slot * 4096ul;
        const device float* gv_c = gv + slot * 128ul;
        const ulong out_tok = ulong(b) * T + ulong(c) * 64ul;
        const uint valid = metal::min(64u, T - c * 64u);
        const float a_last = gv_c[63];

        if (tid < 64u) {
            sA[tid] = gv_c[tid];
        }
        for (uint idx = tid; idx < uint(64 * VT); idx += NTH) {
            const uint u = idx / uint(VT);
            const uint j = idx % uint(VT);
            sXd[idx] = gv_c[64u + u] * float(x_c[ulong(u) * H * P + j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ---- a_t * (C S^T)_t into sO ---------------------------------------------------
        {
            auto tC = dmat(c_c, 64, N, int(G * N));
            auto ct = op_cs.template get_destination_cooperative_tensor<
                decltype(tC), decltype(tS), float>();
            op_cs.run(tC, tS, ct);
            coop_each(ct, [&](int i, int j, thread float& val) {
                (void)j;
                val *= sA[i];
            });
            ct.store(tO);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ---- + (M X)_t, D x_t and the gate ---------------------------------------------
        {
            auto tM = dmat(m_c, 64, 64, 64);
            auto tX = dmat(x_c, 64, VT, int(H * P));
            auto ct = op_mx.template get_destination_cooperative_tensor<
                decltype(tM), decltype(tX), float>();
            op_mx.run(tM, tX, ct);
            coop_each(ct, [&](int i, int j, thread float& val) {
                if (uint(i) < valid) {
                    const ulong o = ((out_tok + ulong(i)) * H + h) * P + v0 + uint(j);
                    float r = val + sO[i * VT + j];
                    if (d_mode == 1u) {
                        r += float(D[h]) * float(x[o]);
                    } else if (d_mode == 2u) {
                        r += float(D[ulong(h) * P + v0 + uint(j)]) * float(x[o]);
                    }
                    if (has_z) {
                        r *= silu(float(z[o]));
                    }
                    y[o] = TIO(r);
                }
            });
        }

        // ---- S = a_63 S + (diag(w) X)^T B ----------------------------------------------
        {
            auto tB = dmat(b_c, 64, N, int(G * N));
            auto ct = op_xb.template get_destination_cooperative_tensor<
                decltype(tXd), decltype(tB), float>();
            ct.load(tS);
            coop_each(ct, [&](int i, int j, thread float& val) {
                (void)i;
                (void)j;
                val *= a_last;
            });
            op_xb.run(tXd, tB, ct);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ct.store(tS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint idx = tid; idx < uint(N * VT); idx += NTH) {
        const uint j = idx / uint(N);
        const uint kk = idx % uint(N);
        fin[(bh * P + v0 + j) * N + kk] = sS[idx];
    }
}

}  // namespace ma_mamba2_fwd_tc

// -----------------------------------------------------------------------------
// PyTorch MPS entry points (METAL_SSM_TORCH_KERNEL == 1).
// Suffix _r1 = relaxed (TF32) tensor ops, _r0 = full fp32.
// -----------------------------------------------------------------------------

#if METAL_SSM_TORCH_KERNEL

#define MA_MAMBA2_FWD_TC_TORCH_ENTRIES(SUF, RLX)                                             \
kernel void mamba2_tc_cb_##SUF(                                                              \
    const device IOStorageT* Bm [[buffer(0)]], const device IOStorageT* Cm [[buffer(1)]],    \
    const device IOStorageT* B_tail [[buffer(2)]],                                           \
    const device IOStorageT* C_tail [[buffer(3)]],                                           \
    const device uint* params [[buffer(4)]], device float* cb [[buffer(5)]],                 \
    uint3 tgid [[threadgroup_position_in_grid]])                                             \
{                                                                                            \
    ma_mamba2_fwd_tc::cb_impl<RLX>(Bm, Cm, B_tail, C_tail, params, cb, tgid);                \
}                                                                                            \
kernel void mamba2_tc_scan_##SUF(                                                            \
    const device IOStorageT* x [[buffer(0)]], const device IOStorageT* Bm [[buffer(1)]],     \
    const device IOStorageT* Cm [[buffer(2)]], const device IOStorageT* x_tail [[buffer(3)]],\
    const device IOStorageT* B_tail [[buffer(4)]],                                           \
    const device IOStorageT* C_tail [[buffer(5)]],                                           \
    const device IOStorageT* z [[buffer(6)]], const device float* D [[buffer(7)]],           \
    const device float* M [[buffer(8)]], const device float* gv [[buffer(9)]],               \
    const device float* init [[buffer(10)]], const device uint* params [[buffer(11)]],       \
    device IOStorageT* y [[buffer(12)]], device float* fin [[buffer(13)]],                   \
    uint3 tgid [[threadgroup_position_in_grid]],                                             \
    uint tid [[thread_index_in_threadgroup]])                                                \
{                                                                                            \
    threadgroup float sS[D_STATE * ma_mamba2_fwd_tc::SCAN_VT];                               \
    threadgroup float sXd[64 * ma_mamba2_fwd_tc::SCAN_VT];                                   \
    threadgroup float sO[64 * ma_mamba2_fwd_tc::SCAN_VT];                                    \
    threadgroup float sA[64];                                                                \
    ma_mamba2_fwd_tc::scan_impl<RLX, ma_mamba2_fwd_tc::SCAN_VT, 4>(                          \
        x, Bm, Cm, x_tail, B_tail, C_tail, z, D, M, gv, init, params, y, fin, tgid, tid,     \
        sS, sXd, sO, sA);                                                                    \
}

MA_MAMBA2_FWD_TC_TORCH_ENTRIES(r0, false)
MA_MAMBA2_FWD_TC_TORCH_ENTRIES(r1, true)

kernel void mamba2_tc_prep(
    const device IOStorageT* dt [[buffer(0)]],
    const device IOStorageT* dt_tail [[buffer(1)]],
    const device float* A [[buffer(2)]],
    const device float* dt_bias [[buffer(3)]],
    const device float* cb [[buffer(4)]],
    const device uint* params [[buffer(5)]],
    device float* M [[buffer(6)]],
    device float* gv [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float s_la[64];
    ma_mamba2_fwd_tc::prep_impl(dt, dt_tail, A, dt_bias, cb, params, M, gv, tgid, tid, s_la);
}

#endif  // METAL_SSM_TORCH_KERNEL
