// =============================================================================
// rwkv7_tc.metal
//   Chunk-parallel RWKV-7 backward pieces on Metal 4 tensor ops (MLX and PyTorch).
//   K = D_STATE (64 or 128), V = HEAD_DIM (64 or 128); 64-token chunks.
//
//   Per chunk and head (r includes `scale`, w clamped to [-88, 0], gamma_t the
//   per-channel cumulative decay inside the chunk, gamma_0 = 1):
//     A^ = gamma_{t-1} a,  B^ = b / gamma,  K^ = k / gamma,  R^ = gamma r     (64 x K)
//     A_ab = strict(A^ B^T), A_ak = strict(A^ K^T), Q_rb = tril(R^ B^T), Q_rk = tril(R^ K^T)
//     M = (I - A_ab)^{-1}
//     U = M (A^ S0 + A_ak V)                     (the a^T S_{t-1} rows)
//     Y = R^ S0 + Q_rb U + Q_rk V,   S_C = Gamma_C S0 + (gC B^)^T U + (gC K^)^T V
//
//   1) rwkv7_tc_prep: chunk maps for the state / co-state scans,
//        Mf = diag(gC) (I + B^T M A^),  Rf = diag(gC) (B^T M A_ak V + K^T V),
//        E = R^ + Q_rb M A^,  Y0 = Q_rb M A_ak V + Q_rk V,  Rc = E^T dY.
//   2) rwkv7_tc_grad: gradients of r, w, k, v, a, b from the chunk start state S0
//      (from the state scan) and the co-state G = dS_C (from the co-state scan),
//      with G' = diag(gC) G:
//        dU = Q_rb^T dY + B^ G',  dX = M^T dU
//        dA_ab = strict(dX U^T), dA_ak = strict(dX V^T), dQ_rb = tril(dY U^T), dQ_rk = tril(dY V^T)
//        dv  = A_ak^T dX + Q_rk^T dY + K^ G'
//        dA^ = dX S0^T + dA_ab B^ + dA_ak K^,   dR^ = dY S0^T + dQ_rb B^ + dQ_rk K^
//        dB^ = U G'^T + dA_ab^T A^ + dQ_rb^T R^, dK^ = V G'^T + dA_ak^T A^ + dQ_rk^T R^
//        da = gamma_{t-1} dA^, db = dB^ / gamma, dk = dK^ / gamma, dr = scale gamma dR^
//        d log gamma_t = R^ dR^ - B^ dB^ - K^ dK^ + A^_{t+1} dA^_{t+1}
//                        + [t = 63] (gC sum_v G S0 + sum_s (B^ (U G'^T) + K^ (V G'^T)))
//        dw = reverse cumsum of d log gamma (masked where w was clamped).
//
//   Both kernels: persistent 1D grid of params[3] threadgroups x 128 threads walking
//   the (chunk, head) items; per-threadgroup fp32 scratch slots (layout below).
//   Tokens stay in the caller's layout: r, w, k, a, b (1, T, H, K), v and dY (1, T, H, V)
//   in the IO dtype (T = all tokens of the batch, sequences back to back).  Chunk c
//   covers tokens [ctab[2c], ctab[2c] + ctab[2c + 1]) (at most 64; a short chunk is
//   zero-padded in scratch, which leaves the recurrence unchanged); ctab[2n], ctab[2n + 1]
//   = [first token past the last sequence, T]: the grad kernel zeroes those gradients.
//   S0T: (n, H, V, K) fp32 (S0 transposed, the scan's checkpoint layout); G: (n, H, K, V)
//   fp32.  params: [0] n chunks, [1] H, [2] scale bits, [3] threadgroups in the grid.
// =============================================================================

#include "common/traits.h"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

namespace ma_rwkv7_tc {

using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr int K = D_STATE;
constant constexpr int V = HEAD_DIM;
constant constexpr uint NT = 128u;

template <typename T>
using dten_t = tensor<device T, dextents<int32_t, 2>, tensor_inline>;
typedef tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tten_t;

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

// dst += op(l) op(r).
template <int M_, int N_, int K_, bool TL, bool TR, bool RLX, typename LT, typename RT, typename DT>
inline void mm_acc(thread LT& l, thread RT& r, thread DT& dst) {
    constexpr auto d = matmul2d_descriptor(
        M_, N_, K_, TL, TR, RLX, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d, execution_simdgroups<4>> op;
    op.run(l, r, dst);
}

template <typename CT, typename Fn>
inline void coop_each(thread CT& ct, Fn fn) {
    for (uint16_t e = 0; e < ct.get_capacity(); ++e) {
        if (ct.is_valid_element(e)) {
            auto ix = ct.get_multidimensional_index(e);
            fn(int(ix[1]), int(ix[0]), ct[e]);
        }
    }
}

inline void sync() {
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
}

// Scratch slot (fp32): five 64 x K panels, four 64 x 64 tiles, three 64 x V panels, K x V.
constant constexpr ulong P_AH = 0;
constant constexpr ulong P_BH = P_AH + 64ul * K;
constant constexpr ulong P_KH = P_BH + 64ul * K;
constant constexpr ulong P_RH = P_KH + 64ul * K;
constant constexpr ulong P_GAM = P_RH + 64ul * K;   // gamma_t
constant constexpr ulong P_T0 = P_GAM + 64ul * K;   // M
constant constexpr ulong P_T1 = P_T0 + 4096ul;      // A_ak / dA_ak
constant constexpr ulong P_T2 = P_T1 + 4096ul;      // Q_rb / dQ_rb
constant constexpr ulong P_T3 = P_T2 + 4096ul;      // Q_rk / dQ_rk
constant constexpr ulong P_X0 = P_T3 + 4096ul;      // 64 x max(K, V) panels
constant constexpr ulong PANEL = 64ul * (K > V ? K : V);
constant constexpr ulong P_X1 = P_X0 + PANEL;
constant constexpr ulong P_X2 = P_X1 + PANEL;
constant constexpr ulong P_KV = P_X2 + PANEL;       // K x V
constant constexpr ulong P_DC = P_KV + ulong(K) * V;  // 64 x K: d log gamma
constant constexpr ulong P_XG = P_DC + 64ul * K;      // 64 x K: B^ (U G'^T) + K^ (V G'^T)
constant constexpr ulong P_VP = P_XG + 64ul * K;      // 64 x V: v (zero-padded)
constant constexpr ulong P_DYP = P_VP + 64ul * V;     // 64 x V: dY (zero-padded)
constant constexpr ulong P_DA = P_DYP + 64ul * V;     // 64 x K hat gradients
constant constexpr ulong P_DR = P_DA + 64ul * K;
constant constexpr ulong P_DB = P_DR + 64ul * K;
constant constexpr ulong P_DK = P_DB + 64ul * K;
constant constexpr ulong SLOT = P_DK + 64ul * K;

// Per-channel cumulative decays and the scaled panels A^, B^, K^, R^ (thread per channel).
// Rows t >= len are zero (w = 0: no decay), as if the chunk were zero-padded.
// Also stages v and dY (zero-padded, fp32) into P_VP / P_DYP.
template <typename TIO, typename TDY>
inline void stage_panels(
    const device TIO* r_c, const device TIO* w_c, const device TIO* k_c,
    const device TIO* v_c, const device TIO* a_c, const device TIO* b_c,
    const device TDY* dy_c, uint ks, uint vs, uint len, float scale, device float* sc,
    uint tid)
{
    for (uint j = tid; j < uint(K); j += NT) {
        float cum = 0.0f;
        for (uint t = 0; t < 64u; ++t) {
            const ulong g = ulong(t) * ks + j;
            const ulong p = ulong(t) * K + j;
            const bool ok = t < len;
            const float gprev = metal::exp(cum);
            cum += ok ? metal::clamp(float(w_c[g]), -88.0f, 0.0f) : 0.0f;
            const float gam = metal::exp(cum);
            sc[P_AH + p] = ok ? gprev * float(a_c[g]) : 0.0f;
            sc[P_BH + p] = ok ? float(b_c[g]) / gam : 0.0f;
            sc[P_KH + p] = ok ? float(k_c[g]) / gam : 0.0f;
            sc[P_RH + p] = ok ? gam * scale * float(r_c[g]) : 0.0f;
            sc[P_GAM + p] = gam;
        }
    }
    for (uint idx = tid; idx < 64u * uint(V); idx += NT) {
        const uint t = idx / uint(V);
        const ulong g = ulong(t) * vs + idx % uint(V);
        const bool ok = t < len;
        sc[P_VP + idx] = ok ? float(v_c[g]) : 0.0f;
        sc[P_DYP + idx] = ok ? float(dy_c[g]) : 0.0f;
    }
}

// M = (I - strict(A^ B^T))^{-1} into sc[P_T0]; strict(A^ K^T), tril(R^ B^T), tril(R^ K^T)
// into P_T1..P_T3.
template <bool RLX>
inline void stage_tiles(device float* sc, threadgroup float* sT, uint tid) {
    auto tAh = dmat(sc + P_AH, 64, K, K);
    auto tBh = dmat(sc + P_BH, 64, K, K);
    auto tKh = dmat(sc + P_KH, 64, K, K);
    auto tRh = dmat(sc + P_RH, 64, K, K);
    {
        auto ct = mm<64, 64, K, false, true, RLX>(tAh, tBh);
        coop_each(ct, [&](int i, int j, thread float& x) { sT[i * 64 + j] = (j < i) ? x : 0.0f; });
    }
    {
        auto ct = mm<64, 64, K, false, true, RLX>(tAh, tKh);
        coop_each(ct, [&](int i, int j, thread float& x) { x = (j < i) ? x : 0.0f; });
        auto t1 = dmat(sc + P_T1, 64, 64, 64);
        ct.store(t1);
    }
    {
        auto ct = mm<64, 64, K, false, true, RLX>(tRh, tBh);
        coop_each(ct, [&](int i, int j, thread float& x) { x = (j <= i) ? x : 0.0f; });
        auto t2 = dmat(sc + P_T2, 64, 64, 64);
        ct.store(t2);
    }
    {
        auto ct = mm<64, 64, K, false, true, RLX>(tRh, tKh);
        coop_each(ct, [&](int i, int j, thread float& x) { x = (j <= i) ? x : 0.0f; });
        auto t3 = dmat(sc + P_T3, 64, 64, 64);
        ct.store(t3);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Forward substitution in place in threadgroup memory: with M = I + L,
    //   L[i][j] = A[i][j] + sum_{j < m < i} A[i][m] L[m][j],
    // row by row (row i of A is only read for row i of L).
    for (uint i = 2u; i < 64u; ++i) {
        const uint j = tid;
        float acc = 0.0f;
        if (j + 1u < i) {
            acc = sT[i * 64u + j];
            for (uint m = j + 1u; m < i; ++m) {
                acc = fma(sT[i * 64u + m], sT[m * 64u + j], acc);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (j + 1u < i) {
            sT[i * 64u + j] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device float* m_c = sc + P_T0;
    for (uint idx = tid; idx < 4096u; idx += NT) {
        const uint i = idx >> 6;
        const uint j = idx & 63u;
        m_c[idx] = (j < i) ? sT[idx] : (i == j ? 1.0f : 0.0f);
    }
    sync();
}

// -----------------------------------------------------------------------------
// 1. Prep.  Outputs (n, H, *) fp32: Mf (K x K), Rf (K x V), E (64 x K), Y0 (64 x V),
//    Rc (K x V).  Scratch panels: X0 = M A^, X1 = A_ak V then M A_ak V.
// -----------------------------------------------------------------------------
template <bool RLX, typename TIO, typename TDY, typename CtabPtr, typename ParamsPtr>
inline void prep_impl(
    const device TIO* r, const device TIO* w, const device TIO* k, const device TIO* v,
    const device TIO* a, const device TIO* b, const device TDY* dy, CtabPtr ctab,
    ParamsPtr params,
    device float* Mf, device float* Rf, device float* Eo, device float* Y0, device float* Rc,
    device float* scratch, uint tg, uint tid, threadgroup float* sT)
{
    const uint n = params[0];
    const uint H = params[1];
    const float scale = as_type<float>(params[2]);
    const uint ntg = params[3];
    device float* sc = scratch + ulong(tg) * SLOT;
    for (uint item = tg; item < n * H; item += ntg) {
        const uint ci = item / H;
        const uint h = item % H;
        const ulong tok0 = ulong(ctab[2u * ci]);
        const uint len = uint(ctab[2u * ci + 1u]);
        const ulong koff = (tok0 * H + h) * K;
        const ulong voff = (tok0 * H + h) * V;
        sync();
        stage_panels(r + koff, w + koff, k + koff, v + voff, a + koff, b + koff, dy + voff,
                     H * K, H * V, len, scale, sc, tid);
        sync();
        stage_tiles<RLX>(sc, sT, tid);

        auto tAh = dmat(sc + P_AH, 64, K, K);
        auto tBh = dmat(sc + P_BH, 64, K, K);
        auto tKh = dmat(sc + P_KH, 64, K, K);
        auto tM = dmat(sc + P_T0, 64, 64, 64);
        auto tAK = dmat(sc + P_T1, 64, 64, 64);
        auto tQRB = dmat(sc + P_T2, 64, 64, 64);
        auto tQRK = dmat(sc + P_T3, 64, 64, 64);
        auto tV = dmat(sc + P_VP, 64, V, V);
        auto tMA = dmat(sc + P_X0, 64, K, K);
        auto tAV = dmat(sc + P_X1, 64, V, V);
        auto tMV = dmat(sc + P_X2, 64, V, V);
        {
            auto ct = mm<64, K, 64, false, false, RLX>(tM, tAh);
            ct.store(tMA);
        }
        {
            auto ct = mm<64, V, 64, false, false, RLX>(tAK, tV);
            ct.store(tAV);
        }
        sync();
        {
            auto ct = mm<64, V, 64, false, false, RLX>(tM, tAV);
            ct.store(tMV);
        }
        sync();
        const ulong item_off = ulong(item);
        const device float* gam63 = sc + P_GAM + 63ul * K;
        // Mf = diag(gC) (I + B^T M A^)
        {
            auto ct = mm<K, K, 64, true, false, RLX>(tBh, tMA);
            coop_each(ct, [&](int i, int j, thread float& x) {
                x = gam63[i] * (x + (i == j ? 1.0f : 0.0f));
            });
            auto tMf = dmat(Mf + item_off * K * K, K, K, K);
            ct.store(tMf);
        }
        // Rf = diag(gC) (B^T M A_ak V + K^T V)
        auto tRf = dmat(Rf + item_off * K * V, K, V, V);
        {
            auto ct = mm<K, V, 64, true, false, RLX>(tBh, tMV);
            ct.store(tRf);
        }
        sync();
        mm_acc<K, V, 64, true, false, RLX>(tKh, tV, tRf);
        // Y0 = Q_rb M A_ak V + Q_rk V
        auto tY0 = dmat(Y0 + item_off * 64 * V, 64, V, V);
        {
            auto ct = mm<64, V, 64, false, false, RLX>(tQRB, tMV);
            ct.store(tY0);
        }
        // E = R^ + Q_rb M A^
        auto tE = dmat(Eo + item_off * 64 * K, 64, K, K);
        {
            auto ct = mm<64, K, 64, false, false, RLX>(tQRB, tMA);
            ct.store(tE);
        }
        sync();
        mm_acc<64, V, 64, false, false, RLX>(tQRK, tV, tY0);
        {
            device float* rf = Rf + item_off * K * V;
            device float* e = Eo + item_off * 64 * K;
            for (uint idx = tid; idx < uint(K * V); idx += NT) {
                rf[idx] *= gam63[idx / uint(V)];
            }
            for (uint idx = tid; idx < uint(64 * K); idx += NT) {
                e[idx] += sc[P_RH + idx];
            }
        }
        sync();
        // Rc = E^T dY
        {
            auto tDY = dmat(sc + P_DYP, 64, V, V);
            auto ct = mm<K, V, 64, true, false, RLX>(tE, tDY);
            auto tRc = dmat(Rc + item_off * K * V, K, V, V);
            ct.store(tRc);
        }
    }
}

// -----------------------------------------------------------------------------
// 2. Gradients.  Outputs (1, T, H, *) in the output dtype: dr, dw, dk, da, db (K), dv (V).
//    Scratch panels: X0 = A^ S0 + A_ak V, then dU, then dv; X1 = U; X2 = dX; KV = G';
//    DA / DR / DB / DK the hat gradients.
// -----------------------------------------------------------------------------
template <bool RLX, typename TIO, typename TDY, typename TO, typename CtabPtr, typename ParamsPtr>
inline void grad_impl(
    const device TIO* r, const device TIO* w, const device TIO* k, const device TIO* v,
    const device TIO* a, const device TIO* b, const device TDY* dy,
    const device float* S0T, const device float* G, CtabPtr ctab, ParamsPtr params,
    device TO* dr, device TO* dw, device TO* dk, device TO* dv,
    device TO* da, device TO* db,
    device float* scratch, uint tg, uint tid, threadgroup float* sT)
{
    const uint n = params[0];
    const uint H = params[1];
    const float scale = as_type<float>(params[2]);
    const uint ntg = params[3];
    const uint ks = H * K;
    const uint vs = H * V;
    device float* sc = scratch + ulong(tg) * SLOT;
    for (uint item = tg; item < n * H; item += ntg) {
        const uint ci = item / H;
        const uint h = item % H;
        const ulong tok0 = ulong(ctab[2u * ci]);
        const uint len = uint(ctab[2u * ci + 1u]);
        const ulong koff = (tok0 * H + h) * K;
        const ulong voff = (tok0 * H + h) * V;
        sync();
        stage_panels(r + koff, w + koff, k + koff, v + voff, a + koff, b + koff, dy + voff,
                     ks, vs, len, scale, sc, tid);
        // G' = diag(gC) G
        const device float* g_c = G + ulong(item) * K * V;
        sync();
        {
            const device float* gam63 = sc + P_GAM + 63ul * K;
            for (uint idx = tid; idx < uint(K * V); idx += NT) {
                sc[P_KV + idx] = gam63[idx / uint(V)] * g_c[idx];
            }
        }
        stage_tiles<RLX>(sc, sT, tid);

        auto tAh = dmat(sc + P_AH, 64, K, K);
        auto tBh = dmat(sc + P_BH, 64, K, K);
        auto tKh = dmat(sc + P_KH, 64, K, K);
        auto tRh = dmat(sc + P_RH, 64, K, K);
        auto tM = dmat(sc + P_T0, 64, 64, 64);
        auto tT1 = dmat(sc + P_T1, 64, 64, 64);
        auto tT2 = dmat(sc + P_T2, 64, 64, 64);
        auto tT3 = dmat(sc + P_T3, 64, 64, 64);
        auto tX0 = dmat(sc + P_X0, 64, V, V);
        auto tU = dmat(sc + P_X1, 64, V, V);
        auto tDX = dmat(sc + P_X2, 64, V, V);
        auto tGp = dmat(sc + P_KV, K, V, V);
        auto tV = dmat(sc + P_VP, 64, V, V);
        auto tDY = dmat(sc + P_DYP, 64, V, V);
        auto tS0T = dmat(S0T + ulong(item) * V * K, V, K, K);

        // X = A^ S0 + A_ak V;  U = M X
        {
            auto ct = mm<64, V, K, false, true, RLX>(tAh, tS0T);
            ct.store(tX0);
        }
        sync();
        mm_acc<64, V, 64, false, false, RLX>(tT1, tV, tX0);
        sync();
        {
            auto ct = mm<64, V, 64, false, false, RLX>(tM, tX0);
            ct.store(tU);
        }
        sync();
        // dU = Q_rb^T dY + B^ G'  (into X0);  dX = M^T dU
        {
            auto ct = mm<64, V, 64, true, false, RLX>(tT2, tDY);
            ct.store(tX0);
        }
        sync();
        mm_acc<64, V, K, false, false, RLX>(tBh, tGp, tX0);
        sync();
        {
            auto ct = mm<64, V, 64, true, false, RLX>(tM, tX0);
            ct.store(tDX);
        }
        sync();
        // dv = A_ak^T dX + Q_rk^T dY + K^ G'  (into X0)
        {
            auto ct = mm<64, V, 64, true, false, RLX>(tT1, tDX);
            ct.store(tX0);
        }
        sync();
        mm_acc<64, V, 64, true, false, RLX>(tT3, tDY, tX0);
        sync();
        mm_acc<64, V, K, false, false, RLX>(tKh, tGp, tX0);
        // Tiles now hold the gradients: T0 = dA_ab, T1 = dA_ak, T2 = dQ_rb, T3 = dQ_rk.
        {
            auto ct = mm<64, 64, V, false, true, RLX>(tDX, tU);
            coop_each(ct, [&](int i, int j, thread float& x) { x = (j < i) ? x : 0.0f; });
            ct.store(tM);
        }
        {
            auto ct = mm<64, 64, V, false, true, RLX>(tDX, tV);
            coop_each(ct, [&](int i, int j, thread float& x) { x = (j < i) ? x : 0.0f; });
            ct.store(tT1);
        }
        {
            auto ct = mm<64, 64, V, false, true, RLX>(tDY, tU);
            coop_each(ct, [&](int i, int j, thread float& x) { x = (j <= i) ? x : 0.0f; });
            ct.store(tT2);
        }
        {
            auto ct = mm<64, 64, V, false, true, RLX>(tDY, tV);
            coop_each(ct, [&](int i, int j, thread float& x) { x = (j <= i) ? x : 0.0f; });
            ct.store(tT3);
        }
        sync();
        // dv rows of the chunk's tokens.
        for (uint idx = tid; idx < len * uint(V); idx += NT) {
            const uint t = idx / uint(V);
            dv[voff + ulong(t) * vs + idx % uint(V)] = TO(sc[P_X0 + idx]);
        }
        auto tDA = dmat(sc + P_DA, 64, K, K);
        auto tDR = dmat(sc + P_DR, 64, K, K);
        auto tDB = dmat(sc + P_DB, 64, K, K);
        auto tDK = dmat(sc + P_DK, 64, K, K);
        // dA^ = dX S0^T + dA_ab B^ + dA_ak K^;  dR^ = dY S0^T + dQ_rb B^ + dQ_rk K^
        {
            auto ct = mm<64, K, V, false, false, RLX>(tDX, tS0T);
            ct.store(tDA);
        }
        {
            auto ct = mm<64, K, V, false, false, RLX>(tDY, tS0T);
            ct.store(tDR);
        }
        // dB^ = U G'^T + ...;  dK^ = V G'^T + ...  (first terms also feed the gC term)
        {
            auto ct = mm<64, K, V, false, true, RLX>(tU, tGp);
            ct.store(tDB);
        }
        {
            auto ct = mm<64, K, V, false, true, RLX>(tV, tGp);
            ct.store(tDK);
        }
        sync();
        for (uint idx = tid; idx < uint(64 * K); idx += NT) {
            sc[P_XG + idx] = sc[P_BH + idx] * sc[P_DB + idx] + sc[P_KH + idx] * sc[P_DK + idx];
        }
        sync();
        mm_acc<64, K, 64, false, false, RLX>(tM, tBh, tDA);
        mm_acc<64, K, 64, false, false, RLX>(tT2, tBh, tDR);
        mm_acc<64, K, 64, true, false, RLX>(tM, tAh, tDB);
        mm_acc<64, K, 64, true, false, RLX>(tT1, tAh, tDK);
        sync();
        mm_acc<64, K, 64, false, false, RLX>(tT1, tKh, tDA);
        mm_acc<64, K, 64, false, false, RLX>(tT3, tKh, tDR);
        mm_acc<64, K, 64, true, false, RLX>(tT2, tRh, tDB);
        mm_acc<64, K, 64, true, false, RLX>(tT3, tRh, tDK);
        sync();
        // d log gamma, and the raw gradients of the chunk's tokens.
        for (uint idx = tid; idx < uint(64 * K); idx += NT) {
            const uint t = idx / uint(K);
            float dcv = sc[P_RH + idx] * sc[P_DR + idx] - sc[P_BH + idx] * sc[P_DB + idx]
                        - sc[P_KH + idx] * sc[P_DK + idx];
            if (t < 63u) {
                dcv = fma(sc[P_AH + idx + uint(K)], sc[P_DA + idx + uint(K)], dcv);
            }
            sc[P_DC + idx] = dcv;
            if (t < len) {
                const ulong o = koff + ulong(t) * ks + idx % uint(K);
                const float gam = sc[P_GAM + idx];
                const float gprev = (t == 0u) ? 1.0f : sc[P_GAM + idx - uint(K)];
                da[o] = TO(gprev * sc[P_DA + idx]);
                dr[o] = TO(gam * scale * sc[P_DR + idx]);
                db[o] = TO(sc[P_DB + idx] / gam);
                dk[o] = TO(sc[P_DK + idx] / gam);
            }
        }
        sync();
        // dw: reverse cumsum per channel.  Row 63 also gets the gamma_C terms:
        // gC sum_v G S0 + sum_s XG_s.
        for (uint j = tid; j < uint(K); j += NT) {
            const float gC = sc[P_GAM + 63ul * K + j];
            float gs = 0.0f;
            for (uint vv = 0; vv < uint(V); ++vv) {
                gs = fma(g_c[ulong(j) * V + vv], S0T[ulong(item) * V * K + ulong(vv) * K + j], gs);
            }
            float xg = 0.0f;
            for (uint t = 0; t < 64u; ++t) {
                xg += sc[P_XG + ulong(t) * K + j];
            }
            float acc = gC * gs + xg;
            for (int t = 63; t >= 0; --t) {
                acc += sc[P_DC + ulong(t) * K + j];
                if (uint(t) < len) {
                    const ulong o = koff + ulong(t) * ks + j;
                    const float wv = float(w[o]);
                    dw[o] = TO((wv > 0.0f || wv < -88.0f) ? 0.0f : acc);
                }
            }
        }
    }
    // Tokens past the last sequence get zero gradients.
    const ulong tail0 = ulong(ctab[2u * n]);
    const ulong total = ulong(ctab[2u * n + 1u]);
    const ulong gid = ulong(tg) * NT + tid;
    const ulong stride = ulong(ntg) * NT;
    for (ulong e = tail0 * ks + gid; e < total * ks; e += stride) {
        dr[e] = TO(0.0f);
        dw[e] = TO(0.0f);
        dk[e] = TO(0.0f);
        da[e] = TO(0.0f);
        db[e] = TO(0.0f);
    }
    for (ulong e = tail0 * vs + gid; e < total * vs; e += stride) {
        dv[e] = TO(0.0f);
    }
}

}  // namespace ma_rwkv7_tc

// -----------------------------------------------------------------------------
// PyTorch MPS entry points (METAL_SSM_TORCH_KERNEL == 1): the two kernels above
// and the Gated DeltaNet tensor-op state / co-state scans that carry the chunk maps
// (fp32 checkpoints).  Suffix _r1 = relaxed (TF32) tensor ops, _r0 = full fp32.
// Bfloat IO needs native bfloat (the PyTorch chunked path runs on M5 only).
// -----------------------------------------------------------------------------

#if METAL_SSM_TORCH_KERNEL

#include "gated_deltanet_tc.metal"

#define MA_RWKV7_TC_TORCH_ENTRIES(SUF, RLX)                                                \
kernel void rwkv7_tc_prep_##SUF(                                                           \
    const device IOStorageT* r [[buffer(0)]], const device IOStorageT* w [[buffer(1)]],    \
    const device IOStorageT* k [[buffer(2)]], const device IOStorageT* v [[buffer(3)]],    \
    const device IOStorageT* a [[buffer(4)]], const device IOStorageT* b [[buffer(5)]],    \
    const device IOStorageT* dy [[buffer(6)]], const device int* ctab [[buffer(7)]],       \
    const device uint* params [[buffer(8)]], device float* Mf [[buffer(9)]],               \
    device float* Rf [[buffer(10)]], device float* Eo [[buffer(11)]],                      \
    device float* Y0 [[buffer(12)]], device float* Rc [[buffer(13)]],                      \
    device float* scratch [[buffer(14)]],                                                  \
    uint3 tgid [[threadgroup_position_in_grid]],                                           \
    uint tid [[thread_index_in_threadgroup]])                                              \
{                                                                                          \
    threadgroup float tile[64 * 64];                                                       \
    ma_rwkv7_tc::prep_impl<RLX>(r, w, k, v, a, b, dy, ctab, params, Mf, Rf, Eo, Y0, Rc,     \
                                scratch, tgid.x, tid, tile);                               \
}                                                                                          \
kernel void rwkv7_tc_grad_##SUF(                                                           \
    const device IOStorageT* r [[buffer(0)]], const device IOStorageT* w [[buffer(1)]],    \
    const device IOStorageT* k [[buffer(2)]], const device IOStorageT* v [[buffer(3)]],    \
    const device IOStorageT* a [[buffer(4)]], const device IOStorageT* b [[buffer(5)]],    \
    const device IOStorageT* dy [[buffer(6)]], const device float* S0T [[buffer(7)]],      \
    const device float* G [[buffer(8)]], const device int* ctab [[buffer(9)]],             \
    const device uint* params [[buffer(10)]], device IOStorageT* dr [[buffer(11)]],        \
    device IOStorageT* dw [[buffer(12)]], device IOStorageT* dk [[buffer(13)]],            \
    device IOStorageT* dv [[buffer(14)]], device IOStorageT* da [[buffer(15)]],            \
    device IOStorageT* db [[buffer(16)]], device float* scratch [[buffer(17)]],            \
    uint3 tgid [[threadgroup_position_in_grid]],                                           \
    uint tid [[thread_index_in_threadgroup]])                                              \
{                                                                                          \
    threadgroup float tile[64 * 64];                                                       \
    ma_rwkv7_tc::grad_impl<RLX>(r, w, k, v, a, b, dy, S0T, G, ctab, params,                \
                                dr, dw, dk, dv, da, db, scratch, tgid.x, tid, tile);       \
}                                                                                          \
kernel void rwkv7_tc_fwd_scan_##SUF(                                                       \
    const device float* Mf [[buffer(0)]], const device float* Rf [[buffer(1)]],            \
    const device float* Eo [[buffer(2)]], const device float* PUo [[buffer(3)]],           \
    const device float* init_state [[buffer(4)]], const device float* carry [[buffer(5)]], \
    const device int* seq_chunks [[buffer(6)]], const device uint* params [[buffer(7)]],   \
    device IOStorageT* out [[buffer(8)]], device float* final_state [[buffer(9)]],         \
    device float* ckpt_state [[buffer(10)]], device half* ckpt_scales [[buffer(11)]],      \
    device float* ckpt_anchors [[buffer(12)]],                                             \
    uint3 tgid [[threadgroup_position_in_grid]],                                           \
    uint tid [[thread_index_in_threadgroup]])                                              \
{                                                                                          \
    threadgroup float sS[D_STATE * ma_dn_tc::COSTATE_VT];                                  \
    ma_dn_tc::fwd_scan_impl<RLX>(Mf, Rf, Eo, PUo, init_state, carry, seq_chunks, params,    \
                                 out, final_state, (device void*)ckpt_state, ckpt_scales,  \
                                 ckpt_anchors, tgid, tid, sS);                             \
}                                                                                          \
kernel void rwkv7_tc_costate_##SUF(                                                        \
    const device float* M [[buffer(0)]], const device float* R [[buffer(1)]],              \
    const device float* dfinal [[buffer(2)]], const device float* carry [[buffer(3)]],     \
    const device int* seq_chunks [[buffer(4)]], const device uint* params [[buffer(5)]],   \
    device float* dS_end [[buffer(6)]], device float* dinit [[buffer(7)]],                 \
    uint3 tgid [[threadgroup_position_in_grid]],                                           \
    uint tid [[thread_index_in_threadgroup]])                                              \
{                                                                                          \
    threadgroup float sS[D_STATE * ma_dn_tc::COSTATE_VT];                                  \
    ma_dn_tc::costate_scan_impl<RLX>(M, R, dfinal, carry, seq_chunks, params, dS_end,      \
                                     dinit, tgid, tid, sS);                                \
}

MA_RWKV7_TC_TORCH_ENTRIES(r0, false)
MA_RWKV7_TC_TORCH_ENTRIES(r1, true)

#endif  // METAL_SSM_TORCH_KERNEL
