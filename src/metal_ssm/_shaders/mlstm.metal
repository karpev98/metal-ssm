#include "common/traits.h"

// =============================================================================
// mlstm.metal
//   xLSTM mLSTM gate stabilizer scan, forward and backward.  Beck et al.,
//   "xLSTM: Extended Long Short-Term Memory" (arXiv:2405.04517).
//
// The mLSTM keeps its matrix memory C and normalizer n scaled by e^{-m}, with the
// log-space stabilizer, per (batch b, head h):
//   m_t = max(lf_t + m_{t-1}, i_t)        lf = logsigmoid(forget pre-activation)
// which is a (max, +) recurrence: a cumsum / cummax closed form loses the low
// bits of m once |sum lf| grows, so it is scanned here exactly, in fp32.
// Everything else of the mLSTM runs on the RWKV-7 kernels (see the dispatchers):
// with decay lf_t + m_{t-1} - m_t and keys e^{i_t - m_t} k_t it is the same
// diagonal-decay outer-product recurrence.
//
// Layouts: lf, ig, m, gm, dlf, dig: (B, T, H) fp32;  m0, dm0: (B, H) fp32.
// One thread per (h, b), sequential in time.
//
// Backward: gm is the cotangent of m.  Walking back, G accumulates the cotangent
// of m_t; it goes to i_t where the input branch won the max and otherwise to
// lf_t and on to m_{t-1}.
// =============================================================================

// params: [0] B, [1] T, [2] H, [3] has_m0

template <typename F32Ptr, typename ParamsPtr>
inline void mlstm_scan_fwd_impl(
    F32Ptr lf,
    F32Ptr ig,
    F32Ptr m0,
    ParamsPtr params,
    device float* m,
    uint2 gid)
{
    const uint B = params[0];
    const uint T = params[1];
    const uint H = params[2];
    const uint h = gid.x;
    const uint b = gid.y;
    if (h >= H || b >= B) {
        return;
    }
    float mm = (params[3] != 0u) ? m0[ulong(b) * H + h] : 0.0f;
    ulong idx = ulong(b) * T * H + h;
    for (uint t = 0; t < T; ++t, idx += H) {
        mm = metal::max(lf[idx] + mm, ig[idx]);
        m[idx] = mm;
    }
}

template <typename F32Ptr, typename ParamsPtr>
inline void mlstm_scan_bwd_impl(
    F32Ptr lf,
    F32Ptr ig,
    F32Ptr m0,
    F32Ptr m,
    F32Ptr gm,
    ParamsPtr params,
    device float* dlf,
    device float* dig,
    device float* dm0,
    uint2 gid)
{
    const uint B = params[0];
    const uint T = params[1];
    const uint H = params[2];
    const uint h = gid.x;
    const uint b = gid.y;
    if (h >= H || b >= B) {
        return;
    }
    const float m_init = (params[3] != 0u) ? m0[ulong(b) * H + h] : 0.0f;
    const ulong row = ulong(b) * T * H + h;
    float G = 0.0f;
    for (uint tt = T; tt > 0u; --tt) {
        const uint t = tt - 1u;
        const ulong idx = row + ulong(t) * H;
        G += gm[idx];
        const float m_prev = (t > 0u) ? m[idx - H] : m_init;
        if (lf[idx] + m_prev >= ig[idx]) {
            dlf[idx] = G;
            dig[idx] = 0.0f;
        } else {
            dig[idx] = G;
            dlf[idx] = 0.0f;
            G = 0.0f;
        }
    }
    dm0[ulong(b) * H + h] = G;
}

// -----------------------------------------------------------------------------
// PyTorch MPS Kernel Entry Wrappers (METAL_SSM_TORCH_KERNEL == 1)
// -----------------------------------------------------------------------------

#if METAL_SSM_TORCH_KERNEL

kernel void mlstm_scan_fwd(
    const device float* lf [[buffer(0)]],
    const device float* ig [[buffer(1)]],
    const device float* m0 [[buffer(2)]],
    const device uint* params [[buffer(3)]],
    device float* m [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])
{
    mlstm_scan_fwd_impl(lf, ig, m0, params, m, gid.xy);
}

kernel void mlstm_scan_bwd(
    const device float* lf [[buffer(0)]],
    const device float* ig [[buffer(1)]],
    const device float* m0 [[buffer(2)]],
    const device float* m [[buffer(3)]],
    const device float* gm [[buffer(4)]],
    const device uint* params [[buffer(5)]],
    device float* dlf [[buffer(6)]],
    device float* dig [[buffer(7)]],
    device float* dm0 [[buffer(8)]],
    uint3 gid [[thread_position_in_grid]])
{
    mlstm_scan_bwd_impl(lf, ig, m0, m, gm, params, dlf, dig, dm0, gid.xy);
}

#endif  // METAL_SSM_TORCH_KERNEL
