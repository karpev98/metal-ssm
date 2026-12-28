// =============================================================================
// linear_tc.metal
//   Dense layer y = x W^T + bias for fp32 tensors on Metal 4 tensor ops
//   (MetalPerformancePrimitives matmul2d, relaxed precision: TF32 products with fp32
//   accumulation), for PyTorch MPS, whose own fp32 matmul does not use them.
//
//   Each simdgroup owns a (16 * FM) x 32 tile of y in registers and walks the input
//   width in steps of 16: it loads FM 16 x 16 fragments of x and one 32 x 16 fragment
//   of W into cooperative tensors and accumulates FM 16 x 32 x 16 products (the register
//   tiling of the MLX "steel" NAX GEMM).  A threadgroup is WM x WN such tiles; its
//   simdgroups meet at a barrier every BK columns so that the rows of x and W they share
//   stay in cache.
//
//   Layouts: x (R, I), w (O, I), bias (O), y (R, O), all fp32 and contiguous.
//   I must be a multiple of 16.  Rows and columns past the end of a tile are read
//   clamped and not written.
//   params: [0] R [1] I [2] O [3] first row [4] end row of this launch [5] has_bias
//   Launch: threadgroup_size = (512, 1, 1); threadgroups
//   (ceil(O / 128), ceil((end - first) / 192), 1).  The host launches blocks of rows:
//   one launch over many more rows loses the cache sharing.
//
//   The fragment loads rely on the relaxed-precision cooperative tensors holding, per
//   thread, runs of 4 elements that are consecutive along the input width; the host
//   checks the kernel against the framework's own matmul once before using it.
// =============================================================================

#include "common/traits.h"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

namespace ma_linear_tc {

using namespace metal;
using namespace mpp::tensor_ops;

#define MA_LIN_UNROLL _Pragma("clang loop unroll(full)")
#define MA_LIN_NO_UNROLL _Pragma("clang loop unroll(disable)")

constant constexpr int FM = 3;    // 16-row fragments per simdgroup: 48 x 32 outputs
constant constexpr int WM = 4;    // simdgroups per threadgroup along the rows
constant constexpr int WN = 4;    // ... and along the columns
constant constexpr int BK = 256;  // input columns between barriers
constant constexpr int NA = 8;    // elements per thread: 16 x 16 fragment
constant constexpr int NB = 16;   // 32 x 16 fragment
constant constexpr int NC = 16;   // 16 x 32 fragment

inline void fwd_impl(
    const device float* x,
    const device float* w,
    const device float* bias,
    const device uint* params,
    device float* y,
    uint3 tgid,
    uint sgid)
{
    const uint R = params[0];
    const uint I = params[1];
    const uint O = params[2];
    const uint row_end = params[4];
    const bool has_bias = params[5] != 0u;
    constexpr int SM = 16 * FM;
    constexpr int SN = 32;
    const uint r0 = params[3] + tgid.y * uint(SM * WM) + (sgid / uint(WN)) * uint(SM);
    const uint c0 = tgid.x * uint(SN * WN) + (sgid % uint(WN)) * uint(SN);
    // Idle simdgroups still take the barriers below with the rest of the threadgroup.
    const bool active = r0 < row_end && c0 < O;

    constexpr auto desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ca = op.get_left_input_cooperative_tensor<float, float, float>();
    auto cb = op.get_right_input_cooperative_tensor<float, float, float>();
    auto cc = op.get_destination_cooperative_tensor<decltype(ca), decltype(cb), float>();

    // Where this thread's runs of 4 start: x fragment m, run e at pa[m][e]; W at pb[e].
    const device float* pa[FM][NA / 4];
    const device float* pb[NB / 4];
    MA_LIN_UNROLL
    for (int e = 0; e < NA / 4; ++e) {
        const auto ix = ca.get_multidimensional_index(e * 4);
        MA_LIN_UNROLL
        for (int m = 0; m < FM; ++m) {
            const uint row = min(r0 + uint(m * 16 + int(ix[1])), R - 1u);
            pa[m][e] = x + ulong(row) * I + uint(ix[0]);
        }
    }
    MA_LIN_UNROLL
    for (int e = 0; e < NB / 4; ++e) {
        const auto ix = cb.get_multidimensional_index(e * 4);
        const uint row = min(c0 + uint(ix[1]), O - 1u);
        pb[e] = w + ulong(row) * I + uint(ix[0]);
    }

    float acc[FM][NC];
    MA_LIN_UNROLL
    for (int m = 0; m < FM; ++m) {
        MA_LIN_UNROLL
        for (int e = 0; e < NC; ++e) {
            acc[m][e] = 0.0f;
        }
    }

    MA_LIN_NO_UNROLL
    for (uint k0 = 0; k0 < I; k0 += uint(BK)) {
        threadgroup_barrier(mem_flags::mem_none);
        if (!active) {
            continue;
        }
        const uint k1 = min(k0 + uint(BK), I);
        MA_LIN_NO_UNROLL
        for (uint k = k0; k < k1; k += 16u) {
            float a[FM][NA];
            float b[NB];
            MA_LIN_UNROLL
            for (int m = 0; m < FM; ++m) {
                MA_LIN_UNROLL
                for (int e = 0; e < NA / 4; ++e) {
                    const float4 t = float4(*(const device packed_float4*)(pa[m][e] + k));
                    a[m][e * 4] = t.x;
                    a[m][e * 4 + 1] = t.y;
                    a[m][e * 4 + 2] = t.z;
                    a[m][e * 4 + 3] = t.w;
                }
            }
            MA_LIN_UNROLL
            for (int e = 0; e < NB / 4; ++e) {
                const float4 t = float4(*(const device packed_float4*)(pb[e] + k));
                b[e * 4] = t.x;
                b[e * 4 + 1] = t.y;
                b[e * 4 + 2] = t.z;
                b[e * 4 + 3] = t.w;
            }
            MA_LIN_UNROLL
            for (int m = 0; m < FM; ++m) {
                MA_LIN_UNROLL
                for (int e = 0; e < NA; ++e) {
                    ca[e] = a[m][e];
                }
                MA_LIN_UNROLL
                for (int e = 0; e < NB; ++e) {
                    cb[e] = b[e];
                }
                MA_LIN_UNROLL
                for (int e = 0; e < NC; ++e) {
                    cc[e] = acc[m][e];
                }
                op.run(ca, cb, cc);
                MA_LIN_UNROLL
                for (int e = 0; e < NC; ++e) {
                    acc[m][e] = cc[e];
                }
            }
        }
    }
    if (!active) {
        return;
    }

    MA_LIN_UNROLL
    for (int e = 0; e < NC; ++e) {
        const auto ix = cc.get_multidimensional_index(e);
        const uint col = c0 + uint(ix[0]);
        if (col >= O) {
            continue;
        }
        const float bj = has_bias ? bias[col] : 0.0f;
        MA_LIN_UNROLL
        for (int m = 0; m < FM; ++m) {
            const uint row = r0 + uint(m * 16 + int(ix[1]));
            if (row < row_end) {
                y[ulong(row) * O + col] = acc[m][e] + bj;
            }
        }
    }
}

}  // namespace ma_linear_tc

// -----------------------------------------------------------------------------
// PyTorch MPS entry point (METAL_SSM_TORCH_KERNEL == 1).
// -----------------------------------------------------------------------------

#if METAL_SSM_TORCH_KERNEL

kernel void linear_tc_fwd(
    const device float* x [[buffer(0)]],
    const device float* w [[buffer(1)]],
    const device float* bias [[buffer(2)]],
    const device uint* params [[buffer(3)]],
    device float* y [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]])
{
    ma_linear_tc::fwd_impl(x, w, bias, params, y, tgid, sgid);
}

#endif  // METAL_SSM_TORCH_KERNEL
