#include "common/traits.h"

// =============================================================================
// rmsnorm_gated.metal
//   Fused Group-RMSNorm + SiLU Gating forward and backward kernels across
//   arbitrary group_size (D_group = 64 .. 8192+) within <= 1 KB threadgroup SRAM.
//
// Parameter buffer `params` (6 uint32s):
//   [0] = rows         (flattened leading row count)
//   [1] = cols         (D; must be divisible by group_size; num_groups = cols / group_size)
//   [2] = group_size   (D_group)
//   [3] = eps_bits     (as_type<float>(params[3]))
//   [4] = has_z        (0 or 1)
//   [5] = has_weight   (0 or 1)
//
// Modes (compile-time macro NORM_BEFORE_GATE):
//   NORM_BEFORE_GATE == 1:
//     u_i = x_i
//     rstd = rsqrt(mean(u^2) + eps)
//     y_i = (u_i * rstd * w_i) * (has_z ? silu(z_i) : 1.0f)
//   NORM_BEFORE_GATE == 0:
//     u_i = x_i * (has_z ? silu(z_i) : 1.0f)
//     rstd = rsqrt(mean(u^2) + eps)
//     y_i = u_i * rstd * w_i
//
// Launch geometry:
//   1) rmsnorm_gated_fwd:
//      - threadgroup_size = (256, 1, 1)
//      - threadgroups     = (num_groups, rows, 1)
//      - total threads    = (num_groups * 256, rows, 1)
//      - `rstd` shape     = (rows, num_groups) in fp32
//   2) rmsnorm_gated_bwd:
//      - threadgroup_size = (256, 1, 1)
//      - threadgroups     = (num_groups, row_tiles, 1)
//                           (e.g. row_tiles = ceil_div(rows, 16), or any 1 <= row_tiles <= rows)
//      - total threads    = (num_groups * 256, row_tiles, 1)
//      - `dw_partial`     = (row_tiles, cols) in fp32 (summed on host via sum(0))
// =============================================================================

constant constexpr uint RMSNORM_DEFAULT_TG_SIZE = 256u;
constant constexpr uint RMSNORM_BWD_ROWS_PER_TILE = 16u;

inline float rmsnorm_tg_reduce_sum(
    float val,
    threadgroup float* shared_sum,
    uint simd_lane,
    uint simd_id,
    uint num_sg)
{
    const float sg_sum = simd_sum(val);
    if (simd_lane == 0u) {
        shared_sum[simd_id] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float v = (simd_lane < num_sg) ? shared_sum[simd_lane] : 0.0f;
    const float total = simd_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

// -----------------------------------------------------------------------------
// 1. Forward Pass (rmsnorm_gated_fwd_impl)
// -----------------------------------------------------------------------------

template <
    typename XPtr,
    typename ZPtr,
    typename WPtr,
    typename ParamsPtr>
inline void rmsnorm_gated_fwd_impl(
    XPtr x,
    ZPtr z,
    WPtr weight,
    ParamsPtr params,
    device IOStorageT* out,
    device float* rstd,
    uint3 tgid,
    uint3 tid,
    uint simd_lane,
    uint simd_id,
    threadgroup float* shared_sum,
    uint tg_size = RMSNORM_DEFAULT_TG_SIZE)
{
    const uint rows = params[0];
    const uint cols = params[1];
    const uint group_size = params[2];
    const float eps = as_type<float>(params[3]);
    const uint has_z = params[4];
    const uint has_weight = params[5];

    if (rows == 0u || cols == 0u || group_size == 0u) {
        return;
    }

    const uint num_groups = cols / group_size;
    const uint group_idx = tgid.x;
    const uint row = tgid.y;
    if (group_idx >= num_groups || row >= rows) {
        return;
    }

    const uint num_sg = (tg_size + 31u) >> 5u;
    const ulong col_base = ulong(group_idx) * ulong(group_size);
    const ulong row_base = ulong(row) * ulong(cols) + col_base;

    float local_sq_sum = 0.0f;
    for (uint i = tid.x; i < group_size; i += tg_size) {
        const ulong idx = row_base + ulong(i);
        const float x_i = io_to_float(x[idx]);
#if NORM_BEFORE_GATE
        const float u_i = x_i;
#else
        const float g_i = (has_z != 0u) ? silu_f32(io_to_float(z[idx])) : 1.0f;
        const float u_i = x_i * g_i;
#endif
        local_sq_sum = fma(u_i, u_i, local_sq_sum);
    }

    const float total_sq_sum =
        rmsnorm_tg_reduce_sum(local_sq_sum, shared_sum, simd_lane, simd_id, num_sg);
    const float rstd_val = metal::rsqrt(total_sq_sum / float(group_size) + eps);

    if (tid.x == 0u) {
        rstd[ulong(row) * ulong(num_groups) + ulong(group_idx)] = rstd_val;
    }

    for (uint i = tid.x; i < group_size; i += tg_size) {
        const ulong idx = row_base + ulong(i);
        const ulong col = col_base + ulong(i);
        const float x_i = io_to_float(x[idx]);
        const float g_i = (has_z != 0u) ? silu_f32(io_to_float(z[idx])) : 1.0f;
        const float w_i = (has_weight != 0u) ? io_to_float(weight[col]) : 1.0f;
#if NORM_BEFORE_GATE
        const float y_i = (x_i * rstd_val * w_i) * g_i;
#else
        const float y_i = (x_i * g_i) * rstd_val * w_i;
#endif
        out[idx] = float_to_io(y_i);
    }
}

// -----------------------------------------------------------------------------
// 2. Backward Pass (rmsnorm_gated_bwd_impl)
// -----------------------------------------------------------------------------

template <
    typename XPtr,
    typename ZPtr,
    typename WPtr,
    typename DoutPtr,
    typename RstdPtr,
    typename ParamsPtr>
inline void rmsnorm_gated_bwd_impl(
    XPtr x,
    ZPtr z,
    WPtr weight,
    DoutPtr dout,
    RstdPtr rstd,
    ParamsPtr params,
    device IOStorageT* dx,
    device IOStorageT* dz,
    device float* dw_partial,
    uint3 tgid,
    uint3 tid,
    uint simd_lane,
    uint simd_id,
    threadgroup float* shared_sum,
    uint num_row_tiles = 0u,
    uint tg_size = RMSNORM_DEFAULT_TG_SIZE)
{
    const uint rows = params[0];
    const uint cols = params[1];
    const uint group_size = params[2];
    const uint has_z = params[4];
    const uint has_weight = params[5];

    if (cols == 0u || group_size == 0u) {
        return;
    }

    const uint num_groups = cols / group_size;
    const uint group_idx = tgid.x;
    const uint row_tile = tgid.y;
    if (group_idx >= num_groups) {
        return;
    }

    const uint effective_row_tiles = (num_row_tiles > 0u)
        ? num_row_tiles
        : ((rows + RMSNORM_BWD_ROWS_PER_TILE - 1u) / RMSNORM_BWD_ROWS_PER_TILE);

    if (row_tile >= effective_row_tiles && rows > 0u) {
        return;
    }

    const ulong col_base = ulong(group_idx) * ulong(group_size);
    const ulong dw_tile_base = ulong(row_tile) * ulong(cols) + col_base;

    if (has_weight != 0u) {
        for (uint i = tid.x; i < group_size; i += tg_size) {
            dw_partial[dw_tile_base + ulong(i)] = 0.0f;
        }
    }

    if (rows == 0u || effective_row_tiles == 0u) {
        return;
    }

    const uint rows_per_tile = (rows + effective_row_tiles - 1u) / effective_row_tiles;
    const uint row_start = row_tile * rows_per_tile;
    const uint row_end = metal::min(rows, row_start + rows_per_tile);
    if (row_start >= row_end) {
        return;
    }

    const uint num_sg = (tg_size + 31u) >> 5u;
    const float inv_group_size = 1.0f / float(group_size);

    for (uint row = row_start; row < row_end; ++row) {
        const ulong row_base = ulong(row) * ulong(cols) + col_base;
        const float r = rstd[ulong(row) * ulong(num_groups) + ulong(group_idx)];

        float local_dot = 0.0f;
        for (uint i = tid.x; i < group_size; i += tg_size) {
            const ulong idx = row_base + ulong(i);
            const ulong col = col_base + ulong(i);
            const float x_i = io_to_float(x[idx]);
            const float dy_i = io_to_float(dout[idx]);
            const float w_i = (has_weight != 0u) ? io_to_float(weight[col]) : 1.0f;
#if NORM_BEFORE_GATE
            const float g_i = (has_z != 0u) ? silu_f32(io_to_float(z[idx])) : 1.0f;
            const float u_hat_i = x_i * r;
            const float dn_i = dy_i * w_i * g_i;
#else
            const float g_i = (has_z != 0u) ? silu_f32(io_to_float(z[idx])) : 1.0f;
            const float u_hat_i = (x_i * g_i) * r;
            const float dn_i = dy_i * w_i;
#endif
            local_dot = fma(dn_i, u_hat_i, local_dot);
        }

        const float c_dot =
            rmsnorm_tg_reduce_sum(local_dot, shared_sum, simd_lane, simd_id, num_sg)
            * inv_group_size;

        for (uint i = tid.x; i < group_size; i += tg_size) {
            const ulong idx = row_base + ulong(i);
            const ulong col = col_base + ulong(i);
            const float x_i = io_to_float(x[idx]);
            const float dy_i = io_to_float(dout[idx]);
            const float w_i = (has_weight != 0u) ? io_to_float(weight[col]) : 1.0f;

#if NORM_BEFORE_GATE
            const float z_i = (has_z != 0u) ? io_to_float(z[idx]) : 0.0f;
            const float g_i = (has_z != 0u) ? silu_f32(z_i) : 1.0f;
            const float u_hat_i = x_i * r;
            const float dn_i = dy_i * w_i * g_i;
            const float dx_i = r * (dn_i - u_hat_i * c_dot);
            dx[idx] = float_to_io(dx_i);

            if (has_z != 0u) {
                const float dg_i = dy_i * u_hat_i * w_i;
                dz[idx] = float_to_io(silu_bwd_f32(z_i, dg_i));
            }
            if (has_weight != 0u) {
                dw_partial[dw_tile_base + ulong(i)] += dy_i * u_hat_i * g_i;
            }
#else
            const float z_i = (has_z != 0u) ? io_to_float(z[idx]) : 0.0f;
            const float g_i = (has_z != 0u) ? silu_f32(z_i) : 1.0f;
            const float u_hat_i = (x_i * g_i) * r;
            const float dn_i = dy_i * w_i;
            const float du_i = r * (dn_i - u_hat_i * c_dot);
            dx[idx] = float_to_io(du_i * g_i);

            if (has_z != 0u) {
                dz[idx] = float_to_io(silu_bwd_f32(z_i, du_i * x_i));
            }
            if (has_weight != 0u) {
                dw_partial[dw_tile_base + ulong(i)] += dy_i * u_hat_i;
            }
#endif
        }
    }
}

// -----------------------------------------------------------------------------
// MLX Body Helper Macros (when METAL_SSM_TORCH_KERNEL == 0)
// -----------------------------------------------------------------------------

#define METAL_SSM_MLX_RMSNORM_GATED_FWD_CALL(x, z, weight, params, out, rstd) \
    threadgroup float _ma_shared_sum[32]; \
    rmsnorm_gated_fwd_impl( \
        MA_IO_CONST_PTR(x), MA_IO_CONST_PTR(z), MA_IO_CONST_PTR(weight), \
        MA_CONST_PTR(uint, params), MA_IO_PTR(out), (device float*)(rstd), \
        threadgroup_position_in_grid, thread_position_in_threadgroup, \
        thread_index_in_simdgroup, simdgroup_index_in_threadgroup, \
        _ma_shared_sum, threads_per_threadgroup.x)

#define METAL_SSM_MLX_RMSNORM_GATED_BWD_CALL(x, z, weight, dout, rstd, params, dx, dz, dw_partial) \
    threadgroup float _ma_shared_sum[32]; \
    rmsnorm_gated_bwd_impl( \
        MA_IO_CONST_PTR(x), MA_IO_CONST_PTR(z), MA_IO_CONST_PTR(weight), \
        MA_IO_CONST_PTR(dout), MA_CONST_PTR(float, rstd), MA_CONST_PTR(uint, params), \
        MA_IO_PTR(dx), MA_IO_PTR(dz), (device float*)(dw_partial), \
        threadgroup_position_in_grid, thread_position_in_threadgroup, \
        thread_index_in_simdgroup, simdgroup_index_in_threadgroup, \
        _ma_shared_sum, (threads_per_grid.y / threads_per_threadgroup.y), \
        threads_per_threadgroup.x)

// -----------------------------------------------------------------------------
// PyTorch MPS Kernel Entry Wrappers (METAL_SSM_TORCH_KERNEL == 1)
// -----------------------------------------------------------------------------

#if METAL_SSM_TORCH_KERNEL

kernel void rmsnorm_gated_fwd(
    const device IOStorageT* x [[buffer(0)]],
    const device IOStorageT* z [[buffer(1)]],
    const device IOStorageT* weight [[buffer(2)]],
    const device uint* params [[buffer(3)]],
    device IOStorageT* out [[buffer(4)]],
    device float* rstd [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint3 tptg [[threads_per_threadgroup]])
{
    threadgroup float shared_sum[32];
    rmsnorm_gated_fwd_impl(
        x, z, weight, params, out, rstd,
        tgid, tid, simd_lane, simd_id, shared_sum, tptg.x);
}

kernel void rmsnorm_gated_bwd(
    const device IOStorageT* x [[buffer(0)]],
    const device IOStorageT* z [[buffer(1)]],
    const device IOStorageT* weight [[buffer(2)]],
    const device IOStorageT* dout [[buffer(3)]],
    const device float* rstd [[buffer(4)]],
    const device uint* params [[buffer(5)]],
    device IOStorageT* dx [[buffer(6)]],
    device IOStorageT* dz [[buffer(7)]],
    device float* dw_partial [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint3 num_tgs [[threadgroups_per_grid]],
    uint3 tptg [[threads_per_threadgroup]])
{
    threadgroup float shared_sum[32];
    rmsnorm_gated_bwd_impl(
        x, z, weight, dout, rstd, params, dx, dz, dw_partial,
        tgid, tid, simd_lane, simd_id, shared_sum, num_tgs.y, tptg.x);
}

#endif  // METAL_SSM_TORCH_KERNEL
