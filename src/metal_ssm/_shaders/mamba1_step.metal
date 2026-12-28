#include "common/traits.h"

// =============================================================================
// mamba1_step.metal
//   Everything between in_proj and out_proj of a Mamba-1 block for one token, in two passes.
//
//   mamba1_step_conv: conv update and activation, and the product with x_proj.  That product
//     sums over all channels: every threadgroup adds up its own M1_TILE channels and leaves
//     one partial sum per row.
//   mamba1_step_ssm: totals the partial sums into [dt | B | C], normalizes the three if asked,
//     then per channel runs dt_proj, softplus, the state update, the readout and the gate.
//
// Channels come in G groups of Dg = Dm / G with projections of their own (Zamba; otherwise
// G = 1), and a threadgroup never spans two groups.  P = R + 2 N is the width of [dt | B | C].
//
// Layouts: xz (B, 2 Dm) as [x | z], conv_state (B, Dm, KW - 1), conv_weight (Dm, KW),
//   x_proj (G, P, Dg), dt_proj (Dm, R), y (B, Dm), in the IO dtype;
//   A_log (Dm, N), D, dt_bias (Dm), norm_weight (P), in the IO dtype, or fp32 with M1_WIDE;
//   x (B, Dm), part (B, G, tiles, P) and the states (B, Dm, N), fp32.
// params: [0] B, [1] Dg, [2] G, [3] R, [4] KW, [5] flags, [6] norm eps bits
// Launch of both: threadgroup_size = (M1_TILE, 1, 1), threadgroups = (G * tiles, B, 1).
// =============================================================================

constant constexpr uint M1_N = uint(D_STATE);
constant constexpr uint M1_TILE = 256u;
constant constexpr uint M1_MAX_PROJ = 1024u;  // largest P

constant constexpr uint M1_CONV_BIAS = 1u;
constant constexpr uint M1_CONV_SILU = 2u;
constant constexpr uint M1_HAS_D = 4u;
constant constexpr uint M1_DT_BIAS = 8u;
constant constexpr uint M1_NORM = 16u;
constant constexpr uint M1_NORM_WEIGHT = 32u;
constant constexpr uint M1_WIDE = 64u;

#define M1_PARAM(ptr, i) \
    (wide ? MA_CONST_PTR(float, ptr)[i] : io_to_float(MA_IO_CONST_PTR(ptr)[i]))

template <typename InPtr, typename ParamPtr>
inline void mamba1_step_conv_impl(
    InPtr xz,
    InPtr conv_state,
    InPtr conv_weight,
    InPtr conv_bias,
    InPtr x_proj,
    ParamPtr params,
    device float* x,
    device IOStorageT* next_conv,
    device float* part,
    uint2 tgid,
    uint tid,
    threadgroup float* s_x)  // M1_TILE
{
    const uint dg = params[1];
    const uint dm = dg * params[2];
    const uint proj = params[3] + 2u * M1_N;
    const uint kw = params[4];
    const uint flags = params[5];
    const uint tiles = (dg + M1_TILE - 1u) / M1_TILE;
    const uint group = tgid.x / tiles;
    const uint first = (tgid.x % tiles) * M1_TILE;  // within the group
    const uint count = metal::min(M1_TILE, dg - first);

    float acc = 0.0f;
    if (tid < count) {
        const uint d = group * dg + first + tid;
        const ulong at = ulong(tgid.y) * dm + d;
        const IOStorageT x_raw = xz[ulong(tgid.y) * 2u * dm + d];
        acc = (flags & M1_CONV_BIAS) != 0u ? io_to_float(conv_bias[d]) : 0.0f;
        for (uint i = 0u; i + 1u < kw; ++i) {
            const IOStorageT past = conv_state[at * (kw - 1u) + i];
            acc = fma(io_to_float(conv_weight[d * kw + i]), io_to_float(past), acc);
            if (i > 0u) {
                next_conv[at * (kw - 1u) + i - 1u] = past;
            }
        }
        next_conv[at * (kw - 1u) + kw - 2u] = x_raw;
        acc = fma(io_to_float(conv_weight[d * kw + kw - 1u]), io_to_float(x_raw), acc);
        if ((flags & M1_CONV_SILU) != 0u) {
            acc = silu_f32(acc);
        }
        x[at] = acc;
    }
    s_x[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // One SIMD-group per row, eight channels per lane.
    const uint lane = tid & 31u;
    const ulong part_base = (ulong(tgid.y) * (params[2] * tiles) + tgid.x) * proj;
    for (uint r = tid >> 5u; r < proj; r += M1_TILE / 32u) {
        const ulong row = ulong(group * proj + r) * dg + first;
        float sum = 0.0f;
        for (uint j = lane * 4u; j < count; j += 128u) {
            if (j + 4u <= count) {
#pragma unroll
                for (uint c = 0u; c < 4u; ++c) {
                    sum = fma(io_to_float(x_proj[row + j + c]), s_x[j + c], sum);
                }
            } else {
                for (uint c = j; c < count; ++c) {
                    sum = fma(io_to_float(x_proj[row + c]), s_x[c], sum);
                }
            }
        }
        sum = simd_sum(sum);
        if (lane == 0u) {
            part[part_base + r] = sum;
        }
    }
}

template <
    typename InPtr, typename FPtr, typename APtr, typename DPtr, typename BiasPtr, typename NormPtr,
    typename ParamPtr>
inline void mamba1_step_ssm_impl(
    InPtr xz,
    FPtr x,
    FPtr part,
    InPtr dt_proj,
    APtr a_log,
    DPtr d_skip,
    BiasPtr dt_bias,
    NormPtr norm_weight,
    FPtr state_in,
    ParamPtr params,
    device IOStorageT* y,
    device float* next_state,
    uint2 tgid,
    uint tid,
    threadgroup float* s_p)  // M1_MAX_PROJ + 3
{
    const uint dg = params[1];
    const uint dm = dg * params[2];
    const uint rank = params[3];
    const uint proj = rank + 2u * M1_N;
    const uint flags = params[5];
    const bool wide = (flags & M1_WIDE) != 0u;
    const uint tiles = (dg + M1_TILE - 1u) / M1_TILE;
    const uint group = tgid.x / tiles;
    const uint in_group = (tgid.x % tiles) * M1_TILE + tid;

    // [dt | B | C], and the factor of the norm of each behind it.
    const ulong part_base = (ulong(tgid.y) * params[2] + group) * (tiles * proj);
    for (uint r = tid; r < proj; r += M1_TILE) {
        float sum = 0.0f;
        for (uint i = 0u; i < tiles; ++i) {
            sum += part[part_base + i * proj + r];
        }
        s_p[r] = sum;
    }
    threadgroup float* s_f = s_p + M1_MAX_PROJ;
    if ((flags & M1_NORM) != 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 3u) {
            const uint from = tid == 0u ? 0u : rank + (tid - 1u) * M1_N;
            const uint n = tid == 0u ? rank : M1_N;
            float total = 0.0f;
            for (uint r = from; r < from + n; ++r) {
                total = fma(s_p[r], s_p[r], total);
            }
            s_f[tid] = metal::rsqrt(total / float(n) + as_type<float>(params[6]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = tid; r < proj; r += M1_TILE) {
            const float w = (flags & M1_NORM_WEIGHT) != 0u ? M1_PARAM(norm_weight, r) : 1.0f;
            s_p[r] *= w * s_f[r < rank ? 0u : (r < rank + M1_N ? 1u : 2u)];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (in_group >= dg) {
        return;
    }

    const uint d = group * dg + in_group;
    const ulong at = ulong(tgid.y) * dm + d;
    float dt = (flags & M1_DT_BIAS) != 0u ? M1_PARAM(dt_bias, d) : 0.0f;
    for (uint r = 0u; r < rank; ++r) {
        dt = fma(io_to_float(dt_proj[ulong(d) * rank + r]), s_p[r], dt);
    }
    const float delta = dt > 20.0f ? dt : metal::log(1.0f + metal::exp(dt));
    const float xv = x[at];
    const threadgroup float* s_b = s_p + rank;
    const threadgroup float* s_c = s_b + M1_N;
    float acc = (flags & M1_HAS_D) != 0u ? M1_PARAM(d_skip, d) * xv : 0.0f;
#pragma unroll
    for (uint n = 0u; n < M1_N; ++n) {
        const float rate = metal::exp(M1_PARAM(a_log, d * M1_N + n));
        const float decay = metal::exp(metal::max(-delta * rate, -88.0f));
        const float h = fma(decay, state_in[at * M1_N + n], delta * s_b[n] * xv);
        next_state[at * M1_N + n] = h;
        acc = fma(s_c[n], h, acc);
    }
    y[at] = float_to_io(acc * silu_f32(io_to_float(xz[ulong(tgid.y) * 2u * dm + dm + d])));
}

#if METAL_SSM_TORCH_KERNEL

kernel void mamba1_step_conv(
    const device IOStorageT* xz [[buffer(0)]],
    const device IOStorageT* conv_state [[buffer(1)]],
    const device IOStorageT* conv_weight [[buffer(2)]],
    const device IOStorageT* conv_bias [[buffer(3)]],
    const device IOStorageT* x_proj [[buffer(4)]],
    const device uint* params [[buffer(5)]],
    device float* x [[buffer(6)]],
    device IOStorageT* next_conv [[buffer(7)]],
    device float* part [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float s_x[M1_TILE];
    mamba1_step_conv_impl(
        xz, conv_state, conv_weight, conv_bias, x_proj, params, x, next_conv, part, tgid.xy, tid,
        s_x);
}

kernel void mamba1_step_ssm(
    const device IOStorageT* xz [[buffer(0)]],
    const device float* x [[buffer(1)]],
    const device float* part [[buffer(2)]],
    const device IOStorageT* dt_proj [[buffer(3)]],
    const device IOStorageT* a_log [[buffer(4)]],
    const device IOStorageT* d_skip [[buffer(5)]],
    const device IOStorageT* dt_bias [[buffer(6)]],
    const device IOStorageT* norm_weight [[buffer(7)]],
    const device float* state_in [[buffer(8)]],
    const device uint* params [[buffer(9)]],
    device IOStorageT* y [[buffer(10)]],
    device float* next_state [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float s_p[M1_MAX_PROJ + 3u];
    mamba1_step_ssm_impl(
        xz, x, part, dt_proj, a_log, d_skip, dt_bias, norm_weight, state_in, params, y,
        next_state, tgid.xy, tid, s_p);
}

#endif  // METAL_SSM_TORCH_KERNEL
