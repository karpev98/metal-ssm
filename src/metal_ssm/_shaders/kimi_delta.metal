#include "common/traits.h"

// =============================================================================
// Kimi Delta Attention: Gated DeltaNet with one decay per key channel
//
//   S_t   = diag(exp(g_t)) S_{t-1} + beta_t * k_t * (v_t - (diag(exp(g_t)) S_{t-1})^T k_t)^T
//   out_t = S_t^T (scale * q_t),    g_t of shape (K,)
//
// Kernels:
//   1) kda_gram_fwd          decayed products inside each chunk of 64 tokens
//   2) kda_gram_bwd          their gradient
//   3) kda_tri_inv           inverse of a unit lower triangle per chunk (MLX only: PyTorch has
//                            a triangular solve on the GPU, MLX has it on the CPU)
//   4) kda_block_decode_step L = 1 conv update over [q | k | v], decay, beta and delta step
//
// With G_i = g_0 + ... + g_i inside a chunk, the two products are, for i >= j,
//   qk_ij = sum_m q_im k_jm exp(G_im - G_jm)
//   kk_ij = sum_m k_im k_jm exp(G_im - G_jm)
// A decay per head would factor out of the sum. Here exp(G_i) and exp(-G_j) could only be
// moved into q and k, and exp(-G_j) overflows fp32 (64 tokens at g = -5 reach e^320). The
// kernels multiply k_j by one token's decay at a time instead, so every factor is <= 1.
// =============================================================================

#define KDA_CHUNK 64u
#define KDA_LANE_CH ((D_STATE + 31) / 32)
#define KDA_TRI 2080u  // 64 * 65 / 2

// q, k, g: (N, 64, K) fp32.  qk, kk: (N, 64, 64), zero above the diagonal; kk also on it.
// Launch: threadgroup_size = (256, 1, 1), threadgroups = (N, 1, 1).
// A SIMD-group walks the columns j = sg, sg + 8, ... downwards; its lanes share the channels.
inline void kda_gram_fwd_impl(
    const device float* q,
    const device float* k,
    const device float* g,
    device float* qk,
    device float* kk,
    uint n,
    uint tid)
{
    const uint lane = tid & 31u;
    const uint sg = tid >> 5u;
    const ulong in_base = ulong(n) * ulong(KDA_CHUNK * uint(D_STATE));
    const ulong out_base = ulong(n) * ulong(KDA_CHUNK * KDA_CHUNK);
    const device float* qn = q + in_base;
    const device float* kn = k + in_base;
    const device float* gn = g + in_base;

    for (uint j = sg; j < KDA_CHUNK; j += 8u) {
        float w[KDA_LANE_CH];
        float dot_q = 0.0f;
        uint t = 0u;
        for (uint m = lane; m < uint(D_STATE); m += 32u, ++t) {
            w[t] = kn[j * uint(D_STATE) + m];
            dot_q = fma(qn[j * uint(D_STATE) + m], w[t], dot_q);
        }
        dot_q = simd_sum(dot_q);
        if (lane == 0u) {
            qk[out_base + j * KDA_CHUNK + j] = dot_q;
        }
        for (uint i = lane; i <= j; i += 32u) {
            kk[out_base + i * KDA_CHUNK + j] = 0.0f;
            if (i < j) {
                qk[out_base + i * KDA_CHUNK + j] = 0.0f;
            }
        }
        for (uint i = j + 1u; i < KDA_CHUNK; ++i) {
            float2 dots = 0.0f;
            t = 0u;
            for (uint m = lane; m < uint(D_STATE); m += 32u, ++t) {
                const uint at = i * uint(D_STATE) + m;
                w[t] *= metal::exp(gn[at]);
                dots = fma(float2(qn[at], kn[at]), float2(w[t]), dots);
            }
            dots = simd_sum(dots);
            if (lane == 0u) {
                qk[out_base + i * KDA_CHUNK + j] = dots.x;
                kk[out_base + i * KDA_CHUNK + j] = dots.y;
            }
        }
    }
}

// Gradient of kda_gram_fwd: x_qk, x_kk (N, 64, 64) -> dq, dk, dg (N, 64, K).
// Launch: threadgroup_size = (128, 1, 1), threadgroups = (ceil_div(K, 128), N, 1).
// Every thread handles one channel and holds its 64 decays exp(G_i - G_j), advanced row by
// row. A decay g_t acts on the pairs j < t <= i, hence its gradient is the sum over the
// rows i >= t minus the sum over the columns j >= t.
inline void kda_gram_bwd_impl(
    const device float* q,
    const device float* k,
    const device float* g,
    const device float* x_qk,
    const device float* x_kk,
    device float* dq,
    device float* dk,
    device float* dg,
    uint3 tgid,
    uint3 tid3,
    threadgroup float2* x_tri)
{
    const uint tid = tid3.x;
    const ulong n = ulong(tgid.y);
    const ulong x_base = n * ulong(KDA_CHUNK * KDA_CHUNK);
    for (uint r = tid; r < KDA_CHUNK * KDA_CHUNK; r += 128u) {
        const uint i = r / KDA_CHUNK;
        const uint j = r % KDA_CHUNK;
        if (j <= i) {
            x_tri[i * (i + 1u) / 2u + j] = float2(x_qk[x_base + r], x_kk[x_base + r]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint m = tgid.x * 128u + tid;
    if (m >= uint(D_STATE)) {
        return;
    }
    const ulong base = n * ulong(KDA_CHUNK * uint(D_STATE)) + ulong(m);
    float decay[KDA_CHUNK];
    float col[KDA_CHUNK];  // gradient of k_j as the column of a product
    float ks[KDA_CHUNK];
    float net[KDA_CHUNK];  // row sum minus column sum of token i, for dg
    for (uint i = 0u; i < KDA_CHUNK; ++i) {
        const ulong at = base + ulong(i * uint(D_STATE));
        const float q_i = q[at];
        const float k_i = k[at];
        const float a = metal::exp(g[at]);
        const threadgroup float2* x_row = x_tri + i * (i + 1u) / 2u;
        float2 row = 0.0f;
        for (uint j = 0u; j < i; ++j) {
            const float d = decay[j] * a;
            decay[j] = d;
            const float2 x = x_row[j] * d;
            row = fma(x, float2(ks[j]), row);
            col[j] += x.x * q_i + x.y * k_i;
        }
        const float x_ii = x_row[i].x;
        decay[i] = 1.0f;
        ks[i] = k_i;
        col[i] = 0.0f;
        net[i] = row.x * q_i + row.y * k_i;
        dq[at] = row.x + x_ii * k_i;
        dk[at] = row.y + x_ii * q_i;
    }
    float acc = 0.0f;
    for (uint r = 0u; r < KDA_CHUNK; ++r) {
        const uint i = KDA_CHUNK - 1u - r;
        const ulong at = base + ulong(i * uint(D_STATE));
        acc += net[i] - col[i] * ks[i];
        dg[at] = acc;
        dk[at] += col[i];
    }
}

// Inverse of I + L for the strict lower triangle of L: (N, 64, 64) fp32, zero above the
// diagonal.  Launch: threadgroup_size = (64, 1, 1), threadgroups = (N, 1, 1).
// Forward substitution; every thread solves for one column.
inline void kda_tri_inv_impl(
    const device float* l,
    device float* inv,
    uint n,
    uint j,
    threadgroup float* s_l)
{
    const ulong base = ulong(n) * ulong(KDA_CHUNK * KDA_CHUNK);
    for (uint i = 0u; i < KDA_CHUNK; ++i) {
        s_l[i * KDA_CHUNK + j] = l[base + i * KDA_CHUNK + j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float x[KDA_CHUNK];
    for (uint i = 0u; i < KDA_CHUNK; ++i) {
        float acc = (i == j) ? 1.0f : 0.0f;
        for (uint m = j; m < i; ++m) {
            acc = fma(-s_l[i * KDA_CHUNK + m], x[m], acc);
        }
        x[i] = acc;
        inv[base + i * KDA_CHUNK + j] = acc;
    }
}

// Fused decode step.  qkv: (B, 3 * H * D) laid out [q | k | v]; f: (B, H * K) decay input;
// b: (B, H) beta input; state: (B, H, K, V) fp32, like the state the models cache.
// params: [0] batch, [1] conv_width, [2] has_conv_bias, [3] conv SiLU, [4] heads,
//   [5] scale bits, [6] L2-normalize q and k, [7] decay mode, [8] lower bound bits,
//   [9] has_dt_bias, [10] beta = sigmoid(b)
// Decay modes: 0  g = f;  1  g = -rate[h] * softplus(f + dt_bias)
//              2  g = lower_bound * sigmoid(rate[h] * (f + dt_bias))
// Launch: threadgroup_size = (32, 8, 1), threadgroups = (ceil_div(V, 8), H, B).
// Row 0 evaluates q, k and the decays of the head once into threadgroup memory; every row
// then updates one of the V state columns.
template <
    typename QkvPtr, typename FPtr, typename BPtr, typename ConvPtr, typename WPtr,
    typename CbPtr, typename RatePtr, typename DtPtr, typename StPtr, typename ParamPtr>
inline void kda_block_decode_step_impl(
    QkvPtr qkv,
    FPtr f_in,
    BPtr b_in,
    ConvPtr conv_state,
    WPtr conv_weight,
    CbPtr conv_bias,
    RatePtr rate,
    DtPtr dt_bias,
    StPtr state_in,
    ParamPtr params,
    device float* out,
    device IOStorageT* next_conv,
    device float* next_state,
    uint3 tgid,
    uint3 tid,
    threadgroup float* s_head)  // [q | k | decay | beta]: 3 * D_STATE + 1
{
    threadgroup float* s_q = s_head;
    threadgroup float* s_k = s_head + D_STATE;
    threadgroup float* s_a = s_head + 2 * D_STATE;
    threadgroup float* s_beta = s_head + 3 * D_STATE;

    const uint batch = params[0];
    const uint state_len = metal::clamp(params[1], 1u, 4u) - 1u;
    const uint has_bias = params[2];
    const uint conv_act = params[3];
    const uint heads = params[4];
    const uint decay_mode = params[7];
    const float lower_bound = as_type<float>(params[8]);

    const uint lane = tid.x;
    const uint row = tid.y;
    const uint p = tgid.x * 8u + row;
    const uint h = tgid.y;
    const uint b = tgid.z;
    const bool live = (b < batch) && (h < heads);
    const uint key_dim = heads * uint(D_STATE);
    const uint conv_ch = 2u * key_dim + heads * uint(HEAD_DIM);
    const uint row_base = b * conv_ch;
    const uint head_idx = b * heads + h;

    if (live && row == 0u) {
        const bool owner = tgid.x == 0u;  // one threadgroup per head advances the conv state
        float2 sq = 0.0f;
        for (uint m = lane; m < uint(D_STATE); m += 32u) {
            const uint q_ch = h * uint(D_STATE) + m;
            const uint k_ch = key_dim + q_ch;
            const float q_m = block_conv_step_tap(
                conv_state, conv_weight, conv_bias, qkv, next_conv,
                (row_base + q_ch) * state_len, q_ch * (state_len + 1u),
                row_base + q_ch, q_ch, state_len, has_bias, conv_act, owner);
            const float k_m = block_conv_step_tap(
                conv_state, conv_weight, conv_bias, qkv, next_conv,
                (row_base + k_ch) * state_len, k_ch * (state_len + 1u),
                row_base + k_ch, k_ch, state_len, has_bias, conv_act, owner);
            s_q[m] = q_m;
            s_k[m] = k_m;
            sq = fma(float2(q_m, k_m), float2(q_m, k_m), sq);

            float g_m = io_to_float(f_in[b * key_dim + q_ch]);
            if (decay_mode != 0u) {
                const float raw = g_m + ((params[9] != 0u) ? dt_bias[q_ch] : 0.0f);
                if (decay_mode == 1u) {
                    const float sp = (raw > 20.0f) ? raw : metal::log(1.0f + metal::exp(raw));
                    g_m = -rate[h] * sp;
                } else {
                    g_m = lower_bound * sigmoid_f32(rate[h] * raw);
                }
            }
            s_a[m] = safe_exp(g_m);
        }
        float q_sc = as_type<float>(params[5]);
        float k_sc = 1.0f;
        if (params[6] != 0u) {
            sq = metal::rsqrt(simd_sum(sq) + 1.0e-6f);
            q_sc *= sq.x;
            k_sc = sq.y;
        }
        for (uint m = lane; m < uint(D_STATE); m += 32u) {
            s_q[m] *= q_sc;
            s_k[m] *= k_sc;
        }
        if (lane == 0u) {
            const float beta = io_to_float(b_in[head_idx]);
            s_beta[0] = (params[10] != 0u) ? sigmoid_f32(beta) : beta;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!live || p >= uint(HEAD_DIM)) {
        return;
    }

    const uint v_ch = 2u * key_dim + h * uint(HEAD_DIM) + p;
    float v_p = 0.0f;
    if (lane == 0u) {
        v_p = block_conv_step_tap(
            conv_state, conv_weight, conv_bias, qkv, next_conv,
            (row_base + v_ch) * state_len, v_ch * (state_len + 1u),
            row_base + v_ch, v_ch, state_len, has_bias, conv_act, true);
    }
    v_p = simd_broadcast_first(v_p);

    const uint st_base = head_idx * uint(D_STATE) * uint(HEAD_DIM) + p;
    float s_dec[KDA_LANE_CH];
    float pred = 0.0f;
    uint t = 0u;
    for (uint m = lane; m < uint(D_STATE); m += 32u, ++t) {
        s_dec[t] = s_a[m] * state_in[st_base + m * uint(HEAD_DIM)];
        pred = fma(s_dec[t], s_k[m], pred);
    }
    const float delta = s_beta[0] * (v_p - simd_sum(pred));
    float out_part = 0.0f;
    t = 0u;
    for (uint m = lane; m < uint(D_STATE); m += 32u, ++t) {
        const float s_new = fma(s_k[m], delta, s_dec[t]);
        next_state[st_base + m * uint(HEAD_DIM)] = s_new;
        out_part = fma(s_new, s_q[m], out_part);
    }
    const float out_p = simd_sum(out_part);
    if (lane == 0u) {
        out[head_idx * uint(HEAD_DIM) + p] = out_p;
    }
}

// -----------------------------------------------------------------------------
// PyTorch MPS Kernel Entry Wrappers (METAL_SSM_TORCH_KERNEL == 1)
// -----------------------------------------------------------------------------

#if METAL_SSM_TORCH_KERNEL

kernel void kda_gram_fwd(
    const device float* q [[buffer(0)]],
    const device float* k [[buffer(1)]],
    const device float* g [[buffer(2)]],
    device float* qk [[buffer(3)]],
    device float* kk [[buffer(4)]],
    uint n [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    kda_gram_fwd_impl(q, k, g, qk, kk, n, tid);
}

kernel void kda_gram_bwd(
    const device float* q [[buffer(0)]],
    const device float* k [[buffer(1)]],
    const device float* g [[buffer(2)]],
    const device float* x_qk [[buffer(3)]],
    const device float* x_kk [[buffer(4)]],
    device float* dq [[buffer(5)]],
    device float* dk [[buffer(6)]],
    device float* dg [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    threadgroup float2 x_tri[KDA_TRI];
    kda_gram_bwd_impl(q, k, g, x_qk, x_kk, dq, dk, dg, tgid, tid, x_tri);
}

kernel void kda_block_decode_step(
    const device IOStorageT* qkv [[buffer(0)]],
    const device IOStorageT* f_in [[buffer(1)]],
    const device IOStorageT* b_in [[buffer(2)]],
    const device IOStorageT* conv_state [[buffer(3)]],
    const device IOStorageT* conv_weight [[buffer(4)]],
    const device IOStorageT* conv_bias [[buffer(5)]],
    const device float* rate [[buffer(6)]],
    const device float* dt_bias [[buffer(7)]],
    const device float* state_in [[buffer(8)]],
    const device uint* params [[buffer(9)]],
    device float* out [[buffer(10)]],
    device IOStorageT* next_conv [[buffer(11)]],
    device float* next_state [[buffer(12)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    threadgroup float s_head[3 * D_STATE + 1];
    kda_block_decode_step_impl(
        qkv, f_in, b_in, conv_state, conv_weight, conv_bias, rate, dt_bias, state_in,
        params, out, next_conv, next_state, tgid, tid, s_head);
}

#endif  // METAL_SSM_TORCH_KERNEL
