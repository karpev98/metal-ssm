#include "common/traits.h"

// =============================================================================
// causal_conv1d.metal
//   Depthwise causal 1D convolution (K <= 4) with optional SiLU activation,
//   arbitrary (stride_b, stride_l, stride_c) view strides, initial/final state
//   passing, and variable-length sequence boundary resets (HAS_VARLEN).
//
// Parameter buffer `params` (14 uint32s):
//   [0]  = batch
//   [1]  = seq_len          (total_tokens when HAS_VARLEN == 1)
//   [2]  = channels
//   [3]  = conv_width       (1 <= K <= 4)
//   [4]  = x_stride_b
//   [5]  = x_stride_l
//   [6]  = x_stride_c
//   [7]  = out_stride_b     (dout stride_b in causal_conv1d_bwd_dx_dw)
//   [8]  = out_stride_l     (dout stride_l in causal_conv1d_bwd_dx_dw)
//   [9]  = out_stride_c     (dout stride_c in causal_conv1d_bwd_dx_dw)
//   [10] = has_bias
//   [11] = has_init_state
//   [12] = return_final_state
//   [13] = num_seq_tiles    (ceil_div(seq_len, 256))
//
// Launch geometry:
//   1) causal_conv1d_fwd:
//      - threadgroup_size = (32, 4, 1)  [128 threads]
//      - threadgroups     = (ceil_div(channels, 4), num_seq_tiles, batch)
//      - total threads    = (ceil_div(channels, 4) * 32, num_seq_tiles * 4, batch)
//   2) causal_conv1d_step:
//      - threadgroup_size = (256, 1, 1)
//      - threadgroups     = (ceil_div(channels, 256), batch, 1)
//      - total threads    = (ceil_div(channels, 256) * 256, batch, 1)
//   3) causal_conv1d_bwd_dx_dw:
//      - threadgroup_size = (32, 4, 1)  [128 threads]
//      - threadgroups     = (ceil_div(channels, 4), num_seq_tiles, 1)
//      - total threads    = (ceil_div(channels, 4) * 32, num_seq_tiles * 4, 1)
//      - Note: `dx` output is contiguous row-major (batch, seq_len, channels);
//        `dw_partial` is fp32 (num_seq_tiles, channels, conv_width);
//        `dbias_partial` is fp32 (num_seq_tiles, channels);
//        `dinit_state_f32` is fp32 (batch_or_num_seqs, channels, conv_width - 1).
// =============================================================================

constant constexpr uint CONV1D_SEQ_TILE = 256u;
constant constexpr uint CONV1D_SUB_TILE = 128u;
constant constexpr uint CONV1D_CHAN_TILE = 4u;
constant constexpr uint CONV1D_LANES = 32u;

// -----------------------------------------------------------------------------
// 1. Forward Prefill (causal_conv1d_fwd_impl)
// -----------------------------------------------------------------------------

template <
    typename XPtr,
    typename WPtr,
    typename BPtr,
    typename InitPtr,
    typename SeqPtr,
    typename ParamsPtr>
inline void causal_conv1d_fwd_impl(
    XPtr x,
    WPtr weight,
    BPtr bias,
    InitPtr init_state,
    SeqPtr seq_id,
    ParamsPtr params,
    device IOStorageT* out,
    device IOStorageT* final_state,
    uint3 tgid,
    uint3 tid,
    threadgroup float (*smem_x)[136],
    threadgroup int* smem_seq,
    bool has_override_strides = false,
    ulong3 ovr_x_st = ulong3(0ul),
    ulong3 ovr_out_st = ulong3(0ul))
{
    const uint batch = params[0];
    const uint seq_len = params[1];
    const uint channels = params[2];
    const uint conv_width = metal::min(params[3], 4u);
    const ulong x_stride_b = has_override_strides ? ovr_x_st.x : ulong(params[4]);
    const ulong x_stride_l = has_override_strides ? ovr_x_st.y : ulong(params[5]);
    const ulong x_stride_c = has_override_strides ? ovr_x_st.z : ulong(params[6]);
    const ulong out_stride_b = has_override_strides ? ovr_out_st.x : ulong(params[7]);
    const ulong out_stride_l = has_override_strides ? ovr_out_st.y : ulong(params[8]);
    const ulong out_stride_c = has_override_strides ? ovr_out_st.z : ulong(params[9]);
    const uint has_bias = params[10];
    const uint has_init_state = params[11];
    const uint return_final_state = params[12];
    const uint num_seq_tiles = params[13];
    const uint state_batch = params[14];
    const uint per_batch_state = params[15];

    const uint lane = tid.x;
    const uint c_local = tid.y;
    const uint c = tgid.x * CONV1D_CHAN_TILE + c_local;
    const uint seq_tile = tgid.y;
    const uint b = tgid.z;

    if (batch == 0u || seq_len == 0u || channels == 0u || conv_width == 0u ||
        b >= batch || seq_tile >= num_seq_tiles) {
        return;
    }

#if !HAS_VARLEN
    (void)seq_id;
    (void)smem_seq;
    (void)state_batch;
    (void)per_batch_state;
#endif

    const bool valid_c = (c < channels);
    const uint state_len = (conv_width > 1u) ? (conv_width - 1u) : 0u;

    float w_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float bias_val = 0.0f;
    if (valid_c) {
        const ulong w_base = ulong(c) * ulong(conv_width);
        for (uint k = 0u; k < conv_width; ++k) {
            w_reg[k] = io_to_float(weight[w_base + ulong(k)]);
        }
        if (has_bias != 0u) {
            bias_val = io_to_float(bias[c]);
        }
    }

    for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
        const uint t_sub_base = seq_tile * CONV1D_SEQ_TILE + half_idx * CONV1D_SUB_TILE;
        if (t_sub_base >= seq_len) {
            break;
        }

        // Load 3 left-halo elements + 128 sub-tile elements (indices 0..130)
#if HAS_VARLEN
        for (uint idx = lane; idx < 132u; idx += CONV1D_LANES) {
            const int t_signed = int(t_sub_base) - 3 + int(idx);
            const bool in_range = (t_signed >= 0) && (uint(t_signed) < seq_len);
            if (c_local == 0u) {
                int raw_s = in_range
                    ? seq_id[ulong(b) * ulong(seq_len) + ulong(uint(t_signed))]
                    : -1;
                if (has_init_state != 0u && raw_s >= 0 && uint(raw_s) >= state_batch) {
                    raw_s = -1;
                }
                smem_seq[idx] = raw_s;
            }
            if (idx < 131u) {
                float xv = 0.0f;
                if (valid_c && in_range) {
                    const ulong x_off = ulong(b) * x_stride_b
                        + ulong(uint(t_signed)) * x_stride_l
                        + ulong(c) * x_stride_c;
                    xv = io_to_float(x[x_off]);
                }
                smem_x[c_local][idx] = xv;
            }
        }
#else
        for (uint idx = lane; idx < 131u; idx += CONV1D_LANES) {
            const int t_signed = int(t_sub_base) - 3 + int(idx);
            float xv = 0.0f;
            if (valid_c) {
                if (t_signed >= 0 && uint(t_signed) < seq_len) {
                    const ulong x_off = ulong(b) * x_stride_b
                        + ulong(uint(t_signed)) * x_stride_l
                        + ulong(c) * x_stride_c;
                    xv = io_to_float(x[x_off]);
                } else if (t_signed < 0 && has_init_state != 0u && state_len > 0u) {
                    const int slot = int(state_len) + t_signed;
                    if (slot >= 0) {
                        const ulong st_off = (ulong(b) * ulong(channels) + ulong(c)) * ulong(state_len)
                            + ulong(uint(slot));
                        xv = io_to_float(init_state[st_off]);
                    }
                }
            }
            smem_x[c_local][idx] = xv;
        }
#endif

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint local_t = lane; local_t < CONV1D_SUB_TILE; local_t += CONV1D_LANES) {
            const uint t = t_sub_base + local_t;
            if (valid_c && t < seq_len) {
                const ulong out_off = ulong(b) * out_stride_b
                    + ulong(t) * out_stride_l
                    + ulong(c) * out_stride_c;

#if HAS_VARLEN
                const int s = smem_seq[3u + local_t];
                if (s < 0) {
                    out[out_off] = float_to_io(0.0f);
                } else {
                    uint m = 0u;
                    while (m < state_len && smem_seq[3u + local_t - (m + 1u)] == s) {
                        ++m;
                    }
                    float acc = bias_val;
                    for (uint d = 0u; d < conv_width; ++d) {
                        float x_hist = 0.0f;
                        if (d <= m) {
                            x_hist = smem_x[c_local][3u + local_t - d];
                        } else if (has_init_state != 0u && state_len > 0u) {
                            const int slot = int(state_len) + int(m) - int(d);
                            if (slot >= 0) {
                                const ulong st_off =
                                    (ulong(uint(s)) * ulong(channels) + ulong(c)) * ulong(state_len)
                                    + ulong(uint(slot));
                                x_hist = io_to_float(init_state[st_off]);
                            }
                        }
                        acc = fma(w_reg[conv_width - 1u - d], x_hist, acc);
                    }
#if HAS_SILU
                    const float y = silu_f32(acc);
#else
                    const float y = acc;
#endif
                    out[out_off] = float_to_io(y);

                    if (return_final_state != 0u && state_len > 0u) {
                        const bool write_b = (per_batch_state != 0u) && ((t + 1u) == seq_len);
                        const bool write_s = (per_batch_state == 0u) &&
                            (smem_seq[3u + local_t + 1u] != s) && (uint(s) < state_batch);
                        if (write_b || write_s) {
                            const uint dst_slot = write_b ? b : uint(s);
                            const ulong fst_base =
                                (ulong(dst_slot) * ulong(channels) + ulong(c)) * ulong(state_len);
                            for (uint s_idx = 0u; s_idx < state_len; ++s_idx) {
                                const uint back = (state_len - 1u) - s_idx;
                                IOStorageT st_val = float_to_io(0.0f);
                                if (back <= m) {
                                    const uint t_src = t - back;
                                    st_val = x[ulong(b) * x_stride_b
                                        + ulong(t_src) * x_stride_l
                                        + ulong(c) * x_stride_c];
                                } else if (has_init_state != 0u && !write_b) {
                                    const uint slot = s_idx + m + 1u;
                                    st_val = init_state[fst_base + ulong(slot)];
                                }
                                final_state[fst_base + ulong(s_idx)] = st_val;
                            }
                        }
                    }
                }
#else
                float acc = bias_val;
                for (uint d = 0u; d < conv_width; ++d) {
                    acc = fma(w_reg[conv_width - 1u - d], smem_x[c_local][3u + local_t - d], acc);
                }
#if HAS_SILU
                const float y = silu_f32(acc);
#else
                const float y = acc;
#endif
                out[out_off] = float_to_io(y);

                if (return_final_state != 0u && state_len > 0u && (t + 1u == seq_len)) {
                    const ulong fst_base =
                        (ulong(b) * ulong(channels) + ulong(c)) * ulong(state_len);
                    for (uint s_idx = 0u; s_idx < state_len; ++s_idx) {
                        const int pos = int(seq_len) - int(state_len) + int(s_idx);
                        IOStorageT st_val = float_to_io(0.0f);
                        if (pos >= 0) {
                            st_val = x[ulong(b) * x_stride_b
                                + ulong(uint(pos)) * x_stride_l
                                + ulong(c) * x_stride_c];
                        } else if (has_init_state != 0u) {
                            const uint slot = uint(int(state_len) + pos);
                            st_val = init_state[fst_base + ulong(slot)];
                        }
                        final_state[fst_base + ulong(s_idx)] = st_val;
                    }
                }
#endif
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// -----------------------------------------------------------------------------
// 2. Single-Step Decode Update (causal_conv1d_step_impl, L = 1)
// -----------------------------------------------------------------------------

template <
    typename XPtr,
    typename StPtr,
    typename WPtr,
    typename BPtr,
    typename ParamsPtr>
inline void causal_conv1d_step_impl(
    XPtr x,
    StPtr conv_state,
    WPtr weight,
    BPtr bias,
    ParamsPtr params,
    device IOStorageT* out,
    device IOStorageT* next_state,
    uint2 gid,
    bool has_override_strides = false,
    ulong3 ovr_x_st = ulong3(0ul),
    ulong3 ovr_out_st = ulong3(0ul))
{
    const uint batch = params[0];
    const uint channels = params[2];
    const uint conv_width = metal::min(params[3], 4u);
    const ulong x_stride_b = has_override_strides ? ovr_x_st.x : ulong(params[4]);
    const ulong x_stride_c = has_override_strides ? ovr_x_st.z : ulong(params[6]);
    const ulong out_stride_b = has_override_strides ? ovr_out_st.x : ulong(params[7]);
    const ulong out_stride_c = has_override_strides ? ovr_out_st.z : ulong(params[9]);
    const uint has_bias = params[10];

    const uint c = gid.x;
    const uint b = gid.y;
    if (c >= channels || b >= batch || conv_width == 0u) {
        return;
    }

    const uint state_len = (conv_width > 1u) ? (conv_width - 1u) : 0u;
    const ulong st_base = (ulong(b) * ulong(channels) + ulong(c)) * ulong(state_len);
    const ulong w_base = ulong(c) * ulong(conv_width);

    IOStorageT s_old[3];
    for (uint s = 0u; s < state_len; ++s) {
        s_old[s] = conv_state[st_base + ulong(s)];
    }

    const IOStorageT x_raw = x[ulong(b) * x_stride_b + ulong(c) * x_stride_c];
    const float x_val = io_to_float(x_raw);

    float acc = (has_bias != 0u) ? io_to_float(bias[c]) : 0.0f;
    for (uint s = 0u; s < state_len; ++s) {
        acc = fma(io_to_float(weight[w_base + ulong(s)]), io_to_float(s_old[s]), acc);
    }
    acc = fma(io_to_float(weight[w_base + ulong(state_len)]), x_val, acc);

    if (state_len > 0u) {
        for (uint s = 0u; s + 1u < state_len; ++s) {
            next_state[st_base + ulong(s)] = s_old[s + 1u];
        }
        next_state[st_base + ulong(state_len - 1u)] = x_raw;
    }

#if HAS_SILU
    const float y = silu_f32(acc);
#else
    const float y = acc;
#endif
    out[ulong(b) * out_stride_b + ulong(c) * out_stride_c] = float_to_io(y);
}

// -----------------------------------------------------------------------------
// 3. Backward Pass (causal_conv1d_bwd_dx_dw_impl)
// -----------------------------------------------------------------------------

template <
    typename XPtr,
    typename WPtr,
    typename BPtr,
    typename InitPtr,
    typename DoutPtr,
    typename DfinPtr,
    typename SeqPtr,
    typename ParamsPtr>
inline void causal_conv1d_bwd_dx_dw_impl(
    XPtr x,
    WPtr weight,
    BPtr bias,
    InitPtr init_state,
    DoutPtr dout,
    DfinPtr dfinal_state,
    SeqPtr seq_id,
    ParamsPtr params,
    device IOStorageT* dx,
    device float* dw_partial,
    device float* dbias_partial,
    device float* dinit_state_f32,
    uint3 tgid,
    uint3 tid,
    threadgroup float (*smem)[160],
    threadgroup int* smem_seq,
    bool has_override_strides = false,
    ulong3 ovr_x_st = ulong3(0ul),
    ulong3 ovr_out_st = ulong3(0ul))
{
    const uint batch = params[0];
    const uint seq_len = params[1];
    const uint channels = params[2];
    const uint conv_width = metal::min(params[3], 4u);
    const ulong x_stride_b = has_override_strides ? ovr_x_st.x : ulong(params[4]);
    const ulong x_stride_l = has_override_strides ? ovr_x_st.y : ulong(params[5]);
    const ulong x_stride_c = has_override_strides ? ovr_x_st.z : ulong(params[6]);
    const ulong dout_stride_b = has_override_strides ? ovr_out_st.x : ulong(params[7]);
    const ulong dout_stride_l = has_override_strides ? ovr_out_st.y : ulong(params[8]);
    const ulong dout_stride_c = has_override_strides ? ovr_out_st.z : ulong(params[9]);
    const uint has_bias = params[10];
    const uint has_init_state = params[11];
    const uint return_final_state = params[12];
    const uint num_seq_tiles = params[13];
    const uint state_batch = params[14];
    const uint per_batch_state = params[15];

    const uint lane = tid.x;
    const uint c_local = tid.y;
    const uint c = tgid.x * CONV1D_CHAN_TILE + c_local;
    const uint seq_tile = tgid.y;

    if (channels == 0u || conv_width == 0u || seq_tile >= num_seq_tiles) {
        return;
    }

#if !HAS_VARLEN
    (void)seq_id;
    (void)smem_seq;
    (void)state_batch;
    (void)per_batch_state;
#endif

    const bool valid_c = (c < channels);
    const uint state_len = (conv_width > 1u) ? (conv_width - 1u) : 0u;

    if (batch == 0u || seq_len == 0u) {
        if (valid_c && lane == 0u) {
            dbias_partial[ulong(seq_tile) * ulong(channels) + ulong(c)] = 0.0f;
            const ulong dw_base =
                (ulong(seq_tile) * ulong(channels) + ulong(c)) * ulong(conv_width);
            for (uint k = 0u; k < conv_width; ++k) {
                dw_partial[dw_base + ulong(k)] = 0.0f;
            }
        }
        return;
    }

    float w_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float bias_val = 0.0f;
    if (valid_c) {
        const ulong w_base = ulong(c) * ulong(conv_width);
        for (uint k = 0u; k < conv_width; ++k) {
            w_reg[k] = io_to_float(weight[w_base + ulong(k)]);
        }
        if (has_bias != 0u) {
            bias_val = io_to_float(bias[c]);
        }
    }

    float dw_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float dbias_acc = 0.0f;

    for (uint b = 0u; b < batch; ++b) {
        for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
            const uint t_sub_base = seq_tile * CONV1D_SEQ_TILE + half_idx * CONV1D_SUB_TILE;
            if (t_sub_base >= seq_len) {
                break;
            }

            // Step 1: Load x for [t_sub_base - 3, t_sub_base + 131) -> 134 slots (0..133)
#if HAS_VARLEN
            for (uint idx = lane; idx < 136u; idx += CONV1D_LANES) {
                const int t_signed = int(t_sub_base) - 3 + int(idx);
                const bool in_range = (t_signed >= 0) && (uint(t_signed) < seq_len);
                if (c_local == 0u) {
                    int raw_s = in_range
                        ? seq_id[ulong(b) * ulong(seq_len) + ulong(uint(t_signed))]
                        : -1;
                    if (has_init_state != 0u && raw_s >= 0 && uint(raw_s) >= state_batch) {
                        raw_s = -1;
                    }
                    smem_seq[idx] = raw_s;
                }
                if (idx < 134u) {
                    float xv = 0.0f;
                    if (valid_c && in_range) {
                        const ulong x_off = ulong(b) * x_stride_b
                            + ulong(uint(t_signed)) * x_stride_l
                            + ulong(c) * x_stride_c;
                        xv = io_to_float(x[x_off]);
                    }
                    smem[c_local][idx] = xv;
                }
            }
#else
            for (uint idx = lane; idx < 134u; idx += CONV1D_LANES) {
                const int t_signed = int(t_sub_base) - 3 + int(idx);
                float xv = 0.0f;
                if (valid_c) {
                    if (t_signed >= 0 && uint(t_signed) < seq_len) {
                        const ulong x_off = ulong(b) * x_stride_b
                            + ulong(uint(t_signed)) * x_stride_l
                            + ulong(c) * x_stride_c;
                        xv = io_to_float(x[x_off]);
                    } else if (t_signed < 0 && has_init_state != 0u && state_len > 0u) {
                        const int slot = int(state_len) + t_signed;
                        if (slot >= 0) {
                            const ulong st_off =
                                (ulong(b) * ulong(channels) + ulong(c)) * ulong(state_len)
                                + ulong(uint(slot));
                            xv = io_to_float(init_state[st_off]);
                        }
                    }
                }
                smem[c_local][idx] = xv;
            }
#endif

            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Step 2: Recompute dpre for u_off in 0..130 (128 tile + 3 right halo)
            float my_dpre[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (uint step = 0u; step < 5u; ++step) {
                const uint u_off = step * CONV1D_LANES + lane;
                if (u_off >= 131u) {
                    break;
                }
                const uint u = t_sub_base + u_off;
                if (valid_c && u < seq_len) {
                    const float dy = io_to_float(
                        dout[ulong(b) * dout_stride_b
                             + ulong(u) * dout_stride_l
                             + ulong(c) * dout_stride_c]);

#if HAS_VARLEN
                    const int s = smem_seq[3u + u_off];
                    if (s >= 0) {
                        uint m = 0u;
                        while (m < state_len && smem_seq[3u + u_off - (m + 1u)] == s) {
                            ++m;
                        }
                        float x_hist_vals[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        float pre = bias_val;
                        for (uint d = 0u; d < conv_width; ++d) {
                            float xh = 0.0f;
                            if (d <= m) {
                                xh = smem[c_local][3u + u_off - d];
                            } else if (has_init_state != 0u && state_len > 0u) {
                                const int slot = int(state_len) + int(m) - int(d);
                                if (slot >= 0) {
                                    const ulong st_off =
                                        (ulong(uint(s)) * ulong(channels) + ulong(c)) * ulong(state_len)
                                        + ulong(uint(slot));
                                    xh = io_to_float(init_state[st_off]);
                                }
                            }
                            x_hist_vals[d] = xh;
                            pre = fma(w_reg[conv_width - 1u - d], xh, pre);
                        }
#if HAS_SILU
                        const float dpre = silu_bwd_f32(pre, dy);
#else
                        const float dpre = dy;
#endif
                        my_dpre[step] = dpre;
                        if (u_off < CONV1D_SUB_TILE) {
                            dbias_acc += dpre;
                            for (uint d = 0u; d < conv_width; ++d) {
                                dw_acc[conv_width - 1u - d] =
                                    fma(dpre, x_hist_vals[d], dw_acc[conv_width - 1u - d]);
                            }
                        }
                    }
#else
                    float pre = bias_val;
                    for (uint d = 0u; d < conv_width; ++d) {
                        pre = fma(w_reg[conv_width - 1u - d], smem[c_local][3u + u_off - d], pre);
                    }
#if HAS_SILU
                    const float dpre = silu_bwd_f32(pre, dy);
#else
                    const float dpre = dy;
#endif
                    my_dpre[step] = dpre;
                    if (u_off < CONV1D_SUB_TILE) {
                        dbias_acc += dpre;
                        for (uint d = 0u; d < conv_width; ++d) {
                            dw_acc[conv_width - 1u - d] =
                                fma(dpre, smem[c_local][3u + u_off - d], dw_acc[conv_width - 1u - d]);
                        }
                    }
#endif
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Step 3: Stage dpre[0..130] into smem[c_local]
            for (uint step = 0u; step < 5u; ++step) {
                const uint u_off = step * CONV1D_LANES + lane;
                if (u_off < 131u) {
                    smem[c_local][u_off] = my_dpre[step];
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Step 4: Compute dx (and dinit_state_f32 at sequence starts)
            for (uint local_t = lane; local_t < CONV1D_SUB_TILE; local_t += CONV1D_LANES) {
                const uint t = t_sub_base + local_t;
                if (valid_c && t < seq_len) {
                    const ulong dx_off =
                        (ulong(b) * ulong(seq_len) + ulong(t)) * ulong(channels) + ulong(c);

#if HAS_VARLEN
                    const int s = smem_seq[3u + local_t];
                    if (s < 0) {
                        dx[dx_off] = float_to_io(0.0f);
                    } else {
                        float dx_val = 0.0f;
                        for (uint d = 0u; d < conv_width; ++d) {
                            if ((t + d < seq_len) && (smem_seq[3u + local_t + d] == s)) {
                                dx_val = fma(w_reg[conv_width - 1u - d], smem[c_local][local_t + d], dx_val);
                            } else {
                                break;
                            }
                        }

                        if (return_final_state != 0u && state_len > 0u) {
                            uint rem_after = 0u;
                            while (rem_after < state_len &&
                                   smem_seq[3u + local_t + 1u + rem_after] == s) {
                                ++rem_after;
                            }
                            if (rem_after < state_len) {
                                const bool read_b = (per_batch_state != 0u) &&
                                    ((t + 1u + rem_after) == seq_len);
                                const bool read_s = (per_batch_state == 0u) &&
                                    (uint(s) < state_batch);
                                if (read_b || read_s) {
                                    const uint src_slot = read_b ? b : uint(s);
                                    const uint s_idx = (state_len - 1u) - rem_after;
                                    const ulong df_off =
                                        (ulong(src_slot) * ulong(channels) + ulong(c)) * ulong(state_len)
                                        + ulong(s_idx);
                                    dx_val += io_to_float(dfinal_state[df_off]);
                                }
                            }
                        }
                        dx[dx_off] = float_to_io(dx_val);

                        // Unique owner of sequence start `t` writes complete dinit_state_f32[s, c, :]
                        if (has_init_state != 0u && per_batch_state == 0u && state_len > 0u &&
                            smem_seq[3u + local_t - 1u] != s && uint(s) < state_batch) {
                            float dinit[3] = {0.0f, 0.0f, 0.0f};
                            uint seq_s_len = 0u;
                            for (uint q = 0u; q < state_len; ++q) {
                                if ((t + q < seq_len) && (smem_seq[3u + local_t + q] == s)) {
                                    ++seq_s_len;
                                    const float dpre_q = smem[c_local][local_t + q];
                                    for (uint slot = q; slot < state_len; ++slot) {
                                        dinit[slot] = fma(w_reg[slot - q], dpre_q, dinit[slot]);
                                    }
                                } else {
                                    break;
                                }
                            }
                            if (return_final_state != 0u && seq_s_len < state_len) {
                                const ulong df_base =
                                    (ulong(uint(s)) * ulong(channels) + ulong(c)) * ulong(state_len);
                                for (uint s_idx = 0u; s_idx < state_len; ++s_idx) {
                                    const int pos = int(seq_s_len) - int(state_len) + int(s_idx);
                                    if (pos < 0) {
                                        const uint slot = uint(int(state_len) + pos);
                                        dinit[slot] += io_to_float(dfinal_state[df_base + ulong(s_idx)]);
                                    }
                                }
                            }
                            const ulong di_base =
                                (ulong(uint(s)) * ulong(channels) + ulong(c)) * ulong(state_len);
                            for (uint slot = 0u; slot < state_len; ++slot) {
                                dinit_state_f32[di_base + ulong(slot)] = dinit[slot];
                            }
                        }
                    }
#else
                    float dx_val = 0.0f;
                    for (uint d = 0u; d < conv_width; ++d) {
                        if (t + d < seq_len) {
                            dx_val = fma(w_reg[conv_width - 1u - d], smem[c_local][local_t + d], dx_val);
                        }
                    }
                    if (return_final_state != 0u && state_len > 0u) {
                        const int s_idx = int(state_len) - int(seq_len - t);
                        if (s_idx >= 0) {
                            const ulong df_off =
                                (ulong(b) * ulong(channels) + ulong(c)) * ulong(state_len)
                                + ulong(uint(s_idx));
                            dx_val += io_to_float(dfinal_state[df_off]);
                        }
                    }
                    dx[dx_off] = float_to_io(dx_val);

                    if (has_init_state != 0u && state_len > 0u && t == 0u) {
                        float dinit[3] = {0.0f, 0.0f, 0.0f};
                        const uint seq_s_len = metal::min(seq_len, state_len);
                        for (uint q = 0u; q < seq_s_len; ++q) {
                            const float dpre_q = smem[c_local][q];
                            for (uint slot = q; slot < state_len; ++slot) {
                                dinit[slot] = fma(w_reg[slot - q], dpre_q, dinit[slot]);
                            }
                        }
                        if (return_final_state != 0u && seq_s_len < state_len) {
                            const ulong df_base =
                                (ulong(b) * ulong(channels) + ulong(c)) * ulong(state_len);
                            for (uint s_idx = 0u; s_idx < state_len; ++s_idx) {
                                const int pos = int(seq_s_len) - int(state_len) + int(s_idx);
                                if (pos < 0) {
                                    const uint slot = uint(int(state_len) + pos);
                                    dinit[slot] += io_to_float(dfinal_state[df_base + ulong(s_idx)]);
                                }
                            }
                        }
                        const ulong di_base =
                            (ulong(b) * ulong(channels) + ulong(c)) * ulong(state_len);
                        for (uint slot = 0u; slot < state_len; ++slot) {
                            dinit_state_f32[di_base + ulong(slot)] = dinit[slot];
                        }
                    }
#endif
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Reduce dbias_acc and dw_acc[0..conv_width-1] across the 32 lanes of channel `c_local`
    smem[c_local][lane] = dbias_acc;
    for (uint k = 0u; k < conv_width; ++k) {
        smem[c_local][(1u + k) * CONV1D_LANES + lane] = dw_acc[k];
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid_c && lane == 0u) {
        float sum_db = 0.0f;
        if (has_bias != 0u) {
            for (uint l = 0u; l < CONV1D_LANES; ++l) {
                sum_db += smem[c_local][l];
            }
        }
        dbias_partial[ulong(seq_tile) * ulong(channels) + ulong(c)] = sum_db;

        const ulong dw_base =
            (ulong(seq_tile) * ulong(channels) + ulong(c)) * ulong(conv_width);
        for (uint k = 0u; k < conv_width; ++k) {
            float sum_dw = 0.0f;
            const uint off = (1u + k) * CONV1D_LANES;
            for (uint l = 0u; l < CONV1D_LANES; ++l) {
                sum_dw += smem[c_local][off + l];
            }
            dw_partial[dw_base + ulong(k)] = sum_dw;
        }
    }
}

// -----------------------------------------------------------------------------
// MLX Body Helper Macros (when METAL_SSM_TORCH_KERNEL == 0)
// -----------------------------------------------------------------------------

#define METAL_SSM_MLX_CAUSAL_CONV1D_FWD_CALL(x, weight, bias, init_state, seq_id, params, out, final_state) \
    threadgroup float _ma_smem_x[4][136]; \
    threadgroup int _ma_smem_seq[136]; \
    causal_conv1d_fwd_impl( \
        MA_IO_CONST_PTR(x), MA_IO_CONST_PTR(weight), MA_IO_CONST_PTR(bias), \
        MA_IO_CONST_PTR(init_state), MA_CONST_PTR(int, seq_id), MA_CONST_PTR(uint, params), \
        MA_IO_PTR(out), MA_IO_PTR(final_state), \
        threadgroup_position_in_grid, thread_position_in_threadgroup, \
        _ma_smem_x, _ma_smem_seq, \
        true, \
        ulong3(ulong(x_strides[0]), ulong(x_strides[1]), ulong(x_strides[2])), \
        ulong3(ulong((params)[7]), ulong((params)[8]), ulong((params)[9])))

#define METAL_SSM_MLX_CAUSAL_CONV1D_STEP_CALL(x, conv_state, weight, bias, params, out, next_state) \
    causal_conv1d_step_impl( \
        MA_IO_CONST_PTR(x), MA_IO_CONST_PTR(conv_state), MA_IO_CONST_PTR(weight), \
        MA_IO_CONST_PTR(bias), MA_CONST_PTR(uint, params), \
        MA_IO_PTR(out), MA_IO_PTR(next_state), \
        uint2(thread_position_in_grid.x, thread_position_in_grid.y))

#define METAL_SSM_MLX_CAUSAL_CONV1D_STEP_STRIDED_CALL(x, conv_state, weight, bias, params, out, next_state) \
    causal_conv1d_step_impl( \
        MA_IO_CONST_PTR(x), MA_IO_CONST_PTR(conv_state), MA_IO_CONST_PTR(weight), \
        MA_IO_CONST_PTR(bias), MA_CONST_PTR(uint, params), \
        MA_IO_PTR(out), MA_IO_PTR(next_state), \
        uint2(thread_position_in_grid.x, thread_position_in_grid.y), \
        true, \
        ulong3(ulong(x_strides[0]), 0ul, ulong(x_strides[1])), \
        ulong3(ulong((params)[7]), 0ul, ulong((params)[9])))

#define METAL_SSM_MLX_CAUSAL_CONV1D_BWD_CALL(x, weight, bias, init_state, dout, dfinal_state, seq_id, params, dx, dw_partial, dbias_partial, dinit_state_f32) \
    threadgroup float _ma_smem[4][160]; \
    threadgroup int _ma_smem_seq[136]; \
    causal_conv1d_bwd_dx_dw_impl( \
        MA_IO_CONST_PTR(x), MA_IO_CONST_PTR(weight), MA_IO_CONST_PTR(bias), \
        MA_IO_CONST_PTR(init_state), MA_IO_CONST_PTR(dout), MA_IO_CONST_PTR(dfinal_state), \
        MA_CONST_PTR(int, seq_id), MA_CONST_PTR(uint, params), \
        MA_IO_PTR(dx), (device float*)(dw_partial), (device float*)(dbias_partial), \
        (device float*)(dinit_state_f32), \
        threadgroup_position_in_grid, thread_position_in_threadgroup, \
        _ma_smem, _ma_smem_seq, \
        true, \
        ulong3(ulong(x_strides[0]), ulong(x_strides[1]), ulong(x_strides[2])), \
        ulong3(ulong(dout_strides[0]), ulong(dout_strides[1]), ulong(dout_strides[2])))

// -----------------------------------------------------------------------------
// PyTorch MPS Kernel Entry Wrappers (METAL_SSM_TORCH_KERNEL == 1)
// -----------------------------------------------------------------------------

#if METAL_SSM_TORCH_KERNEL

kernel void causal_conv1d_fwd(
    const device IOStorageT* x [[buffer(0)]],
    const device IOStorageT* weight [[buffer(1)]],
    const device IOStorageT* bias [[buffer(2)]],
    const device IOStorageT* init_state [[buffer(3)]],
    const device int* seq_id [[buffer(4)]],
    const device uint* params [[buffer(5)]],
    device IOStorageT* out [[buffer(6)]],
    device IOStorageT* final_state [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    threadgroup float smem_x[4][136];
#if HAS_VARLEN
    threadgroup int smem_seq[136];
    causal_conv1d_fwd_impl(
        x, weight, bias, init_state, seq_id, params, out, final_state, tgid, tid, smem_x, smem_seq);
#else
    causal_conv1d_fwd_impl(
        x, weight, bias, init_state, seq_id, params, out, final_state, tgid, tid, smem_x, nullptr);
#endif
}

kernel void causal_conv1d_step(
    const device IOStorageT* x [[buffer(0)]],
    const device IOStorageT* conv_state [[buffer(1)]],
    const device IOStorageT* weight [[buffer(2)]],
    const device IOStorageT* bias [[buffer(3)]],
    const device uint* params [[buffer(4)]],
    device IOStorageT* out [[buffer(5)]],
    device IOStorageT* next_state [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    causal_conv1d_step_impl(x, conv_state, weight, bias, params, out, next_state, gid);
}

kernel void causal_conv1d_bwd_dx_dw(
    const device IOStorageT* x [[buffer(0)]],
    const device IOStorageT* weight [[buffer(1)]],
    const device IOStorageT* bias [[buffer(2)]],
    const device IOStorageT* init_state [[buffer(3)]],
    const device IOStorageT* dout [[buffer(4)]],
    const device IOStorageT* dfinal_state [[buffer(5)]],
    const device int* seq_id [[buffer(6)]],
    const device uint* params [[buffer(7)]],
    device IOStorageT* dx [[buffer(8)]],
    device float* dw_partial [[buffer(9)]],
    device float* dbias_partial [[buffer(10)]],
    device float* dinit_state_f32 [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    threadgroup float smem[4][160];
#if HAS_VARLEN
    threadgroup int smem_seq[136];
    causal_conv1d_bwd_dx_dw_impl(
        x, weight, bias, init_state, dout, dfinal_state, seq_id, params,
        dx, dw_partial, dbias_partial, dinit_state_f32, tgid, tid, smem, smem_seq);
#else
    causal_conv1d_bwd_dx_dw_impl(
        x, weight, bias, init_state, dout, dfinal_state, seq_id, params,
        dx, dw_partial, dbias_partial, dinit_state_f32, tgid, tid, smem, nullptr);
#endif
}

#endif  // METAL_SSM_TORCH_KERNEL
