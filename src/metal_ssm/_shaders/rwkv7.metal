#include "common/traits.h"

// =============================================================================
// rwkv7.metal
//   RWKV-7 ("Goose") generalized delta-rule recurrence, forward and backward,
//   dense (B, T, H, *) or cu_seqlens-packed (1, T_total, H, *) layouts.
//
// Recurrence per (sequence, head), fp32 state S of shape (K, V):
//   sa_t = a_t^T S_{t-1}                                   (V)
//   S_t  = diag(exp(w_t)) S_{t-1} + b_t sa_t^T + k_t v_t^T  (K x V)
//   y_t  = scale * r_t^T S_t                               (V)
// `w` is the log decay (exp is clamped to [-88, 0] like the other ops).
// Every column of S evolves independently: the transition acts on K only.
//
// Inputs r, w, k, a, b: (B, T, H, K); v, y: (B, T, H, V).  K == HEAD_DIM.
// States (init / final / dinit / dfinal): fp32 (Z, H, K, V), Z = B or N seqs.
//
// Forward (rwkv7_fwd): "column" layout.  Threadgroup = RWKV7_FWD_COLS columns x
//   RWKV7_FWD_LPC lanes; each group of LPC lanes owns one column and K/LPC rows of
//   it (row j = e * LPC + lane), so the two reductions over K per step are
//   log2(LPC) xor shuffles.  Wider groups trade fewer rows per lane for more
//   threads; the default below was tuned on M5.  Per-step r/w/k/a/b and
//   v are staged in threadgroup memory RWKV7_FWD_TT steps at a time.
//   Grid: threadgroups (ceil(V/RWKV7_FWD_COLS), H, Z) x RWKV7_FWD_THREADS.
//   With save_ckpt the state before every RWKV7_CKPT_LEN-th step of each
//   sequence is written to `ckpt` (slots, H, K, V) for the backward.
//
// Backward (rwkv7_bwd): "row" layout.  One simdgroup holds all K rows of
//   RWKV7_BWD_SG_COLS columns (lane l owns rows l, l+32, ...), so the reductions over K
//   (sa, dsa, dv) are simd_sums and the gradients for r/w/k/a/b are per-row
//   sums over the threadgroup's columns, finished through threadgroup memory.
//   Each checkpoint segment is replayed forward into `scratch` and then
//   walked backward.  Persistent 1D grid of ntg threadgroups x (nsg * 32) walking the
//   (Z, H, ceil(V/RWKV7_BWD_COLS)) groups; scratch holds one replay per threadgroup.
//   `dparts` is (5, B*T, H, K) fp32 for dr, dw, dk, da, db; with several column
//   blocks (CB > 1) they are atomically added into a zeroed buffer.  `dv` is
//   (B*T, H, V) fp32.
//
// Checkpoint slots: dense  slot = z * ceil(T/L) + m
//                   varlen slot = cu[z] / L + z + m   (fits in T/L + N + 1)
// =============================================================================

#define RWKV7_K HEAD_DIM

constant constexpr uint RWKV7_CKPT_LEN = 64u;
// Forward tiling (columns per threadgroup, lanes per column);
// keep in sync with _RWKV7_FWD_TILING in both backend dispatchers.
// 32 columns x 8 lanes won the M5 sweep for K = 32, 64 and 128 (1.5-1.8x over 4 lanes).
#define RWKV7_FWD_TILE_COLS 32
#define RWKV7_FWD_TILE_LPC 8
#ifndef RWKV7_FWD_COLS_CFG
#define RWKV7_FWD_COLS_CFG RWKV7_FWD_TILE_COLS
#endif
#ifndef RWKV7_FWD_LPC_CFG
#define RWKV7_FWD_LPC_CFG RWKV7_FWD_TILE_LPC
#endif
// Backward tiling (simdgroups per threadgroup, columns per simdgroup): 4 x 4 on M5
// (TIER_ID 3), 8 x 8 elsewhere; keep in sync with _RWKV7_BWD_TILING in the dispatchers.
#if TIER_ID == 3
#define RWKV7_BWD_TILE_SG 4
#define RWKV7_BWD_TILE_COLS 4
#else
#define RWKV7_BWD_TILE_SG 8
#define RWKV7_BWD_TILE_COLS 8
#endif
#ifndef RWKV7_BWD_SG_CFG
#define RWKV7_BWD_SG_CFG RWKV7_BWD_TILE_SG
#endif
#ifndef RWKV7_BWD_SG_COLS_CFG
#define RWKV7_BWD_SG_COLS_CFG RWKV7_BWD_TILE_COLS
#endif
constant constexpr uint RWKV7_FWD_COLS = RWKV7_FWD_COLS_CFG;
constant constexpr uint RWKV7_FWD_LPC = RWKV7_FWD_LPC_CFG;
constant constexpr uint RWKV7_FWD_THREADS = RWKV7_FWD_COLS * RWKV7_FWD_LPC;
constant constexpr uint RWKV7_FWD_TT = 1024u / RWKV7_K;
constant constexpr uint RWKV7_KQ = RWKV7_K / RWKV7_FWD_LPC;
constant constexpr uint RWKV7_BWD_SG_COLS = RWKV7_BWD_SG_COLS_CFG;
constant constexpr uint RWKV7_BWD_MAX_SG = RWKV7_BWD_SG_CFG;
constant constexpr uint RWKV7_BWD_COLS = RWKV7_BWD_SG_COLS * RWKV7_BWD_MAX_SG;
constant constexpr uint RWKV7_R = RWKV7_K / 32u;
// Double-buffered gradient reduction (one barrier per step) when it fits in 32 KB.
constant constexpr uint RWKV7_RED_BUFS = (RWKV7_K <= 64u) ? 2u : 1u;
constant constexpr uint RWKV7_RED_SIZE = RWKV7_RED_BUFS * RWKV7_BWD_MAX_SG * 5u * RWKV7_K;
// scratch per step and simdgroup: R*8 state values per lane + 1 lane-distributed sa
constant constexpr uint RWKV7_SCR_SG = (RWKV7_R * RWKV7_BWD_SG_COLS + 1u) * 32u;

static_assert(RWKV7_K == 32 || RWKV7_K == 64 || RWKV7_K == 128,
              "rwkv7 kernels support K in {32, 64, 128}");
static_assert(RWKV7_FWD_LPC >= 4 && RWKV7_FWD_LPC <= 32 && (RWKV7_FWD_LPC & (RWKV7_FWD_LPC - 1)) == 0
              && RWKV7_FWD_LPC <= RWKV7_K && RWKV7_FWD_THREADS <= 1024,
              "rwkv7 forward: lanes per column must be a power of two in [4, min(32, K)]");

template <typename CuPtr>
inline void rwkv7_seq_range(
    CuPtr cu_seqlens,
    uint num_seqs,
    uint z,
    uint T,
    thread uint& bidx,
    thread uint& t0,
    thread uint& t1,
    thread uint& slot0)
{
    if (num_seqs > 0u) {
        bidx = 0u;
        t0 = uint(cu_seqlens[z]);
        t1 = uint(cu_seqlens[z + 1u]);
        slot0 = t0 / RWKV7_CKPT_LEN + z;
    } else {
        bidx = z;
        t0 = 0u;
        t1 = T;
        slot0 = z * ((T + RWKV7_CKPT_LEN - 1u) / RWKV7_CKPT_LEN);
    }
}

// -----------------------------------------------------------------------------
// 1. Forward
//   params: [0] B, [1] T, [2] H, [3] V, [4] num_seqs (0 = dense),
//           [5] has_init, [6] save_ckpt, [7] scale bits,
//           [8] aug: identity columns prepended to the state (chunk transitions),
//           [9] y_f32: write outputs to the fp32 `y_f32` instead of `y`
//   With aug > 0 the state has V = aug + V_in columns: the first aug start as the
//   identity and see v = 0, so the final state is [P | S_v] (P the product of the
//   transitions) and the outputs are [r^T P_t | y_t].  v / init use V_in columns.
// -----------------------------------------------------------------------------

template <typename InPtr, typename InitPtr, typename CuPtr, typename ParamsPtr>
inline void rwkv7_fwd_impl(
    InPtr r,
    InPtr w,
    InPtr k,
    InPtr v,
    InPtr a,
    InPtr b,
    InitPtr init_state,
    CuPtr cu_seqlens,
    ParamsPtr params,
    device IOStorageT* y,
    device float* y_f32,
    device float* final_state,
    device float* ckpt,
    uint3 tgid,
    uint tid,
    threadgroup float* s_r,
    threadgroup float* s_w,
    threadgroup float* s_k,
    threadgroup float* s_a,
    threadgroup float* s_b,
    threadgroup float* s_v)
{
    const uint T = params[1];
    const uint H = params[2];
    const uint V = params[3];
    const uint num_seqs = params[4];
    const bool has_init = params[5] != 0u;
    const bool save_ckpt = params[6] != 0u;
    const float scale = as_type<float>(params[7]);
    const uint aug = params[8];
    const bool out_f32 = params[9] != 0u;
    const uint Vin = V - aug;

    const uint cb = tgid.x;
    const uint h = tgid.y;
    const uint z = tgid.z;
    uint bidx, t0, t1, slot0;
    rwkv7_seq_range(cu_seqlens, num_seqs, z, T, bidx, t0, t1, slot0);

    const uint col_local = tid / RWKV7_FWD_LPC;
    const uint q = tid % RWKV7_FWD_LPC;
    const uint c = cb * RWKV7_FWD_COLS + col_local;
    const bool active = c < V;
    const ulong state_base = (ulong(z) * H + h) * RWKV7_K * V;
    const ulong init_base = (ulong(z) * H + h) * RWKV7_K * Vin;

    float s[RWKV7_KQ];
    for (uint e = 0; e < RWKV7_KQ; ++e) {
        const uint j = e * RWKV7_FWD_LPC + q;
        if (c < aug) {
            s[e] = (j == c) ? 1.0f : 0.0f;
        } else {
            s[e] = (has_init && active)
                ? float(init_state[init_base + ulong(j) * Vin + (c - aug)])
                : 0.0f;
        }
    }

    for (uint tt0 = t0; tt0 < t1; tt0 += RWKV7_FWD_TT) {
        const uint nt = min(RWKV7_FWD_TT, t1 - tt0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < nt * RWKV7_K; idx += RWKV7_FWD_THREADS) {
            const uint i = idx / RWKV7_K;
            const uint j = idx % RWKV7_K;
            const ulong g = ((ulong(bidx) * T + tt0 + i) * H + h) * RWKV7_K + j;
            s_r[idx] = io_to_float(r[g]) * scale;
            s_w[idx] = safe_exp(io_to_float(w[g]));
            s_k[idx] = io_to_float(k[g]);
            s_a[idx] = io_to_float(a[g]);
            s_b[idx] = io_to_float(b[g]);
        }
        for (uint idx = tid; idx < nt * RWKV7_FWD_COLS; idx += RWKV7_FWD_THREADS) {
            const uint i = idx / RWKV7_FWD_COLS;
            const uint cc = cb * RWKV7_FWD_COLS + idx % RWKV7_FWD_COLS;
            s_v[idx] = (cc < V && cc >= aug)
                ? io_to_float(v[((ulong(bidx) * T + tt0 + i) * H + h) * Vin + (cc - aug)])
                : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = 0; i < nt; ++i) {
            const uint tl = tt0 + i - t0;
            if (save_ckpt && active && (tl % RWKV7_CKPT_LEN) == 0u) {
                const ulong slot = slot0 + tl / RWKV7_CKPT_LEN;
                const ulong cbase = (slot * H + h) * RWKV7_K * V + c;
                for (uint e = 0; e < RWKV7_KQ; ++e) {
                    ckpt[cbase + ulong(e * RWKV7_FWD_LPC + q) * V] = s[e];
                }
            }
            const uint row = i * RWKV7_K;
            float sa = 0.0f;
            for (uint e = 0; e < RWKV7_KQ; ++e) {
                sa = fma(s_a[row + e * RWKV7_FWD_LPC + q], s[e], sa);
            }
            for (ushort m = 1; m < RWKV7_FWD_LPC; m <<= 1) {
                sa += simd_shuffle_xor(sa, m);
            }
            const float vv = s_v[i * RWKV7_FWD_COLS + col_local];
            float yv = 0.0f;
            for (uint e = 0; e < RWKV7_KQ; ++e) {
                const uint j = row + e * RWKV7_FWD_LPC + q;
                s[e] = fma(s[e], s_w[j], fma(s_b[j], sa, s_k[j] * vv));
                yv = fma(s_r[j], s[e], yv);
            }
            for (ushort m = 1; m < RWKV7_FWD_LPC; m <<= 1) {
                yv += simd_shuffle_xor(yv, m);
            }
            if (active && q == 0u) {
                const ulong yo = ((ulong(bidx) * T + tt0 + i) * H + h) * V + c;
                if (out_f32) {
                    y_f32[yo] = yv;
                } else {
                    y[yo] = float_to_io(yv);
                }
            }
        }
    }

    if (active) {
        for (uint e = 0; e < RWKV7_KQ; ++e) {
            final_state[state_base + ulong(e * RWKV7_FWD_LPC + q) * V + c] = s[e];
        }
    }
}

// -----------------------------------------------------------------------------
// 2. Backward
//   params: [0] B, [1] T, [2] H, [3] V, [4] num_seqs (0 = dense),
//           [5] has_dfinal, [6] CB (column blocks), [7] scale bits,
//           [8] threadgroups in the (persistent, 1D) grid, [9] ckpt_by_seq
// -----------------------------------------------------------------------------

template <typename InPtr, typename DfPtr, typename CuPtr, typename CkptPtr, typename ParamsPtr>
inline void rwkv7_bwd_group(
    InPtr r,
    InPtr w,
    InPtr k,
    InPtr v,
    InPtr a,
    InPtr b,
    InPtr dy,
    DfPtr dfinal,
    CuPtr cu_seqlens,
    CkptPtr ckpt,
    ParamsPtr params,
    device float* dparts,
    device float* dv,
    device float* dinit,
    device float* scratch,
    uint cb,
    uint h,
    uint z,
    uint slot,
    uint lane,
    uint sg,
    uint nsg,
    threadgroup float* red)
{
    const uint T = params[1];
    const uint H = params[2];
    const uint V = params[3];
    const uint num_seqs = params[4];
    const bool has_dfinal = params[5] != 0u;
    const uint CB = params[6];
    const float scale = as_type<float>(params[7]);
    const bool ckpt_by_seq = params[9] != 0u;

    uint bidx, t0, t1, slot0;
    rwkv7_seq_range(cu_seqlens, num_seqs, z, T, bidx, t0, t1, slot0);
    if (ckpt_by_seq) {
        slot0 = z;
    }

    const uint B = params[0];
    const ulong BT = (num_seqs > 0u) ? ulong(T) : ulong(B) * T;
    const ulong q_stride = BT * H * RWKV7_K;
    const uint nthreads = nsg * 32u;
    const uint tid = sg * 32u + lane;

    const uint c0 = cb * RWKV7_BWD_COLS + sg * RWKV7_BWD_SG_COLS;
    bool col_ok[RWKV7_BWD_SG_COLS];
    for (uint i = 0; i < RWKV7_BWD_SG_COLS; ++i) {
        col_ok[i] = (c0 + i) < V;
    }

    const ulong state_base = (ulong(z) * H + h) * RWKV7_K * V;
    const ulong g_tg = slot;
    // scratch: [g][tl][sg][(r, i) | sa][lane]
    const ulong scr_step = ulong(RWKV7_BWD_MAX_SG) * RWKV7_SCR_SG;
    device float* scr = scratch + g_tg * RWKV7_CKPT_LEN * scr_step
        + ulong(sg) * RWKV7_SCR_SG + lane;
    constexpr uint SA_OFF = RWKV7_R * RWKV7_BWD_SG_COLS * 32u;
    uint red_buf = 0u;

    float sp[RWKV7_R][RWKV7_BWD_SG_COLS];
    float ds[RWKV7_R][RWKV7_BWD_SG_COLS];
    for (uint rr = 0; rr < RWKV7_R; ++rr) {
        const uint j = lane + 32u * rr;
        for (uint i = 0; i < RWKV7_BWD_SG_COLS; ++i) {
            ds[rr][i] = (has_dfinal && col_ok[i])
                ? float(dfinal[state_base + ulong(j) * V + c0 + i])
                : 0.0f;
        }
    }

    const uint len = t1 - t0;
    const int nseg = int((len + RWKV7_CKPT_LEN - 1u) / RWKV7_CKPT_LEN);
    for (int m = nseg - 1; m >= 0; --m) {
        const uint ts = t0 + uint(m) * RWKV7_CKPT_LEN;
        const uint n = min(RWKV7_CKPT_LEN, t1 - ts);
        const ulong cbase = (ulong(slot0 + uint(m)) * H + h) * RWKV7_K * V;
        for (uint rr = 0; rr < RWKV7_R; ++rr) {
            const uint j = lane + 32u * rr;
            for (uint i = 0; i < RWKV7_BWD_SG_COLS; ++i) {
                sp[rr][i] = col_ok[i] ? ckpt[cbase + ulong(j) * V + c0 + i] : 0.0f;
            }
        }

        // Phase A: replay the segment, saving S_{t-1} for every step.
        for (uint i_t = 0; i_t < n; ++i_t) {
            const ulong tok = ulong(bidx) * T + ts + i_t;
            const ulong rowg = (tok * H + h) * RWKV7_K + lane;
            const ulong colg = (tok * H + h) * V + c0;
            device float* scr_t = scr + ulong(i_t) * scr_step;
            float vv[RWKV7_BWD_SG_COLS];
            for (uint i = 0; i < RWKV7_BWD_SG_COLS; ++i) {
                vv[i] = col_ok[i] ? io_to_float(v[colg + i]) : 0.0f;
            }
            float ar[RWKV7_R], wr[RWKV7_R], br[RWKV7_R], kr[RWKV7_R];
            for (uint rr = 0; rr < RWKV7_R; ++rr) {
                ar[rr] = io_to_float(a[rowg + 32u * rr]);
                wr[rr] = safe_exp(io_to_float(w[rowg + 32u * rr]));
                br[rr] = io_to_float(b[rowg + 32u * rr]);
                kr[rr] = io_to_float(k[rowg + 32u * rr]);
            }
            float sa_mine = 0.0f;
            for (uint i = 0; i < RWKV7_BWD_SG_COLS; ++i) {
                float part = 0.0f;
                for (uint rr = 0; rr < RWKV7_R; ++rr) {
                    scr_t[(rr * RWKV7_BWD_SG_COLS + i) * 32u] = sp[rr][i];
                    part = fma(ar[rr], sp[rr][i], part);
                }
                const float sa = simd_sum(part);
                sa_mine = (lane == i) ? sa : sa_mine;
                for (uint rr = 0; rr < RWKV7_R; ++rr) {
                    sp[rr][i] = fma(sp[rr][i], wr[rr], fma(br[rr], sa, kr[rr] * vv[i]));
                }
            }
            scr_t[SA_OFF] = sa_mine;
        }

        // Phase B: walk the segment backward.
        for (int i_t = int(n) - 1; i_t >= 0; --i_t) {
            const ulong tok = ulong(bidx) * T + ts + uint(i_t);
            const ulong rowg = (tok * H + h) * RWKV7_K + lane;
            const ulong colg = (tok * H + h) * V + c0;
            device const float* scr_t = scr + ulong(i_t) * scr_step;

            float vv[RWKV7_BWD_SG_COLS], gy[RWKV7_BWD_SG_COLS];
            for (uint i = 0; i < RWKV7_BWD_SG_COLS; ++i) {
                vv[i] = col_ok[i] ? io_to_float(v[colg + i]) : 0.0f;
                gy[i] = col_ok[i] ? io_to_float(dy[colg + i]) : 0.0f;
            }
            float rr_s[RWKV7_R], ar[RWKV7_R], wr[RWKV7_R], wm[RWKV7_R], br[RWKV7_R], kr[RWKV7_R];
            for (uint rr = 0; rr < RWKV7_R; ++rr) {
                const float lw = io_to_float(w[rowg + 32u * rr]);
                rr_s[rr] = io_to_float(r[rowg + 32u * rr]) * scale;
                ar[rr] = io_to_float(a[rowg + 32u * rr]);
                wr[rr] = safe_exp(lw);
                wm[rr] = (lw > 0.0f || lw < -88.0f) ? 0.0f : 1.0f;
                br[rr] = io_to_float(b[rowg + 32u * rr]);
                kr[rr] = io_to_float(k[rowg + 32u * rr]);
            }

            float p_r[RWKV7_R], p_w[RWKV7_R], p_k[RWKV7_R], p_a[RWKV7_R], p_b[RWKV7_R];
            for (uint rr = 0; rr < RWKV7_R; ++rr) {
                p_r[rr] = 0.0f; p_w[rr] = 0.0f; p_k[rr] = 0.0f; p_a[rr] = 0.0f; p_b[rr] = 0.0f;
            }

            const float sa_mine = scr_t[SA_OFF];
            for (uint i = 0; i < RWKV7_BWD_SG_COLS; ++i) {
                for (uint rr = 0; rr < RWKV7_R; ++rr) {
                    sp[rr][i] = scr_t[(rr * RWKV7_BWD_SG_COLS + i) * 32u];
                }
                const float sa = simd_broadcast(sa_mine, ushort(i));
                float pdsa = 0.0f;
                float pdv = 0.0f;
                for (uint rr = 0; rr < RWKV7_R; ++rr) {
                    const float st = fma(sp[rr][i], wr[rr], fma(br[rr], sa, kr[rr] * vv[i]));
                    p_r[rr] = fma(st, gy[i], p_r[rr]);
                    const float d = fma(rr_s[rr], gy[i], ds[rr][i]);
                    ds[rr][i] = d;
                    p_k[rr] = fma(d, vv[i], p_k[rr]);
                    p_b[rr] = fma(d, sa, p_b[rr]);
                    p_w[rr] = fma(d, sp[rr][i], p_w[rr]);
                    pdsa = fma(br[rr], d, pdsa);
                    pdv = fma(kr[rr], d, pdv);
                }
                const float dsa = simd_sum(pdsa);
                const float dvi = simd_sum(pdv);
                if (lane == 0u && col_ok[i]) {
                    dv[colg + i] = dvi;
                }
                for (uint rr = 0; rr < RWKV7_R; ++rr) {
                    p_a[rr] = fma(sp[rr][i], dsa, p_a[rr]);
                    ds[rr][i] = fma(wr[rr], ds[rr][i], ar[rr] * dsa);
                }
            }

            // Finish the per-row sums over this threadgroup's columns.
            threadgroup float* rb = red + red_buf * (RWKV7_BWD_MAX_SG * 5u * RWKV7_K);
            for (uint rr = 0; rr < RWKV7_R; ++rr) {
                const uint j = lane + 32u * rr;
                rb[(sg * 5u + 0u) * RWKV7_K + j] = p_r[rr] * scale;
                rb[(sg * 5u + 1u) * RWKV7_K + j] = p_w[rr] * wr[rr] * wm[rr];
                rb[(sg * 5u + 2u) * RWKV7_K + j] = p_k[rr];
                rb[(sg * 5u + 3u) * RWKV7_K + j] = p_a[rr];
                rb[(sg * 5u + 4u) * RWKV7_K + j] = p_b[rr];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < 5u * RWKV7_K; idx += nthreads) {
                const uint qq = idx / RWKV7_K;
                const uint j = idx % RWKV7_K;
                float acc = 0.0f;
                for (uint s2 = 0; s2 < nsg; ++s2) {
                    acc += rb[(s2 * 5u + qq) * RWKV7_K + j];
                }
                device float* dst = dparts + ulong(qq) * q_stride + (tok * H + h) * RWKV7_K + j;
                if (CB == 1u) {
                    *dst = acc;
                } else {
                    atomic_fetch_add_explicit(
                        reinterpret_cast<device atomic_float*>(dst), acc, memory_order_relaxed);
                }
            }
            if (RWKV7_RED_BUFS == 1u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            red_buf = (red_buf + 1u) % RWKV7_RED_BUFS;
        }
    }

    for (uint rr = 0; rr < RWKV7_R; ++rr) {
        const uint j = lane + 32u * rr;
        for (uint i = 0; i < RWKV7_BWD_SG_COLS; ++i) {
            if (col_ok[i]) {
                dinit[state_base + ulong(j) * V + c0 + i] = ds[rr][i];
            }
        }
    }
}

// Persistent grid: params[8] threadgroups walk the (z, h, cb) groups, each reusing
// its own scratch slot, so scratch does not grow with the number of groups.
// params[9] ckpt_by_seq: `ckpt` holds one start state per sequence (every sequence
// fits in one checkpoint segment), indexed by sequence instead of slot.
template <typename InPtr, typename DfPtr, typename CuPtr, typename CkptPtr, typename ParamsPtr>
inline void rwkv7_bwd_impl(
    InPtr r,
    InPtr w,
    InPtr k,
    InPtr v,
    InPtr a,
    InPtr b,
    InPtr dy,
    DfPtr dfinal,
    CuPtr cu_seqlens,
    CkptPtr ckpt,
    ParamsPtr params,
    device float* dparts,
    device float* dv,
    device float* dinit,
    device float* scratch,
    uint3 tgid,
    uint lane,
    uint sg,
    uint nsg,
    threadgroup float* red)
{
    const uint H = params[2];
    const uint num_seqs = params[4];
    const uint CB = params[6];
    const uint ntg = params[8];
    const uint Z = (num_seqs > 0u) ? num_seqs : params[0];
    const uint total = Z * H * CB;
    for (uint g = tgid.x; g < total; g += ntg) {
        const uint cb = g % CB;
        const uint h = (g / CB) % H;
        const uint z = g / (CB * H);
        rwkv7_bwd_group(
            r, w, k, v, a, b, dy, dfinal, cu_seqlens, ckpt, params,
            dparts, dv, dinit, scratch, cb, h, z, tgid.x, lane, sg, nsg, red);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// -----------------------------------------------------------------------------
// PyTorch MPS Kernel Entry Wrappers (METAL_SSM_TORCH_KERNEL == 1)
// -----------------------------------------------------------------------------

#if METAL_SSM_TORCH_KERNEL

kernel void rwkv7_fwd(
    const device IOStorageT* r [[buffer(0)]],
    const device IOStorageT* w [[buffer(1)]],
    const device IOStorageT* k [[buffer(2)]],
    const device IOStorageT* v [[buffer(3)]],
    const device IOStorageT* a [[buffer(4)]],
    const device IOStorageT* b [[buffer(5)]],
    const device float* init_state [[buffer(6)]],
    const device int* cu_seqlens [[buffer(7)]],
    const device uint* params [[buffer(8)]],
    device IOStorageT* y [[buffer(9)]],
    device float* y_f32 [[buffer(10)]],
    device float* final_state [[buffer(11)]],
    device float* ckpt [[buffer(12)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    threadgroup float s_r[RWKV7_FWD_TT * RWKV7_K];
    threadgroup float s_w[RWKV7_FWD_TT * RWKV7_K];
    threadgroup float s_k[RWKV7_FWD_TT * RWKV7_K];
    threadgroup float s_a[RWKV7_FWD_TT * RWKV7_K];
    threadgroup float s_b[RWKV7_FWD_TT * RWKV7_K];
    threadgroup float s_v[RWKV7_FWD_TT * RWKV7_FWD_COLS];
    rwkv7_fwd_impl(
        r, w, k, v, a, b, init_state, cu_seqlens, params, y, y_f32, final_state, ckpt,
        tgid, tid.x, s_r, s_w, s_k, s_a, s_b, s_v);
}

kernel void rwkv7_bwd(
    const device IOStorageT* r [[buffer(0)]],
    const device IOStorageT* w [[buffer(1)]],
    const device IOStorageT* k [[buffer(2)]],
    const device IOStorageT* v [[buffer(3)]],
    const device IOStorageT* a [[buffer(4)]],
    const device IOStorageT* b [[buffer(5)]],
    const device IOStorageT* dy [[buffer(6)]],
    const device float* dfinal [[buffer(7)]],
    const device int* cu_seqlens [[buffer(8)]],
    const device float* ckpt [[buffer(9)]],
    const device uint* params [[buffer(10)]],
    device float* dparts [[buffer(11)]],
    device float* dv [[buffer(12)]],
    device float* dinit [[buffer(13)]],
    device float* scratch [[buffer(14)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    threadgroup float red[RWKV7_RED_SIZE];
    rwkv7_bwd_impl(
        r, w, k, v, a, b, dy, dfinal, cu_seqlens, ckpt, params,
        dparts, dv, dinit, scratch, tgid, lane, sg, nsg, red);
}

#endif  // METAL_SSM_TORCH_KERNEL
