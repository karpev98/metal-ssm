#ifndef METAL_SSM_COMMON_TRAITS_H
#define METAL_SSM_COMMON_TRAITS_H

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>

#ifndef METAL_SSM_TORCH_KERNEL
#define METAL_SSM_TORCH_KERNEL 1
#endif

#ifndef TIER_ID
#define TIER_ID 1
#endif

#ifndef IO_DTYPE_ID
#define IO_DTYPE_ID 2
#endif

#ifndef HEAD_DIM
#define HEAD_DIM 64
#endif

#ifndef D_STATE
#define D_STATE 64
#endif

#ifndef CHUNK_SIZE
#define CHUNK_SIZE 64
#endif

#ifndef B_OUT
#define B_OUT 32
#endif

#ifndef CONV_WIDTH
#define CONV_WIDTH 4
#endif

#ifndef STATE_QUANT_ID
#define STATE_QUANT_ID 0
#endif

#ifndef HAS_VARLEN
#define HAS_VARLEN 0
#endif

#ifndef HAS_SILU
#define HAS_SILU 1
#endif

#ifndef NORM_BEFORE_GATE
#define NORM_BEFORE_GATE 1
#endif

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400) && (TIER_ID == 3)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#define METAL_SSM_HAS_MPP 1
#else
#define METAL_SSM_HAS_MPP 0
#endif

using namespace metal;

// -----------------------------------------------------------------------------
// IEEE-754 bfloat16 <-> float32 bit-exact register conversions (round-to-even)
// -----------------------------------------------------------------------------

inline float bf16_bits_to_float(ushort v) {
    return as_type<float>(uint(v) << 16);
}

inline ushort float_to_bf16_bits(float v) {
    uint bits = as_type<uint>(v);
    if (!isnan(v)) {
        bits += 0x7fffu + ((bits >> 16) & 1u);
        return ushort(bits >> 16);
    }
    return ushort((bits >> 16) | 0x0040u);
}

// -----------------------------------------------------------------------------
// IOStorageT & Load/Store Conversion Helpers
//   IO_DTYPE_ID == 0 : half   (fp16)
//   IO_DTYPE_ID == 1 : ushort (bf16 on TIER_M1 or MSL < 3.1) / bfloat (M2+)
//   IO_DTYPE_ID == 2 : float  (fp32)
// -----------------------------------------------------------------------------

#if IO_DTYPE_ID == 0

#define METAL_SSM_NATIVE_BF16 0
typedef half IOStorageT;

inline float io_to_float(IOStorageT v) {
    return float(v);
}

inline IOStorageT float_to_io(float v) {
    return half(v);
}

#elif IO_DTYPE_ID == 1

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 310) && (TIER_ID >= 2)
#define METAL_SSM_NATIVE_BF16 1
typedef bfloat IOStorageT;

inline float io_to_float(IOStorageT v) {
    return float(v);
}

inline IOStorageT float_to_io(float v) {
    return bfloat(v);
}
#else
#define METAL_SSM_NATIVE_BF16 0
typedef ushort IOStorageT;

inline float io_to_float(IOStorageT v) {
    return bf16_bits_to_float(v);
}

inline IOStorageT float_to_io(float v) {
    return float_to_bf16_bits(v);
}
#endif

#else  // IO_DTYPE_ID == 2

#define METAL_SSM_NATIVE_BF16 0
typedef float IOStorageT;

inline float io_to_float(IOStorageT v) {
    return v;
}

inline IOStorageT float_to_io(float v) {
    return v;
}

#endif

template <typename DstT, typename SrcT>
inline const device DstT* ma_const_ptr(const device SrcT* ptr) {
    return (const device DstT*)(ptr);
}

template <typename DstT, typename SrcT>
inline const constant DstT* ma_const_ptr(const constant SrcT* ptr) {
    return (const constant DstT*)(ptr);
}

#define MA_IO_CONST_PTR(ptr) (ma_const_ptr<IOStorageT>(ptr))
#define MA_CONST_PTR(T, ptr) (ma_const_ptr<T>(ptr))
#define MA_IO_PTR(ptr) (reinterpret_cast<device IOStorageT*>(ptr))

// -----------------------------------------------------------------------------
// Tier-Universal fp32 Device Atomic Addition (Metal 3.0+ apple7..apple10 safe)
// -----------------------------------------------------------------------------

inline void atomic_add_device_f32(device float* addr, float val) {
    if (val == 0.0f) {
        return;
    }
    device atomic_uint* uaddr = reinterpret_cast<device atomic_uint*>(addr);
    uint expected = atomic_load_explicit(uaddr, memory_order_relaxed);
    while (true) {
        const float next_val = as_type<float>(expected) + val;
        const uint desired = as_type<uint>(next_val);
        if (atomic_compare_exchange_weak_explicit(
                uaddr, &expected, desired,
                memory_order_relaxed, memory_order_relaxed)) {
            break;
        }
    }
}

// -----------------------------------------------------------------------------
// Numerically Stable Elementwise & Activation Primitives (fp32)
// -----------------------------------------------------------------------------

// Clamped non-positive log-decay exponential: exp(clamp(x, -88.0f, 0.0f))
inline float safe_exp(float x) {
    return metal::exp(metal::clamp(x, -88.0f, 0.0f));
}

// Overflow-free sigmoid in fp32 (avoids exp(+large) == +Inf under fast-math). Written with
// a single exp: the two-branch form is flattened by the compiler and evaluates both.
inline float sigmoid_f32(float x) {
    const float e = metal::exp(-metal::abs(x));
    return ((x >= 0.0f) ? 1.0f : e) / (1.0f + e);
}

// SiLU / Swish activation: x / (1 + exp(-x))
inline float silu_f32(float x) {
    return x * sigmoid_f32(x);
}

// Analytical derivative of SiLU: dy * sigmoid(x) * (1 + x * (1 - sigmoid(x)))
inline float silu_bwd_f32(float x, float dy) {
    float s = sigmoid_f32(x);
    return dy * s * (1.0f + x * (1.0f - s));
}

// -----------------------------------------------------------------------------
// Single-token depthwise causal-conv tap for the fused block decode steps
// -----------------------------------------------------------------------------

// Convolves channel `ch` over its rolling window (conv_state[st_base .. st_base + state_len))
// and the new sample x_in[x_off], with weights conv_weight[w_base .. w_base + state_len].
// With `write_state` the window shifted by one sample is stored to next_conv (raw bits, so
// the state stays exact in the I/O dtype). Offsets are 32-bit.
template <typename StPtr, typename WPtr, typename BPtr, typename XPtr>
inline float block_conv_step_tap(
    StPtr conv_state,
    WPtr conv_weight,
    BPtr conv_bias,
    XPtr x_in,
    device IOStorageT* next_conv,
    uint st_base,
    uint w_base,
    uint x_off,
    uint ch,
    uint state_len,
    uint has_bias,
    uint conv_act,
    bool write_state)
{
    float acc = (has_bias != 0u) ? io_to_float(conv_bias[ch]) : 0.0f;
    for (uint s = 0u; s < state_len; ++s) {
        const IOStorageT s_raw = conv_state[st_base + s];
        acc = fma(io_to_float(conv_weight[w_base + s]), io_to_float(s_raw), acc);
        if (write_state && s > 0u) {
            next_conv[st_base + s - 1u] = s_raw;
        }
    }
    const IOStorageT x_raw = x_in[x_off];
    acc = fma(io_to_float(conv_weight[w_base + state_len]), io_to_float(x_raw), acc);
    if (write_state && state_len > 0u) {
        next_conv[st_base + state_len - 1u] = x_raw;
    }
    return (conv_act != 0u) ? silu_f32(acc) : acc;
}

// -----------------------------------------------------------------------------
// SIMD-group Reduction & Associative Scan Helpers
// -----------------------------------------------------------------------------

inline float simd_sum_f32(float v) {
    return simd_sum(v);
}

inline float simd_max_f32(float v) {
    return simd_max(v);
}

inline float simd_prefix_inclusive_sum_f32(float v) {
    return simd_prefix_inclusive_sum(v);
}

inline float simd_prefix_exclusive_sum_f32(float v) {
    return simd_prefix_exclusive_sum(v);
}

// Inclusive first-order affine scan across a 32-lane SIMD-group:
// Recurrence h_t = a_t * h_{t-1} + b_t encoded as float2(a_t, b_t).
inline float2 simd_affine_inclusive_scan_f32(float2 ab, uint simd_lane) {
    for (ushort offset = 1u; offset < 32u; offset <<= 1u) {
        float a_prev = simd_shuffle_up(ab.x, offset);
        float b_prev = simd_shuffle_up(ab.y, offset);
        if (simd_lane >= uint(offset)) {
            ab = float2(ab.x * a_prev, fma(ab.x, b_prev, ab.y));
        }
    }
    return ab;
}

// -----------------------------------------------------------------------------
// TIER_M1 4 x 8x8 fp32 Bounce-Tile Helpers (256 floats = 1,024 B threadgroup)
// Enables simdgroup_load / simdgroup_store without downcasting bf16 to fp16.
// -----------------------------------------------------------------------------


template <typename SrcPtr>
inline void load_bounce_tile_8x8_f32(
    thread simdgroup_matrix<float, 8, 8>& dst_mat,
    SrcPtr src,
    uint row_stride,
    uint valid_rows,
    uint valid_cols,
    threadgroup float* sg_bounce_64,
    uint simd_lane)
{
    for (uint idx = simd_lane; idx < 64u; idx += 32u) {
        uint r = idx >> 3u;
        uint c = idx & 7u;
        float val = 0.0f;
        if (r < valid_rows && c < valid_cols) {
            val = io_to_float(src[r * row_stride + c]);
        }
        sg_bounce_64[idx] = val;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_load(dst_mat, sg_bounce_64, 8ul);
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

inline void store_bounce_tile_8x8_f32(
    const thread simdgroup_matrix<float, 8, 8>& src_mat,
    device IOStorageT* dst,
    uint row_stride,
    uint valid_rows,
    uint valid_cols,
    threadgroup float* sg_bounce_64,
    uint simd_lane)
{
    simdgroup_store(src_mat, sg_bounce_64, 8ul);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = simd_lane; idx < 64u; idx += 32u) {
        uint r = idx >> 3u;
        uint c = idx & 7u;
        if (r < valid_rows && c < valid_cols) {
            dst[r * row_stride + c] = float_to_io(sg_bounce_64[idx]);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

// -----------------------------------------------------------------------------
// Hardware-Tier Tile Matrix-Multiply Policy (M1 -> M2..M4 -> M5)
// -----------------------------------------------------------------------------

struct TileMatmulPolicy {
    static constant constexpr uint tile_m = 8u;
    static constant constexpr uint tile_n = 8u;
    static constant constexpr uint tile_k = 8u;
    static constant constexpr uint tier_id = uint(TIER_ID);
    static constant constexpr bool uses_mpp_tensor_ops = (METAL_SSM_HAS_MPP == 1);
    static constant constexpr bool needs_f32_bounce =
        (IO_DTYPE_ID == 1) && (METAL_SSM_NATIVE_BF16 == 0);

    typedef simdgroup_matrix<float, 8, 8> AccTile;

#if IO_DTYPE_ID == 0
    typedef half OperandScalar;
    typedef simdgroup_matrix<half, 8, 8> OperandTile;
#elif (IO_DTYPE_ID == 1) && (METAL_SSM_NATIVE_BF16 == 1)
    typedef bfloat OperandScalar;
    typedef simdgroup_matrix<bfloat, 8, 8> OperandTile;
#else
    typedef float OperandScalar;
    typedef simdgroup_matrix<float, 8, 8> OperandTile;
#endif

    static inline AccTile zero_acc() {
        return make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    static inline void mma(
        thread AccTile& acc,
        const thread OperandTile& a,
        const thread OperandTile& b) {
        simdgroup_multiply_accumulate(acc, a, b, acc);
    }
};

#endif  // METAL_SSM_COMMON_TRAITS_H
