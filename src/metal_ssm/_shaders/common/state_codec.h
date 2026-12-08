#ifndef METAL_SSM_COMMON_STATE_CODEC_H
#define METAL_SSM_COMMON_STATE_CODEC_H

#include "common/traits.h"

// =============================================================================
// common/state_codec.h
//   Header-only StateCheckpointCodec shared across forward chunk-boundary
//   checkpoints, backward state reloads, and quantized decode/cache helpers.
//
//   Group size is fixed at G = 64 contiguous elements in unswizzled row-major
//   layout:
//     - STATE_QUANT_ID == 0 ("none"):
//         Lossless IOStorageT (fp16 / bf16 / fp32)
//     - STATE_QUANT_ID == 1 ("int8_sym_g64"):
//         Symmetric int8 (`char` in [-127, 127]) + 1 `half` scale per 64 elems.
//         Supports unbiased Philox-4x32-10 stochastic rounding for training
//         chunk boundaries and round-to-nearest-even (`rint`) for caches.
//     - STATE_QUANT_ID == 2 ("uint4_asym_g64"):
//         Asymmetric uint4 (`uchar` packed low-nibble-first: q0 | (q1 << 4))
//         + 1 `half` scale + 1 `half` zero_point per 64 elems.
// =============================================================================

constant constexpr uint STATE_CODEC_GROUP_SIZE = 64u;

// -----------------------------------------------------------------------------
// Counter-Based Philox-4x32-10 PRNG (Salmon et al., SC 2011)
// -----------------------------------------------------------------------------

inline uint4 philox4x32_single_round(uint4 ctr, uint2 key) {
    const uint M0 = 0xD2511F53u;
    const uint M1 = 0xCD9E8D57u;
    const uint hi0 = mulhi(M0, ctr.x);
    const uint lo0 = M0 * ctr.x;
    const uint hi1 = mulhi(M1, ctr.z);
    const uint lo1 = M1 * ctr.z;
    return uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
}

inline uint4 philox4x32_10(uint4 ctr, uint2 key) {
    const uint W0 = 0x9E3779B9u;
    const uint W1 = 0xBB67AE85u;
    for (uint r = 0u; r < 10u; ++r) {
        ctr = philox4x32_single_round(ctr, key);
        key.x += W0;
        key.y += W1;
    }
    return ctr;
}

inline float philox_u01(uint rand_bits) {
    return float(rand_bits >> 8u) * (1.0f / 16777216.0f);
}

inline float2 philox_rounding_pair(uint seed, uint tag_a, uint tag_b, uint pair_idx) {
    const uint4 r = philox4x32_10(
        uint4(pair_idx, tag_a, tag_b, 0xA5A5A5A5u),
        uint2(seed, seed ^ 0x6C8E9CF5u));
    return float2(philox_u01(r.x) - 0.5f, philox_u01(r.y) - 0.5f);
}

// -----------------------------------------------------------------------------
// Symmetric Group-64 int8 Codec (`int8_sym_g64`)
//   32-lane SIMD-group cooperative helpers (lane `l` owns elements 2*l, 2*l+1)
// -----------------------------------------------------------------------------

inline float2 encode_int8_sym_g64(
    float2 vals,
    device char* qdata_g64,
    device half* scale_out,
    uint simd_lane,
    bool stochastic,
    uint seed = 0u,
    uint tag_a = 0u,
    uint tag_b = 0u)
{
    const float local_amax = metal::max(metal::fabs(vals.x), metal::fabs(vals.y));
    const float group_amax = simd_max(local_amax);
    const half scale_h = half(metal::max(group_amax / 127.0f, 1.0e-7f));
    if (simd_lane == 0u) {
        *scale_out = scale_h;
    }

    const float scale_f = float(scale_h);
    const float inv_scale = (scale_f > 0.0f) ? (1.0f / scale_f) : 0.0f;
    const float2 noise = stochastic
        ? philox_rounding_pair(seed, tag_a, tag_b, simd_lane)
        : float2(0.0f, 0.0f);

    const int q0 = metal::clamp(int(metal::rint(vals.x * inv_scale + noise.x)), -127, 127);
    const int q1 = metal::clamp(int(metal::rint(vals.y * inv_scale + noise.y)), -127, 127);

    const uint base = simd_lane << 1u;
    qdata_g64[base] = char(q0);
    qdata_g64[base + 1u] = char(q1);

    // Return exact dequantized pair for boundary-consistent forward propagation
    return float2(float(char(q0)) * scale_f, float(char(q1)) * scale_f);
}

template <typename QPtr, typename ScalePtr>
inline float2 decode_int8_sym_g64(
    QPtr qdata_g64,
    ScalePtr scale_in,
    uint simd_lane)
{
    const float scale_f = float(*scale_in);
    const uint base = simd_lane << 1u;
    const float v0 = float(qdata_g64[base]) * scale_f;
    const float v1 = float(qdata_g64[base + 1u]) * scale_f;
    return float2(v0, v1);
}

// Threadgroup-array group-64 int8 helper (for arbitrary thread mappings)
inline void encode_int8_sym_g64_tg(
    threadgroup float* grp_64,
    device char* qdata_g64,
    device half* scale_out,
    uint lane_32,
    bool stochastic,
    uint seed = 0u,
    uint tag_a = 0u,
    uint tag_b = 0u)
{
    if (lane_32 < 32u) {
        const float2 v = float2(grp_64[2u * lane_32], grp_64[2u * lane_32 + 1u]);
        const float2 deq = encode_int8_sym_g64(
            v, qdata_g64, scale_out, lane_32, stochastic, seed, tag_a, tag_b);
        grp_64[2u * lane_32] = deq.x;
        grp_64[2u * lane_32 + 1u] = deq.y;
    }
}

// -----------------------------------------------------------------------------
// Asymmetric Group-64 uint4 Codec (`uint4_asym_g64`)
//   Low-nibble-first packing: packed_byte = (q0 & 0x0F) | ((q1 & 0x0F) << 4)
// -----------------------------------------------------------------------------

inline float2 encode_uint4_asym_g64(
    float2 vals,
    device uchar* qdata_packed_32,
    device half* scale_out,
    device half* zero_point_out,
    uint simd_lane)
{
    const float local_min = metal::min(vals.x, vals.y);
    const float local_max = metal::max(vals.x, vals.y);
    const float vmin = simd_min(local_min);
    const float vmax = simd_max(local_max);

    const half zp_h = half(vmin);
    const float zp_f = float(zp_h);
    const half scale_h = half(metal::max((vmax - zp_f) / 15.0f, 1.0e-7f));
    const float scale_f = float(scale_h);

    if (simd_lane == 0u) {
        *scale_out = scale_h;
        *zero_point_out = zp_h;
    }

    const float inv_scale = (scale_f > 0.0f) ? (1.0f / scale_f) : 0.0f;
    const uint q0 = uint(metal::clamp(int(metal::rint((vals.x - zp_f) * inv_scale)), 0, 15));
    const uint q1 = uint(metal::clamp(int(metal::rint((vals.y - zp_f) * inv_scale)), 0, 15));

    qdata_packed_32[simd_lane] = uchar((q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4u));
    return float2(fma(float(q0), scale_f, zp_f), fma(float(q1), scale_f, zp_f));
}

template <typename QPtr, typename ScalePtr, typename ZPPtr>
inline float2 decode_uint4_asym_g64(
    QPtr qdata_packed_32,
    ScalePtr scale_in,
    ZPPtr zero_point_in,
    uint simd_lane)
{
    const uchar packed = qdata_packed_32[simd_lane];
    const float scale_f = float(*scale_in);
    const float zp_f = float(*zero_point_in);
    const float q0 = float(packed & 0x0Fu);
    const float q1 = float((packed >> 4u) & 0x0Fu);
    return float2(fma(q0, scale_f, zp_f), fma(q1, scale_f, zp_f));
}

#endif  // METAL_SSM_COMMON_STATE_CODEC_H
