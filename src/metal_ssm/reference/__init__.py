"""Pure-framework fp32-accumulating reference operators."""

from __future__ import annotations

from metal_ssm.reference.pure_ops import (
    ref_causal_conv1d,
    ref_causal_conv1d_update,
    ref_gated_deltanet,
    ref_gated_deltanet_block_step,
    ref_gated_deltanet_quant_step,
    ref_gated_deltanet_step,
    ref_mamba2_block_step,
    ref_mamba2_quant_step,
    ref_mamba2_ssd,
    ref_mamba2_step,
    ref_mlstm,
    ref_rmsnorm_gated,
    ref_rwkv4,
    ref_rwkv6,
    ref_rwkv7,
    ref_rwkv7_block_step,
    ref_selective_scan,
    ref_selective_scan_step,
    ref_slstm,
)

__all__ = [
    "ref_causal_conv1d",
    "ref_causal_conv1d_update",
    "ref_gated_deltanet",
    "ref_gated_deltanet_block_step",
    "ref_gated_deltanet_quant_step",
    "ref_gated_deltanet_step",
    "ref_mamba2_block_step",
    "ref_mamba2_quant_step",
    "ref_mamba2_ssd",
    "ref_mamba2_step",
    "ref_mlstm",
    "ref_rmsnorm_gated",
    "ref_rwkv4",
    "ref_rwkv6",
    "ref_rwkv7",
    "ref_rwkv7_block_step",
    "ref_selective_scan",
    "ref_selective_scan_step",
    "ref_slstm",
]
