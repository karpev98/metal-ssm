"""PyTorch MPS backend entry points (zero MLX dependency)."""

from __future__ import annotations

try:
    import torch  # noqa: F401
except ImportError as exc:
    raise ImportError("Install PyTorch support via `pip install metal-ssm[torch]`") from exc

from metal_ssm.torch_backend.dispatch import (
    torch_causal_conv1d,
    torch_causal_conv1d_update,
    torch_gated_deltanet,
    torch_gated_deltanet_block_step,
    torch_gated_deltanet_quant_step,
    torch_gated_deltanet_step,
    torch_linear,
    torch_mamba2_block_step,
    torch_mamba2_quant_step,
    torch_mamba2_ssd,
    torch_mamba2_step,
    torch_mlstm,
    torch_rmsnorm_gated,
    torch_rwkv4,
    torch_rwkv7,
    torch_rwkv7_block_step,
    torch_selective_scan,
    torch_selective_scan_step,
    torch_slstm,
)
from metal_ssm.torch_backend.kimi_delta import (
    torch_kimi_delta_attention,
    torch_kimi_delta_attention_block_step,
)
from metal_ssm.torch_backend.mamba1 import torch_mamba1_block_step

__all__ = [
    "torch_causal_conv1d",
    "torch_causal_conv1d_update",
    "torch_gated_deltanet",
    "torch_gated_deltanet_block_step",
    "torch_gated_deltanet_quant_step",
    "torch_gated_deltanet_step",
    "torch_kimi_delta_attention",
    "torch_kimi_delta_attention_block_step",
    "torch_linear",
    "torch_mamba1_block_step",
    "torch_mamba2_block_step",
    "torch_mamba2_quant_step",
    "torch_mamba2_ssd",
    "torch_mamba2_step",
    "torch_mlstm",
    "torch_rmsnorm_gated",
    "torch_rwkv4",
    "torch_rwkv7",
    "torch_rwkv7_block_step",
    "torch_selective_scan",
    "torch_selective_scan_step",
    "torch_slstm",
]
