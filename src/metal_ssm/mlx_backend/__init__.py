"""MLX backend entry points (zero PyTorch dependency)."""

from __future__ import annotations

try:
    import mlx.core as mx  # noqa: F401
except ImportError as exc:
    raise ImportError("Install MLX support via `pip install metal-ssm[mlx]`") from exc

from metal_ssm.mlx_backend.dispatch import (
    mlx_causal_conv1d,
    mlx_causal_conv1d_update,
    mlx_gated_deltanet,
    mlx_gated_deltanet_block_step,
    mlx_gated_deltanet_quant_step,
    mlx_gated_deltanet_step,
    mlx_linear,
    mlx_mamba2_block_step,
    mlx_mamba2_quant_step,
    mlx_mamba2_ssd,
    mlx_mamba2_step,
    mlx_mlstm,
    mlx_rmsnorm_gated,
    mlx_rwkv4,
    mlx_rwkv7,
    mlx_rwkv7_block_step,
    mlx_selective_scan,
    mlx_selective_scan_step,
    mlx_slstm,
)
from metal_ssm.mlx_backend.kimi_delta import (
    mlx_kimi_delta_attention,
    mlx_kimi_delta_attention_block_step,
)
from metal_ssm.mlx_backend.mamba1 import mlx_mamba1_block_step

__all__ = [
    "mlx_causal_conv1d",
    "mlx_causal_conv1d_update",
    "mlx_gated_deltanet",
    "mlx_gated_deltanet_block_step",
    "mlx_gated_deltanet_quant_step",
    "mlx_gated_deltanet_step",
    "mlx_kimi_delta_attention",
    "mlx_kimi_delta_attention_block_step",
    "mlx_linear",
    "mlx_mamba1_block_step",
    "mlx_mamba2_block_step",
    "mlx_mamba2_quant_step",
    "mlx_mamba2_ssd",
    "mlx_mamba2_step",
    "mlx_mlstm",
    "mlx_rmsnorm_gated",
    "mlx_rwkv4",
    "mlx_rwkv7",
    "mlx_rwkv7_block_step",
    "mlx_selective_scan",
    "mlx_selective_scan_step",
    "mlx_slstm",
]
