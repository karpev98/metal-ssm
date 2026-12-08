"""Drop-in shim for upstream ``mamba-ssm == 2.2.*`` Mamba-2 SSD and ``RMSNormGated`` APIs."""

from __future__ import annotations

import importlib
import sys
from typing import Any, Literal

from metal_ssm.exceptions import InvalidInputLayoutError, UnsupportedConfigurationError

__all__ = [
    "RMSNormGated",
    "mamba_chunk_scan_combined",
    "mamba_split_conv1d_scan_combined",
    "selective_scan_fn",
    "selective_state_update",
]


def _is_torch_available() -> bool:
    if "torch" in sys.modules and sys.modules["torch"] is None:
        return False
    try:
        importlib.import_module("torch")
        return True
    except ImportError:
        return False


def mamba_chunk_scan_combined(
    x: Any,
    dt: Any,
    A: Any,
    B: Any,
    C: Any,
    chunk_size: int,
    D: Any = None,
    z: Any = None,
    dt_bias: Any = None,
    initial_states: Any = None,
    seq_idx: Any = None,
    cu_seqlens: Any = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    return_final_states: bool = False,
    return_varlen_states: bool = False,
) -> Any:
    """Drop-in replacement for ``mamba_ssm.ops.triton.ssd_combined.mamba_chunk_scan_combined``."""
    ops = importlib.import_module("metal_ssm.ops")
    need_final = bool(return_final_states or return_varlen_states)
    res = ops.mamba2_ssd(
        x,
        dt,
        A,
        B,
        C,
        D=D,
        z=z,
        dt_bias=dt_bias,
        dt_softplus=dt_softplus,
        dt_limit=dt_limit,
        initial_state=initial_states,
        return_final_state=need_final,
        chunk_size=chunk_size,
        cu_seqlens=cu_seqlens,
        seq_idx=seq_idx,
    )
    if not need_final:
        return res
    out, final_state = res
    if return_final_states and return_varlen_states:
        return out, final_state, final_state
    return out, final_state


def mamba_split_conv1d_scan_combined(
    zxbcdt: Any,
    conv1d_weight: Any,
    conv1d_bias: Any,
    dt_bias: Any,
    A: Any,
    D: Any,
    chunk_size: int,
    initial_states: Any = None,
    seq_idx: Any = None,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    return_final_states: bool = False,
    activation: str = "silu",
    rmsnorm_weight: Any = None,
    rmsnorm_eps: float = 1e-6,
    outproj_weight: Any = None,
    outproj_bias: Any = None,
    headdim: int | None = None,
    ngroups: int = 1,
    norm_before_gate: bool = True,
) -> Any:
    """Drop-in replacement for ``mamba_split_conv1d_scan_combined``."""
    ops = importlib.import_module("metal_ssm.ops")
    torch_mod = importlib.import_module("torch")

    batch, seqlen, total_dim = (
        int(zxbcdt.shape[0]),
        int(zxbcdt.shape[1]),
        int(zxbcdt.shape[2]),
    )
    nheads = int(A.shape[0])
    if headdim is None:
        if D.ndim == 2:
            headdim = int(D.shape[1])
        else:
            raise InvalidInputLayoutError(
                "headdim must be specified when D is 1D in mamba_split_conv1d_scan_combined."
            )
    d_inner = nheads * headdim
    conv_channels = int(conv1d_weight.shape[0])
    d_state = (conv_channels - d_inner) // (2 * ngroups)
    if 2 * d_inner + 2 * ngroups * d_state + nheads != total_dim:
        raise InvalidInputLayoutError(
            f"zxbcdt last dim ({total_dim}) does not match "
            f"2*d_inner + 2*ngroups*d_state + nheads "
            f"({2 * d_inner + 2 * ngroups * d_state + nheads}).",
            name="zxbcdt",
            shape=tuple(zxbcdt.shape),
        )

    z, xBC, dt = torch_mod.split(zxbcdt, [d_inner, d_inner + 2 * ngroups * d_state, nheads], dim=-1)
    w_2d = conv1d_weight.squeeze(1) if conv1d_weight.ndim == 3 else conv1d_weight
    act_norm: Literal["none", "silu", "swish"] = (
        "none" if activation in (None, "none") else ("swish" if activation == "swish" else "silu")
    )
    xBC_conv = ops.causal_conv1d(xBC, w_2d, bias=conv1d_bias, activation=act_norm, seq_idx=seq_idx)
    x_raw, B_raw, C_raw = torch_mod.split(
        xBC_conv, [d_inner, ngroups * d_state, ngroups * d_state], dim=-1
    )
    x_4d = x_raw.reshape(batch, seqlen, nheads, headdim)
    B_4d = B_raw.reshape(batch, seqlen, ngroups, d_state)
    C_4d = C_raw.reshape(batch, seqlen, ngroups, d_state)
    z_for_ssd = z.reshape(batch, seqlen, nheads, headdim) if rmsnorm_weight is None else None

    ssd_res = ops.mamba2_ssd(
        x_4d,
        dt,
        A,
        B_4d,
        C_4d,
        D=D,
        z=z_for_ssd,
        dt_bias=dt_bias,
        dt_softplus=True,
        dt_limit=dt_limit,
        initial_state=initial_states,
        return_final_state=return_final_states,
        chunk_size=chunk_size,
        seq_idx=seq_idx,
    )
    if return_final_states:
        y_4d, final_state = ssd_res
    else:
        y_4d = ssd_res
        final_state = None

    out = y_4d.reshape(batch, seqlen, d_inner)
    if rmsnorm_weight is not None:
        out = ops.rmsnorm_gated(
            out,
            z=z,
            weight=rmsnorm_weight,
            eps=rmsnorm_eps,
            group_size=d_inner // ngroups,
            norm_before_gate=norm_before_gate,
        )
    if outproj_weight is not None:
        out = torch_mod.nn.functional.linear(out, outproj_weight, outproj_bias)

    if return_final_states:
        return out, final_state
    return out


def selective_state_update(
    state: Any,
    x: Any,
    dt: Any,
    A: Any,
    B: Any,
    C: Any,
    D: Any = None,
    z: Any = None,
    dt_bias: Any = None,
    dt_softplus: bool = False,
    state_batch_indices: Any = None,
) -> Any:
    """In-place Mamba-2 multi-head decode update matching ``mamba_ssm``."""
    ops = importlib.import_module("metal_ssm.ops")

    # Normalize expanded Mamba-2 views (e.g. HuggingFace Mamba2Mixer passes 3D dt / 3D A)
    dt_2d = dt[..., 0] if getattr(dt, "ndim", 0) == 3 else dt
    A_1d = A[:, 0, 0] if getattr(A, "ndim", 0) == 3 else A
    dt_bias_1d = (
        dt_bias[:, 0] if (dt_bias is not None and getattr(dt_bias, "ndim", 0) == 2) else dt_bias
    )
    B_3d = B.unsqueeze(1) if getattr(B, "ndim", 0) == 2 else B
    C_3d = C.unsqueeze(1) if getattr(C, "ndim", 0) == 2 else C

    idx_long = state_batch_indices.long() if state_batch_indices is not None else None
    active_state = state.index_select(0, idx_long) if idx_long is not None else state

    out, next_state = ops.mamba2_step(
        x,
        dt_2d,
        A_1d,
        B_3d,
        C_3d,
        active_state,
        D=D,
        z=z,
        dt_bias=dt_bias_1d,
        dt_softplus=dt_softplus,
    )

    if idx_long is not None:
        state.index_copy_(0, idx_long, next_state)
    else:
        state.copy_(next_state)
    return out


def selective_scan_fn(*args: Any, **kwargs: Any) -> Any:
    """Raise ``UnsupportedConfigurationError`` for legacy Mamba-1 elementwise selective scan."""
    _ = (args, kwargs)
    raise UnsupportedConfigurationError(
        "Legacy Mamba-1 elementwise selective_scan_fn is an explicit Non-Goal of metal_ssm "
        "(cannot leverage Apple Silicon simdgroup_matrix or M5 Neural Accelerators). "
        "Use Mamba-2 mamba_chunk_scan_combined or Gated DeltaNet instead.",
        op="selective_scan_fn",
        reason="legacy_mamba1_non_goal",
    )


if _is_torch_available():
    import torch

    class RMSNormGated(torch.nn.Module):
        """Drop-in PyTorch ``nn.Module`` for ``mamba_ssm`` ``RMSNormGated``."""

        def __init__(
            self,
            hidden_size: int,
            eps: float = 1e-5,
            group_size: int | None = None,
            norm_before_gate: bool = True,
            device: Any = None,
            dtype: Any = None,
        ) -> None:
            super().__init__()
            self.hidden_size = int(hidden_size)
            self.eps = float(eps)
            self.group_size = group_size
            self.norm_before_gate = bool(norm_before_gate)
            factory_kwargs: dict[str, Any] = {}
            if device is not None:
                factory_kwargs["device"] = device
            if dtype is not None:
                factory_kwargs["dtype"] = dtype
            self.weight = torch.nn.Parameter(torch.ones(self.hidden_size, **factory_kwargs))

        def forward(self, x: Any, z: Any = None) -> Any:
            ops = importlib.import_module("metal_ssm.ops")
            return ops.rmsnorm_gated(
                x,
                z=z,
                weight=self.weight,
                eps=self.eps,
                group_size=self.group_size,
                norm_before_gate=self.norm_before_gate,
            )

else:  # pragma: no cover

    class RMSNormGated:  # type: ignore[no-redef]
        """Fallback ``RMSNormGated`` stub when PyTorch is not installed."""

        def __init__(
            self,
            hidden_size: int,
            eps: float = 1e-5,
            group_size: int | None = None,
            norm_before_gate: bool = True,
            device: Any = None,
            dtype: Any = None,
        ) -> None:
            _ = (hidden_size, eps, group_size, norm_before_gate, device, dtype)
            raise ImportError("Install PyTorch support via `pip install metal-ssm[torch]`")

        def forward(self, x: Any, z: Any = None) -> Any:
            _ = (x, z)
            raise ImportError("Install PyTorch support via `pip install metal-ssm[torch]`")
