"""Drop-in shim for upstream ``causal-conv1d == 1.5.*`` channel-first PyTorch APIs."""

from __future__ import annotations

import importlib
from typing import Any, Literal

from metal_ssm.exceptions import InvalidInputLayoutError, UnsupportedConfigurationError
from metal_ssm.shims._dtypes import as_dtype_of

__all__ = [
    "causal_conv1d_fn",
    "causal_conv1d_update",
]


def _normalize_activation(activation: str | bool | None) -> Literal["none", "silu", "swish"]:
    if activation is None or activation is False or activation == "none":
        return "none"
    if activation is True or activation == "silu":
        return "silu"
    if activation == "swish":
        return "swish"
    raise UnsupportedConfigurationError(
        f"Unsupported causal_conv1d activation={activation!r}; expected None, 'silu', or 'swish'.",
        op="causal_conv1d",
        reason="invalid_activation",
    )


def causal_conv1d_fn(
    x: Any,
    weight: Any,
    bias: Any = None,
    seq_idx: Any = None,
    initial_states: Any = None,
    return_final_states: bool = False,
    final_states_out: Any = None,
    activation: str | None = None,
) -> Any:
    """Channel-first ``(B, D, L)`` drop-in replacement for ``causal_conv1d.causal_conv1d_fn``."""
    ops = importlib.import_module("metal_ssm.ops")
    if getattr(x, "ndim", None) != 3:
        raise InvalidInputLayoutError(
            "causal_conv1d_fn expects 3D channel-first input (B, D, L), "
            f"got ndim={getattr(x, 'ndim', None)}.",
            name="x",
        )

    act = _normalize_activation(activation)
    need_final = bool(return_final_states or final_states_out is not None)
    weight, bias, initial_states = as_dtype_of(x, weight, bias, initial_states)

    # Zero-copy channel-first (B, D, L) -> sequence-first (B, L, D) view via stride metadata
    is_mlx = type(x).__module__.startswith("mlx")
    if is_mlx:
        mx = importlib.import_module("mlx.core")
        x_bld = mx.swapaxes(x, 1, 2)
    else:
        x_bld = x.transpose(1, 2) if hasattr(x, "transpose") else x
    res = ops.causal_conv1d(
        x_bld,
        weight,
        bias=bias,
        activation=act,
        initial_state=initial_states,
        return_final_state=need_final,
        seq_idx=seq_idx,
    )

    if need_final:
        out_bld, final_state = res
    else:
        out_bld = res
        final_state = None

    if is_mlx:
        mx = importlib.import_module("mlx.core")
        out_bdl = mx.contiguous(mx.swapaxes(out_bld, 1, 2))
    else:
        out_bdl = out_bld.transpose(1, 2).contiguous() if hasattr(out_bld, "transpose") else out_bld

    if final_states_out is not None and final_state is not None:
        final_states_out.copy_(final_state)

    if return_final_states:
        return out_bdl, final_state
    return out_bdl


def causal_conv1d_update(
    x: Any,
    conv_state: Any,
    weight: Any,
    bias: Any = None,
    activation: bool | str | None = None,
    cache_seqlens: Any = None,
    conv_state_indices: Any = None,
) -> Any:
    """In-place decode update matching ``causal_conv1d.causal_conv1d_update``."""
    ops = importlib.import_module("metal_ssm.ops")
    act = _normalize_activation(activation)

    squeeze_time = False
    if x.ndim == 2:
        # (B, D) single-step input
        x_steps = x.unsqueeze(-1)  # (B, D, 1)
        squeeze_time = True
    elif x.ndim == 3:
        # (B, D, T) channel-first step(s)
        x_steps = x
    else:
        raise InvalidInputLayoutError(
            "causal_conv1d_update expects 2D (B, D) or 3D (B, D, T) x, "
            f"got shape={tuple(x.shape)}.",
            name="x",
            shape=tuple(x.shape),
        )

    batch, channels, step_len = int(x_steps.shape[0]), int(x_steps.shape[1]), int(x_steps.shape[2])
    conv_width = int(weight.shape[1])
    state_len = int(conv_state.shape[2])
    hist_len = conv_width - 1

    if state_len < hist_len:
        raise InvalidInputLayoutError(
            f"conv_state last dim ({state_len}) must be >= conv_width - 1 ({hist_len}).",
            name="conv_state",
            shape=tuple(conv_state.shape),
        )

    idx_long = conv_state_indices.long() if conv_state_indices is not None else None
    working_full = conv_state.index_select(0, idx_long) if idx_long is not None else conv_state
    weight, bias, working_full = as_dtype_of(x, weight, bias, working_full)

    # Extract ordered (B, D, K - 1) rolling window when circular cache_seqlens is used
    if cache_seqlens is not None and hist_len > 0:
        torch_mod = importlib.import_module("torch")
        positions = (
            cache_seqlens.to(device=x.device, dtype=torch_mod.long).unsqueeze(1)
            + torch_mod.arange(-hist_len, 0, device=x.device, dtype=torch_mod.long).unsqueeze(0)
        ) % state_len
        gather_idx = positions.unsqueeze(1).expand(batch, channels, hist_len)
        rolling_state = torch_mod.gather(working_full, dim=2, index=gather_idx)
    else:
        rolling_state = (
            working_full[:, :, -hist_len:].contiguous() if hist_len > 0 else working_full[:, :, :0]
        )

    outputs: list[Any] = []
    cur_state = rolling_state
    for t in range(step_len):
        x_t = x_steps[:, :, t]
        out_t, cur_state = ops.causal_conv1d_update(
            x_t,
            cur_state,
            weight,
            bias=bias,
            activation=act,
        )
        outputs.append(out_t)

    # Commit updated state in-place into conv_state
    if cache_seqlens is not None and hist_len > 0:
        torch_mod = importlib.import_module("torch")
        updated_full = working_full.clone()
        for t in range(step_len):
            write_pos = (cache_seqlens.to(device=x.device, dtype=torch_mod.long) + t) % state_len
            scatter_idx = write_pos.view(batch, 1, 1).expand(batch, channels, 1)
            updated_full.scatter_(2, scatter_idx, x_steps[:, :, t : t + 1])
    elif state_len == hist_len:
        updated_full = cur_state
    else:
        # Upstream Mamba2 sometimes allocates state_len == K (keeping trailing K-1 or shifting K)
        torch_mod = importlib.import_module("torch")
        if step_len >= state_len:
            updated_full = x_steps[:, :, -state_len:].contiguous()
        else:
            updated_full = torch_mod.cat([working_full[:, :, step_len:], x_steps], dim=2)

    if idx_long is not None:
        conv_state.index_copy_(0, idx_long, updated_full)
    else:
        conv_state.copy_(updated_full)

    if squeeze_time:
        return outputs[0]
    torch_mod = importlib.import_module("torch")
    return torch_mod.stack(outputs, dim=2)
