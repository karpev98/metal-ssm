"""Canonical functional operator API for ``metal_ssm``."""

from __future__ import annotations

import dataclasses
import importlib
import math
from typing import Any, Literal

from metal_ssm.config import CheckpointPolicy, get_config, is_op_disabled
from metal_ssm.device import resolve_tier
from metal_ssm.exceptions import (
    InvalidInputLayoutError,
    NumericalFaultError,
    UnsupportedConfigurationError,
)
from metal_ssm.reference.pure_ops import (
    RWKV7_W_SCALE,
    ref_causal_conv1d,
    ref_causal_conv1d_update,
    ref_gated_deltanet,
    ref_gated_deltanet_block_step,
    ref_gated_deltanet_quant_step,
    ref_gated_deltanet_step,
    ref_kimi_delta_attention,
    ref_kimi_delta_attention_block_step,
    ref_mamba1_block_step,
    ref_mamba2_block_step,
    ref_mamba2_quant_step,
    ref_mamba2_ssd,
    ref_mamba2_step,
    ref_mlstm,
    ref_rmsnorm_gated,
    ref_rwkv4,
    ref_rwkv7,
    ref_rwkv7_block_step,
    ref_selective_scan,
    ref_selective_scan_step,
    ref_slstm,
)
from metal_ssm.telemetry import record_dispatch

ActivationMode = Literal["none", "silu", "swish"]


def _detect_framework(x: Any, *, name: str = "x") -> Literal["torch", "mlx"]:
    mod = type(x).__module__
    if mod.startswith("torch"):
        return "torch"
    if mod.startswith("mlx"):
        return "mlx"
    raise InvalidInputLayoutError(
        f"Argument {name!r} must be a torch.Tensor or mlx.core.array, got {type(x).__qualname__}.",
        name=name,
    )


def _validate_io_tensor(
    t: Any,
    *,
    name: str,
    framework: Literal["torch", "mlx"],
    op_name: str,
    expected_dtype: Any | None = None,
    allow_fp32_param: bool = False,
) -> Any:
    t_fw = _detect_framework(t, name=name)
    if t_fw != framework:
        raise InvalidInputLayoutError(
            f"Framework mismatch for {name!r}: expected {framework!r}, got {t_fw!r}.",
            name=name,
        )

    if framework == "torch":
        import torch

        if not isinstance(t, torch.Tensor):
            raise InvalidInputLayoutError(f"{name!r} must be a torch.Tensor.", name=name)
        if t.device.type != "mps":
            raise InvalidInputLayoutError(
                f"Tensor {name!r} must be on 'mps' device, got {str(t.device)!r}.",
                name=name,
                shape=tuple(int(d) for d in t.shape),
                strides=tuple(int(s) for s in t.stride()),
                dtype=str(t.dtype),
                device=str(t.device),
            )
        if t.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise UnsupportedConfigurationError(
                f"Unsupported dtype {t.dtype} for {name!r} in {op_name}; "
                "expected float16, bfloat16, or float32.",
                op=op_name,
                framework="torch",
                dtype=str(t.dtype),
                reason="unsupported_dtype",
            )
        if (
            expected_dtype is not None
            and t.dtype != expected_dtype
            and not (allow_fp32_param and t.dtype == torch.float32)
        ):
            raise InvalidInputLayoutError(
                f"Dtype mismatch for {name!r}: expected {expected_dtype}, got {t.dtype}.",
                name=name,
                shape=tuple(int(d) for d in t.shape),
                dtype=str(t.dtype),
                device=str(t.device),
            )
        return t.dtype

    import mlx.core as mx

    if t.dtype not in (mx.float16, mx.bfloat16, mx.float32):
        raise UnsupportedConfigurationError(
            f"Unsupported dtype {t.dtype} for {name!r} in {op_name}; "
            "expected float16, bfloat16, or float32.",
            op=op_name,
            framework="mlx",
            dtype=str(t.dtype),
            reason="unsupported_dtype",
        )
    if (
        expected_dtype is not None
        and t.dtype != expected_dtype
        and not (allow_fp32_param and t.dtype == mx.float32)
    ):
        raise InvalidInputLayoutError(
            f"Dtype mismatch for {name!r}: expected {expected_dtype}, got {t.dtype}.",
            name=name,
            shape=tuple(int(d) for d in t.shape),
            dtype=str(t.dtype),
        )
    return t.dtype


def _validate_index_tensor(
    idx_t: Any,
    *,
    name: str,
    framework: Literal["torch", "mlx"],
) -> None:
    t_fw = _detect_framework(idx_t, name=name)
    if t_fw != framework:
        raise InvalidInputLayoutError(
            f"Framework mismatch for {name!r}: expected {framework!r}, got {t_fw!r}.",
            name=name,
        )
    if framework == "torch":
        import torch

        if idx_t.device.type != "mps":
            raise InvalidInputLayoutError(
                f"Index tensor {name!r} must reside on 'mps' device, got {str(idx_t.device)!r}.",
                name=name,
                shape=tuple(int(d) for d in idx_t.shape),
                dtype=str(idx_t.dtype),
                device=str(idx_t.device),
            )
        if idx_t.dtype not in (torch.int32, torch.int64):
            raise InvalidInputLayoutError(
                f"Index tensor {name!r} must have int32 or int64 dtype, got {idx_t.dtype}.",
                name=name,
                shape=tuple(int(d) for d in idx_t.shape),
                dtype=str(idx_t.dtype),
                device=str(idx_t.device),
            )
        return

    import mlx.core as mx

    if idx_t.dtype not in (mx.int32, mx.int64):
        raise InvalidInputLayoutError(
            f"Index array {name!r} must have int32 or int64 dtype, got {idx_t.dtype}.",
            name=name,
            shape=tuple(int(d) for d in idx_t.shape),
            dtype=str(idx_t.dtype),
        )


def _check_ref_faults(result: Any, *, framework: Literal["torch", "mlx"], op_name: str) -> None:
    items = result if isinstance(result, tuple) else (result,)
    if framework == "torch":
        import torch

        torch.mps.synchronize()
        for t in items:
            if t is not None and t.numel() > 0 and not bool(torch.isfinite(t).all().item()):
                raise NumericalFaultError(
                    op=op_name,
                    detail="Non-finite values detected in reference output.",
                )
    else:
        import mlx.core as mx

        non_empty = [a for a in items if a is not None and int(a.size) > 0]
        if non_empty:
            mx.eval(*non_empty)
            for a in non_empty:
                if not bool(mx.all(mx.isfinite(a.astype(mx.float32))).item()):
                    raise NumericalFaultError(
                        op=op_name,
                        detail="Non-finite values detected in reference output.",
                    )


def _validate_cu_seqlens_faults(
    cu_seqlens: Any | None,
    seq_len: int,
    *,
    framework: Literal["torch", "mlx"],
    op_name: str,
) -> None:
    if cu_seqlens is None:
        return
    if framework == "torch":
        import torch

        torch.mps.synchronize()
        cu_list = [int(v) for v in cu_seqlens.detach().cpu().tolist()]
    else:
        import mlx.core as mx

        mx.eval(cu_seqlens)
        cu_list = [int(v) for v in cu_seqlens.tolist()]
    num_seqs = len(cu_list) - 1
    valid = (
        len(cu_list) >= 1
        and cu_list[0] == 0
        and cu_list[-1] <= seq_len
        and all(cu_list[i + 1] >= cu_list[i] for i in range(num_seqs))
    )
    if not valid:
        raise NumericalFaultError(
            op=op_name,
            detail="cu_seqlens failed monotonicity or total_tokens bounds check.",
        )


# =============================================================================
# 1. causal_conv1d & causal_conv1d_update
# =============================================================================


def causal_conv1d(
    x: Any,
    weight: Any,
    bias: Any | None = None,
    *,
    activation: ActivationMode = "silu",
    initial_state: Any | None = None,
    return_final_state: bool = False,
    cu_seqlens: Any | None = None,
    seq_idx: Any | None = None,
) -> Any:
    """Depthwise causal 1D convolution over 3D ``(B, L, C)`` inputs with ``K <= 4``."""
    fw = _detect_framework(x, name="x")
    if activation not in ("none", "silu", "swish"):
        raise UnsupportedConfigurationError(
            f"Unsupported activation {activation!r} for causal_conv1d.",
            op="causal_conv1d",
            framework=fw,
            reason="invalid_activation",
        )

    io_dt = _validate_io_tensor(x, name="x", framework=fw, op_name="causal_conv1d")
    if int(x.ndim) != 3:
        raise InvalidInputLayoutError(
            f"causal_conv1d expects 3D x of shape (B, L, C), got {tuple(x.shape)}.",
            name="x",
            shape=tuple(int(d) for d in x.shape),
        )
    batch, seq_len, channels = (int(d) for d in x.shape)

    _validate_io_tensor(
        weight, name="weight", framework=fw, op_name="causal_conv1d", expected_dtype=io_dt
    )
    if int(weight.ndim) != 2 or int(weight.shape[0]) != channels:
        raise InvalidInputLayoutError(
            f"causal_conv1d expects weight of shape ({channels}, K), got {tuple(weight.shape)}.",
            name="weight",
            shape=tuple(int(d) for d in weight.shape),
        )
    conv_width = int(weight.shape[1])
    if conv_width < 1 or conv_width > 4:
        raise UnsupportedConfigurationError(
            f"causal_conv1d supports conv_width in 1..4, got {conv_width}.",
            op="causal_conv1d",
            framework=fw,
            reason="unsupported_conv_width",
        )

    if bias is not None:
        _validate_io_tensor(
            bias, name="bias", framework=fw, op_name="causal_conv1d", expected_dtype=io_dt
        )
        if int(bias.ndim) != 1 or int(bias.shape[0]) != channels:
            raise InvalidInputLayoutError(
                f"causal_conv1d expects 1D bias of shape ({channels},), got {tuple(bias.shape)}.",
                name="bias",
                shape=tuple(int(d) for d in bias.shape),
            )

    if cu_seqlens is not None and seq_idx is not None:
        raise InvalidInputLayoutError(
            "cu_seqlens and seq_idx cannot both be specified in causal_conv1d.",
            name="cu_seqlens",
        )

    if cu_seqlens is not None:
        _validate_index_tensor(cu_seqlens, name="cu_seqlens", framework=fw)
        if int(cu_seqlens.ndim) != 1 or int(cu_seqlens.shape[0]) < 1:
            raise InvalidInputLayoutError(
                f"cu_seqlens must be 1D with length >= 1, got shape {tuple(cu_seqlens.shape)}.",
                name="cu_seqlens",
                shape=tuple(int(d) for d in cu_seqlens.shape),
            )
        if batch != 1:
            raise InvalidInputLayoutError(
                f"cu_seqlens requires x batch size == 1, got {batch}.",
                name="x",
                shape=(batch, seq_len, channels),
            )

    if seq_idx is not None:
        _validate_index_tensor(seq_idx, name="seq_idx", framework=fw)
        if int(seq_idx.ndim) != 2 or tuple(int(d) for d in seq_idx.shape) != (
            batch,
            seq_len,
        ):
            raise InvalidInputLayoutError(
                f"seq_idx must have shape ({batch}, {seq_len}), got {tuple(seq_idx.shape)}.",
                name="seq_idx",
                shape=tuple(int(d) for d in seq_idx.shape),
            )

    state_len = max(conv_width - 1, 0)
    if initial_state is not None:
        _validate_io_tensor(
            initial_state,
            name="initial_state",
            framework=fw,
            op_name="causal_conv1d",
            expected_dtype=io_dt,
        )
        if (
            int(initial_state.ndim) != 3
            or int(initial_state.shape[1]) != channels
            or int(initial_state.shape[2]) != state_len
        ):
            raise InvalidInputLayoutError(
                f"initial_state must have shape (B_or_N, {channels}, {state_len}), "
                f"got {tuple(initial_state.shape)}.",
                name="initial_state",
                shape=tuple(int(d) for d in initial_state.shape),
            )
        if cu_seqlens is not None:
            expected_n = int(cu_seqlens.shape[0]) - 1
            if int(initial_state.shape[0]) != expected_n:
                raise InvalidInputLayoutError(
                    f"initial_state batch dim ({int(initial_state.shape[0])}) must match "
                    f"num_seqs ({expected_n}) from cu_seqlens.",
                    name="initial_state",
                    shape=tuple(int(d) for d in initial_state.shape),
                )
        elif seq_idx is None and int(initial_state.shape[0]) != batch:
            init_b = int(initial_state.shape[0])
            raise InvalidInputLayoutError(
                f"initial_state batch dim ({init_b}) must match x batch ({batch}).",
                name="initial_state",
                shape=tuple(int(d) for d in initial_state.shape),
            )

    cfg = get_config()
    requested_tier, effective_tier = resolve_tier(fw, cfg)
    if is_op_disabled("causal_conv1d", cfg):
        record_dispatch(
            op_name="causal_conv1d",
            pass_kind="fwd",
            framework=fw,
            requested_tier=requested_tier,
            executed_tier=effective_tier,
            execution_path="reference",
            cache_hit=False,
        )
        if cfg.check_faults:
            _validate_cu_seqlens_faults(cu_seqlens, seq_len, framework=fw, op_name="causal_conv1d")
        res = ref_causal_conv1d(
            x,
            weight,
            bias,
            activation=activation,
            initial_state=initial_state,
            return_final_state=return_final_state,
            cu_seqlens=cu_seqlens,
            seq_idx=seq_idx,
        )
        if cfg.check_faults:
            _check_ref_faults(res, framework=fw, op_name="causal_conv1d")
        return res

    if fw == "mlx":
        mlx_mod = importlib.import_module("metal_ssm.mlx_backend")
        return mlx_mod.mlx_causal_conv1d(
            x,
            weight,
            bias,
            activation=activation,
            initial_state=initial_state,
            return_final_state=return_final_state,
            cu_seqlens=cu_seqlens,
            seq_idx=seq_idx,
        )

    torch_mod = importlib.import_module("metal_ssm.torch_backend")
    return torch_mod.torch_causal_conv1d(
        x,
        weight,
        bias,
        activation=activation,
        initial_state=initial_state,
        return_final_state=return_final_state,
        cu_seqlens=cu_seqlens,
        seq_idx=seq_idx,
    )


def causal_conv1d_update(
    x: Any,
    conv_state: Any,
    weight: Any,
    bias: Any | None = None,
    *,
    activation: ActivationMode = "silu",
) -> tuple[Any, Any]:
    """Single-step ``L = 1`` causal 1D convolution rolling state update."""
    fw = _detect_framework(x, name="x")
    if activation not in ("none", "silu", "swish"):
        raise UnsupportedConfigurationError(
            f"Unsupported activation {activation!r} for causal_conv1d_update.",
            op="causal_conv1d_update",
            framework=fw,
            reason="invalid_activation",
        )

    io_dt = _validate_io_tensor(x, name="x", framework=fw, op_name="causal_conv1d_update")
    if int(x.ndim) == 2:
        batch, channels = int(x.shape[0]), int(x.shape[1])
    elif int(x.ndim) == 3 and int(x.shape[1]) == 1:
        batch, channels = int(x.shape[0]), int(x.shape[2])
    else:
        raise InvalidInputLayoutError(
            f"causal_conv1d_update expects x of shape (B, C) or (B, 1, C), got {tuple(x.shape)}.",
            name="x",
            shape=tuple(int(d) for d in x.shape),
        )

    _validate_io_tensor(
        weight,
        name="weight",
        framework=fw,
        op_name="causal_conv1d_update",
        expected_dtype=io_dt,
    )
    if int(weight.ndim) != 2 or int(weight.shape[0]) != channels:
        w_shape = tuple(weight.shape)
        raise InvalidInputLayoutError(
            f"causal_conv1d_update expects weight of shape ({channels}, K), got {w_shape}.",
            name="weight",
            shape=tuple(int(d) for d in weight.shape),
        )
    conv_width = int(weight.shape[1])
    if conv_width < 1 or conv_width > 4:
        raise UnsupportedConfigurationError(
            f"causal_conv1d_update supports conv_width in 1..4, got {conv_width}.",
            op="causal_conv1d_update",
            framework=fw,
            reason="unsupported_conv_width",
        )

    state_len = max(conv_width - 1, 0)
    _validate_io_tensor(
        conv_state,
        name="conv_state",
        framework=fw,
        op_name="causal_conv1d_update",
        expected_dtype=io_dt,
    )
    if tuple(int(d) for d in conv_state.shape) != (batch, channels, state_len):
        raise InvalidInputLayoutError(
            f"conv_state must have shape ({batch}, {channels}, {state_len}), "
            f"got {tuple(conv_state.shape)}.",
            name="conv_state",
            shape=tuple(int(d) for d in conv_state.shape),
        )

    if bias is not None:
        _validate_io_tensor(
            bias,
            name="bias",
            framework=fw,
            op_name="causal_conv1d_update",
            expected_dtype=io_dt,
        )
        if int(bias.ndim) != 1 or int(bias.shape[0]) != channels:
            raise InvalidInputLayoutError(
                f"bias must have shape ({channels},), got {tuple(bias.shape)}.",
                name="bias",
                shape=tuple(int(d) for d in bias.shape),
            )

    cfg = get_config()
    requested_tier, effective_tier = resolve_tier(fw, cfg)
    if is_op_disabled("causal_conv1d_update", cfg):
        record_dispatch(
            op_name="causal_conv1d_update",
            pass_kind="step",
            framework=fw,
            requested_tier=requested_tier,
            executed_tier=effective_tier,
            execution_path="reference",
            cache_hit=False,
        )
        res = ref_causal_conv1d_update(x, conv_state, weight, bias, activation=activation)
        if cfg.check_faults:
            _check_ref_faults(res, framework=fw, op_name="causal_conv1d_update")
        return res

    if fw == "mlx":
        mlx_mod = importlib.import_module("metal_ssm.mlx_backend")
        out, next_st = mlx_mod.mlx_causal_conv1d_update(
            x, conv_state, weight, bias, activation=activation
        )
        return out, next_st

    torch_mod = importlib.import_module("metal_ssm.torch_backend")
    out, next_st = torch_mod.torch_causal_conv1d_update(
        x, conv_state, weight, bias, activation=activation
    )
    return out, next_st


# =============================================================================
# 2. rmsnorm_gated
# =============================================================================


def rmsnorm_gated(
    x: Any,
    z: Any | None = None,
    weight: Any | None = None,
    *,
    eps: float = 1e-5,
    group_size: int | None = None,
    norm_before_gate: bool = True,
) -> Any:
    """Fused Group-RMSNorm with optional SiLU gating over ``(..., D)`` inputs."""
    fw = _detect_framework(x, name="x")
    io_dt = _validate_io_tensor(x, name="x", framework=fw, op_name="rmsnorm_gated")
    if int(x.ndim) < 1 or int(x.shape[-1]) < 1:
        raise InvalidInputLayoutError(
            f"rmsnorm_gated expects x with rank >= 1 and last dim >= 1, got {tuple(x.shape)}.",
            name="x",
            shape=tuple(int(d) for d in x.shape),
        )
    if not math.isfinite(eps) or eps < 0.0:
        raise InvalidInputLayoutError(f"eps must be finite and >= 0, got {eps!r}.")

    cols = int(x.shape[-1])
    eff_group_size = cols if group_size is None else int(group_size)
    if eff_group_size <= 0 or cols % eff_group_size != 0:
        raise InvalidInputLayoutError(
            f"group_size ({eff_group_size}) must be > 0 and divide last dim D={cols}.",
            name="x",
            shape=tuple(int(d) for d in x.shape),
        )

    if z is not None:
        _validate_io_tensor(
            z, name="z", framework=fw, op_name="rmsnorm_gated", expected_dtype=io_dt
        )
        if tuple(int(d) for d in z.shape) != tuple(int(d) for d in x.shape):
            raise InvalidInputLayoutError(
                f"z shape {tuple(z.shape)} must match x shape {tuple(x.shape)}.",
                name="z",
                shape=tuple(int(d) for d in z.shape),
            )

    if weight is not None:
        _validate_io_tensor(
            weight,
            name="weight",
            framework=fw,
            op_name="rmsnorm_gated",
            expected_dtype=io_dt,
        )
        if int(weight.ndim) != 1 or int(weight.shape[0]) != cols:
            raise InvalidInputLayoutError(
                f"weight must have shape ({cols},), got {tuple(weight.shape)}.",
                name="weight",
                shape=tuple(int(d) for d in weight.shape),
            )

    cfg = get_config()
    requested_tier, effective_tier = resolve_tier(fw, cfg)
    if is_op_disabled("rmsnorm_gated", cfg):
        record_dispatch(
            op_name="rmsnorm_gated",
            pass_kind="fwd",
            framework=fw,
            requested_tier=requested_tier,
            executed_tier=effective_tier,
            execution_path="reference",
            cache_hit=False,
        )
        res = ref_rmsnorm_gated(
            x,
            z,
            weight,
            eps=eps,
            group_size=eff_group_size,
            norm_before_gate=norm_before_gate,
        )
        if cfg.check_faults:
            _check_ref_faults(res, framework=fw, op_name="rmsnorm_gated")
        return res

    if fw == "mlx":
        mlx_mod = importlib.import_module("metal_ssm.mlx_backend")
        return mlx_mod.mlx_rmsnorm_gated(
            x,
            z,
            weight,
            eps=eps,
            group_size=eff_group_size,
            norm_before_gate=norm_before_gate,
        )

    torch_mod = importlib.import_module("metal_ssm.torch_backend")
    return torch_mod.torch_rmsnorm_gated(
        x,
        z,
        weight,
        eps=eps,
        group_size=eff_group_size,
        norm_before_gate=norm_before_gate,
    )


# =============================================================================
# 3. mamba2_ssd & mamba2_step
# =============================================================================


def mamba2_ssd(
    x: Any,
    dt: Any,
    A: Any,
    B: Any,
    C: Any,
    D: Any | None = None,
    z: Any | None = None,
    *,
    dt_bias: Any | None = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = (0.0, math.inf),
    initial_state: Any | None = None,
    return_final_state: bool = False,
    chunk_size: int = 64,
    cu_seqlens: Any | None = None,
    seq_idx: Any | None = None,
    checkpoint_policy: CheckpointPolicy | None = None,
) -> Any:
    """Mamba-2 Chunked Structured State Space Duality over 4D ``(B, L, H, P)`` inputs."""
    if x is None:
        raise UnsupportedConfigurationError(
            "mamba2_ssd requires valid tensor arguments.",
            op="mamba2_ssd",
            reason="none_input",
        )
    fw = _detect_framework(x, name="x")
    if chunk_size < 64 or chunk_size % 64 != 0:
        raise UnsupportedConfigurationError(
            f"mamba2_ssd requires chunk_size to be a positive multiple of 64, got {chunk_size}.",
            op="mamba2_ssd",
            framework=fw,
            reason="invalid_chunk_size",
        )

    io_dt = _validate_io_tensor(x, name="x", framework=fw, op_name="mamba2_ssd")
    if int(x.ndim) != 4:
        raise InvalidInputLayoutError(
            f"mamba2_ssd expects 4D x of shape (B, L, H, P), got {tuple(x.shape)}.",
            name="x",
            shape=tuple(int(d) for d in x.shape),
        )
    batch, seq_len, nheads, head_dim = (int(d) for d in x.shape)
    if nheads < 1 or head_dim < 1:
        raise InvalidInputLayoutError(
            f"mamba2_ssd requires nheads >= 1 and head_dim >= 1, got {tuple(x.shape)}.",
            name="x",
            shape=tuple(int(d) for d in x.shape),
        )

    _validate_io_tensor(dt, name="dt", framework=fw, op_name="mamba2_ssd", expected_dtype=io_dt)
    if int(dt.ndim) != 3 or tuple(int(d) for d in dt.shape) != (batch, seq_len, nheads):
        raise InvalidInputLayoutError(
            f"dt must have shape ({batch}, {seq_len}, {nheads}), got {tuple(dt.shape)}.",
            name="dt",
            shape=tuple(int(d) for d in dt.shape),
        )

    _validate_io_tensor(
        A,
        name="A",
        framework=fw,
        op_name="mamba2_ssd",
        expected_dtype=io_dt,
        allow_fp32_param=True,
    )
    if int(A.ndim) != 1 or int(A.shape[0]) != nheads:
        raise InvalidInputLayoutError(
            f"A must have shape ({nheads},), got {tuple(A.shape)}.",
            name="A",
            shape=tuple(int(d) for d in A.shape),
        )

    _validate_io_tensor(B, name="B", framework=fw, op_name="mamba2_ssd", expected_dtype=io_dt)
    _validate_io_tensor(C, name="C", framework=fw, op_name="mamba2_ssd", expected_dtype=io_dt)
    if int(B.ndim) != 4 or int(B.shape[0]) != batch or int(B.shape[1]) != seq_len:
        raise InvalidInputLayoutError(
            f"B must have shape ({batch}, {seq_len}, G, N), got {tuple(B.shape)}.",
            name="B",
            shape=tuple(int(d) for d in B.shape),
        )
    ngroups, d_state = int(B.shape[2]), int(B.shape[3])
    if ngroups < 1 or d_state < 1 or nheads % ngroups != 0:
        raise InvalidInputLayoutError(
            f"nheads ({nheads}) must be divisible by ngroups ({ngroups}) and d_state >= 1.",
            name="B",
            shape=tuple(int(d) for d in B.shape),
        )
    if d_state > 512:
        raise UnsupportedConfigurationError(
            f"mamba2_ssd supports d_state <= 512 within 32 KB threadgroup SRAM, got d_state={d_state}.",
            op="mamba2_ssd",
            framework=fw,
            reason="d_state_exceeds_sram_limit",
        )
    if tuple(int(d) for d in C.shape) != (batch, seq_len, ngroups, d_state):
        raise InvalidInputLayoutError(
            f"C shape {tuple(C.shape)} must match B shape {tuple(B.shape)}.",
            name="C",
            shape=tuple(int(d) for d in C.shape),
        )

    if D is not None:
        _validate_io_tensor(
            D,
            name="D",
            framework=fw,
            op_name="mamba2_ssd",
            expected_dtype=io_dt,
            allow_fp32_param=True,
        )
        d_shape = tuple(int(d) for d in D.shape)
        if d_shape not in ((nheads,), (nheads, head_dim)):
            raise InvalidInputLayoutError(
                f"D must have shape ({nheads},) or ({nheads}, {head_dim}), got {d_shape}.",
                name="D",
                shape=d_shape,
            )

    if z is not None:
        _validate_io_tensor(z, name="z", framework=fw, op_name="mamba2_ssd", expected_dtype=io_dt)
        if tuple(int(d) for d in z.shape) != (batch, seq_len, nheads, head_dim):
            raise InvalidInputLayoutError(
                f"z shape {tuple(z.shape)} must match x shape {tuple(x.shape)}.",
                name="z",
                shape=tuple(int(d) for d in z.shape),
            )

    if dt_bias is not None:
        _validate_io_tensor(
            dt_bias,
            name="dt_bias",
            framework=fw,
            op_name="mamba2_ssd",
            expected_dtype=io_dt,
            allow_fp32_param=True,
        )
        if tuple(int(d) for d in dt_bias.shape) != (nheads,):
            raise InvalidInputLayoutError(
                f"dt_bias must have shape ({nheads},), got {tuple(dt_bias.shape)}.",
                name="dt_bias",
                shape=tuple(int(d) for d in dt_bias.shape),
            )

    if cu_seqlens is not None and seq_idx is not None:
        raise InvalidInputLayoutError(
            "cu_seqlens and seq_idx cannot both be specified in mamba2_ssd.",
            name="cu_seqlens",
        )
    if cu_seqlens is not None:
        _validate_index_tensor(cu_seqlens, name="cu_seqlens", framework=fw)
        if int(cu_seqlens.ndim) != 1 or int(cu_seqlens.shape[0]) < 1:
            raise InvalidInputLayoutError(
                f"cu_seqlens must be 1D with length >= 1, got {tuple(cu_seqlens.shape)}.",
                name="cu_seqlens",
                shape=tuple(int(d) for d in cu_seqlens.shape),
            )
        if batch != 1:
            raise InvalidInputLayoutError(
                f"cu_seqlens requires batch == 1, got {batch}.",
                name="x",
                shape=tuple(int(d) for d in x.shape),
            )
    if seq_idx is not None:
        _validate_index_tensor(seq_idx, name="seq_idx", framework=fw)
        if tuple(int(d) for d in seq_idx.shape) != (batch, seq_len):
            raise InvalidInputLayoutError(
                f"seq_idx must have shape ({batch}, {seq_len}), got {tuple(seq_idx.shape)}.",
                name="seq_idx",
                shape=tuple(int(d) for d in seq_idx.shape),
            )

    if initial_state is not None:
        _validate_io_tensor(
            initial_state,
            name="initial_state",
            framework=fw,
            op_name="mamba2_ssd",
            expected_dtype=io_dt,
        )
        if int(initial_state.ndim) != 4 or tuple(int(d) for d in initial_state.shape[1:]) != (
            nheads,
            head_dim,
            d_state,
        ):
            raise InvalidInputLayoutError(
                f"initial_state must have shape (B_or_N, {nheads}, {head_dim}, {d_state}), "
                f"got {tuple(initial_state.shape)}.",
                name="initial_state",
                shape=tuple(int(d) for d in initial_state.shape),
            )
        if cu_seqlens is not None:
            expected_n = int(cu_seqlens.shape[0]) - 1
            if int(initial_state.shape[0]) != expected_n:
                raise InvalidInputLayoutError(
                    f"initial_state batch ({int(initial_state.shape[0])}) must match "
                    f"num_seqs ({expected_n}).",
                    name="initial_state",
                    shape=tuple(int(d) for d in initial_state.shape),
                )
        elif seq_idx is None and int(initial_state.shape[0]) != batch:
            raise InvalidInputLayoutError(
                f"initial_state batch ({int(initial_state.shape[0])}) must match batch ({batch}).",
                name="initial_state",
                shape=tuple(int(d) for d in initial_state.shape),
            )

    cfg = get_config()
    requested_tier, effective_tier = resolve_tier(fw, cfg)
    if is_op_disabled("mamba2_ssd", cfg):
        record_dispatch(
            op_name="mamba2_ssd",
            pass_kind="fwd",
            framework=fw,
            requested_tier=requested_tier,
            executed_tier=effective_tier,
            execution_path="reference",
            cache_hit=False,
        )
        if cfg.check_faults:
            _validate_cu_seqlens_faults(cu_seqlens, seq_len, framework=fw, op_name="mamba2_ssd")
        res = ref_mamba2_ssd(
            x,
            dt,
            A,
            B,
            C,
            D,
            z,
            dt_bias=dt_bias,
            dt_softplus=dt_softplus,
            dt_limit=dt_limit,
            initial_state=initial_state,
            return_final_state=return_final_state,
            chunk_size=chunk_size,
            cu_seqlens=cu_seqlens,
            seq_idx=seq_idx,
            checkpoint_policy=checkpoint_policy,
        )
        if cfg.check_faults:
            _check_ref_faults(res, framework=fw, op_name="mamba2_ssd")
        return res

    # Subdivide chunk_size multiples (64, 128, 256) transparently into hw_chunk_size = 64
    hw_chunk_size = 64
    if fw == "mlx":
        mlx_mod = importlib.import_module("metal_ssm.mlx_backend")
        return mlx_mod.mlx_mamba2_ssd(
            x,
            dt,
            A,
            B,
            C,
            D,
            z,
            dt_bias=dt_bias,
            dt_softplus=dt_softplus,
            dt_limit=dt_limit,
            initial_state=initial_state,
            return_final_state=return_final_state,
            chunk_size=hw_chunk_size,
            cu_seqlens=cu_seqlens,
            seq_idx=seq_idx,
            checkpoint_policy=checkpoint_policy,
        )

    torch_mod = importlib.import_module("metal_ssm.torch_backend")
    return torch_mod.torch_mamba2_ssd(
        x,
        dt,
        A,
        B,
        C,
        D,
        z,
        dt_bias=dt_bias,
        dt_softplus=dt_softplus,
        dt_limit=dt_limit,
        initial_state=initial_state,
        return_final_state=return_final_state,
        chunk_size=hw_chunk_size,
        cu_seqlens=cu_seqlens,
        seq_idx=seq_idx,
        checkpoint_policy=checkpoint_policy,
    )


def mamba2_step(
    x: Any,
    dt: Any,
    A: Any,
    B: Any,
    C: Any,
    state: Any,
    D: Any | None = None,
    z: Any | None = None,
    *,
    dt_bias: Any | None = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = (0.0, math.inf),
) -> tuple[Any, Any]:
    """Single-step ``L = 1`` Mamba-2 recurrent decode update."""
    if x is None:
        raise UnsupportedConfigurationError(
            "mamba2_step requires valid tensor arguments.",
            op="mamba2_step",
            reason="none_input",
        )
    fw = _detect_framework(x, name="x")
    io_dt = _validate_io_tensor(x, name="x", framework=fw, op_name="mamba2_step")

    if int(x.ndim) == 3:
        batch, nheads, head_dim = (int(d) for d in x.shape)
    elif int(x.ndim) == 4 and int(x.shape[1]) == 1:
        batch, nheads, head_dim = int(x.shape[0]), int(x.shape[2]), int(x.shape[3])
    else:
        raise InvalidInputLayoutError(
            f"mamba2_step expects x of shape (B, H, P) or (B, 1, H, P), got {tuple(x.shape)}.",
            name="x",
            shape=tuple(int(d) for d in x.shape),
        )

    _validate_io_tensor(dt, name="dt", framework=fw, op_name="mamba2_step", expected_dtype=io_dt)
    dt_shape = tuple(int(d) for d in dt.shape)
    if dt_shape not in ((batch, nheads), (batch, 1, nheads)):
        raise InvalidInputLayoutError(
            f"dt must have shape ({batch}, {nheads}) or ({batch}, 1, {nheads}), got {dt_shape}.",
            name="dt",
            shape=dt_shape,
        )

    _validate_io_tensor(
        A,
        name="A",
        framework=fw,
        op_name="mamba2_step",
        expected_dtype=io_dt,
        allow_fp32_param=True,
    )
    if tuple(int(d) for d in A.shape) != (nheads,):
        raise InvalidInputLayoutError(
            f"A must have shape ({nheads},), got {tuple(A.shape)}.",
            name="A",
            shape=tuple(int(d) for d in A.shape),
        )

    _validate_io_tensor(B, name="B", framework=fw, op_name="mamba2_step", expected_dtype=io_dt)
    _validate_io_tensor(C, name="C", framework=fw, op_name="mamba2_step", expected_dtype=io_dt)
    if int(B.ndim) == 3:
        b_bsz, ngroups, d_state = (int(d) for d in B.shape)
    elif int(B.ndim) == 4 and int(B.shape[1]) == 1:
        b_bsz, ngroups, d_state = int(B.shape[0]), int(B.shape[2]), int(B.shape[3])
    else:
        raise InvalidInputLayoutError(
            f"B must have shape (B, G, N) or (B, 1, G, N), got {tuple(B.shape)}.",
            name="B",
            shape=tuple(int(d) for d in B.shape),
        )
    if b_bsz != batch or ngroups < 1 or nheads % ngroups != 0:
        raise InvalidInputLayoutError(
            f"Incompatible B shape {tuple(B.shape)} for batch={batch}, nheads={nheads}.",
            name="B",
            shape=tuple(int(d) for d in B.shape),
        )
    if tuple(int(d) for d in C.shape) != tuple(int(d) for d in B.shape):
        raise InvalidInputLayoutError(
            f"C shape {tuple(C.shape)} must match B shape {tuple(B.shape)}.",
            name="C",
            shape=tuple(int(d) for d in C.shape),
        )

    _validate_io_tensor(
        state, name="state", framework=fw, op_name="mamba2_step", expected_dtype=io_dt
    )
    if tuple(int(d) for d in state.shape) != (batch, nheads, head_dim, d_state):
        raise InvalidInputLayoutError(
            f"state must have shape ({batch}, {nheads}, {head_dim}, {d_state}), "
            f"got {tuple(state.shape)}.",
            name="state",
            shape=tuple(int(d) for d in state.shape),
        )

    if D is not None:
        _validate_io_tensor(
            D,
            name="D",
            framework=fw,
            op_name="mamba2_step",
            expected_dtype=io_dt,
            allow_fp32_param=True,
        )
        if tuple(int(d) for d in D.shape) not in ((nheads,), (nheads, head_dim)):
            raise InvalidInputLayoutError(
                f"D must have shape ({nheads},) or ({nheads}, {head_dim}), got {tuple(D.shape)}.",
                name="D",
                shape=tuple(int(d) for d in D.shape),
            )

    if z is not None:
        _validate_io_tensor(z, name="z", framework=fw, op_name="mamba2_step", expected_dtype=io_dt)
        if tuple(int(d) for d in z.shape) not in (
            (batch, nheads, head_dim),
            (batch, 1, nheads, head_dim),
        ):
            raise InvalidInputLayoutError(
                f"z shape {tuple(z.shape)} incompatible with x shape {tuple(x.shape)}.",
                name="z",
                shape=tuple(int(d) for d in z.shape),
            )

    if dt_bias is not None:
        _validate_io_tensor(
            dt_bias,
            name="dt_bias",
            framework=fw,
            op_name="mamba2_step",
            expected_dtype=io_dt,
            allow_fp32_param=True,
        )
        if tuple(int(d) for d in dt_bias.shape) != (nheads,):
            raise InvalidInputLayoutError(
                f"dt_bias must have shape ({nheads},), got {tuple(dt_bias.shape)}.",
                name="dt_bias",
                shape=tuple(int(d) for d in dt_bias.shape),
            )

    cfg = get_config()
    requested_tier, effective_tier = resolve_tier(fw, cfg)
    if is_op_disabled("mamba2_step", cfg):
        record_dispatch(
            op_name="mamba2_step",
            pass_kind="step",
            framework=fw,
            requested_tier=requested_tier,
            executed_tier=effective_tier,
            execution_path="reference",
            cache_hit=False,
        )
        res = ref_mamba2_step(
            x,
            dt,
            A,
            B,
            C,
            state,
            D,
            z,
            dt_bias=dt_bias,
            dt_softplus=dt_softplus,
            dt_limit=dt_limit,
        )
        if cfg.check_faults:
            _check_ref_faults(res, framework=fw, op_name="mamba2_step")
        return res

    if fw == "mlx":
        mlx_mod = importlib.import_module("metal_ssm.mlx_backend")
        out_m, next_m = mlx_mod.mlx_mamba2_step(
            x,
            dt,
            A,
            B,
            C,
            state,
            D,
            z,
            dt_bias=dt_bias,
            dt_softplus=dt_softplus,
            dt_limit=dt_limit,
        )
        return out_m, next_m

    torch_mod = importlib.import_module("metal_ssm.torch_backend")
    out_t, next_t = torch_mod.torch_mamba2_step(
        x,
        dt,
        A,
        B,
        C,
        state,
        D,
        z,
        dt_bias=dt_bias,
        dt_softplus=dt_softplus,
        dt_limit=dt_limit,
    )
    return out_t, next_t


_BLOCK_STEP_MAX_D_STATE = 1024  # 2 * N floats of threadgroup memory for the shared B / C
_BLOCK_STEP_MAX_STATE_ELEMS = 1 << 32  # the kernel indexes the state with 32-bit offsets
_block_step_backends: dict[str, Any] = {}


def _block_step_layout_error(
    name: str, t: Any, expected: str, op: str = "mamba2_block_step"
) -> InvalidInputLayoutError:
    return InvalidInputLayoutError(
        f"{op} expects {name} of shape {expected}, got {_shape(t)}.",
        name=name,
        shape=_shape(t),
    )


def mamba2_block_step(
    zxbcdt: Any,
    conv_state: Any,
    ssm_state: Any,
    conv_weight: Any,
    conv_bias: Any | None,
    A: Any,
    D: Any | None = None,
    *,
    dt_bias: Any | None = None,
    dt_softplus: bool = True,
    dt_limit: tuple[float, float] = (0.0, math.inf),
    conv_activation: ActivationMode = "silu",
    rmsnorm: bool = True,
    norm_weight: Any | None = None,
    norm_eps: float = 1e-5,
    norm_group_size: int | None = None,
    norm_before_gate: bool = False,
) -> tuple[Any, Any, Any]:
    """Fused ``L = 1`` Mamba-2 block decode step.

    Everything between ``in_proj`` and ``out_proj`` of a Mamba-2 block for one token behind
    one call: a single kernel does the causal-conv update over ``[x | B | C]``, the SSD state
    update, ``y = S @ C + D * x`` and the ``SiLU(z)`` gate; the group RMSNorm follows.

    Args:
        zxbcdt: ``(B, 2 * Dm + 2 * G * N + H)`` ``in_proj`` output laid out
            ``[z | x | B | C | dt]`` with ``Dm = H * P``.
        conv_state: ``(B, Dm + 2 * G * N, KW - 1)`` rolling conv window, ``KW`` in 2..4.
        ssm_state: ``(B, H, P, N)``.
        conv_weight: ``(Dm + 2 * G * N, KW)``; conv_bias: ``(Dm + 2 * G * N,)`` or ``None``.
        A: ``(H,)``; D: ``(H,)``, ``(H, P)`` or ``None``; dt_bias: ``(H,)`` or ``None``.
        rmsnorm: apply the gated RMSNorm (``norm_weight`` ``(Dm,)``, groups of
            ``norm_group_size`` channels, whole ``Dm`` by default). With ``rmsnorm=False``
            the result is ``y * SiLU(z)``.

    Returns:
        ``(y, next_conv_state, next_ssm_state)`` with ``y`` of shape ``(B, Dm)``.

    Decode only: no gradients flow through this op.
    """
    fw = _detect_framework(zxbcdt, name="zxbcdt")
    io_dt = zxbcdt.dtype

    if ssm_state is None or len(ssm_state.shape) != 4:
        raise _block_step_layout_error("ssm_state", ssm_state, "(B, H, P, N)")
    batch, nheads, head_dim, d_state = ssm_state.shape
    if conv_weight is None or len(conv_weight.shape) != 2:
        raise _block_step_layout_error("conv_weight", conv_weight, "(Dm + 2 * G * N, KW)")
    conv_ch, conv_width = conv_weight.shape
    d_inner = nheads * head_dim
    bc_width = conv_ch - d_inner
    if conv_width < 2 or conv_width > 4:
        raise UnsupportedConfigurationError(
            f"mamba2_block_step supports conv_width in 2..4, got {conv_width}.",
            op="mamba2_block_step",
            framework=fw,
            reason="unsupported_conv_width",
        )
    if d_state < 1 or bc_width < 2 * d_state or bc_width % (2 * d_state) != 0:
        raise _block_step_layout_error(
            "conv_weight", conv_weight, f"({d_inner} + 2 * G * {d_state}, KW)"
        )
    ngroups = bc_width // (2 * d_state)
    if nheads % ngroups != 0:
        raise _block_step_layout_error(
            "conv_weight",
            conv_weight,
            f"({d_inner} + 2 * G * {d_state}, KW) with {nheads} % G == 0",
        )
    if tuple(zxbcdt.shape) != (batch, d_inner + conv_ch + nheads):
        raise _block_step_layout_error("zxbcdt", zxbcdt, f"({batch}, {d_inner + conv_ch + nheads})")
    if conv_state is None or tuple(conv_state.shape) != (batch, conv_ch, conv_width - 1):
        raise _block_step_layout_error(
            "conv_state", conv_state, f"({batch}, {conv_ch}, {conv_width - 1})"
        )
    if A is None or tuple(A.shape) != (nheads,):
        raise _block_step_layout_error("A", A, f"({nheads},)")
    if conv_bias is not None and tuple(conv_bias.shape) != (conv_ch,):
        raise _block_step_layout_error("conv_bias", conv_bias, f"({conv_ch},)")
    if D is not None and tuple(D.shape) not in ((nheads,), (nheads, head_dim)):
        raise _block_step_layout_error("D", D, f"({nheads},) or ({nheads}, {head_dim})")
    if dt_bias is not None and tuple(dt_bias.shape) != (nheads,):
        raise _block_step_layout_error("dt_bias", dt_bias, f"({nheads},)")
    if norm_weight is not None and tuple(norm_weight.shape) != (d_inner,):
        raise _block_step_layout_error("norm_weight", norm_weight, f"({d_inner},)")
    if norm_group_size is not None and (norm_group_size < 1 or d_inner % norm_group_size != 0):
        raise InvalidInputLayoutError(
            f"norm_group_size ({norm_group_size}) must divide d_inner ({d_inner}).",
            name="norm_group_size",
        )
    if conv_activation not in ("none", "silu", "swish"):
        raise UnsupportedConfigurationError(
            f"Unsupported activation {conv_activation!r} for mamba2_block_step.",
            op="mamba2_block_step",
            framework=fw,
            reason="invalid_activation",
        )

    # Dtype equality also rejects tensors from the other framework. The slow validator runs
    # only to produce the error.
    if (
        conv_state.dtype != io_dt
        or ssm_state.dtype != io_dt
        or conv_weight.dtype != io_dt
        or (conv_bias is not None and conv_bias.dtype != io_dt)
    ):
        for name, t in (
            ("conv_state", conv_state),
            ("ssm_state", ssm_state),
            ("conv_weight", conv_weight),
            ("conv_bias", conv_bias),
        ):
            if t is not None:
                _validate_io_tensor(
                    t, name=name, framework=fw, op_name="mamba2_block_step", expected_dtype=io_dt
                )
    for name, t in (("A", A), ("D", D), ("dt_bias", dt_bias), ("norm_weight", norm_weight)):
        if t is not None and t.dtype != io_dt:
            _validate_io_tensor(
                t,
                name=name,
                framework=fw,
                op_name="mamba2_block_step",
                expected_dtype=io_dt,
                allow_fp32_param=True,
            )

    cfg = get_config()
    if (
        d_state > _BLOCK_STEP_MAX_D_STATE
        or batch * d_inner * d_state >= _BLOCK_STEP_MAX_STATE_ELEMS
        or (cfg.disabled_ops and is_op_disabled("mamba2_block_step", cfg))
    ):
        _validate_io_tensor(zxbcdt, name="zxbcdt", framework=fw, op_name="mamba2_block_step")
        requested_tier, effective_tier = resolve_tier(fw, cfg)
        record_dispatch(
            op_name="mamba2_block_step",
            pass_kind="block_step",
            framework=fw,
            requested_tier=requested_tier,
            executed_tier=effective_tier,
            execution_path="reference",
            cache_hit=False,
        )
        res = ref_mamba2_block_step(
            zxbcdt,
            conv_state,
            ssm_state,
            conv_weight,
            conv_bias,
            A,
            D,
            dt_bias=dt_bias,
            dt_softplus=dt_softplus,
            dt_limit=dt_limit,
            conv_activation=conv_activation,
            rmsnorm=rmsnorm,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
            norm_group_size=norm_group_size,
            norm_before_gate=norm_before_gate,
        )
        if cfg.check_faults:
            _check_ref_faults(res, framework=fw, op_name="mamba2_block_step")
        return res

    if fw == "mlx":
        backend = _block_step_backends.get("mlx")
        if backend is None:
            backend = importlib.import_module("metal_ssm.mlx_backend").mlx_mamba2_block_step
            _block_step_backends["mlx"] = backend
    else:
        backend = _block_step_backends.get("torch")
        if backend is None:
            backend = importlib.import_module("metal_ssm.torch_backend").torch_mamba2_block_step
            _block_step_backends["torch"] = backend
    y, next_conv, next_state = backend(
        zxbcdt,
        conv_state,
        ssm_state,
        conv_weight,
        conv_bias,
        A,
        D,
        dt_bias=dt_bias,
        dt_softplus=dt_softplus,
        dt_limit=dt_limit,
        conv_activation=conv_activation,
        rmsnorm=rmsnorm,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        norm_group_size=norm_group_size,
        norm_before_gate=norm_before_gate,
        cfg=cfg,
    )
    return y, next_conv, next_state


# =============================================================================
# 4. gated_deltanet & gated_deltanet_step
# =============================================================================


def gated_deltanet(
    q: Any,
    k: Any,
    v: Any,
    g: Any,
    beta: Any,
    *,
    scale: float | None = None,
    initial_state: Any | None = None,
    return_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    chunk_size: int = 64,
    cu_seqlens: Any | None = None,
    checkpoint_policy: CheckpointPolicy | None = None,
) -> Any:
    """Chunked Gated DeltaNet with fp32 WY Householder solve over 4D head-last inputs."""
    if q is None:
        raise UnsupportedConfigurationError(
            "gated_deltanet requires valid tensor arguments.",
            op="gated_deltanet",
            reason="none_input",
        )
    fw = _detect_framework(q, name="q")
    if chunk_size < 64 or chunk_size % 64 != 0:
        raise UnsupportedConfigurationError(
            f"gated_deltanet requires chunk_size multiple of 64 (>= 64), got {chunk_size}.",
            op="gated_deltanet",
            framework=fw,
            reason="invalid_chunk_size",
        )

    io_dt = _validate_io_tensor(q, name="q", framework=fw, op_name="gated_deltanet")
    if int(q.ndim) != 4:
        raise InvalidInputLayoutError(
            f"gated_deltanet expects 4D q of shape (B, L, H_k, K), got {tuple(q.shape)}.",
            name="q",
            shape=tuple(int(d) for d in q.shape),
        )
    batch, seq_len, h_k, k_dim = (int(d) for d in q.shape)
    if h_k < 1 or k_dim < 1:
        raise InvalidInputLayoutError(
            f"gated_deltanet requires H_k >= 1 and K >= 1, got {tuple(q.shape)}.",
            name="q",
            shape=tuple(int(d) for d in q.shape),
        )
    if k_dim > 512:
        raise UnsupportedConfigurationError(
            f"gated_deltanet supports head_k_dim <= 512 within 32 KB threadgroup SRAM, got K={k_dim}.",
            op="gated_deltanet",
            framework=fw,
            reason="k_dim_exceeds_sram_limit",
        )

    _validate_io_tensor(k, name="k", framework=fw, op_name="gated_deltanet", expected_dtype=io_dt)
    if tuple(int(d) for d in k.shape) != (batch, seq_len, h_k, k_dim):
        raise InvalidInputLayoutError(
            f"k shape {tuple(k.shape)} must match q shape {tuple(q.shape)}.",
            name="k",
            shape=tuple(int(d) for d in k.shape),
        )

    _validate_io_tensor(v, name="v", framework=fw, op_name="gated_deltanet", expected_dtype=io_dt)
    if int(v.ndim) != 4 or int(v.shape[0]) != batch or int(v.shape[1]) != seq_len:
        raise InvalidInputLayoutError(
            f"v must have shape ({batch}, {seq_len}, H_v, V), got {tuple(v.shape)}.",
            name="v",
            shape=tuple(int(d) for d in v.shape),
        )
    h_v, v_dim = int(v.shape[2]), int(v.shape[3])
    if h_v < 1 or v_dim < 1 or h_v % h_k != 0:
        raise InvalidInputLayoutError(
            f"H_v ({h_v}) must be divisible by H_k ({h_k}) and V ({v_dim}) >= 1.",
            name="v",
            shape=tuple(int(d) for d in v.shape),
        )

    _validate_io_tensor(
        g,
        name="g",
        framework=fw,
        op_name="gated_deltanet",
        expected_dtype=io_dt,
        allow_fp32_param=True,
    )
    if tuple(int(d) for d in g.shape) != (batch, seq_len, h_v):
        raise InvalidInputLayoutError(
            f"g must have shape ({batch}, {seq_len}, {h_v}), got {tuple(g.shape)}.",
            name="g",
            shape=tuple(int(d) for d in g.shape),
        )

    _validate_io_tensor(
        beta,
        name="beta",
        framework=fw,
        op_name="gated_deltanet",
        expected_dtype=io_dt,
        allow_fp32_param=True,
    )
    if tuple(int(d) for d in beta.shape) != (batch, seq_len, h_v):
        raise InvalidInputLayoutError(
            f"beta must have shape ({batch}, {seq_len}, {h_v}), got {tuple(beta.shape)}.",
            name="beta",
            shape=tuple(int(d) for d in beta.shape),
        )

    if cu_seqlens is not None:
        _validate_index_tensor(cu_seqlens, name="cu_seqlens", framework=fw)
        if int(cu_seqlens.ndim) != 1 or int(cu_seqlens.shape[0]) < 1:
            raise InvalidInputLayoutError(
                f"cu_seqlens must be 1D with length >= 1, got {tuple(cu_seqlens.shape)}.",
                name="cu_seqlens",
                shape=tuple(int(d) for d in cu_seqlens.shape),
            )
        if batch != 1:
            raise InvalidInputLayoutError(
                f"cu_seqlens requires batch == 1, got {batch}.",
                name="q",
                shape=tuple(int(d) for d in q.shape),
            )

    if initial_state is not None:
        _validate_io_tensor(
            initial_state,
            name="initial_state",
            framework=fw,
            op_name="gated_deltanet",
            expected_dtype=io_dt,
        )
        if int(initial_state.ndim) != 4 or tuple(int(d) for d in initial_state.shape[1:]) != (
            h_v,
            k_dim,
            v_dim,
        ):
            raise InvalidInputLayoutError(
                f"initial_state must have shape (B_or_N, {h_v}, {k_dim}, {v_dim}), "
                f"got {tuple(initial_state.shape)}.",
                name="initial_state",
                shape=tuple(int(d) for d in initial_state.shape),
            )
        expected_b = int(cu_seqlens.shape[0]) - 1 if cu_seqlens is not None else batch
        if int(initial_state.shape[0]) != expected_b:
            raise InvalidInputLayoutError(
                f"initial_state batch ({int(initial_state.shape[0])}) must match ({expected_b}).",
                name="initial_state",
                shape=tuple(int(d) for d in initial_state.shape),
            )

    cfg = get_config()
    requested_tier, effective_tier = resolve_tier(fw, cfg)
    if is_op_disabled("gated_deltanet", cfg):
        record_dispatch(
            op_name="gated_deltanet",
            pass_kind="fwd",
            framework=fw,
            requested_tier=requested_tier,
            executed_tier=effective_tier,
            execution_path="reference",
            cache_hit=False,
        )
        if cfg.check_faults:
            _validate_cu_seqlens_faults(cu_seqlens, seq_len, framework=fw, op_name="gated_deltanet")
        res = ref_gated_deltanet(
            q,
            k,
            v,
            g,
            beta,
            scale=scale,
            initial_state=initial_state,
            return_final_state=return_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            chunk_size=chunk_size,
            cu_seqlens=cu_seqlens,
            checkpoint_policy=checkpoint_policy,
        )
        if cfg.check_faults:
            _check_ref_faults(res, framework=fw, op_name="gated_deltanet")
        return res

    hw_chunk_size = 64
    if fw == "mlx":
        mlx_mod = importlib.import_module("metal_ssm.mlx_backend")
        return mlx_mod.mlx_gated_deltanet(
            q,
            k,
            v,
            g,
            beta,
            scale=scale,
            initial_state=initial_state,
            return_final_state=return_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            chunk_size=hw_chunk_size,
            cu_seqlens=cu_seqlens,
            checkpoint_policy=checkpoint_policy,
        )

    torch_mod = importlib.import_module("metal_ssm.torch_backend")
    return torch_mod.torch_gated_deltanet(
        q,
        k,
        v,
        g,
        beta,
        scale=scale,
        initial_state=initial_state,
        return_final_state=return_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        chunk_size=hw_chunk_size,
        cu_seqlens=cu_seqlens,
        checkpoint_policy=checkpoint_policy,
    )


def gated_deltanet_step(
    q: Any,
    k: Any,
    v: Any,
    g: Any,
    beta: Any,
    state: Any,
    *,
    scale: float | None = None,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[Any, Any]:
    """Single-step ``L = 1`` Gated DeltaNet recurrent decode update."""
    if q is None:
        raise UnsupportedConfigurationError(
            "gated_deltanet_step requires valid tensor arguments.",
            op="gated_deltanet_step",
            reason="none_input",
        )
    fw = _detect_framework(q, name="q")
    io_dt = _validate_io_tensor(q, name="q", framework=fw, op_name="gated_deltanet_step")
    if int(q.ndim) == 3:
        batch, h_k, k_dim = (int(d) for d in q.shape)
    elif int(q.ndim) == 4 and int(q.shape[1]) == 1:
        batch, h_k, k_dim = int(q.shape[0]), int(q.shape[2]), int(q.shape[3])
    else:
        raise InvalidInputLayoutError(
            f"gated_deltanet_step expects q of shape (B, H_k, K) or (B, 1, H_k, K), "
            f"got {tuple(q.shape)}.",
            name="q",
            shape=tuple(int(d) for d in q.shape),
        )

    _validate_io_tensor(
        k, name="k", framework=fw, op_name="gated_deltanet_step", expected_dtype=io_dt
    )
    if tuple(int(d) for d in k.shape) != tuple(int(d) for d in q.shape):
        raise InvalidInputLayoutError(
            f"k shape {tuple(k.shape)} must match q shape {tuple(q.shape)}.",
            name="k",
            shape=tuple(int(d) for d in k.shape),
        )

    _validate_io_tensor(
        v, name="v", framework=fw, op_name="gated_deltanet_step", expected_dtype=io_dt
    )
    if int(v.ndim) == 3:
        v_b, h_v, v_dim = (int(d) for d in v.shape)
    elif int(v.ndim) == 4 and int(v.shape[1]) == 1:
        v_b, h_v, v_dim = int(v.shape[0]), int(v.shape[2]), int(v.shape[3])
    else:
        raise InvalidInputLayoutError(
            f"v must have shape (B, H_v, V) or (B, 1, H_v, V), got {tuple(v.shape)}.",
            name="v",
            shape=tuple(int(d) for d in v.shape),
        )
    if v_b != batch or h_k < 1 or h_v < 1 or h_v % h_k != 0:
        raise InvalidInputLayoutError(
            f"Incompatible v shape {tuple(v.shape)} for batch={batch}, H_k={h_k}.",
            name="v",
            shape=tuple(int(d) for d in v.shape),
        )

    _validate_io_tensor(
        g,
        name="g",
        framework=fw,
        op_name="gated_deltanet_step",
        expected_dtype=io_dt,
        allow_fp32_param=True,
    )
    if tuple(int(d) for d in g.shape) not in ((batch, h_v), (batch, 1, h_v)):
        raise InvalidInputLayoutError(
            f"g must have shape ({batch}, {h_v}) or ({batch}, 1, {h_v}), got {tuple(g.shape)}.",
            name="g",
            shape=tuple(int(d) for d in g.shape),
        )

    _validate_io_tensor(
        beta,
        name="beta",
        framework=fw,
        op_name="gated_deltanet_step",
        expected_dtype=io_dt,
        allow_fp32_param=True,
    )
    if tuple(int(d) for d in beta.shape) not in ((batch, h_v), (batch, 1, h_v)):
        b_sh = tuple(beta.shape)
        raise InvalidInputLayoutError(
            f"beta must have shape ({batch}, {h_v}) or ({batch}, 1, {h_v}), got {b_sh}.",
            name="beta",
            shape=tuple(int(d) for d in beta.shape),
        )

    _validate_io_tensor(
        state,
        name="state",
        framework=fw,
        op_name="gated_deltanet_step",
        expected_dtype=io_dt,
    )
    if tuple(int(d) for d in state.shape) != (batch, h_v, k_dim, v_dim):
        raise InvalidInputLayoutError(
            f"state must have shape ({batch}, {h_v}, {k_dim}, {v_dim}), got {tuple(state.shape)}.",
            name="state",
            shape=tuple(int(d) for d in state.shape),
        )

    cfg = get_config()
    requested_tier, effective_tier = resolve_tier(fw, cfg)
    if is_op_disabled("gated_deltanet_step", cfg):
        record_dispatch(
            op_name="gated_deltanet_step",
            pass_kind="step",
            framework=fw,
            requested_tier=requested_tier,
            executed_tier=effective_tier,
            execution_path="reference",
            cache_hit=False,
        )
        res = ref_gated_deltanet_step(
            q,
            k,
            v,
            g,
            beta,
            state,
            scale=scale,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )
        if cfg.check_faults:
            _check_ref_faults(res, framework=fw, op_name="gated_deltanet_step")
        return res

    if fw == "mlx":
        mlx_mod = importlib.import_module("metal_ssm.mlx_backend")
        out_m, next_m = mlx_mod.mlx_gated_deltanet_step(
            q,
            k,
            v,
            g,
            beta,
            state,
            scale=scale,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )
        return out_m, next_m

    torch_mod = importlib.import_module("metal_ssm.torch_backend")
    out_t, next_t = torch_mod.torch_gated_deltanet_step(
        q,
        k,
        v,
        g,
        beta,
        state,
        scale=scale,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
    )
    return out_t, next_t


def _validate_quant_gemv_inputs(
    u_in: Any,
    qweight: Any,
    w_scales: Any,
    w_zeros: Any,
    *,
    min_out_rows: int,
    framework: Literal["torch", "mlx"],
    op_name: str,
) -> tuple[int, int]:
    if int(u_in.ndim) != 2:
        raise InvalidInputLayoutError(
            f"u_in must be 2D (B, d_in), got {tuple(u_in.shape)}.",
            name="u_in",
            shape=tuple(int(d) for d in u_in.shape),
        )
    batch, d_in = int(u_in.shape[0]), int(u_in.shape[1])
    if d_in < 64 or d_in % 64 != 0:
        raise UnsupportedConfigurationError(
            f"{op_name} requires d_in to be a positive multiple of 64, got {d_in}.",
            op=op_name,
            framework=framework,
            reason="invalid_quant_group_dim",
        )

    for name, t in (("qweight", qweight), ("w_scales", w_scales), ("w_zeros", w_zeros)):
        if _detect_framework(t, name=name) != framework:
            raise InvalidInputLayoutError(
                f"Framework mismatch for {name!r}: expected {framework!r}.",
                name=name,
            )
        if framework == "torch" and t.device.type != "mps":
            raise InvalidInputLayoutError(
                f"Tensor {name!r} must reside on 'mps' device, got {str(t.device)!r}.",
                name=name,
                device=str(t.device),
            )
        if int(t.ndim) != 2:
            raise InvalidInputLayoutError(
                f"{name!r} must be 2D, got {tuple(t.shape)}.",
                name=name,
                shape=tuple(int(d) for d in t.shape),
            )

    out_rows = int(qweight.shape[0])
    if out_rows < min_out_rows:
        raise InvalidInputLayoutError(
            f"qweight has {out_rows} rows, expected at least {min_out_rows}.",
            name="qweight",
            shape=tuple(int(d) for d in qweight.shape),
        )

    if framework == "torch":
        import torch

        elem_bytes = int(qweight.element_size())
        if qweight.dtype not in (torch.uint8, torch.int32, torch.uint32):
            raise UnsupportedConfigurationError(
                f"Unsupported qweight dtype {qweight.dtype} for {op_name}.",
                op=op_name,
                framework="torch",
                dtype=str(qweight.dtype),
                reason="unsupported_quant_dtype",
            )
    else:
        import mlx.core as mx

        if qweight.dtype == mx.uint8:
            elem_bytes = 1
        elif qweight.dtype in (mx.uint32, mx.int32):
            elem_bytes = 4
        else:
            raise UnsupportedConfigurationError(
                f"Unsupported qweight dtype {qweight.dtype} for {op_name}.",
                op=op_name,
                framework="mlx",
                dtype=str(qweight.dtype),
                reason="unsupported_quant_dtype",
            )

    packed_bytes = int(qweight.shape[1]) * elem_bytes
    if packed_bytes != d_in // 2:
        raise InvalidInputLayoutError(
            f"qweight packed row width ({packed_bytes} bytes) must equal d_in // 2 ({d_in // 2}).",
            name="qweight",
            shape=tuple(int(d) for d in qweight.shape),
        )

    groups_in = d_in // 64
    for name, t in (("w_scales", w_scales), ("w_zeros", w_zeros)):
        _validate_io_tensor(t, name=name, framework=framework, op_name=op_name)
        if tuple(int(d) for d in t.shape) != (out_rows, groups_in):
            raise InvalidInputLayoutError(
                f"{name!r} must have shape ({out_rows}, {groups_in}), got {tuple(t.shape)}.",
                name=name,
                shape=tuple(int(d) for d in t.shape),
            )

    return batch, d_in


def mamba2_quant_step(
    u_in: Any,
    qweight: Any,
    w_scales: Any,
    w_zeros: Any,
    A: Any,
    state: Any,
    *,
    dt: Any | None = None,
    B: Any | None = None,
    C: Any | None = None,
    D: Any | None = None,
    z: Any | None = None,
    dt_bias: Any | None = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = (0.0, math.inf),
    ngroups: int = 8,
) -> tuple[Any, Any]:
    """Stage 3 opt-in fused group-64 uint4_asym_g64 GEMV + Mamba-2 L=1 decode step."""
    if u_in is None:
        raise UnsupportedConfigurationError(
            "mamba2_quant_step requires valid tensor arguments.",
            op="mamba2_quant_step",
            reason="none_input",
        )
    fw = _detect_framework(u_in, name="u_in")
    io_dt = _validate_io_tensor(u_in, name="u_in", framework=fw, op_name="mamba2_quant_step")
    _validate_io_tensor(
        state,
        name="state",
        framework=fw,
        op_name="mamba2_quant_step",
        expected_dtype=io_dt,
    )
    if int(state.ndim) != 4:
        raise InvalidInputLayoutError(
            f"state must be 4D (B, H, P, N), got {tuple(state.shape)}.",
            name="state",
            shape=tuple(int(d) for d in state.shape),
        )
    st_b, nheads, head_dim, d_state = (int(d) for d in state.shape)
    if nheads < 1 or head_dim < 1 or d_state < 1:
        raise InvalidInputLayoutError(
            f"state dimensions (H, P, N) must be >= 1, got {tuple(state.shape)}.",
            name="state",
            shape=tuple(int(d) for d in state.shape),
        )
    if d_state > 512:
        raise UnsupportedConfigurationError(
            f"mamba2_quant_step supports d_state <= 512, got {d_state}.",
            op="mamba2_quant_step",
            framework=fw,
            reason="d_state_exceeds_sram_limit",
        )

    has_any_dbc = dt is not None or B is not None or C is not None
    has_all_dbc = dt is not None and B is not None and C is not None
    if has_any_dbc and not has_all_dbc:
        raise InvalidInputLayoutError(
            "dt, B, and C must either all be provided or all be omitted for fused projection.",
            name="dt",
        )

    if not has_all_dbc:
        if ngroups < 1 or nheads % ngroups != 0:
            raise InvalidInputLayoutError(
                f"nheads ({nheads}) must be divisible by ngroups ({ngroups}).",
                name="state",
                shape=tuple(int(d) for d in state.shape),
            )
        min_rows = nheads * head_dim + 2 * ngroups * d_state + nheads
    else:
        assert dt is not None and B is not None and C is not None
        _validate_io_tensor(
            dt, name="dt", framework=fw, op_name="mamba2_quant_step", expected_dtype=io_dt
        )
        _validate_io_tensor(
            B, name="B", framework=fw, op_name="mamba2_quant_step", expected_dtype=io_dt
        )
        _validate_io_tensor(
            C, name="C", framework=fw, op_name="mamba2_quant_step", expected_dtype=io_dt
        )
        if tuple(int(d) for d in dt.shape) != (st_b, nheads):
            raise InvalidInputLayoutError(
                f"dt must have shape ({st_b}, {nheads}), got {tuple(dt.shape)}.",
                name="dt",
                shape=tuple(int(d) for d in dt.shape),
            )
        if int(B.ndim) != 3 or int(B.shape[0]) != st_b or int(B.shape[2]) != d_state:
            raise InvalidInputLayoutError(
                f"B must have shape ({st_b}, G, {d_state}), got {tuple(B.shape)}.",
                name="B",
                shape=tuple(int(d) for d in B.shape),
            )
        ngroups = int(B.shape[1])
        if ngroups < 1 or nheads % ngroups != 0:
            raise InvalidInputLayoutError(
                f"nheads ({nheads}) must be divisible by ngroups ({ngroups}).",
                name="B",
                shape=tuple(int(d) for d in B.shape),
            )
        if tuple(int(d) for d in C.shape) != (st_b, ngroups, d_state):
            raise InvalidInputLayoutError(
                f"C must have shape ({st_b}, {ngroups}, {d_state}), got {tuple(C.shape)}.",
                name="C",
                shape=tuple(int(d) for d in C.shape),
            )
        min_rows = nheads * head_dim

    batch, _d_in = _validate_quant_gemv_inputs(
        u_in,
        qweight,
        w_scales,
        w_zeros,
        min_out_rows=min_rows,
        framework=fw,
        op_name="mamba2_quant_step",
    )
    if batch != st_b:
        raise InvalidInputLayoutError(
            f"u_in batch ({batch}) must match state batch ({st_b}).",
            name="u_in",
            shape=tuple(int(d) for d in u_in.shape),
        )

    _validate_io_tensor(
        A,
        name="A",
        framework=fw,
        op_name="mamba2_quant_step",
        expected_dtype=io_dt,
        allow_fp32_param=True,
    )
    if tuple(int(d) for d in A.shape) != (nheads,):
        raise InvalidInputLayoutError(
            f"A must have shape ({nheads},), got {tuple(A.shape)}.",
            name="A",
            shape=tuple(int(d) for d in A.shape),
        )

    if D is not None:
        _validate_io_tensor(
            D,
            name="D",
            framework=fw,
            op_name="mamba2_quant_step",
            expected_dtype=io_dt,
            allow_fp32_param=True,
        )
        if tuple(int(d) for d in D.shape) not in ((nheads,), (nheads, head_dim)):
            raise InvalidInputLayoutError(
                f"D must have shape ({nheads},) or ({nheads}, {head_dim}), got {tuple(D.shape)}.",
                name="D",
                shape=tuple(int(d) for d in D.shape),
            )

    if z is not None:
        _validate_io_tensor(
            z, name="z", framework=fw, op_name="mamba2_quant_step", expected_dtype=io_dt
        )
        if tuple(int(d) for d in z.shape) != (batch, nheads, head_dim):
            raise InvalidInputLayoutError(
                f"z must have shape ({batch}, {nheads}, {head_dim}), got {tuple(z.shape)}.",
                name="z",
                shape=tuple(int(d) for d in z.shape),
            )

    if dt_bias is not None:
        _validate_io_tensor(
            dt_bias,
            name="dt_bias",
            framework=fw,
            op_name="mamba2_quant_step",
            expected_dtype=io_dt,
            allow_fp32_param=True,
        )
        if tuple(int(d) for d in dt_bias.shape) != (nheads,):
            raise InvalidInputLayoutError(
                f"dt_bias must have shape ({nheads},), got {tuple(dt_bias.shape)}.",
                name="dt_bias",
                shape=tuple(int(d) for d in dt_bias.shape),
            )

    cfg = get_config()
    requested_tier, effective_tier = resolve_tier(fw, cfg)
    if is_op_disabled("mamba2_quant_step", cfg):
        record_dispatch(
            op_name="mamba2_quant_step",
            pass_kind="quant_step",
            framework=fw,
            requested_tier=requested_tier,
            executed_tier=effective_tier,
            execution_path="reference",
            cache_hit=False,
        )
        res = ref_mamba2_quant_step(
            u_in,
            qweight,
            w_scales,
            w_zeros,
            A,
            state,
            dt=dt,
            B=B,
            C=C,
            D=D,
            z=z,
            dt_bias=dt_bias,
            dt_softplus=dt_softplus,
            dt_limit=dt_limit,
            ngroups=ngroups,
        )
        if cfg.check_faults:
            _check_ref_faults(res, framework=fw, op_name="mamba2_quant_step")
        return res

    if fw == "mlx":
        mlx_mod = importlib.import_module("metal_ssm.mlx_backend")
        out_m, next_m = mlx_mod.mlx_mamba2_quant_step(
            u_in,
            qweight,
            w_scales,
            w_zeros,
            A,
            state,
            dt=dt,
            B=B,
            C=C,
            D=D,
            z=z,
            dt_bias=dt_bias,
            dt_softplus=dt_softplus,
            dt_limit=dt_limit,
            ngroups=ngroups,
        )
        return out_m, next_m

    torch_mod = importlib.import_module("metal_ssm.torch_backend")
    out_t, next_t = torch_mod.torch_mamba2_quant_step(
        u_in,
        qweight,
        w_scales,
        w_zeros,
        A,
        state,
        dt=dt,
        B=B,
        C=C,
        D=D,
        z=z,
        dt_bias=dt_bias,
        dt_softplus=dt_softplus,
        dt_limit=dt_limit,
        ngroups=ngroups,
    )
    return out_t, next_t


def gated_deltanet_block_step(
    qkv: Any,
    a: Any,
    b: Any,
    conv_state: Any,
    state: Any,
    conv_weight: Any,
    conv_bias: Any | None = None,
    gate: Any | None = None,
    *,
    A: Any | None = None,
    dt_bias: Any | None = None,
    beta_sigmoid: bool = True,
    beta_scale: float = 1.0,
    conv_activation: ActivationMode = "silu",
    scale: float | None = None,
    use_qk_l2norm_in_kernel: bool = True,
    rmsnorm: bool = True,
    norm_weight: Any | None = None,
    norm_eps: float = 1e-5,
) -> tuple[Any, Any, Any]:
    """Fused ``L = 1`` Gated DeltaNet block decode step.

    Everything between the input projections and ``o_proj`` of a Gated DeltaNet block for one
    token behind one call: a single kernel does the causal-conv update over ``[q | k | v]``,
    the decay and beta activations, the optional q / k L2 normalization and the delta-rule
    state update with its readout; the per-head gated RMSNorm follows.

    Args:
        qkv: ``(B, 2 * H_k * K + H_v * V)`` projections before the short convolution, laid
            out ``[q | k | v]``.
        a: ``(B, H_v)`` decay input. With ``A`` (``(H_v,)``, usually ``-exp(A_log)``) the log
            decay is ``A * softplus(a + dt_bias)``; without it ``a`` is the log decay itself.
        b: ``(B, H_v)`` beta input: ``beta = beta_scale * sigmoid(b)``, or
            ``beta_scale * b`` with ``beta_sigmoid=False``.
        conv_state: ``(B, 2 * H_k * K + H_v * V, KW - 1)`` rolling conv window, ``KW`` in 2..4.
        state: ``(B, H_v, K, V)``.
        conv_weight: ``(2 * H_k * K + H_v * V, KW)``; conv_bias: same channels or ``None``.
        gate: ``(B, H_v * V)`` or ``None``; the output is multiplied by ``SiLU(gate)``.
        rmsnorm: normalize every head's ``V`` outputs before the gate; ``norm_weight`` is
            ``(V,)`` (shared by all heads) or ``(H_v * V,)``.

    Returns:
        ``(out, next_conv_state, next_state)`` with ``out`` of shape ``(B, H_v * V)``.

    Decode only: no gradients flow through this op.
    """
    op = "gated_deltanet_block_step"
    fw = _detect_framework(qkv, name="qkv")
    io_dt = qkv.dtype

    if state is None or len(state.shape) != 4:
        raise _block_step_layout_error("state", state, "(B, H_v, K, V)", op)
    batch, h_v, k_dim, v_dim = state.shape
    if conv_weight is None or len(conv_weight.shape) != 2:
        raise _block_step_layout_error("conv_weight", conv_weight, "(C, KW)", op)
    conv_ch, conv_width = conv_weight.shape
    val_dim = h_v * v_dim
    qk_width = conv_ch - val_dim
    if conv_width < 2 or conv_width > 4:
        raise UnsupportedConfigurationError(
            f"{op} supports conv_width in 2..4, got {conv_width}.",
            op=op,
            framework=fw,
            reason="unsupported_conv_width",
        )
    if k_dim < 1 or v_dim < 1 or qk_width < 2 * k_dim or qk_width % (2 * k_dim) != 0:
        raise _block_step_layout_error(
            "conv_weight", conv_weight, f"(2 * H_k * {k_dim} + {val_dim}, KW)", op
        )
    h_k = qk_width // (2 * k_dim)
    if h_v % h_k != 0:
        raise _block_step_layout_error(
            "conv_weight",
            conv_weight,
            f"(2 * H_k * {k_dim} + {val_dim}, KW) with {h_v} % H_k == 0",
            op,
        )
    if tuple(qkv.shape) != (batch, conv_ch):
        raise _block_step_layout_error("qkv", qkv, f"({batch}, {conv_ch})", op)
    if conv_state is None or tuple(conv_state.shape) != (batch, conv_ch, conv_width - 1):
        raise _block_step_layout_error(
            "conv_state", conv_state, f"({batch}, {conv_ch}, {conv_width - 1})", op
        )
    if a is None or tuple(a.shape) != (batch, h_v):
        raise _block_step_layout_error("a", a, f"({batch}, {h_v})", op)
    if b is None or tuple(b.shape) != (batch, h_v):
        raise _block_step_layout_error("b", b, f"({batch}, {h_v})", op)
    if conv_bias is not None and tuple(conv_bias.shape) != (conv_ch,):
        raise _block_step_layout_error("conv_bias", conv_bias, f"({conv_ch},)", op)
    if gate is not None and tuple(gate.shape) != (batch, val_dim):
        raise _block_step_layout_error("gate", gate, f"({batch}, {val_dim})", op)
    if A is not None and tuple(A.shape) != (h_v,):
        raise _block_step_layout_error("A", A, f"({h_v},)", op)
    if dt_bias is not None:
        if A is None:
            raise InvalidInputLayoutError(f"{op}: dt_bias requires A.", name="dt_bias")
        if tuple(dt_bias.shape) != (h_v,):
            raise _block_step_layout_error("dt_bias", dt_bias, f"({h_v},)", op)
    if norm_weight is not None and tuple(norm_weight.shape) not in ((v_dim,), (val_dim,)):
        raise _block_step_layout_error(
            "norm_weight", norm_weight, f"({v_dim},) or ({val_dim},)", op
        )
    if conv_activation not in ("none", "silu", "swish"):
        raise UnsupportedConfigurationError(
            f"Unsupported activation {conv_activation!r} for {op}.",
            op=op,
            framework=fw,
            reason="invalid_activation",
        )

    # Dtype equality also rejects tensors from the other framework. The slow validator runs
    # only to produce the error.
    if (
        conv_state.dtype != io_dt
        or state.dtype != io_dt
        or conv_weight.dtype != io_dt
        or (conv_bias is not None and conv_bias.dtype != io_dt)
        or (gate is not None and gate.dtype != io_dt)
    ):
        for name, t in (
            ("conv_state", conv_state),
            ("state", state),
            ("conv_weight", conv_weight),
            ("conv_bias", conv_bias),
            ("gate", gate),
        ):
            if t is not None:
                _validate_io_tensor(t, name=name, framework=fw, op_name=op, expected_dtype=io_dt)
    for name, t in (
        ("a", a),
        ("b", b),
        ("A", A),
        ("dt_bias", dt_bias),
        ("norm_weight", norm_weight),
    ):
        if t is not None and t.dtype != io_dt:
            _validate_io_tensor(
                t,
                name=name,
                framework=fw,
                op_name=op,
                expected_dtype=io_dt,
                allow_fp32_param=True,
            )

    cfg = get_config()
    kwargs: dict[str, Any] = {
        "A": A,
        "dt_bias": dt_bias,
        "beta_sigmoid": beta_sigmoid,
        "beta_scale": beta_scale,
        "conv_activation": conv_activation,
        "scale": scale,
        "use_qk_l2norm_in_kernel": use_qk_l2norm_in_kernel,
        "rmsnorm": rmsnorm,
        "norm_weight": norm_weight,
        "norm_eps": norm_eps,
    }
    if (
        k_dim > _BLOCK_STEP_MAX_D_STATE
        or batch * val_dim * k_dim >= _BLOCK_STEP_MAX_STATE_ELEMS
        or (cfg.disabled_ops and is_op_disabled(op, cfg))
    ):
        _validate_io_tensor(qkv, name="qkv", framework=fw, op_name=op)
        requested_tier, effective_tier = resolve_tier(fw, cfg)
        record_dispatch(
            op_name=op,
            pass_kind="block_step",
            framework=fw,
            requested_tier=requested_tier,
            executed_tier=effective_tier,
            execution_path="reference",
            cache_hit=False,
        )
        res = ref_gated_deltanet_block_step(
            qkv, a, b, conv_state, state, conv_weight, conv_bias, gate, **kwargs
        )
        if cfg.check_faults:
            _check_ref_faults(res, framework=fw, op_name=op)
        return res

    key = f"gdn_{fw}"
    backend = _block_step_backends.get(key)
    if backend is None:
        mod = importlib.import_module(f"metal_ssm.{fw}_backend")
        backend = getattr(mod, f"{fw}_gated_deltanet_block_step")
        _block_step_backends[key] = backend
    out, next_conv, next_state = backend(
        qkv, a, b, conv_state, state, conv_weight, conv_bias, gate, cfg=cfg, **kwargs
    )
    return out, next_conv, next_state


def _check_step_shapes(op: str, specs: tuple[tuple[str, Any, tuple[int, ...]], ...]) -> None:
    for name, t, want in specs:
        if t is None or tuple(t.shape) != want:
            raise _block_step_layout_error(name, t, str(want), op)


def _step_on_reference(op: str, fw: str, pass_kind: str, cfg: Any) -> bool:
    """Whether ``op`` takes the reference path; records the dispatch if so."""
    if not is_op_disabled(op, cfg):
        return False
    requested_tier, effective_tier = resolve_tier(fw, cfg)
    record_dispatch(
        op_name=op,
        pass_kind=pass_kind,
        framework=fw,
        requested_tier=requested_tier,
        executed_tier=effective_tier,
        execution_path="reference",
        cache_hit=False,
    )
    return True


def kimi_delta_attention(
    q: Any,
    k: Any,
    v: Any,
    g: Any,
    beta: Any,
    *,
    scale: float | None = None,
    initial_state: Any | None = None,
    return_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
) -> Any:
    """Kimi Delta Attention: Gated DeltaNet with one decay per key channel.

    ``S_t = diag(exp(g_t)) S_{t-1} + beta_t k_t (v_t - S'^T k_t)^T`` with ``S'`` the decayed
    state, read out as ``S_t^T (scale * q_t)``.

    Args:
        q, k: ``(B, L, H, K)``; v: ``(B, L, H, V)``.
        g: ``(B, L, H, K)`` log decay, ``<= 0``.
        beta: ``(B, L, H)``.
        scale: factor on ``q``, ``K ** -0.5`` by default.
        initial_state: ``(B, H, K, V)`` or ``None`` for zeros.

    Returns the output ``(B, L, H, V)`` in the dtype of ``v``; with ``return_final_state``
    also the state, in fp32.  All arguments may differ in dtype: the op computes in fp32.

    Disabling the op (``disabled_ops``) takes the reference recurrence, which is
    differentiable but walks the tokens one at a time.
    """
    op = "kimi_delta_attention"
    fw = _detect_framework(q, name="q")
    if len(q.shape) != 4 or v is None or len(v.shape) != 4:
        raise _block_step_layout_error("q", q, "(B, L, H, K) with v of shape (B, L, H, V)", op)
    batch, seq_len, heads, k_dim = (int(d) for d in q.shape)
    v_dim = int(v.shape[3])
    _check_step_shapes(
        op,
        (
            ("k", k, (batch, seq_len, heads, k_dim)),
            ("v", v, (batch, seq_len, heads, v_dim)),
            ("g", g, (batch, seq_len, heads, k_dim)),
            ("beta", beta, (batch, seq_len, heads)),
        ),
    )
    if initial_state is not None:
        _check_step_shapes(op, (("initial_state", initial_state, (batch, heads, k_dim, v_dim)),))
    for name, t in (("q", q), ("k", k), ("v", v), ("g", g), ("beta", beta)):
        _validate_io_tensor(t, name=name, framework=fw, op_name=op)

    cfg = get_config()
    kwargs: dict[str, Any] = {
        "scale": scale,
        "initial_state": initial_state,
        "return_final_state": return_final_state,
        "use_qk_l2norm_in_kernel": use_qk_l2norm_in_kernel,
    }
    if _step_on_reference(op, fw, "fwd", cfg):
        res = ref_kimi_delta_attention(q, k, v, g, beta, **kwargs)
        if cfg.check_faults:
            _check_ref_faults(res, framework=fw, op_name=op)
        return res
    backend = importlib.import_module(f"metal_ssm.{fw}_backend")
    return getattr(backend, f"{fw}_{op}")(q, k, v, g, beta, cfg=cfg, **kwargs)


def kimi_delta_attention_block_step(
    qkv: Any,
    f: Any,
    b: Any,
    conv_state: Any,
    state: Any,
    conv_weight: Any,
    conv_bias: Any | None = None,
    gate: Any | None = None,
    *,
    decay_rate: Any | None = None,
    dt_bias: Any | None = None,
    decay_lower_bound: float | None = None,
    beta_sigmoid: bool = True,
    conv_activation: ActivationMode = "silu",
    scale: float | None = None,
    use_qk_l2norm_in_kernel: bool = True,
    norm_weight: Any | None = None,
    norm_eps: float = 1e-5,
) -> tuple[Any, Any, Any]:
    """Fused ``L = 1`` Kimi Delta Attention block decode step.

    Everything between the input projections and ``o_proj`` for one token: the causal-conv
    update over ``[q | k | v]``, the decay and beta activations, the delta-rule state update
    with its readout, the per-head RMSNorm and the sigmoid output gate.

    Args:
        qkv: ``(B, 2 * H * K + H * V)`` projections before the short convolution.
        f: ``(B, H * K)`` decay input.  Without ``decay_rate`` it is the log decay itself.
            With ``decay_rate`` (``(H,)``, ``exp(A_log)``) and ``x = f + dt_bias`` the log
            decay is ``-decay_rate * softplus(x)`` (Kimi Linear), or
            ``decay_lower_bound * sigmoid(decay_rate * x)`` with a bound (GLM-5-Next).
        b: ``(B, H)`` beta input, through a sigmoid unless ``beta_sigmoid=False``.
        conv_state: ``(B, 2 * H * K + H * V, KW - 1)``, ``KW`` in 2..4.
        state: ``(B, H, K, V)`` in fp32, whatever the dtype of the other tensors.
        conv_weight: ``(2 * H * K + H * V, KW)``; dt_bias: ``(H * K,)``;
        norm_weight: ``(V,)``.
        gate: ``(B, H * V)`` or ``None``; the output is multiplied by ``sigmoid(gate)``.

    Returns:
        ``(out, next_conv_state, next_state)`` with ``out`` of shape ``(B, H * V)``.

    Decode only: no gradients flow through this op.
    """
    op = "kimi_delta_attention_block_step"
    fw = _detect_framework(qkv, name="qkv")
    if state is None or len(state.shape) != 4:
        raise _block_step_layout_error("state", state, "(B, H, K, V)", op)
    if conv_weight is None or len(conv_weight.shape) != 2:
        raise _block_step_layout_error("conv_weight", conv_weight, "(C, KW)", op)
    batch, heads, k_dim, v_dim = (int(d) for d in state.shape)
    conv_ch, conv_width = 2 * heads * k_dim + heads * v_dim, int(conv_weight.shape[1])
    if not 2 <= conv_width <= 4:
        raise UnsupportedConfigurationError(
            f"{op} supports conv_width in 2..4, got {conv_width}.",
            op=op,
            framework=fw,
            reason="unsupported_conv_width",
        )
    if conv_activation not in ("none", "silu", "swish"):
        raise UnsupportedConfigurationError(
            f"Unsupported activation {conv_activation!r} for {op}.",
            op=op,
            framework=fw,
            reason="invalid_activation",
        )
    if decay_rate is None and (dt_bias is not None or decay_lower_bound is not None):
        raise InvalidInputLayoutError(
            f"{op}: dt_bias and decay_lower_bound require decay_rate.", name="decay_rate"
        )
    _check_step_shapes(
        op,
        (
            ("qkv", qkv, (batch, conv_ch)),
            ("f", f, (batch, heads * k_dim)),
            ("b", b, (batch, heads)),
            ("conv_state", conv_state, (batch, conv_ch, conv_width - 1)),
            ("conv_weight", conv_weight, (conv_ch, conv_width)),
        ),
    )
    optional = (
        ("conv_bias", conv_bias, (conv_ch,)),
        ("gate", gate, (batch, heads * v_dim)),
        ("decay_rate", decay_rate, (heads,)),
        ("dt_bias", dt_bias, (heads * k_dim,)),
        ("norm_weight", norm_weight, (v_dim,)),
    )
    _check_step_shapes(op, tuple(spec for spec in optional if spec[1] is not None))
    io_dt = qkv.dtype
    _validate_io_tensor(qkv, name="qkv", framework=fw, op_name=op)
    for name, t, fp32_ok in (
        ("conv_state", conv_state, False),
        ("conv_weight", conv_weight, False),
        ("conv_bias", conv_bias, False),
        ("f", f, True),
        ("b", b, True),
        ("gate", gate, True),
        ("decay_rate", decay_rate, True),
        ("dt_bias", dt_bias, True),
        ("norm_weight", norm_weight, True),
    ):
        if t is not None and t.dtype != io_dt:
            _validate_io_tensor(
                t,
                name=name,
                framework=fw,
                op_name=op,
                expected_dtype=io_dt,
                allow_fp32_param=fp32_ok,
            )

    cfg = get_config()
    kwargs: dict[str, Any] = {
        "decay_rate": decay_rate,
        "dt_bias": dt_bias,
        "decay_lower_bound": decay_lower_bound,
        "beta_sigmoid": beta_sigmoid,
        "conv_activation": conv_activation,
        "scale": scale,
        "use_qk_l2norm_in_kernel": use_qk_l2norm_in_kernel,
        "norm_weight": norm_weight,
        "norm_eps": norm_eps,
    }
    args = (qkv, f, b, conv_state, state, conv_weight, conv_bias, gate)
    if (
        k_dim > _BLOCK_STEP_MAX_D_STATE
        or batch * heads * v_dim * k_dim >= _BLOCK_STEP_MAX_STATE_ELEMS
    ):
        cfg = dataclasses.replace(cfg, disabled_ops=cfg.disabled_ops | {op})
    if _step_on_reference(op, fw, "block_step", cfg):
        res = ref_kimi_delta_attention_block_step(*args, **kwargs)
        if cfg.check_faults:
            _check_ref_faults(res, framework=fw, op_name=op)
        return res
    backend = importlib.import_module(f"metal_ssm.{fw}_backend")
    out, next_conv, next_state = getattr(backend, f"{fw}_{op}")(*args, cfg=cfg, **kwargs)
    return out, next_conv, next_state


def gated_deltanet_quant_step(
    u_in: Any,
    qweight: Any,
    w_scales: Any,
    w_zeros: Any,
    q: Any,
    k: Any,
    g: Any,
    beta: Any,
    state: Any,
    *,
    scale: float | None = None,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[Any, Any]:
    """Stage 3 opt-in fused group-64 uint4_asym_g64 GEMV (u_in -> v) + Gated DeltaNet L=1 step."""
    if u_in is None:
        raise UnsupportedConfigurationError(
            "gated_deltanet_quant_step requires valid tensor arguments.",
            op="gated_deltanet_quant_step",
            reason="none_input",
        )
    fw = _detect_framework(u_in, name="u_in")
    io_dt = _validate_io_tensor(
        u_in, name="u_in", framework=fw, op_name="gated_deltanet_quant_step"
    )
    _validate_io_tensor(
        state,
        name="state",
        framework=fw,
        op_name="gated_deltanet_quant_step",
        expected_dtype=io_dt,
    )
    if int(state.ndim) != 4:
        raise InvalidInputLayoutError(
            f"state must be 4D (B, H_v, K, V), got {tuple(state.shape)}.",
            name="state",
            shape=tuple(int(d) for d in state.shape),
        )
    st_b, h_v, k_dim, v_dim = (int(d) for d in state.shape)
    if h_v < 1 or k_dim < 1 or v_dim < 1:
        raise InvalidInputLayoutError(
            f"state dimensions (H_v, K, V) must be >= 1, got {tuple(state.shape)}.",
            name="state",
            shape=tuple(int(d) for d in state.shape),
        )

    batch, _d_in = _validate_quant_gemv_inputs(
        u_in,
        qweight,
        w_scales,
        w_zeros,
        min_out_rows=h_v * v_dim,
        framework=fw,
        op_name="gated_deltanet_quant_step",
    )
    if batch != st_b:
        raise InvalidInputLayoutError(
            f"u_in batch ({batch}) must match state batch ({st_b}).",
            name="u_in",
            shape=tuple(int(d) for d in u_in.shape),
        )

    _validate_io_tensor(
        q, name="q", framework=fw, op_name="gated_deltanet_quant_step", expected_dtype=io_dt
    )
    _validate_io_tensor(
        k, name="k", framework=fw, op_name="gated_deltanet_quant_step", expected_dtype=io_dt
    )
    if int(q.ndim) != 3 or int(q.shape[0]) != batch or int(q.shape[2]) != k_dim:
        raise InvalidInputLayoutError(
            f"q must have shape ({batch}, H_k, {k_dim}), got {tuple(q.shape)}.",
            name="q",
            shape=tuple(int(d) for d in q.shape),
        )
    h_k = int(q.shape[1])
    if h_k < 1 or h_v % h_k != 0:
        raise InvalidInputLayoutError(
            f"H_v ({h_v}) must be divisible by H_k ({h_k}).",
            name="q",
            shape=tuple(int(d) for d in q.shape),
        )
    if tuple(int(d) for d in k.shape) != (batch, h_k, k_dim):
        raise InvalidInputLayoutError(
            f"k must have shape ({batch}, {h_k}, {k_dim}), got {tuple(k.shape)}.",
            name="k",
            shape=tuple(int(d) for d in k.shape),
        )

    _validate_io_tensor(
        g,
        name="g",
        framework=fw,
        op_name="gated_deltanet_quant_step",
        expected_dtype=io_dt,
        allow_fp32_param=True,
    )
    _validate_io_tensor(
        beta,
        name="beta",
        framework=fw,
        op_name="gated_deltanet_quant_step",
        expected_dtype=io_dt,
        allow_fp32_param=True,
    )
    if tuple(int(d) for d in g.shape) != (batch, h_v):
        raise InvalidInputLayoutError(
            f"g must have shape ({batch}, {h_v}), got {tuple(g.shape)}.",
            name="g",
            shape=tuple(int(d) for d in g.shape),
        )
    if tuple(int(d) for d in beta.shape) != (batch, h_v):
        raise InvalidInputLayoutError(
            f"beta must have shape ({batch}, {h_v}), got {tuple(beta.shape)}.",
            name="beta",
            shape=tuple(int(d) for d in beta.shape),
        )

    cfg = get_config()
    requested_tier, effective_tier = resolve_tier(fw, cfg)
    if is_op_disabled("gated_deltanet_quant_step", cfg):
        record_dispatch(
            op_name="gated_deltanet_quant_step",
            pass_kind="quant_step",
            framework=fw,
            requested_tier=requested_tier,
            executed_tier=effective_tier,
            execution_path="reference",
            cache_hit=False,
        )
        res = ref_gated_deltanet_quant_step(
            u_in,
            qweight,
            w_scales,
            w_zeros,
            q,
            k,
            g,
            beta,
            state,
            scale=scale,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )
        if cfg.check_faults:
            _check_ref_faults(res, framework=fw, op_name="gated_deltanet_quant_step")
        return res

    if fw == "mlx":
        mlx_mod = importlib.import_module("metal_ssm.mlx_backend")
        out_m, next_m = mlx_mod.mlx_gated_deltanet_quant_step(
            u_in,
            qweight,
            w_scales,
            w_zeros,
            q,
            k,
            g,
            beta,
            state,
            scale=scale,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )
        return out_m, next_m

    torch_mod = importlib.import_module("metal_ssm.torch_backend")
    out_t, next_t = torch_mod.torch_gated_deltanet_quant_step(
        u_in,
        qweight,
        w_scales,
        w_zeros,
        q,
        k,
        g,
        beta,
        state,
        scale=scale,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
    )
    return out_t, next_t


# =============================================================================
# RWKV-7 generalized delta rule
# =============================================================================

_RWKV7_HEAD_DIMS = (32, 64, 128)


def rwkv7(
    r: Any,
    w: Any,
    k: Any,
    v: Any,
    a: Any,
    b: Any,
    *,
    scale: float = 1.0,
    initial_state: Any | None = None,
    return_final_state: bool = False,
    cu_seqlens: Any | None = None,
) -> Any:
    """RWKV-7 generalized delta-rule recurrence over 4D head-last inputs.

    Per head, with an fp32 state ``S`` of shape ``(K, V)``::

        S_t = diag(exp(w_t)) S_{t-1} + b_t (a_t^T S_{t-1}) + k_t v_t^T
        y_t = scale * r_t^T S_t

    ``r, w, k, a, b`` are ``(B, T, H, K)`` and ``v`` is ``(B, T, H, V)``, all of
    one dtype; ``w`` is the log decay (``<= 0``).  In the RWKV-7 model ``a = -kk``
    and ``b = kk * a_lr`` (the FLA ``chunk_rwkv7`` convention).
    ``initial_state`` is ``(B or N, H, K, V)`` in any float dtype; the returned
    final state is fp32.  ``cu_seqlens`` packs ``N`` sequences into ``B == 1``.
    """
    if r is None:
        raise UnsupportedConfigurationError(
            "rwkv7 requires valid tensor arguments.", op="rwkv7", reason="none_input"
        )
    fw = _detect_framework(r, name="r")
    io_dt = _validate_io_tensor(r, name="r", framework=fw, op_name="rwkv7")
    if int(r.ndim) != 4:
        raise InvalidInputLayoutError(
            f"rwkv7 expects 4D r of shape (B, T, H, K), got {tuple(r.shape)}.",
            name="r",
            shape=tuple(int(d) for d in r.shape),
        )
    batch, seq_len, heads, k_dim = (int(d) for d in r.shape)
    if heads < 1 or k_dim < 1:
        raise InvalidInputLayoutError(
            f"rwkv7 requires H >= 1 and K >= 1, got {tuple(r.shape)}.",
            name="r",
            shape=tuple(int(d) for d in r.shape),
        )
    for name, t in (("w", w), ("k", k), ("a", a), ("b", b)):
        _validate_io_tensor(t, name=name, framework=fw, op_name="rwkv7", expected_dtype=io_dt)
        if tuple(int(d) for d in t.shape) != (batch, seq_len, heads, k_dim):
            raise InvalidInputLayoutError(
                f"{name} shape {tuple(t.shape)} must match r shape {tuple(r.shape)}.",
                name=name,
                shape=tuple(int(d) for d in t.shape),
            )
    _validate_io_tensor(v, name="v", framework=fw, op_name="rwkv7", expected_dtype=io_dt)
    if int(v.ndim) != 4 or tuple(int(d) for d in v.shape[:3]) != (batch, seq_len, heads):
        raise InvalidInputLayoutError(
            f"v must have shape ({batch}, {seq_len}, {heads}, V), got {tuple(v.shape)}.",
            name="v",
            shape=tuple(int(d) for d in v.shape),
        )
    v_dim = int(v.shape[3])
    if v_dim < 1:
        raise InvalidInputLayoutError(
            f"rwkv7 requires V >= 1, got {tuple(v.shape)}.",
            name="v",
            shape=tuple(int(d) for d in v.shape),
        )

    if cu_seqlens is not None:
        _validate_index_tensor(cu_seqlens, name="cu_seqlens", framework=fw)
        if int(cu_seqlens.ndim) != 1 or int(cu_seqlens.shape[0]) < 1:
            raise InvalidInputLayoutError(
                f"cu_seqlens must be 1D with length >= 1, got {tuple(cu_seqlens.shape)}.",
                name="cu_seqlens",
                shape=tuple(int(d) for d in cu_seqlens.shape),
            )
        if batch != 1:
            raise InvalidInputLayoutError(
                f"cu_seqlens requires batch == 1, got {batch}.",
                name="r",
                shape=tuple(int(d) for d in r.shape),
            )
    num_states = int(cu_seqlens.shape[0]) - 1 if cu_seqlens is not None else batch

    if initial_state is not None:
        _validate_io_tensor(
            initial_state,
            name="initial_state",
            framework=fw,
            op_name="rwkv7",
            expected_dtype=io_dt,
            allow_fp32_param=True,
        )
        if tuple(int(d) for d in initial_state.shape) != (num_states, heads, k_dim, v_dim):
            raise InvalidInputLayoutError(
                f"initial_state must have shape ({num_states}, {heads}, {k_dim}, {v_dim}), "
                f"got {tuple(initial_state.shape)}.",
                name="initial_state",
                shape=tuple(int(d) for d in initial_state.shape),
            )

    cfg = get_config()
    if cfg.check_faults:
        _validate_cu_seqlens_faults(cu_seqlens, seq_len, framework=fw, op_name="rwkv7")
    requested_tier, effective_tier = resolve_tier(fw, cfg)
    if is_op_disabled("rwkv7", cfg) or k_dim not in _RWKV7_HEAD_DIMS:
        record_dispatch(
            op_name="rwkv7",
            pass_kind="fwd",
            framework=fw,
            requested_tier=requested_tier,
            executed_tier=effective_tier,
            execution_path="reference",
            cache_hit=False,
        )
        res = ref_rwkv7(
            r,
            w,
            k,
            v,
            a,
            b,
            scale=scale,
            initial_state=initial_state,
            return_final_state=return_final_state,
            cu_seqlens=cu_seqlens,
        )
        if cfg.check_faults:
            _check_ref_faults(res, framework=fw, op_name="rwkv7")
        return res

    backend = importlib.import_module(
        "metal_ssm.mlx_backend" if fw == "mlx" else "metal_ssm.torch_backend"
    )
    impl = backend.mlx_rwkv7 if fw == "mlx" else backend.torch_rwkv7
    return impl(
        r,
        w,
        k,
        v,
        a,
        b,
        scale=float(scale),
        initial_state=initial_state,
        return_final_state=return_final_state,
        cu_seqlens=cu_seqlens,
    )


_RWKV7_BLOCK_STEP_MAX_V = 1024  # 2 * V floats of threadgroup memory for the head's y and v


def rwkv7_block_step(
    r: Any,
    w: Any,
    k: Any,
    v: Any,
    a: Any,
    state: Any,
    k_k: Any,
    k_a: Any,
    r_k: Any,
    gate: Any | None = None,
    *,
    v_first: Any | None = None,
    v_gate: Any | None = None,
    w_scale: float = RWKV7_W_SCALE,
    groupnorm: bool = True,
    norm_weight: Any | None = None,
    norm_bias: Any | None = None,
    norm_eps: float = 1e-5,
) -> tuple[Any, Any]:
    """Fused ``T = 1`` RWKV-7 time-mixing decode step.

    Everything between the projections and ``o_proj`` of an RWKV-7 attention block for one
    token in one kernel: the decay and learning-rate sigmoids, the value mix with the first
    layer's value, the key normalization and correction, the generalized delta-rule state
    update with its readout, the per-head GroupNorm, the output correction and the gate::

        w   = w_scale * sigmoid(w)             a = sigmoid(a)
        v   = v + (v_first - v) * sigmoid(v_gate)
        kk  = normalize(k * k_k)               k = k * (1 + (a - 1) * k_a)
        S   = diag(exp(w)) S - (kk * a) (kk^T S) + k v^T
        out = (GroupNorm(r^T S) + sum(r * k * r_k) * v) * gate

    Args:
        r, k: ``(B, H * K)`` receptance and key projections.
        w, a: ``(B, H * K)`` decay and learning-rate LoRA outputs, before their sigmoids.
        v: ``(B, H * V)`` value projection.
        state: ``(B, H, K, V)``, ``K`` in {32, 64, 128}; fp32 is passed through as is.
        k_k, k_a: ``(H * K,)``; r_k: ``(H, K)`` or ``(H * K,)``. These and the norm
            parameters are in the dtype of ``r`` or fp32; fp32 ones are read unrounded.
        gate: ``(B, H * V)`` or ``None``; multiplies the output.
        v_first, v_gate: ``(B, H * V)``, both or neither: the first layer's value and the
            value LoRA output before its sigmoid.
        groupnorm: normalize every head's ``V`` outputs (``nn.GroupNorm`` with ``H`` groups);
            ``norm_weight`` and ``norm_bias`` are ``(H * V,)`` and ``norm_eps`` is the eps
            given to the GroupNorm (the RWKV-7 model uses ``head_dim * 1e-5``).

    Returns:
        ``(out, next_state)``: ``out`` is ``(B, H * V)`` in the dtype of ``r`` and the state
        is fp32 ``(B, H, K, V)``.

    Decode only: no gradients flow through this op.
    """
    op = "rwkv7_block_step"
    fw = _detect_framework(r, name="r")
    io_dt = r.dtype

    if state is None or len(state.shape) != 4:
        raise _block_step_layout_error("state", state, "(B, H, K, V)", op)
    batch, heads, k_dim, v_dim = state.shape
    if heads < 1 or k_dim < 1 or v_dim < 1:
        raise _block_step_layout_error("state", state, "(B, H >= 1, K >= 1, V >= 1)", op)
    key_dim, val_dim = heads * k_dim, heads * v_dim
    for name, t in (("r", r), ("w", w), ("k", k), ("a", a)):
        if t is None or tuple(t.shape) != (batch, key_dim):
            raise _block_step_layout_error(name, t, f"({batch}, {key_dim})", op)
    if v is None or tuple(v.shape) != (batch, val_dim):
        raise _block_step_layout_error("v", v, f"({batch}, {val_dim})", op)
    if (v_first is None) != (v_gate is None):
        raise InvalidInputLayoutError(
            f"{op}: v_first and v_gate must be given together.",
            name="v_first" if v_first is None else "v_gate",
        )
    for name, t in (("gate", gate), ("v_first", v_first), ("v_gate", v_gate)):
        if t is not None and tuple(t.shape) != (batch, val_dim):
            raise _block_step_layout_error(name, t, f"({batch}, {val_dim})", op)
    for name, t in (("k_k", k_k), ("k_a", k_a)):
        if t is None or tuple(t.shape) != (key_dim,):
            raise _block_step_layout_error(name, t, f"({key_dim},)", op)
    if r_k is None or tuple(r_k.shape) not in ((heads, k_dim), (key_dim,)):
        raise _block_step_layout_error("r_k", r_k, f"({heads}, {k_dim}) or ({key_dim},)", op)
    for name, t in (("norm_weight", norm_weight), ("norm_bias", norm_bias)):
        if t is not None and tuple(t.shape) != (val_dim,):
            raise _block_step_layout_error(name, t, f"({val_dim},)", op)

    # Dtype equality also rejects tensors from the other framework. The slow validator runs
    # only to produce the error.
    if (
        w.dtype != io_dt
        or k.dtype != io_dt
        or v.dtype != io_dt
        or a.dtype != io_dt
        or (gate is not None and gate.dtype != io_dt)
        or (v_first is not None and v_first.dtype != io_dt)
        or (v_gate is not None and v_gate.dtype != io_dt)
    ):
        for name, t in (
            ("w", w),
            ("k", k),
            ("v", v),
            ("a", a),
            ("gate", gate),
            ("v_first", v_first),
            ("v_gate", v_gate),
        ):
            if t is not None:
                _validate_io_tensor(t, name=name, framework=fw, op_name=op, expected_dtype=io_dt)
    for name, t in (
        ("state", state),
        ("k_k", k_k),
        ("k_a", k_a),
        ("r_k", r_k),
        ("norm_weight", norm_weight),
        ("norm_bias", norm_bias),
    ):
        if t is not None and t.dtype != io_dt:
            _validate_io_tensor(
                t,
                name=name,
                framework=fw,
                op_name=op,
                expected_dtype=io_dt,
                allow_fp32_param=True,
            )

    cfg = get_config()
    kwargs: dict[str, Any] = {
        "v_first": v_first,
        "v_gate": v_gate,
        "w_scale": w_scale,
        "groupnorm": groupnorm,
        "norm_weight": norm_weight,
        "norm_bias": norm_bias,
        "norm_eps": norm_eps,
    }
    if (
        k_dim not in _RWKV7_HEAD_DIMS
        or v_dim > _RWKV7_BLOCK_STEP_MAX_V
        or (cfg.disabled_ops and is_op_disabled(op, cfg))
    ):
        _validate_io_tensor(r, name="r", framework=fw, op_name=op)
        requested_tier, effective_tier = resolve_tier(fw, cfg)
        record_dispatch(
            op_name=op,
            pass_kind="block_step",
            framework=fw,
            requested_tier=requested_tier,
            executed_tier=effective_tier,
            execution_path="reference",
            cache_hit=False,
        )
        res = ref_rwkv7_block_step(r, w, k, v, a, state, k_k, k_a, r_k, gate, **kwargs)
        if cfg.check_faults:
            _check_ref_faults(res, framework=fw, op_name=op)
        return res

    key = f"rwkv7_{fw}"
    backend = _block_step_backends.get(key)
    if backend is None:
        mod = importlib.import_module(f"metal_ssm.{fw}_backend")
        backend = getattr(mod, f"{fw}_rwkv7_block_step")
        _block_step_backends[key] = backend
    out, next_state = backend(r, w, k, v, a, state, k_k, k_a, r_k, gate, cfg=cfg, **kwargs)
    return out, next_state


# Mamba-1 selective scan: the Metal kernels hold the state in registers and stage
# B / C per chunk in threadgroup memory, which bounds d_state.
_SELECTIVE_SCAN_MAX_D_STATE = 16
_MAMBA1_STEP_MAX_PROJ = 1024  # R + 2 N, held in threadgroup memory (M1_MAX_PROJ)


def _shape(t: Any) -> tuple[int, ...]:
    return tuple(int(d) for d in t.shape)


def _check_param(
    t: Any | None, *, name: str, framework: Literal["torch", "mlx"], shape: tuple[int, ...]
) -> None:
    if t is None:
        return
    if _detect_framework(t, name=name) != framework:
        raise InvalidInputLayoutError(
            f"Framework mismatch for {name!r}: expected {framework!r}.", name=name
        )
    if _shape(t) != shape:
        raise InvalidInputLayoutError(
            f"{name} must have shape {shape}, got {_shape(t)}.", name=name, shape=_shape(t)
        )


def _check_bc_pair(
    B: Any,
    C: Any,
    *,
    framework: Literal["torch", "mlx"],
    op_name: str,
    io_dt: Any,
    lead: tuple[int, ...],
    d_inner: int,
    d_state: int,
) -> None:
    """Validate B / C of shape ``lead + (N,)`` or ``lead + (G, N)`` with ``Dm % G == 0``."""
    for name, t in (("B", B), ("C", C)):
        _validate_io_tensor(
            t, name=name, framework=framework, op_name=op_name, expected_dtype=io_dt
        )
    shape, n = _shape(B), len(lead)
    ok = shape[:n] == lead and shape[-1:] == (d_state,)
    if len(shape) == n + 2:
        ok = ok and shape[n] >= 1 and d_inner % shape[n] == 0
    elif len(shape) != n + 1:
        ok = False
    if not ok:
        raise InvalidInputLayoutError(
            f"B must have shape {lead + (d_state,)} or {lead + ('G', d_state)} with "
            f"{d_inner} % G == 0, got {shape}.",
            name="B",
            shape=shape,
        )
    if _shape(C) != shape:
        raise InvalidInputLayoutError(
            f"C shape {_shape(C)} must match B shape {shape}.", name="C", shape=_shape(C)
        )


def selective_scan(
    x: Any,
    dt: Any,
    A: Any,
    B: Any,
    C: Any,
    D: Any | None = None,
    z: Any | None = None,
    *,
    dt_bias: Any | None = None,
    dt_softplus: bool = False,
    initial_state: Any | None = None,
    return_final_state: bool = False,
) -> Any:
    """Mamba-1 selective scan (S6) over sequence-first ``(Bt, T, Dm)`` inputs.

    Per channel ``d`` with an fp32 state ``h`` of ``N`` entries::

        delta_t = softplus(dt_t + dt_bias)        (or dt_t + dt_bias)
        h_t     = exp(delta_t * A[d]) * h_{t-1} + delta_t * B_t * x_t
        y_t     = C_t . h_t + D[d] * x_t,   times silu(z_t) when z is given

    ``x``, ``dt`` and ``z`` are ``(Bt, T, Dm)`` and ``B``, ``C`` are ``(Bt, T, N)`` or
    ``(Bt, T, G, N)`` (channel ``d`` uses group ``d // (Dm // G)``), all of one dtype.
    ``A`` is ``(Dm, N)`` (``-exp(A_log)``); ``D`` and ``dt_bias`` are ``(Dm,)``; these
    may be any float dtype.  ``initial_state`` is ``(Bt, Dm, N)`` and the returned final
    state is fp32.  Metal kernels cover ``N <= 16``; larger ``N`` uses the reference.
    """
    if x is None:
        raise UnsupportedConfigurationError(
            "selective_scan requires valid tensor arguments.",
            op="selective_scan",
            reason="none_input",
        )
    op = "selective_scan"
    fw = _detect_framework(x, name="x")
    io_dt = _validate_io_tensor(x, name="x", framework=fw, op_name=op)
    if int(x.ndim) != 3:
        raise InvalidInputLayoutError(
            f"selective_scan expects x of shape (Bt, T, Dm), got {_shape(x)}.",
            name="x",
            shape=_shape(x),
        )
    batch, seq_len, d_inner = _shape(x)
    for name, t in (("dt", dt), ("z", z)):
        if t is None:
            continue
        _validate_io_tensor(t, name=name, framework=fw, op_name=op, expected_dtype=io_dt)
        if _shape(t) != _shape(x):
            raise InvalidInputLayoutError(
                f"{name} shape {_shape(t)} must match x shape {_shape(x)}.",
                name=name,
                shape=_shape(t),
            )
    if dt is None:
        raise InvalidInputLayoutError("selective_scan requires dt.", name="dt")
    if _detect_framework(A, name="A") != fw or int(A.ndim) != 2 or int(A.shape[0]) != d_inner:
        raise InvalidInputLayoutError(
            f"A must have shape ({d_inner}, N), got {_shape(A)}.", name="A", shape=_shape(A)
        )
    d_state = int(A.shape[1])
    _check_bc_pair(
        B,
        C,
        framework=fw,
        op_name=op,
        io_dt=io_dt,
        lead=(batch, seq_len),
        d_inner=d_inner,
        d_state=d_state,
    )
    _check_param(D, name="D", framework=fw, shape=(d_inner,))
    _check_param(dt_bias, name="dt_bias", framework=fw, shape=(d_inner,))
    _check_param(initial_state, name="initial_state", framework=fw, shape=(batch, d_inner, d_state))

    cfg = get_config()
    requested_tier, effective_tier = resolve_tier(fw, cfg)
    if is_op_disabled(op, cfg) or d_state > _SELECTIVE_SCAN_MAX_D_STATE:
        record_dispatch(
            op_name=op,
            pass_kind="fwd",
            framework=fw,
            requested_tier=requested_tier,
            executed_tier=effective_tier,
            execution_path="reference",
            cache_hit=False,
        )
        res = ref_selective_scan(
            x,
            dt,
            A,
            B,
            C,
            D,
            z,
            dt_bias=dt_bias,
            dt_softplus=dt_softplus,
            initial_state=initial_state,
            return_final_state=return_final_state,
        )
        if cfg.check_faults:
            _check_ref_faults(res, framework=fw, op_name=op)
        return res

    if int(B.ndim) == 3:
        B = B[:, :, None, :]
        C = C[:, :, None, :]
    backend = importlib.import_module(
        "metal_ssm.mlx_backend" if fw == "mlx" else "metal_ssm.torch_backend"
    )
    impl = backend.mlx_selective_scan if fw == "mlx" else backend.torch_selective_scan
    return impl(
        x,
        dt,
        A,
        B,
        C,
        D,
        z,
        dt_bias=dt_bias,
        dt_softplus=dt_softplus,
        initial_state=initial_state,
        return_final_state=return_final_state,
    )


def selective_scan_step(
    x: Any,
    dt: Any,
    A: Any,
    B: Any,
    C: Any,
    state: Any,
    D: Any | None = None,
    z: Any | None = None,
    *,
    dt_bias: Any | None = None,
    dt_softplus: bool = False,
) -> tuple[Any, Any]:
    """Single Mamba-1 decode step: ``x``, ``dt``, ``z`` ``(Bt, Dm)``; ``B``, ``C``
    ``(Bt, N)`` or ``(Bt, G, N)``; ``state`` ``(Bt, Dm, N)``.

    Returns ``(y, new_state)``; ``new_state`` is fp32 and ``state`` is not modified.
    """
    if x is None:
        raise UnsupportedConfigurationError(
            "selective_scan_step requires valid tensor arguments.",
            op="selective_scan_step",
            reason="none_input",
        )
    op = "selective_scan_step"
    fw = _detect_framework(x, name="x")
    io_dt = _validate_io_tensor(x, name="x", framework=fw, op_name=op)
    if int(x.ndim) != 2:
        raise InvalidInputLayoutError(
            f"selective_scan_step expects x of shape (Bt, Dm), got {_shape(x)}.",
            name="x",
            shape=_shape(x),
        )
    batch, d_inner = _shape(x)
    for name, t in (("dt", dt), ("z", z)):
        if t is None:
            continue
        _validate_io_tensor(t, name=name, framework=fw, op_name=op, expected_dtype=io_dt)
        if _shape(t) != _shape(x):
            raise InvalidInputLayoutError(
                f"{name} shape {_shape(t)} must match x shape {_shape(x)}.",
                name=name,
                shape=_shape(t),
            )
    if dt is None:
        raise InvalidInputLayoutError("selective_scan_step requires dt.", name="dt")
    if _detect_framework(A, name="A") != fw or int(A.ndim) != 2 or int(A.shape[0]) != d_inner:
        raise InvalidInputLayoutError(
            f"A must have shape ({d_inner}, N), got {_shape(A)}.", name="A", shape=_shape(A)
        )
    d_state = int(A.shape[1])
    _check_bc_pair(
        B,
        C,
        framework=fw,
        op_name=op,
        io_dt=io_dt,
        lead=(batch,),
        d_inner=d_inner,
        d_state=d_state,
    )
    _check_param(state, name="state", framework=fw, shape=(batch, d_inner, d_state))
    _check_param(D, name="D", framework=fw, shape=(d_inner,))
    _check_param(dt_bias, name="dt_bias", framework=fw, shape=(d_inner,))

    cfg = get_config()
    requested_tier, effective_tier = resolve_tier(fw, cfg)
    if is_op_disabled("selective_scan_step", cfg) or d_state > _SELECTIVE_SCAN_MAX_D_STATE:
        record_dispatch(
            op_name="selective_scan",
            pass_kind="step",
            framework=fw,
            requested_tier=requested_tier,
            executed_tier=effective_tier,
            execution_path="reference",
            cache_hit=False,
        )
        y, new_state = ref_selective_scan_step(
            x, dt, A, B, C, state, D, z, dt_bias=dt_bias, dt_softplus=dt_softplus
        )
        return y, new_state
    if int(B.ndim) == 2:
        B = B[:, None, :]
        C = C[:, None, :]
    backend = importlib.import_module(
        "metal_ssm.mlx_backend" if fw == "mlx" else "metal_ssm.torch_backend"
    )
    impl = backend.mlx_selective_scan_step if fw == "mlx" else backend.torch_selective_scan_step
    y, new_state = impl(x, dt, A, B, C, state, D, z, dt_bias=dt_bias, dt_softplus=dt_softplus)
    return y, new_state


def mamba1_block_step(
    xz: Any,
    conv_state: Any,
    ssm_state: Any,
    conv_weight: Any,
    conv_bias: Any | None,
    x_proj_weight: Any,
    dt_proj_weight: Any,
    A_log: Any,
    D: Any | None = None,
    *,
    dt_bias: Any | None = None,
    conv_activation: ActivationMode = "silu",
    param_norm_eps: float | None = None,
    param_norm_weight: Any | None = None,
) -> tuple[Any, Any, Any]:
    """Fused ``L = 1`` Mamba-1 block decode step.

    Everything between ``in_proj`` and ``out_proj`` of a Mamba-1 block for one token: the
    causal-conv update, ``x_proj``, the split into ``dt``, ``B`` and ``C``, ``dt_proj`` with its
    bias and softplus, the state update, ``y = C h + D x`` and the ``SiLU(z)`` gate.

    Args:
        xz: ``(B, 2 * Dm)`` ``in_proj`` output laid out ``[x | z]``.
        conv_state: ``(B, Dm, KW - 1)`` rolling conv window, ``KW`` in 2..4.
        ssm_state: ``(B, Dm, N)``.
        conv_weight: ``(Dm, KW)``; conv_bias: ``(Dm,)`` or ``None``.
        x_proj_weight: ``(R + 2 * N, Dm)``, or ``(G, R + 2 * N, Dm / G)`` for ``G`` groups of
            consecutive channels with projections of their own (the heads of Zamba).
        dt_proj_weight: ``(Dm, R)``; A_log: ``(Dm, N)`` with ``A = -exp(A_log)``;
            D, dt_bias: ``(Dm,)`` or ``None``.
        param_norm_eps: RMS-normalize ``dt`` (before ``dt_proj``), ``B`` and ``C``, each on its
            own, with this epsilon (Falcon-Mamba, Jamba).
        param_norm_weight: ``(R + 2 * N,)``, the weights of the three norms one after the other.

    Returns:
        ``(y, next_conv_state, next_ssm_state)`` with ``y`` of shape ``(B, Dm)`` and
        ``next_ssm_state`` in fp32.

    Decode only: no gradients flow through this op.
    """
    op = "mamba1_block_step"
    fw = _detect_framework(xz, name="xz")
    if ssm_state is None or len(ssm_state.shape) != 3:
        raise _block_step_layout_error("ssm_state", ssm_state, "(B, Dm, N)", op)
    if conv_weight is None or len(conv_weight.shape) != 2:
        raise _block_step_layout_error("conv_weight", conv_weight, "(Dm, KW)", op)
    if dt_proj_weight is None or len(dt_proj_weight.shape) != 2:
        raise _block_step_layout_error("dt_proj_weight", dt_proj_weight, "(Dm, R)", op)
    batch, d_inner, d_state = (int(d) for d in ssm_state.shape)
    conv_width, rank = int(conv_weight.shape[1]), int(dt_proj_weight.shape[1])
    if not 2 <= conv_width <= 4:
        raise UnsupportedConfigurationError(
            f"{op} supports conv_width in 2..4, got {conv_width}.",
            op=op,
            framework=fw,
            reason="unsupported_conv_width",
        )
    if conv_activation not in ("none", "silu", "swish"):
        raise UnsupportedConfigurationError(
            f"Unsupported activation {conv_activation!r} for {op}.",
            op=op,
            framework=fw,
            reason="invalid_activation",
        )
    if param_norm_weight is not None and param_norm_eps is None:
        raise InvalidInputLayoutError(
            f"{op}: param_norm_weight requires param_norm_eps.", name="param_norm_eps"
        )
    if x_proj_weight is not None and len(x_proj_weight.shape) == 2:
        x_proj_weight = x_proj_weight[None]
    groups = int(x_proj_weight.shape[0]) if x_proj_weight is not None else 1
    if groups < 1 or d_inner < 1 or d_inner % groups:
        raise _block_step_layout_error(
            "x_proj_weight", x_proj_weight, f"(G, R + 2 * N, {d_inner} / G)", op
        )
    width = rank + 2 * d_state
    _check_step_shapes(
        op,
        (
            ("xz", xz, (batch, 2 * d_inner)),
            ("conv_state", conv_state, (batch, d_inner, conv_width - 1)),
            ("conv_weight", conv_weight, (d_inner, conv_width)),
            ("x_proj_weight", x_proj_weight, (groups, width, d_inner // groups)),
            ("dt_proj_weight", dt_proj_weight, (d_inner, rank)),
            ("A_log", A_log, (d_inner, d_state)),
        ),
    )
    optional = (
        ("conv_bias", conv_bias, (d_inner,)),
        ("D", D, (d_inner,)),
        ("dt_bias", dt_bias, (d_inner,)),
        ("param_norm_weight", param_norm_weight, (width,)),
    )
    _check_step_shapes(op, tuple(spec for spec in optional if spec[1] is not None))
    io_dt = xz.dtype
    _validate_io_tensor(xz, name="xz", framework=fw, op_name=op)
    for name, t, fp32_ok in (
        ("conv_state", conv_state, False),
        ("conv_weight", conv_weight, False),
        ("conv_bias", conv_bias, False),
        ("x_proj_weight", x_proj_weight, False),
        ("dt_proj_weight", dt_proj_weight, False),
        ("ssm_state", ssm_state, True),
        ("A_log", A_log, True),
        ("D", D, True),
        ("dt_bias", dt_bias, True),
        ("param_norm_weight", param_norm_weight, True),
    ):
        if t is not None and t.dtype != io_dt:
            _validate_io_tensor(
                t,
                name=name,
                framework=fw,
                op_name=op,
                expected_dtype=io_dt,
                allow_fp32_param=fp32_ok,
            )

    cfg = get_config()
    args = (
        xz,
        conv_state,
        ssm_state,
        conv_weight,
        conv_bias,
        x_proj_weight,
        dt_proj_weight,
        A_log,
        D,
    )
    kwargs: dict[str, Any] = {
        "dt_bias": dt_bias,
        "conv_activation": conv_activation,
        "param_norm_eps": param_norm_eps,
        "param_norm_weight": param_norm_weight,
    }
    if d_state > _SELECTIVE_SCAN_MAX_D_STATE or width > _MAMBA1_STEP_MAX_PROJ:
        cfg = dataclasses.replace(cfg, disabled_ops=cfg.disabled_ops | {op})
    if _step_on_reference(op, fw, "block_step", cfg):
        res = ref_mamba1_block_step(*args, **kwargs)
        if cfg.check_faults:
            _check_ref_faults(res, framework=fw, op_name=op)
        return res
    backend = importlib.import_module(f"metal_ssm.{fw}_backend")
    y, next_conv, next_state = getattr(backend, f"{fw}_{op}")(*args, cfg=cfg, **kwargs)
    return y, next_conv, next_state


# =============================================================================
# RWKV-6 / RWKV-5 (on top of the RWKV-7 kernel)
# =============================================================================


def _rwkv6_shift(x: Any, keep: Any | None, fw: Literal["torch", "mlx"]) -> Any:
    """``x_{t-1}`` along time, zero at ``t = 0`` and (via ``keep``) at each sequence start."""
    out: Any
    if fw == "torch":
        import torch

        out = torch.cat([torch.zeros_like(x[:, :1]), x[:, :-1]], dim=1)
    else:
        import mlx.core as mx

        out = mx.concatenate([mx.zeros_like(x[:, :1]), x[:, :-1]], axis=1)
    return out if keep is None else out * keep


def rwkv6(
    r: Any,
    w: Any,
    k: Any,
    v: Any,
    u: Any,
    *,
    scale: float | None = None,
    initial_state: Any | None = None,
    return_final_state: bool = False,
    cu_seqlens: Any | None = None,
) -> Any:
    """RWKV-6 (Finch) recurrence with a per-channel bonus, over 4D head-last inputs.

    Per head, with an fp32 state ``S`` of shape ``(K, V)``::

        y_t = scale * r_t^T (S_{t-1} + diag(u) k_t v_t^T)
        S_t = diag(exp(w_t)) S_{t-1} + k_t v_t^T

    ``r, w, k`` are ``(B, T, H, K)``, ``v`` is ``(B, T, H, V)`` (one dtype), ``u`` is
    ``(H, K)`` in any float dtype and ``w`` is the log decay (``<= 0``), as in FLA
    ``chunk_rwkv6``.  ``scale`` defaults to ``K ** -0.5`` (FLA); RWKV-6 models pass
    ``1.0``.  ``initial_state`` is ``(B or N, H, K, V)``; the final state is fp32.
    ``cu_seqlens`` packs ``N`` sequences into ``B == 1``.

    No dedicated kernel: this is :func:`rwkv7` with ``a = b = 0`` on inputs shifted one
    step in time (so ``S_{t-1}`` is the state it reads), plus the bonus term and a
    final-step state update.  Forward and backward run on the RWKV-7 kernels.
    """
    if r is None or w is None or k is None or v is None or u is None:
        raise UnsupportedConfigurationError(
            "rwkv6 requires valid tensor arguments.", op="rwkv6", reason="none_input"
        )
    fw = _detect_framework(r, name="r")
    if int(r.ndim) != 4:
        raise InvalidInputLayoutError(
            f"rwkv6 expects 4D r of shape (B, T, H, K), got {tuple(r.shape)}.",
            name="r",
            shape=tuple(int(d) for d in r.shape),
        )
    batch, seq_len, heads, k_dim = (int(d) for d in r.shape)
    for name, t in (("w", w), ("k", k)):
        if tuple(int(d) for d in t.shape) != (batch, seq_len, heads, k_dim):
            raise InvalidInputLayoutError(
                f"{name} shape {tuple(t.shape)} must match r shape {tuple(r.shape)}.",
                name=name,
                shape=tuple(int(d) for d in t.shape),
            )
    if int(v.ndim) != 4 or tuple(int(d) for d in v.shape[:3]) != (batch, seq_len, heads):
        raise InvalidInputLayoutError(
            f"v must have shape ({batch}, {seq_len}, {heads}, V), got {tuple(v.shape)}.",
            name="v",
            shape=tuple(int(d) for d in v.shape),
        )
    _validate_io_tensor(u, name="u", framework=fw, op_name="rwkv6")
    if tuple(int(d) for d in u.shape) != (heads, k_dim):
        raise InvalidInputLayoutError(
            f"u must have shape ({heads}, {k_dim}), got {tuple(u.shape)}.",
            name="u",
            shape=tuple(int(d) for d in u.shape),
        )
    if scale is None:
        scale = k_dim**-0.5
    if cu_seqlens is not None and (int(cu_seqlens.ndim) != 1 or int(cu_seqlens.shape[0]) < 1):
        raise InvalidInputLayoutError(
            f"cu_seqlens must be 1D with length >= 1, got {tuple(cu_seqlens.shape)}.",
            name="cu_seqlens",
            shape=tuple(int(d) for d in cu_seqlens.shape),
        )

    f32: Any
    keep: Any = None
    inside: Any = None
    zeros: Any
    pos: Any
    if fw == "torch":
        import torch

        f32 = torch.float32
        if cu_seqlens is not None:
            pos = torch.arange(seq_len, device=r.device, dtype=cu_seqlens.dtype)
            is_start = (pos[:, None] == cu_seqlens[None, :-1]).any(-1)
            keep = (~is_start).to(r.dtype)[None, :, None, None]
            inside = ((pos >= cu_seqlens[0]) & (pos < cu_seqlens[-1])).to(f32)[None, :, None, None]
        zeros = torch.zeros_like(r)
    else:
        import mlx.core as mx

        f32 = mx.float32
        if cu_seqlens is not None:
            pos = mx.arange(seq_len, dtype=cu_seqlens.dtype)
            is_start = mx.any(pos[:, None] == cu_seqlens[None, :-1], axis=-1)
            keep = mx.logical_not(is_start).astype(r.dtype)[None, :, None, None]
            inside = ((pos >= cu_seqlens[0]) & (pos < cu_seqlens[-1])).astype(f32)
            inside = inside[None, :, None, None]
        zeros = mx.zeros_like(r)

    def _f(x: Any) -> Any:
        return x.to(f32) if fw == "torch" else x.astype(f32)

    res = rwkv7(
        r,
        _rwkv6_shift(w, keep, fw),
        _rwkv6_shift(k, keep, fw),
        _rwkv6_shift(v, keep, fw),
        zeros,
        zeros,
        scale=float(scale),
        initial_state=initial_state,
        return_final_state=return_final_state,
        cu_seqlens=cu_seqlens,
    )
    y7, state = res if return_final_state else (res, None)
    state_any: Any = state

    # Bonus: scale * (r . (u * k)) v_t, accumulated in fp32.
    ruk = _f(r) * _f(u) * _f(k)
    bonus = ruk.sum(-1, keepdim=True) if fw == "torch" else ruk.sum(-1, keepdims=True)
    if inside is not None:  # rwkv7 leaves tokens outside every packed sequence at zero
        bonus = bonus * inside
    y32 = _f(y7) + (scale * bonus) * _f(v)
    y = y32.to(v.dtype) if fw == "torch" else y32.astype(v.dtype)
    if not return_final_state:
        return y
    if seq_len == 0:
        return y, state

    # rwkv7 stopped one step short: apply the last token's decay and k v^T.
    nonempty: Any = None
    last: Any
    if cu_seqlens is None:
        w_l, k_l, v_l = w[:, -1], k[:, -1], v[:, -1]
    else:
        ends = cu_seqlens[1:]
        nonempty = ends > cu_seqlens[:-1]
        if fw == "torch":
            last = (ends.to(torch.long) - 1).clamp(min=0)
        else:
            last = mx.maximum(ends.astype(mx.int32) - 1, 0)
        w_l, k_l, v_l = w[0][last], k[0][last], v[0][last]
    exp = torch.exp if fw == "torch" else mx.exp
    fin = exp(_f(w_l))[..., None] * state_any + _f(k_l)[..., None] * _f(v_l)[..., None, :]
    if nonempty is not None:
        where: Any = torch.where if fw == "torch" else mx.where
        fin = where(nonempty[:, None, None, None], fin, state_any)
    return y, fin


def rwkv5(
    r: Any,
    w: Any,
    k: Any,
    v: Any,
    u: Any,
    *,
    scale: float | None = None,
    initial_state: Any | None = None,
    return_final_state: bool = False,
    cu_seqlens: Any | None = None,
) -> Any:
    """RWKV-5 (Eagle): :func:`rwkv6` with a decay constant over time.

    ``w`` is the ``(H, K)`` log decay (``-exp(time_decay)`` in RWKV-5 checkpoints),
    broadcast over batch and time and cast to ``r``'s dtype; every other argument is
    as in :func:`rwkv6`.
    """
    if w is None or r is None:
        raise UnsupportedConfigurationError(
            "rwkv5 requires valid tensor arguments.", op="rwkv5", reason="none_input"
        )
    fw = _detect_framework(r, name="r")
    if int(r.ndim) != 4 or tuple(int(d) for d in w.shape) != tuple(int(d) for d in r.shape[2:]):
        raise InvalidInputLayoutError(
            f"rwkv5 expects r of shape (B, T, H, K) and w of shape (H, K), "
            f"got {tuple(r.shape)} and {tuple(w.shape)}.",
            name="w",
            shape=tuple(int(d) for d in w.shape),
        )
    if fw == "torch":
        w_full = w.to(r.dtype)[None, None].expand(r.shape)
    else:
        import mlx.core as mx

        w_full = mx.broadcast_to(w.astype(r.dtype)[None, None], r.shape)
    return rwkv6(
        r,
        w_full,
        k,
        v,
        u,
        scale=scale,
        initial_state=initial_state,
        return_final_state=return_final_state,
        cu_seqlens=cu_seqlens,
    )


def rwkv4(
    time_decay: Any,
    time_first: Any,
    k: Any,
    v: Any,
    *,
    initial_state: Any | None = None,
    return_final_state: bool = False,
) -> Any:
    """RWKV-4 WKV (time-mixing) recurrence, as in Hugging Face ``transformers`` ``Rwkv``.

    Per channel ``c``, with ``w = -exp(time_decay[c])`` and ``u = time_first[c]``::

        y_t = (A_{t-1} + e^{u + k_t} v_t) / (B_{t-1} + e^{u + k_t})
        A_t = e^w A_{t-1} + e^{k_t} v_t,    B_t = e^w B_{t-1} + e^{k_t}

    ``k`` and ``v`` are ``(Bt, T, C)`` of one dtype (the output's); ``time_decay`` and
    ``time_first`` are ``(C,)`` of any float dtype.  The state is fp32 ``(Bt, 3, C)``
    with rows ``(num, den, max)`` (``A = num * e^max``, ``B = den * e^max``), the
    numerically stable form ``transformers`` caches; the returned final state uses the
    same form.  Gradients flow to ``time_decay``, ``time_first``, ``k`` and ``v``, not
    into ``initial_state`` (as with the RWKV-4 CUDA kernel).
    """
    op = "rwkv4"
    if k is None or v is None:
        raise UnsupportedConfigurationError(
            "rwkv4 requires valid tensor arguments.", op=op, reason="none_input"
        )
    fw = _detect_framework(k, name="k")
    io_dt = _validate_io_tensor(k, name="k", framework=fw, op_name=op)
    _validate_io_tensor(v, name="v", framework=fw, op_name=op, expected_dtype=io_dt)
    if int(k.ndim) != 3 or _shape(v) != _shape(k):
        raise InvalidInputLayoutError(
            f"rwkv4 expects k and v of one shape (Bt, T, C), got {_shape(k)} and {_shape(v)}.",
            name="v",
            shape=_shape(v),
        )
    batch, _seq_len, channels = _shape(k)
    for name, t in (("time_decay", time_decay), ("time_first", time_first)):
        if t is None:
            raise InvalidInputLayoutError(f"rwkv4 requires {name}.", name=name)
        _check_param(t, name=name, framework=fw, shape=(channels,))
    _check_param(initial_state, name="initial_state", framework=fw, shape=(batch, 3, channels))

    cfg = get_config()
    requested_tier, effective_tier = resolve_tier(fw, cfg)
    if is_op_disabled(op, cfg):
        record_dispatch(
            op_name=op,
            pass_kind="fwd",
            framework=fw,
            requested_tier=requested_tier,
            executed_tier=effective_tier,
            execution_path="reference",
            cache_hit=False,
        )
        res = ref_rwkv4(
            time_decay,
            time_first,
            k,
            v,
            initial_state=initial_state,
            return_final_state=return_final_state,
        )
        if cfg.check_faults:
            _check_ref_faults(res, framework=fw, op_name=op)
        return res

    backend = importlib.import_module(
        "metal_ssm.mlx_backend" if fw == "mlx" else "metal_ssm.torch_backend"
    )
    impl = backend.mlx_rwkv4 if fw == "mlx" else backend.torch_rwkv4
    return impl(
        time_decay,
        time_first,
        k,
        v,
        initial_state=initial_state,
        return_final_state=return_final_state,
    )


def mlstm(
    q: Any,
    k: Any,
    v: Any,
    igate: Any,
    fgate: Any,
    *,
    eps: float = 1e-6,
    initial_state: tuple[Any, Any, Any] | None = None,
    return_final_state: bool = False,
) -> Any:
    """xLSTM mLSTM (matrix memory) recurrence over head-last inputs.

    Per head, with ``lf_t = logsigmoid(fgate_t)`` and the fp32 state ``(C, n, m)``::

        m_t = max(lf_t + m_{t-1}, igate_t)
        f'  = exp(lf_t + m_{t-1} - m_t),    i' = exp(igate_t - m_t)
        C_t = f' C_{t-1} + i' k_t v_t^T,    n_t = f' n_{t-1} + i' k_t
        h_t = q~^T C_t / (max(|q~ . n_t|, exp(-m_t)) + eps),    q~ = q_t / sqrt(K)

    ``q, k`` are ``(B, T, H, K)`` and ``v`` is ``(B, T, H, V)``, all of one dtype (the
    output's); ``igate`` and ``fgate`` are ``(B, T, H)`` gate pre-activations in any
    float dtype.  ``initial_state`` is ``(C (B, H, K, V), n (B, H, K), m (B, H))`` in the
    stabilized form used by ``mlstm_kernels`` and Hugging Face ``transformers`` (the true
    memory times ``e^{-m}``); the returned final state is fp32 in the same form.  A
    missing state is all zeros.  Gradients flow to every input, including the state.
    """
    op = "mlstm"
    if q is None or k is None or v is None or igate is None or fgate is None:
        raise UnsupportedConfigurationError(
            "mlstm requires valid tensor arguments.", op=op, reason="none_input"
        )
    fw = _detect_framework(q, name="q")
    io_dt = _validate_io_tensor(q, name="q", framework=fw, op_name=op)
    _validate_io_tensor(k, name="k", framework=fw, op_name=op, expected_dtype=io_dt)
    _validate_io_tensor(v, name="v", framework=fw, op_name=op, expected_dtype=io_dt)
    if int(q.ndim) != 4 or _shape(k) != _shape(q):
        raise InvalidInputLayoutError(
            f"mlstm expects q and k of one shape (B, T, H, K), got {_shape(q)} and {_shape(k)}.",
            name="k",
            shape=_shape(k),
        )
    batch, seq_len, heads, k_dim = _shape(q)
    if int(v.ndim) != 4 or _shape(v)[:3] != (batch, seq_len, heads):
        raise InvalidInputLayoutError(
            f"v must have shape ({batch}, {seq_len}, {heads}, V), got {_shape(v)}.",
            name="v",
            shape=_shape(v),
        )
    v_dim = _shape(v)[3]
    if heads < 1 or k_dim < 1 or v_dim < 1:
        raise InvalidInputLayoutError(
            f"mlstm requires H, K, V >= 1, got q {_shape(q)} and v {_shape(v)}.",
            name="q",
            shape=_shape(q),
        )
    _check_param(igate, name="igate", framework=fw, shape=(batch, seq_len, heads))
    _check_param(fgate, name="fgate", framework=fw, shape=(batch, seq_len, heads))
    if initial_state is not None:
        if not isinstance(initial_state, (tuple, list)) or len(initial_state) != 3:
            raise InvalidInputLayoutError(
                "mlstm initial_state must be a (C, n, m) tuple.", name="initial_state"
            )
        state_shapes = ((batch, heads, k_dim, v_dim), (batch, heads, k_dim), (batch, heads))
        for name, t, shape in zip(("C", "n", "m"), initial_state, state_shapes, strict=True):
            if t is None:
                raise InvalidInputLayoutError(
                    f"mlstm initial_state[{name}] is None.", name="initial_state"
                )
            _check_param(t, name=f"initial_state[{name}]", framework=fw, shape=shape)
        initial_state = (initial_state[0], initial_state[1], initial_state[2])
    if not eps >= 0.0:
        raise UnsupportedConfigurationError(
            f"mlstm eps must be >= 0, got {eps}.", op=op, reason="invalid_eps"
        )

    cfg = get_config()
    requested_tier, effective_tier = resolve_tier(fw, cfg)
    # Small heads run their matrix memory on the RWKV-7 kernels, so disabling those
    # disables this too.
    if is_op_disabled(op, cfg) or is_op_disabled("rwkv7", cfg):
        record_dispatch(
            op_name=op,
            pass_kind="fwd",
            framework=fw,
            requested_tier=requested_tier,
            executed_tier=effective_tier,
            execution_path="reference",
            cache_hit=False,
        )
        res = ref_mlstm(
            q,
            k,
            v,
            igate,
            fgate,
            eps=eps,
            initial_state=initial_state,
            return_final_state=return_final_state,
        )
        if cfg.check_faults:
            _check_ref_faults(
                (res[0], *res[1]) if return_final_state else res, framework=fw, op_name=op
            )
        return res

    backend = importlib.import_module(
        "metal_ssm.mlx_backend" if fw == "mlx" else "metal_ssm.torch_backend"
    )
    impl = backend.mlx_mlstm if fw == "mlx" else backend.torch_mlstm
    return impl(
        q,
        k,
        v,
        igate,
        fgate,
        eps=float(eps),
        initial_state=initial_state,
        return_final_state=return_final_state,
    )


# Largest sLSTM head the kernels take: one thread per hidden unit of a head.
_SLSTM_MAX_HEAD_DIM = 1024


def slstm(
    x: Any,
    r: Any,
    bias: Any | None = None,
    *,
    initial_state: Any | None = None,
    return_final_state: bool = False,
) -> Any:
    """xLSTM sLSTM (scalar memory with memory mixing inside each head).

    Per head, with the previous hidden vector ``y_{t-1}`` of that head and gates
    ``g`` in ``(i, f, z, o)``::

        raw_g = x_t[g] + bias[g] + R[g] y_{t-1}
        m_t   = max(raw_i, m_{t-1} + logsigmoid(raw_f))      (raw_i while n_{t-1} == 0)
        i'    = exp(raw_i - m_t),    f' = exp(m_{t-1} + logsigmoid(raw_f) - m_t)
        c_t   = f' c_{t-1} + i' tanh(raw_z),    n_t = f' n_{t-1} + i'
        y_t   = sigmoid(raw_o) c_t / n_t

    ``x`` is ``(B, T, 4, H, D)`` gate pre-activations (the output's dtype); ``r`` is
    ``(4, H, D, D)`` indexed ``[gate, head, out, in]`` and ``bias`` is ``(4, H, D)``,
    both any float dtype.  The output is ``(B, T, H, D)``.  The state is fp32
    ``(B, 4, H, D)`` with rows ``(y, c, n, m)``; a missing state is all zeros.
    Gradients flow to ``x``, ``r`` and ``bias``, not into ``initial_state``.
    """
    op = "slstm"
    if x is None or r is None:
        raise UnsupportedConfigurationError(
            "slstm requires valid tensor arguments.", op=op, reason="none_input"
        )
    fw = _detect_framework(x, name="x")
    _validate_io_tensor(x, name="x", framework=fw, op_name=op)
    if int(x.ndim) != 5 or _shape(x)[2] != 4:
        raise InvalidInputLayoutError(
            f"slstm expects x of shape (B, T, 4, H, D), got {_shape(x)}.",
            name="x",
            shape=_shape(x),
        )
    batch, _seq_len, _gates, heads, head_dim = _shape(x)
    if heads < 1 or head_dim < 1:
        raise InvalidInputLayoutError(
            f"slstm requires H >= 1 and D >= 1, got {_shape(x)}.", name="x", shape=_shape(x)
        )
    _check_param(r, name="r", framework=fw, shape=(4, heads, head_dim, head_dim))
    _check_param(bias, name="bias", framework=fw, shape=(4, heads, head_dim))
    _check_param(
        initial_state, name="initial_state", framework=fw, shape=(batch, 4, heads, head_dim)
    )

    cfg = get_config()
    requested_tier, effective_tier = resolve_tier(fw, cfg)
    if is_op_disabled(op, cfg) or head_dim > _SLSTM_MAX_HEAD_DIM:
        record_dispatch(
            op_name=op,
            pass_kind="fwd",
            framework=fw,
            requested_tier=requested_tier,
            executed_tier=effective_tier,
            execution_path="reference",
            cache_hit=False,
        )
        res = ref_slstm(
            x, r, bias, initial_state=initial_state, return_final_state=return_final_state
        )
        if cfg.check_faults:
            _check_ref_faults(res, framework=fw, op_name=op)
        return res

    backend = importlib.import_module(
        "metal_ssm.mlx_backend" if fw == "mlx" else "metal_ssm.torch_backend"
    )
    impl = backend.mlx_slstm if fw == "mlx" else backend.torch_slstm
    return impl(x, r, bias, initial_state=initial_state, return_final_state=return_final_state)


def linear(x: Any, weight: Any, bias: Any | None = None) -> Any:
    """Dense layer ``x @ weight.T + bias``: ``x (..., I)``, ``weight (O, I)``, ``bias (O)``.

    The recurrences above are a small part of a model's forward pass next to its
    projections, and PyTorch's fp32 matmul on MPS does not use the Metal 4 tensor ops of
    recent GPUs (M5), while its half-precision one and MLX's do.  With
    ``fp32_matmul_precision="high"``, large fp32 PyTorch layers that need no gradient run
    on a tensor-op kernel instead: TF32 products (about 5e-4 relative error) accumulated
    in fp32, about 3x faster.  With the default ``"highest"`` the result is fp32-accurate
    on both frameworks; other dtypes, training and small inputs always use the
    framework's own matmul.
    """
    op = "linear"
    if x is None or weight is None:
        raise UnsupportedConfigurationError(
            "linear requires valid tensor arguments.", op=op, reason="none_input"
        )
    fw = _detect_framework(x, name="x")
    io_dt = _validate_io_tensor(x, name="x", framework=fw, op_name=op)
    _validate_io_tensor(weight, name="weight", framework=fw, op_name=op, expected_dtype=io_dt)
    if int(weight.ndim) != 2 or int(x.ndim) < 1 or _shape(x)[-1] != _shape(weight)[1]:
        raise InvalidInputLayoutError(
            f"linear expects x (..., I) and weight (O, I), got {_shape(x)} and {_shape(weight)}.",
            name="weight",
            shape=_shape(weight),
        )
    if bias is not None:
        _validate_io_tensor(bias, name="bias", framework=fw, op_name=op, expected_dtype=io_dt)
        _check_param(bias, name="bias", framework=fw, shape=(_shape(weight)[0],))

    cfg = get_config()
    if is_op_disabled(op, cfg):
        requested_tier, effective_tier = resolve_tier(fw, cfg)
        record_dispatch(
            op_name=op,
            pass_kind="fwd",
            framework=fw,
            requested_tier=requested_tier,
            executed_tier=effective_tier,
            execution_path="reference",
            cache_hit=False,
        )
        if fw == "torch":
            import torch.nn.functional as F

            return F.linear(x, weight, bias)
        y = x @ weight.T
        return y + bias if bias is not None else y

    backend = importlib.import_module(
        "metal_ssm.mlx_backend" if fw == "mlx" else "metal_ssm.torch_backend"
    )
    impl = backend.mlx_linear if fw == "mlx" else backend.torch_linear
    return impl(x, weight, bias)


__all__ = [
    "ActivationMode",
    "causal_conv1d",
    "causal_conv1d_update",
    "gated_deltanet",
    "gated_deltanet_block_step",
    "gated_deltanet_quant_step",
    "gated_deltanet_step",
    "kimi_delta_attention",
    "kimi_delta_attention_block_step",
    "linear",
    "mamba1_block_step",
    "mamba2_block_step",
    "mamba2_quant_step",
    "mamba2_ssd",
    "mamba2_step",
    "mlstm",
    "rmsnorm_gated",
    "rwkv4",
    "rwkv5",
    "rwkv6",
    "rwkv7",
    "rwkv7_block_step",
    "selective_scan",
    "selective_scan_step",
    "slstm",
]
