"""The fused Mamba-1 block decode step on PyTorch MPS."""

from __future__ import annotations

import torch

from metal_ssm.config import RuntimeConfig, get_config
from metal_ssm.device import resolve_tier
from metal_ssm.telemetry import record_dispatch
from metal_ssm.torch_backend.dispatch import (
    _TORCH_BLOCK_STEP_PARAMS,
    _alloc_kernel_io,
    _ceil_div,
    _check_torch_finite,
    _ensure_mps_tensor,
    _f32_to_u32_bits,
    _from_kernel_io,
    _get_torch_shader,
    _make_params_tensor,
    _needs_bf16_bitcast,
    _to_kernel_io,
    _torch_dtype_to_io_name,
)

_OP = "mamba1_block_step"
_SHADER = "mamba1_step.metal"
_TILE = 256  # channels per threadgroup (M1_TILE)


def torch_mamba1_block_step(
    xz: torch.Tensor,
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor | None,
    x_proj_weight: torch.Tensor,
    dt_proj_weight: torch.Tensor,
    A_log: torch.Tensor,
    D: torch.Tensor | None = None,
    *,
    dt_bias: torch.Tensor | None = None,
    conv_activation: str = "silu",
    param_norm_eps: float | None = None,
    param_norm_weight: torch.Tensor | None = None,
    cfg: RuntimeConfig | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Two kernels: the conv update with ``x_proj``, then ``dt_proj`` with the state update."""
    _ensure_mps_tensor(ssm_state, "ssm_state")
    if cfg is None:
        cfg = get_config()
    f32 = torch.float32
    dtype, device = xz.dtype, xz.device
    io_dtype = _torch_dtype_to_io_name(dtype, _OP)
    requested_tier, tier = resolve_tier("torch", cfg)
    bitcast = _needs_bf16_bitcast(io_dtype, tier)
    batch, d_inner, d_state = (int(d) for d in ssm_state.shape)
    groups, width, d_group = (int(d) for d in x_proj_weight.shape)
    conv_width = int(conv_weight.shape[1])

    lib, cache_hit = _get_torch_shader(
        _OP,
        "block_step",
        _SHADER,
        "mamba1_step_ssm",
        effective_tier=tier,
        io_dtype=io_dtype,
        d_state=d_state,
    )
    if cfg.profile_dispatch:
        record_dispatch(
            op_name=_OP,
            pass_kind="block_step",
            framework="torch",
            requested_tier=requested_tier,
            executed_tier=tier,
            execution_path="metal",
            cache_hit=cache_hit,
        )
    if batch == 0:
        out = torch.empty((0, d_inner), dtype=dtype, device=device)
        return out, conv_state.clone(), ssm_state.to(f32, copy=True)

    small = (A_log, D, dt_bias, param_norm_weight)
    wide = any(t is not None and t.dtype != dtype for t in small)
    flags = (
        (conv_bias is not None)
        | (conv_activation != "none") << 1
        | (D is not None) << 2
        | (dt_bias is not None) << 3
        | (param_norm_eps is not None) << 4
        | (param_norm_weight is not None) << 5
        | wide << 6
    )
    values = (
        batch,
        d_group,
        groups,
        width - 2 * d_state,
        conv_width,
        flags,
        _f32_to_u32_bits(float(param_norm_eps or 0.0)),
    )
    params_key = ("mamba1", device, *values)
    params = _TORCH_BLOCK_STEP_PARAMS.get(params_key)
    if params is None:
        params = _make_params_tensor(list(values), device=device)
        if len(_TORCH_BLOCK_STEP_PARAMS) >= 64:
            _TORCH_BLOCK_STEP_PARAMS.clear()
        _TORCH_BLOCK_STEP_PARAMS[params_key] = params

    def io(t: torch.Tensor) -> torch.Tensor:
        return _to_kernel_io(t, bitcast_bf16=bitcast, force_contiguous=True)

    def alloc(*shape: int) -> torch.Tensor:
        return _alloc_kernel_io(shape, orig_dtype=dtype, bitcast_bf16=bitcast, device=device)

    with torch.no_grad():
        xz_k, weight_k = io(xz), io(conv_weight)

        def small_param(t: torch.Tensor | None) -> torch.Tensor:
            if t is None:
                return weight_k  # not read
            return t.to(f32).contiguous() if wide else io(t)

        tiles = _ceil_div(d_group, _TILE)
        x = torch.empty((batch, d_inner), dtype=f32, device=device)
        part = torch.empty((batch, groups * tiles, width), dtype=f32, device=device)
        conv_k = alloc(batch, d_inner, conv_width - 1)
        y_k = alloc(batch, d_inner)
        next_state = torch.empty((batch, d_inner, d_state), dtype=f32, device=device)
        threads = (groups * tiles * _TILE, batch)
        lib.mamba1_step_conv(
            xz_k,
            io(conv_state),
            weight_k,
            io(conv_bias) if conv_bias is not None else weight_k,
            io(x_proj_weight),
            params,
            x,
            conv_k,
            part,
            threads=threads,
            group_size=(_TILE, 1),
        )
        lib.mamba1_step_ssm(
            xz_k,
            x,
            part,
            io(dt_proj_weight),
            *(small_param(t) for t in small),
            ssm_state.to(f32).contiguous(),
            params,
            y_k,
            next_state,
            threads=threads,
            group_size=(_TILE, 1),
        )
        y = _from_kernel_io(y_k, orig_dtype=dtype, bitcast_bf16=bitcast)
        next_conv = _from_kernel_io(conv_k, orig_dtype=dtype, bitcast_bf16=bitcast)
    if cfg.check_faults:
        _check_torch_finite((y, next_state), _OP)
    return y, next_conv, next_state
