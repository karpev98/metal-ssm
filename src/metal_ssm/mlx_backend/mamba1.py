"""The fused Mamba-1 block decode step on MLX."""

from __future__ import annotations

from typing import Any

import mlx.core as mx

from metal_ssm.config import RuntimeConfig, get_config
from metal_ssm.device import resolve_tier
from metal_ssm.mlx_backend.dispatch import (
    _MLX_BLOCK_STEP_PARAMS,
    _ceil_div,
    _check_mlx_finite,
    _f32_to_u32_bits,
    _mlx_dtype_to_io_name,
    _needs_bf16_bitcast,
    _to_kernel_io,
)
from metal_ssm.shader_cache import IODtypeName, SpecializationKey, get_or_compile_shader
from metal_ssm.telemetry import record_dispatch

_OP = "mamba1_block_step"
_TILE = 256  # channels per threadgroup (M1_TILE)

_CONV_BODY = """
threadgroup float _ma_s_x[M1_TILE];
mamba1_step_conv_impl(
    MA_IO_CONST_PTR(xz), MA_IO_CONST_PTR(conv_state), MA_IO_CONST_PTR(conv_weight),
    MA_IO_CONST_PTR(conv_bias), MA_IO_CONST_PTR(x_proj), params, x, MA_IO_PTR(next_conv), part,
    threadgroup_position_in_grid.xy, thread_position_in_threadgroup.x, _ma_s_x);
"""

_SSM_BODY = """
threadgroup float _ma_s_p[M1_MAX_PROJ + 3u];
mamba1_step_ssm_impl(
    MA_IO_CONST_PTR(xz), x, part, MA_IO_CONST_PTR(dt_proj), a_log, d_skip, dt_bias, norm_weight,
    state_in, params, MA_IO_PTR(y), next_state,
    threadgroup_position_in_grid.xy, thread_position_in_threadgroup.x, _ma_s_p);
"""

# pass -> (entry point, inputs, outputs, body)
_KERNELS: dict[str, tuple[str, list[str], list[str], str]] = {
    "conv": (
        "mamba1_step_conv",
        ["xz", "conv_state", "conv_weight", "conv_bias", "x_proj", "params"],
        ["x", "next_conv", "part"],
        _CONV_BODY,
    ),
    "block_step": (
        "mamba1_step_ssm",
        [
            "xz",
            "x",
            "part",
            "dt_proj",
            "a_log",
            "d_skip",
            "dt_bias",
            "norm_weight",
            "state_in",
            "params",
        ],
        ["y", "next_state"],
        _SSM_BODY,
    ),
}


def _kernel(pass_kind: str, tier: str, io_dtype: IODtypeName, d_state: int) -> tuple[Any, bool]:
    entry, inputs, outputs, body = _KERNELS[pass_kind]

    def compile_kernel(header: str, source: str) -> Any:
        return mx.fast.metal_kernel(
            name=f"ma_{entry}_{tier.lower()}_{io_dtype}_n{d_state}",
            input_names=inputs,
            output_names=outputs,
            source=source,
            header=header,
            ensure_row_contiguous=True,
        )

    return get_or_compile_shader(
        SpecializationKey(
            framework="mlx",
            op_name=_OP,
            pass_kind=pass_kind,
            effective_tier=tier,
            io_dtype=io_dtype,
            d_state=d_state,
        ),
        shader_file="mamba1_step.metal",
        entry_name=entry,
        compiler_fn=compile_kernel,
        mlx_body=body,
    )


def mlx_mamba1_block_step(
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
    conv_activation: str = "silu",
    param_norm_eps: float | None = None,
    param_norm_weight: Any | None = None,
    cfg: RuntimeConfig | None = None,
) -> tuple[Any, Any, Any]:
    """Two kernels: the conv update with ``x_proj``, then ``dt_proj`` with the state update."""
    if cfg is None:
        cfg = get_config()
    f32, dtype = mx.float32, xz.dtype
    io_dtype = _mlx_dtype_to_io_name(dtype, _OP)
    requested_tier, tier = resolve_tier("mlx", cfg)
    bitcast = _needs_bf16_bitcast(io_dtype, tier)
    kernel_dtype = mx.uint16 if bitcast else dtype
    batch, d_inner, d_state = ssm_state.shape
    groups, width, d_group = x_proj_weight.shape
    conv_width = conv_weight.shape[1]

    conv_kernel, _ = _kernel("conv", tier, io_dtype, d_state)
    ssm_kernel, cache_hit = _kernel("block_step", tier, io_dtype, d_state)
    if cfg.profile_dispatch:
        record_dispatch(
            op_name=_OP,
            pass_kind="block_step",
            framework="mlx",
            requested_tier=requested_tier,
            executed_tier=tier,
            execution_path="metal",
            cache_hit=cache_hit,
        )
    if batch == 0:
        return mx.zeros((0, d_inner), dtype=dtype), conv_state, ssm_state.astype(f32)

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
    params_key = ("mamba1", *values)
    params = _MLX_BLOCK_STEP_PARAMS.get(params_key)
    if params is None:
        params = mx.array(values, dtype=mx.uint32)
        mx.eval(params)
        if len(_MLX_BLOCK_STEP_PARAMS) >= 64:
            _MLX_BLOCK_STEP_PARAMS.clear()
        _MLX_BLOCK_STEP_PARAMS[params_key] = params

    def io(t: Any) -> Any:
        return _to_kernel_io(t, bitcast_bf16=bitcast, force_contiguous=bitcast)

    xz_k, weight_k = io(xz), io(conv_weight)

    def small_param(t: Any | None) -> Any:
        if t is None:
            return weight_k  # not read
        return t.astype(f32) if wide else io(t)

    tiles = _ceil_div(d_group, _TILE)
    grid, threadgroup = (groups * tiles * _TILE, batch, 1), (_TILE, 1, 1)
    x, next_conv, part = conv_kernel(
        inputs=[
            xz_k,
            io(conv_state),
            weight_k,
            io(conv_bias) if conv_bias is not None else weight_k,
            io(x_proj_weight),
            params,
        ],
        grid=grid,
        threadgroup=threadgroup,
        output_shapes=[
            (batch, d_inner),
            (batch, d_inner, conv_width - 1),
            (batch, groups * tiles, width),
        ],
        output_dtypes=[f32, kernel_dtype, f32],
    )
    y, next_state = ssm_kernel(
        inputs=[
            xz_k,
            x,
            part,
            io(dt_proj_weight),
            *(small_param(t) for t in small),
            ssm_state.astype(f32),
            params,
        ],
        grid=grid,
        threadgroup=threadgroup,
        output_shapes=[(batch, d_inner), (batch, d_inner, d_state)],
        output_dtypes=[kernel_dtype, f32],
    )
    if bitcast:
        y, next_conv = y.view(dtype), next_conv.view(dtype)
    if cfg.check_faults:
        _check_mlx_finite((y, next_state), _OP)
    return y, next_conv, next_state
