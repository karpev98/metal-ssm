"""Static MSL template specialization, ``#include`` resolution, and JIT shader cache."""

from __future__ import annotations

import importlib
import posixpath
import re
import sys
import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from importlib import resources
from typing import Any, Literal

from metal_ssm.config import get_config, normalize_tier, override_config
from metal_ssm.device import TIER_RANK, get_device_info, has_live_metal_device
from metal_ssm.exceptions import ShaderCacheFrozenError, UnsupportedConfigurationError

__all__ = [
    "FrameworkName",
    "IODtypeName",
    "SpecializationKey",
    "clear_shader_cache",
    "get_or_compile_shader",
    "get_shader_cache_size",
    "render_msl_source",
    "warmup",
]

FrameworkName = Literal["mlx", "torch"]
IODtypeName = Literal["fp16", "bf16", "fp32"]

_TIER_TO_ID: dict[str, int] = {
    "TIER_M1": 1,
    "TIER_M2_M4": 2,
    "TIER_M5": 3,
}

_DTYPE_TO_ID: dict[str, int] = {
    "fp16": 0,
    "bf16": 1,
    "fp32": 2,
}

_QUANT_TO_ID: dict[str, int] = {
    "none": 0,
    "int8_sym_g64": 1,
    "uint4_asym_g64": 2,
}

_DEFAULT_SHADER_FILES: dict[str, str] = {
    "causal_conv1d": "causal_conv1d.metal",
    "causal_conv1d_update": "causal_conv1d.metal",
    "rmsnorm_gated": "rmsnorm_gated.metal",
    "mamba2_ssd": "mamba2_ssd.metal",
    "mamba2_step": "mamba2_ssd.metal",
    "mamba2_quant_step": "mamba2_ssd.metal",
    "mamba2_block_step": "mamba2_ssd.metal",
    "gated_deltanet": "gated_deltanet.metal",
    "gated_deltanet_step": "gated_deltanet.metal",
    "gated_deltanet_quant_step": "gated_deltanet.metal",
    "gated_deltanet_block_step": "gated_deltanet.metal",
    "kimi_delta_attention": "kimi_delta.metal",
    "kimi_delta_attention_block_step": "kimi_delta.metal",
    "varlen_tile_map": "varlen_tile_map.metal",
    "rwkv4": "rwkv4.metal",
    "rwkv7": "rwkv7.metal",
    "rwkv7_block_step": "rwkv7.metal",
    "selective_scan": "selective_scan.metal",
    "mamba1_block_step": "mamba1_step.metal",
    "mlstm": "mlstm.metal",
    "slstm": "slstm.metal",
}

_DEFAULT_ENTRY_NAMES: dict[tuple[str, str], str] = {
    ("causal_conv1d", "fwd"): "causal_conv1d_fwd",
    ("causal_conv1d", "prefill"): "causal_conv1d_fwd",
    ("causal_conv1d", "step"): "causal_conv1d_step",
    ("causal_conv1d", "decode"): "causal_conv1d_step",
    ("causal_conv1d_update", "fwd"): "causal_conv1d_step",
    ("causal_conv1d_update", "step"): "causal_conv1d_step",
    ("causal_conv1d", "bwd"): "causal_conv1d_bwd_dx_dw",
    ("causal_conv1d", "bwd_dx_dw"): "causal_conv1d_bwd_dx_dw",
    ("rmsnorm_gated", "fwd"): "rmsnorm_gated_fwd",
    ("rmsnorm_gated", "bwd"): "rmsnorm_gated_bwd",
    ("mamba2_ssd", "fwd"): "mamba2_inter_chunk_scan_fwd",
    ("mamba2_ssd", "inter_chunk_fwd"): "mamba2_inter_chunk_scan_fwd",
    ("mamba2_ssd", "fused_fwd"): "mamba2_fused_chunk_fwd",
    ("mamba2_ssd", "state_scan"): "mamba2_chunk_state_scan",
    ("mamba2_ssd", "costate_scan"): "mamba2_chunk_costate_scan",
    ("mamba2_ssd", "step"): "mamba2_decode_step",
    ("mamba2_ssd", "quant_step"): "mamba2_quant_decode_step",
    ("mamba2_step", "fwd"): "mamba2_decode_step",
    ("mamba2_step", "step"): "mamba2_decode_step",
    ("mamba2_step", "quant_step"): "mamba2_quant_decode_step",
    ("mamba2_quant_step", "fwd"): "mamba2_quant_decode_step",
    ("mamba2_quant_step", "step"): "mamba2_quant_decode_step",
    ("mamba2_quant_step", "quant_step"): "mamba2_quant_decode_step",
    ("mamba2_ssd", "block_step"): "mamba2_block_decode_step",
    ("mamba2_block_step", "fwd"): "mamba2_block_decode_step",
    ("mamba2_block_step", "step"): "mamba2_block_decode_step",
    ("mamba2_block_step", "block_step"): "mamba2_block_decode_step",
    ("mamba2_ssd", "bwd_dh_scan"): "mamba2_bwd_dh_scan",
    ("mamba2_ssd", "bwd"): "mamba2_recompute_bwd",
    ("gated_deltanet", "wy_solve_fwd"): "deltanet_wy_solve_fwd",
    ("gated_deltanet", "fwd"): "deltanet_inter_chunk_fwd",
    ("gated_deltanet", "inter_chunk_fwd"): "deltanet_inter_chunk_fwd",
    ("gated_deltanet", "fused_fwd"): "deltanet_fused_chunk_fwd",
    ("gated_deltanet", "step"): "deltanet_decode_step",
    ("gated_deltanet", "quant_step"): "deltanet_quant_decode_step",
    ("gated_deltanet_step", "fwd"): "deltanet_decode_step",
    ("gated_deltanet_step", "step"): "deltanet_decode_step",
    ("gated_deltanet_step", "quant_step"): "deltanet_quant_decode_step",
    ("gated_deltanet_quant_step", "fwd"): "deltanet_quant_decode_step",
    ("gated_deltanet_quant_step", "step"): "deltanet_quant_decode_step",
    ("gated_deltanet_quant_step", "quant_step"): "deltanet_quant_decode_step",
    ("gated_deltanet", "block_step"): "deltanet_block_decode_step",
    ("gated_deltanet_block_step", "fwd"): "deltanet_block_decode_step",
    ("gated_deltanet_block_step", "step"): "deltanet_block_decode_step",
    ("gated_deltanet_block_step", "block_step"): "deltanet_block_decode_step",
    ("gated_deltanet", "bwd"): "deltanet_recompute_bwd",
    ("kimi_delta_attention", "fwd"): "kda_gram_fwd",
    ("kimi_delta_attention", "bwd"): "kda_gram_bwd",
    ("kimi_delta_attention", "scan_fwd"): "kda_scan_fwd",
    ("kimi_delta_attention", "block_step"): "kda_block_decode_step",
    ("kimi_delta_attention_block_step", "block_step"): "kda_block_decode_step",
    ("varlen_tile_map", "fwd"): "build_varlen_tile_map",
    ("rwkv4", "fwd"): "rwkv4_fwd",
    ("rwkv4", "bwd"): "rwkv4_bwd",
    ("rwkv7", "fwd"): "rwkv7_fwd",
    ("rwkv7", "bwd"): "rwkv7_bwd",
    ("rwkv7", "block_step"): "rwkv7_block_decode_step",
    ("rwkv7_block_step", "fwd"): "rwkv7_block_decode_step",
    ("rwkv7_block_step", "step"): "rwkv7_block_decode_step",
    ("rwkv7_block_step", "block_step"): "rwkv7_block_decode_step",
    ("selective_scan", "fwd"): "selective_scan_fwd",
    ("selective_scan", "bwd"): "selective_scan_bwd",
    ("selective_scan", "step"): "selective_scan_step",
    ("mamba1_block_step", "conv"): "mamba1_step_conv",
    ("mamba1_block_step", "block_step"): "mamba1_step_ssm",
    ("mlstm", "scan_fwd"): "mlstm_scan_fwd",
    ("mlstm", "scan_bwd"): "mlstm_scan_bwd",
    ("slstm", "fwd"): "slstm_fwd",
    ("slstm", "bwd"): "slstm_bwd",
}

_LOCAL_INCLUDE_RE = re.compile(r'^\s*#\s*include\s+"([^"]+)"\s*$')
_PRAGMA_ONCE_RE = re.compile(r"^\s*#\s*pragma\s+once\b.*$")


@dataclass(frozen=True)
class SpecializationKey:
    """Immutable shader specialization key restricted strictly to static structural constants."""

    framework: FrameworkName
    op_name: str
    pass_kind: str
    effective_tier: str
    io_dtype: IODtypeName
    head_dim: int = 64
    d_state: int = 64
    chunk_size: int = 64
    conv_width: int = 4
    state_quant_mode: str = "none"
    has_varlen: bool = False
    has_silu: bool = True
    norm_before_gate: bool = True

    def __post_init__(self) -> None:
        if self.framework not in ("mlx", "torch"):
            raise UnsupportedConfigurationError(
                f"Invalid SpecializationKey.framework={self.framework!r}; "
                "expected 'mlx' or 'torch'.",
                framework=str(self.framework),
                reason="invalid_specialization_framework",
            )
        norm_tier = normalize_tier(self.effective_tier)
        if norm_tier is None:
            raise UnsupportedConfigurationError(
                f"Invalid SpecializationKey.effective_tier={self.effective_tier!r}.",
                tier=str(self.effective_tier),
                reason="invalid_specialization_tier",
            )
        object.__setattr__(self, "effective_tier", norm_tier)

        if self.io_dtype not in _DTYPE_TO_ID:
            raise UnsupportedConfigurationError(
                f"Invalid SpecializationKey.io_dtype={self.io_dtype!r}; "
                "expected 'fp16', 'bf16', or 'fp32'.",
                dtype=str(self.io_dtype),
                reason="invalid_specialization_dtype",
            )
        if self.state_quant_mode not in _QUANT_TO_ID:
            raise UnsupportedConfigurationError(
                f"Invalid SpecializationKey.state_quant_mode={self.state_quant_mode!r}.",
                reason="invalid_specialization_quant_mode",
            )
        if self.head_dim < 1 or self.d_state < 1 or self.chunk_size < 1 or self.conv_width < 1:
            raise UnsupportedConfigurationError(
                "SpecializationKey dimensions (head_dim, d_state, chunk_size, conv_width) "
                "must all be >= 1.",
                op=self.op_name,
                reason="invalid_specialization_dimensions",
            )


def _resolve_shader_file(key: SpecializationKey, shader_file: str) -> str:
    if shader_file:
        return shader_file
    return _DEFAULT_SHADER_FILES.get(key.op_name, f"{key.op_name}.metal")


def _resolve_entry_name(key: SpecializationKey, entry_name: str) -> str:
    if entry_name:
        return entry_name
    return _DEFAULT_ENTRY_NAMES.get((key.op_name, key.pass_kind), f"{key.op_name}_{key.pass_kind}")


def _read_shader_resource(rel_path: str) -> str:
    norm_path = posixpath.normpath(rel_path).lstrip("/")
    root = resources.files("metal_ssm._shaders")
    target: Any = root
    for part in norm_path.split("/"):
        target = target.joinpath(part)
    try:
        return str(target.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Embedded MSL shader resource {norm_path!r} not found in metal_ssm._shaders."
        ) from exc


def _expand_local_includes(rel_path: str, seen_includes: set[str]) -> str:
    norm_path = posixpath.normpath(rel_path).lstrip("/")
    raw_text = _read_shader_resource(norm_path)
    parent_dir = posixpath.dirname(norm_path)
    out_lines: list[str] = []

    for line in raw_text.splitlines():
        if _PRAGMA_ONCE_RE.match(line):
            continue
        match = _LOCAL_INCLUDE_RE.match(line)
        if match is None:
            out_lines.append(line)
            continue

        inc_target = match.group(1)
        candidates = [posixpath.normpath(inc_target)]
        if parent_dir:
            candidates.append(posixpath.normpath(posixpath.join(parent_dir, inc_target)))

        resolved_inc: str | None = None
        for cand in candidates:
            try:
                _read_shader_resource(cand)
                resolved_inc = cand
                break
            except FileNotFoundError:
                continue

        if resolved_inc is None:
            raise FileNotFoundError(
                f"Unable to resolve local MSL #include {inc_target!r} from {norm_path!r}."
            )

        if resolved_inc in seen_includes:
            continue
        seen_includes.add(resolved_inc)
        out_lines.append(f"// --- begin inlined {resolved_inc} ---")
        out_lines.append(_expand_local_includes(resolved_inc, seen_includes))
        out_lines.append(f"// --- end inlined {resolved_inc} ---")

    return "\n".join(out_lines)


def _render_macro_preamble(key: SpecializationKey) -> str:
    torch_kernel = 1 if key.framework == "torch" else 0
    tier_id = _TIER_TO_ID[key.effective_tier]
    io_dtype_id = _DTYPE_TO_ID[key.io_dtype]
    state_quant_id = _QUANT_TO_ID[key.state_quant_mode]
    b_out = min(key.head_dim, max(1, 2048 // key.d_state))
    has_varlen = 1 if key.has_varlen else 0
    has_silu = 1 if key.has_silu else 0
    norm_before_gate = 1 if key.norm_before_gate else 0

    lines = [
        f"#define METAL_SSM_TORCH_KERNEL {torch_kernel}",
        f"#define TIER_ID {tier_id}",
        f"#define IO_DTYPE_ID {io_dtype_id}",
        f"#define HEAD_DIM {int(key.head_dim)}",
        f"#define D_STATE {int(key.d_state)}",
        f"#define CHUNK_SIZE {int(key.chunk_size)}",
        f"#define B_OUT {int(b_out)}",
        f"#define CONV_WIDTH {int(key.conv_width)}",
        f"#define STATE_QUANT_ID {state_quant_id}",
        f"#define HAS_VARLEN {has_varlen}",
        f"#define HAS_SILU {has_silu}",
        f"#define NORM_BEFORE_GATE {norm_before_gate}",
    ]
    return "\n".join(lines)


def render_msl_source(
    key: SpecializationKey,
    *,
    shader_file: str = "",
    entry_name: str = "",
    mlx_body: str = "",
) -> tuple[str, str]:
    """Render specialized MSL source for ``key``.

    Returns ``(header_src, mlx_body)`` when ``key.framework == 'mlx'`` or
    ``(full_msl_src, resolved_entry_name)`` when ``key.framework == 'torch'``.
    """
    resolved_file = _resolve_shader_file(key, shader_file)
    resolved_entry = _resolve_entry_name(key, entry_name)
    preamble = _render_macro_preamble(key)
    expanded_shader = _expand_local_includes(resolved_file, seen_includes={resolved_file})
    combined = f"{preamble}\n\n{expanded_shader}\n"

    if key.framework == "mlx":
        return combined, mlx_body
    return combined, resolved_entry


_cache_lock = threading.RLock()
_shader_cache: dict[tuple[SpecializationKey, str], Any] = {}


def get_or_compile_shader(
    key: SpecializationKey,
    *,
    shader_file: str = "",
    entry_name: str = "",
    compiler_fn: Callable[[str, str], Any],
    mlx_body: str = "",
) -> tuple[Any, bool]:
    """Return ``(compiled_shader, cache_hit)`` for ``key``, compiling on miss unless frozen."""
    resolved_entry = _resolve_entry_name(key, entry_name)
    cache_key = (key, resolved_entry)

    with _cache_lock:
        cached = _shader_cache.get(cache_key)
        if cached is not None:
            return cached, True

        if get_config().freeze_cache:
            raise ShaderCacheFrozenError(key=key)

        src_a, src_b = render_msl_source(
            key,
            shader_file=shader_file,
            entry_name=resolved_entry,
            mlx_body=mlx_body,
        )
        compiled = compiler_fn(src_a, src_b)
        _shader_cache[cache_key] = compiled
        return compiled, False


def clear_shader_cache() -> None:
    """Clear all process-local compiled shader handles."""
    with _cache_lock:
        _shader_cache.clear()


def get_shader_cache_size() -> int:
    """Return the number of compiled shader entries currently cached in memory."""
    with _cache_lock:
        return len(_shader_cache)


def _is_blocked(mod_name: str) -> bool:
    return mod_name in sys.modules and sys.modules[mod_name] is None


def _mamba1_step_shapes(d_state: int, conv_width: int) -> list[tuple[int, ...]]:
    """Shapes of the positional arguments of ``ops.mamba1_block_step`` for one channel."""
    kw = max(2, conv_width)
    return [
        (1, 2),
        (1, 1, kw - 1),
        (1, 1, d_state),
        (1, kw),
        (1,),
        (1 + 2 * d_state, 1),
        (1, 1),
    ] + [
        (1, d_state),
        (1,),
    ]


def _warmup_mlx_single(
    ops_mod: Any,
    mx: Any,
    *,
    io_dtype: IODtypeName,
    head_dim: int = 64,
    d_state: int = 64,
    conv_width: int = 4,
    has_silu: bool = True,
    norm_before_gate: bool = True,
    op_filter: str | None = None,
) -> None:
    dtype_map = {
        "fp16": mx.float16,
        "bf16": mx.bfloat16,
        "fp32": mx.float32,
    }
    mx_dtype = dtype_map[io_dtype]
    activation: Literal["silu", "none"] = "silu" if has_silu else "none"

    if op_filter in (None, "causal_conv1d"):
        x = mx.zeros((1, 8, 8), dtype=mx_dtype)
        w = mx.zeros((8, conv_width), dtype=mx_dtype)
        b = mx.zeros((8,), dtype=mx_dtype)

        def _conv_loss(inp: Any, weight: Any, bias: Any) -> Any:
            y = ops_mod.causal_conv1d(inp, weight, bias, activation=activation)
            return mx.sum(y)

        loss, grads = mx.value_and_grad(_conv_loss, argnums=(0, 1, 2))(x, w, b)
        mx.eval(loss, grads)

    if op_filter in (None, "causal_conv1d", "causal_conv1d_update"):
        x_step = mx.zeros((1, 8), dtype=mx_dtype)
        state = mx.zeros((1, 8, max(1, conv_width - 1)), dtype=mx_dtype)
        w = mx.zeros((8, conv_width), dtype=mx_dtype)
        b = mx.zeros((8,), dtype=mx_dtype)
        out_step, next_state = ops_mod.causal_conv1d_update(
            x_step, state, w, b, activation=activation
        )
        mx.eval(out_step, next_state)

    if op_filter in (None, "rmsnorm_gated"):
        x_norm = mx.ones((2, 64), dtype=mx_dtype)
        z_norm = mx.ones((2, 64), dtype=mx_dtype)
        w_norm = mx.ones((64,), dtype=mx_dtype)

        def _norm_loss(inp: Any, gate: Any, weight: Any) -> Any:
            y = ops_mod.rmsnorm_gated(
                inp, gate, weight, group_size=64, norm_before_gate=norm_before_gate
            )
            return mx.sum(y)

        loss_n, grads_n = mx.value_and_grad(_norm_loss, argnums=(0, 1, 2))(x_norm, z_norm, w_norm)
        mx.eval(loss_n, grads_n)

    if op_filter in (None, "mamba2_ssd", "mamba2_step", "mamba2_block_step"):
        try:
            x_m = mx.zeros((1, 64, 2, head_dim), dtype=mx_dtype)
            dt_m = mx.ones((1, 64, 2), dtype=mx_dtype) * 0.05
            a_m = mx.ones((2,), dtype=mx.float32) * -1.0
            b_m = mx.zeros((1, 64, 1, d_state), dtype=mx_dtype)
            c_m = mx.zeros((1, 64, 1, d_state), dtype=mx_dtype)
            d_m = mx.ones((2,), dtype=mx_dtype)

            for disable_fused in (False, True):
                with override_config(disable_fused_tiles=disable_fused):

                    def _ssd_loss(xm: Any, dtm: Any, bm: Any, cm: Any) -> Any:
                        ym = ops_mod.mamba2_ssd(xm, dtm, a_m, bm, cm, D=d_m, chunk_size=64)
                        return mx.sum(ym)

                    loss_m, grads_m = mx.value_and_grad(_ssd_loss, argnums=(0, 1, 2, 3))(
                        x_m, dt_m, b_m, c_m
                    )
                    mx.eval(loss_m, grads_m)

            st_m = mx.zeros((1, 2, head_dim, d_state), dtype=mx_dtype)
            out_ms, next_ms = ops_mod.mamba2_step(
                x_m[:, 0], dt_m[:, 0], a_m, b_m[:, 0], c_m[:, 0], st_m, D=d_m
            )
            mx.eval(out_ms, next_ms)

            conv_ch = 2 * head_dim + 2 * d_state
            blk_m = ops_mod.mamba2_block_step(
                mx.zeros((1, 2 * head_dim + conv_ch + 2), dtype=mx_dtype),
                mx.zeros((1, conv_ch, 3), dtype=mx_dtype),
                st_m,
                mx.zeros((conv_ch, 4), dtype=mx_dtype),
                None,
                a_m,
                d_m,
            )
            mx.eval(blk_m)
        except UnsupportedConfigurationError:
            pass

    if op_filter in (
        None,
        "gated_deltanet",
        "gated_deltanet_step",
        "gated_deltanet_block_step",
    ):
        try:
            q_d = mx.zeros((1, 64, 1, d_state), dtype=mx_dtype)
            k_d = mx.zeros((1, 64, 1, d_state), dtype=mx_dtype)
            v_d = mx.zeros((1, 64, 2, head_dim), dtype=mx_dtype)
            g_d = mx.ones((1, 64, 2), dtype=mx_dtype) * -0.1
            beta_d = mx.ones((1, 64, 2), dtype=mx_dtype) * 0.5

            for disable_fused in (False, True):
                with override_config(disable_fused_tiles=disable_fused):

                    def _dn_loss(qd: Any, kd: Any, vd: Any, gd: Any, bd: Any) -> Any:
                        yd = ops_mod.gated_deltanet(qd, kd, vd, gd, bd, chunk_size=64)
                        return mx.sum(yd)

                    loss_d, grads_d = mx.value_and_grad(_dn_loss, argnums=(0, 1, 2, 3, 4))(
                        q_d, k_d, v_d, g_d, beta_d
                    )
                    mx.eval(loss_d, grads_d)

            st_d = mx.zeros((1, 2, d_state, head_dim), dtype=mx_dtype)
            out_ds, next_ds = ops_mod.gated_deltanet_step(
                q_d[:, 0], k_d[:, 0], v_d[:, 0], g_d[:, 0], beta_d[:, 0], st_d
            )
            mx.eval(out_ds, next_ds)

            qkv_ch = 2 * d_state + 2 * head_dim
            blk_d = ops_mod.gated_deltanet_block_step(
                mx.zeros((1, qkv_ch), dtype=mx_dtype),
                g_d[:, 0],
                beta_d[:, 0],
                mx.zeros((1, qkv_ch, 3), dtype=mx_dtype),
                st_d,
                mx.zeros((qkv_ch, 4), dtype=mx_dtype),
            )
            mx.eval(blk_d)
        except UnsupportedConfigurationError:
            pass

    if op_filter in (None, "mamba1_block_step"):
        m1_shapes = _mamba1_step_shapes(min(d_state, 16), conv_width)
        try:
            mx.eval(ops_mod.mamba1_block_step(*(mx.zeros(s, dtype=mx_dtype) for s in m1_shapes)))
        except UnsupportedConfigurationError:
            pass

    if op_filter in (None, "kimi_delta_attention", "kimi_delta_attention_block_step"):
        try:

            def _kda_loss(*args: Any) -> Any:
                return mx.sum(ops_mod.kimi_delta_attention(*args))

            shapes = [(1, 64, 1, d) for d in (d_state, d_state, head_dim, d_state)]
            seqs = [mx.zeros(s, dtype=mx_dtype) for s in (*shapes, (1, 64, 1))]
            mx.eval(mx.value_and_grad(_kda_loss, argnums=(0, 1, 2, 3, 4))(*seqs))
            kda_ch = 2 * d_state + head_dim
            mx.eval(
                ops_mod.kimi_delta_attention_block_step(
                    mx.zeros((1, kda_ch), dtype=mx_dtype),
                    mx.zeros((1, d_state), dtype=mx_dtype),
                    mx.zeros((1, 1), dtype=mx_dtype),
                    mx.zeros((1, kda_ch, 3), dtype=mx_dtype),
                    mx.zeros((1, 1, d_state, head_dim)),
                    mx.zeros((kda_ch, 4), dtype=mx_dtype),
                )
            )
        except UnsupportedConfigurationError:
            pass


def _warmup_torch_single(
    ops_mod: Any,
    torch_mod: Any,
    *,
    io_dtype: IODtypeName,
    head_dim: int = 64,
    d_state: int = 64,
    conv_width: int = 4,
    has_silu: bool = True,
    norm_before_gate: bool = True,
    op_filter: str | None = None,
) -> None:
    dtype_map = {
        "fp16": torch_mod.float16,
        "bf16": torch_mod.bfloat16,
        "fp32": torch_mod.float32,
    }
    t_dtype = dtype_map[io_dtype]
    activation: Literal["silu", "none"] = "silu" if has_silu else "none"

    if op_filter in (None, "causal_conv1d"):
        x = torch_mod.zeros((1, 8, 8), dtype=t_dtype, device="mps", requires_grad=True)
        w = torch_mod.zeros((8, conv_width), dtype=t_dtype, device="mps", requires_grad=True)
        b = torch_mod.zeros((8,), dtype=t_dtype, device="mps", requires_grad=True)
        y = ops_mod.causal_conv1d(x, w, b, activation=activation)
        y.sum().backward()

    if op_filter in (None, "causal_conv1d", "causal_conv1d_update"):
        with torch_mod.no_grad():
            x_step = torch_mod.zeros((1, 8), dtype=t_dtype, device="mps")
            state = torch_mod.zeros((1, 8, max(1, conv_width - 1)), dtype=t_dtype, device="mps")
            w_step = torch_mod.zeros((8, conv_width), dtype=t_dtype, device="mps")
            b_step = torch_mod.zeros((8,), dtype=t_dtype, device="mps")
            ops_mod.causal_conv1d_update(x_step, state, w_step, b_step, activation=activation)

    if op_filter in (None, "rmsnorm_gated"):
        x_norm = torch_mod.ones((2, 64), dtype=t_dtype, device="mps", requires_grad=True)
        z_norm = torch_mod.ones((2, 64), dtype=t_dtype, device="mps", requires_grad=True)
        w_norm = torch_mod.ones((64,), dtype=t_dtype, device="mps", requires_grad=True)
        y_norm = ops_mod.rmsnorm_gated(
            x_norm, z_norm, w_norm, group_size=64, norm_before_gate=norm_before_gate
        )
        y_norm.sum().backward()

    if op_filter in (None, "mamba2_ssd", "mamba2_step", "mamba2_block_step"):
        try:
            for disable_fused in (False, True):
                with override_config(disable_fused_tiles=disable_fused):
                    x_m = torch_mod.zeros(
                        (1, 64, 2, head_dim), dtype=t_dtype, device="mps", requires_grad=True
                    )
                    dt_m = (
                        (torch_mod.ones((1, 64, 2), dtype=t_dtype, device="mps") * 0.05)
                        .detach()
                        .requires_grad_(True)
                    )
                    a_m = (
                        (torch_mod.ones((2,), dtype=torch_mod.float32, device="mps") * -1.0)
                        .detach()
                        .requires_grad_(True)
                    )
                    b_m = torch_mod.zeros(
                        (1, 64, 1, d_state), dtype=t_dtype, device="mps", requires_grad=True
                    )
                    c_m = torch_mod.zeros(
                        (1, 64, 1, d_state), dtype=t_dtype, device="mps", requires_grad=True
                    )
                    d_m = torch_mod.ones((2,), dtype=t_dtype, device="mps", requires_grad=True)
                    y_m = ops_mod.mamba2_ssd(x_m, dt_m, a_m, b_m, c_m, D=d_m, chunk_size=64)
                    y_m.sum().backward()

            with torch_mod.no_grad():
                st_m = torch_mod.zeros((1, 2, head_dim, d_state), dtype=t_dtype, device="mps")
                ops_mod.mamba2_step(
                    x_m[:, 0].detach(),
                    dt_m[:, 0].detach(),
                    a_m.detach(),
                    b_m[:, 0].detach(),
                    c_m[:, 0].detach(),
                    st_m,
                    D=d_m.detach(),
                )
                conv_ch = 2 * head_dim + 2 * d_state
                ops_mod.mamba2_block_step(
                    torch_mod.zeros((1, 2 * head_dim + conv_ch + 2), dtype=t_dtype, device="mps"),
                    torch_mod.zeros((1, conv_ch, 3), dtype=t_dtype, device="mps"),
                    st_m,
                    torch_mod.zeros((conv_ch, 4), dtype=t_dtype, device="mps"),
                    None,
                    a_m.detach(),
                    d_m.detach(),
                )
        except UnsupportedConfigurationError:
            pass

    if op_filter in (
        None,
        "gated_deltanet",
        "gated_deltanet_step",
        "gated_deltanet_block_step",
    ):
        try:
            for disable_fused in (False, True):
                with override_config(disable_fused_tiles=disable_fused):
                    q_d = torch_mod.zeros(
                        (1, 64, 1, d_state), dtype=t_dtype, device="mps", requires_grad=True
                    )
                    k_d = torch_mod.zeros(
                        (1, 64, 1, d_state), dtype=t_dtype, device="mps", requires_grad=True
                    )
                    v_d = torch_mod.zeros(
                        (1, 64, 2, head_dim), dtype=t_dtype, device="mps", requires_grad=True
                    )
                    g_d = (
                        (torch_mod.ones((1, 64, 2), dtype=t_dtype, device="mps") * -0.1)
                        .detach()
                        .requires_grad_(True)
                    )
                    beta_d = (
                        (torch_mod.ones((1, 64, 2), dtype=t_dtype, device="mps") * 0.5)
                        .detach()
                        .requires_grad_(True)
                    )
                    y_d = ops_mod.gated_deltanet(q_d, k_d, v_d, g_d, beta_d, chunk_size=64)
                    y_d.sum().backward()

            with torch_mod.no_grad():
                st_d = torch_mod.zeros((1, 2, d_state, head_dim), dtype=t_dtype, device="mps")
                ops_mod.gated_deltanet_step(
                    q_d[:, 0].detach(),
                    k_d[:, 0].detach(),
                    v_d[:, 0].detach(),
                    g_d[:, 0].detach(),
                    beta_d[:, 0].detach(),
                    st_d,
                )
                qkv_ch = 2 * d_state + 2 * head_dim
                ops_mod.gated_deltanet_block_step(
                    torch_mod.zeros((1, qkv_ch), dtype=t_dtype, device="mps"),
                    g_d[:, 0].detach(),
                    beta_d[:, 0].detach(),
                    torch_mod.zeros((1, qkv_ch, 3), dtype=t_dtype, device="mps"),
                    st_d,
                    torch_mod.zeros((qkv_ch, 4), dtype=t_dtype, device="mps"),
                )
        except UnsupportedConfigurationError:
            pass

    if op_filter in (None, "mamba1_block_step"):
        m1_shapes = _mamba1_step_shapes(min(d_state, 16), conv_width)
        try:
            ops_mod.mamba1_block_step(
                *(torch_mod.zeros(s, dtype=t_dtype, device="mps") for s in m1_shapes)
            )
        except UnsupportedConfigurationError:
            pass

    if op_filter in (None, "kimi_delta_attention", "kimi_delta_attention_block_step"):
        try:

            def _zeros(*shape: int, grad: bool = False, dtype: Any = t_dtype) -> Any:
                return torch_mod.zeros(shape, dtype=dtype, device="mps", requires_grad=grad)

            y_kda = ops_mod.kimi_delta_attention(
                _zeros(1, 64, 1, d_state, grad=True),
                _zeros(1, 64, 1, d_state, grad=True),
                _zeros(1, 64, 1, head_dim, grad=True),
                _zeros(1, 64, 1, d_state, grad=True),
                _zeros(1, 64, 1, grad=True),
            )
            y_kda.sum().backward()
            ops_mod.kimi_delta_attention(
                *(_zeros(1, 64, 1, d) for d in (d_state, d_state, head_dim, d_state)),
                _zeros(1, 64, 1),
            )
            ch = 2 * d_state + head_dim
            ops_mod.kimi_delta_attention_block_step(
                _zeros(1, ch),
                _zeros(1, d_state),
                _zeros(1, 1),
                _zeros(1, ch, 3),
                _zeros(1, 1, d_state, head_dim, dtype=torch_mod.float32),
                _zeros(ch, 4),
            )
        except UnsupportedConfigurationError:
            pass


def warmup(configs: Iterable[SpecializationKey] | None = None) -> int:
    """Pre-compile and cache shaders for ``configs`` (or canonical ``chunk_size=64`` shapes).

    Returns the number of cached shader specializations after warmup.
    """
    dev_info = get_device_info()

    try:
        ops_mod: Any = importlib.import_module("metal_ssm.ops")
    except ImportError:
        ops_mod = None

    live_gpu = has_live_metal_device()

    mx: Any = None
    if live_gpu and not _is_blocked("mlx") and not _is_blocked("mlx.core"):
        try:
            cand_mx = importlib.import_module("mlx.core")
            if cand_mx.metal.is_available():
                mx = cand_mx
        except (ImportError, AttributeError, RuntimeError, OSError):
            mx = None

    torch_mod: Any = None
    if live_gpu and not _is_blocked("torch"):
        try:
            cand_torch = importlib.import_module("torch")
            if cand_torch.backends.mps.is_available():
                torch_mod = cand_torch
        except (ImportError, AttributeError, RuntimeError, OSError):
            torch_mod = None

    active_cfg = get_config()

    if configs is None:
        if ops_mod is None:
            return get_shader_cache_size()
        with override_config(
            disabled_ops=frozenset(),
            force_tier=active_cfg.force_tier,
            freeze_cache=False,
            check_faults=False,
            profile_dispatch=False,
        ):
            io_dtypes: tuple[IODtypeName, ...] = ("fp16", "bf16", "fp32")
            for io_dt in io_dtypes:
                for conv_w in (3, 4):
                    if mx is not None:
                        _warmup_mlx_single(
                            ops_mod,
                            mx,
                            io_dtype=io_dt,
                            conv_width=conv_w,
                            has_silu=True,
                            norm_before_gate=True,
                            op_filter="causal_conv1d",
                        )
                    if torch_mod is not None:
                        _warmup_torch_single(
                            ops_mod,
                            torch_mod,
                            io_dtype=io_dt,
                            conv_width=conv_w,
                            has_silu=True,
                            norm_before_gate=True,
                            op_filter="causal_conv1d",
                        )
                for op_fam in ("rmsnorm_gated", "mamba2_ssd", "gated_deltanet"):
                    if mx is not None:
                        _warmup_mlx_single(
                            ops_mod,
                            mx,
                            io_dtype=io_dt,
                            head_dim=64,
                            d_state=64,
                            conv_width=4,
                            has_silu=True,
                            norm_before_gate=True,
                            op_filter=op_fam,
                        )
                    if torch_mod is not None:
                        _warmup_torch_single(
                            ops_mod,
                            torch_mod,
                            io_dtype=io_dt,
                            head_dim=64,
                            d_state=64,
                            conv_width=4,
                            has_silu=True,
                            norm_before_gate=True,
                            op_filter=op_fam,
                        )
        if torch_mod is not None:
            torch_mod.mps.synchronize()
        return get_shader_cache_size()

    for key in configs:
        if TIER_RANK[key.effective_tier] > TIER_RANK[dev_info.detected_tier]:
            raise UnsupportedConfigurationError(
                f"Cannot warm up {key.effective_tier} on {dev_info.detected_tier} host.",
                framework=key.framework,
                tier=key.effective_tier,
                reason="warmup_tier_exceeds_detected_tier",
            )
        if ops_mod is not None and key.op_name in (
            "causal_conv1d",
            "causal_conv1d_update",
            "rmsnorm_gated",
            "mamba2_ssd",
            "mamba2_step",
            "mamba2_block_step",
            "mamba1_block_step",
            "gated_deltanet",
            "gated_deltanet_step",
            "gated_deltanet_block_step",
            "kimi_delta_attention",
            "kimi_delta_attention_block_step",
        ):
            with override_config(
                disabled_ops=frozenset(),
                force_tier=key.effective_tier,
                freeze_cache=False,
                check_faults=False,
                profile_dispatch=False,
            ):
                if key.framework == "mlx" and mx is not None:
                    _warmup_mlx_single(
                        ops_mod,
                        mx,
                        io_dtype=key.io_dtype,
                        head_dim=key.head_dim,
                        d_state=key.d_state,
                        conv_width=key.conv_width,
                        has_silu=key.has_silu,
                        norm_before_gate=key.norm_before_gate,
                        op_filter=key.op_name,
                    )
                elif key.framework == "torch" and torch_mod is not None:
                    _warmup_torch_single(
                        ops_mod,
                        torch_mod,
                        io_dtype=key.io_dtype,
                        head_dim=key.head_dim,
                        d_state=key.d_state,
                        conv_width=key.conv_width,
                        has_silu=key.has_silu,
                        norm_before_gate=key.norm_before_gate,
                        op_filter=key.op_name,
                    )
        elif key.framework == "torch" and torch_mod is not None:
            with override_config(freeze_cache=False):
                get_or_compile_shader(
                    key,
                    compiler_fn=lambda src, _entry: torch_mod.mps.compile_shader(src),
                )

    if torch_mod is not None:
        torch_mod.mps.synchronize()
    return get_shader_cache_size()
