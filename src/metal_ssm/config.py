"""Runtime configuration, environment parsing, and rollback controls."""

from __future__ import annotations

import os
import threading
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any, Literal

from metal_ssm.exceptions import UnsupportedConfigurationError

__all__ = [
    "CheckpointPolicy",
    "Fp32MatmulPrecision",
    "QuantMode",
    "RuntimeConfig",
    "TierName",
    "get_config",
    "is_op_disabled",
    "normalize_tier",
    "override_config",
    "should_use_fused_tiles",
]

TierName = Literal["TIER_M1", "TIER_M2_M4", "TIER_M5"]
QuantMode = Literal["none", "int8_sym_g64"]
Fp32MatmulPrecision = Literal["highest", "high"]

_VALID_FP32_MATMUL_PRECISIONS: frozenset[str] = frozenset({"highest", "high"})

VALID_DISABLE_OPS: frozenset[str] = frozenset(
    {
        "all",
        "causal_conv1d",
        "causal_conv1d_update",
        "rmsnorm_gated",
        "mamba1_block_step",
        "mamba2_ssd",
        "mamba2_step",
        "mamba2_block_step",
        "mamba2_quant_step",
        "gated_deltanet",
        "gated_deltanet_step",
        "gated_deltanet_block_step",
        "gated_deltanet_quant_step",
        "kimi_delta_attention",
        "kimi_delta_attention_block_step",
        "linear",
        "mlstm",
        "rwkv4",
        "rwkv7",
        "rwkv7_block_step",
        "selective_scan",
        "selective_scan_step",
        "slstm",
    }
)

_STEP_OP_PARENTS: dict[str, str] = {
    "causal_conv1d_update": "causal_conv1d",
    "mamba1_block_step": "selective_scan",
    "mamba2_step": "mamba2_ssd",
    "mamba2_block_step": "mamba2_ssd",
    "mamba2_quant_step": "mamba2_ssd",
    "gated_deltanet_step": "gated_deltanet",
    "gated_deltanet_quant_step": "gated_deltanet",
    "gated_deltanet_block_step": "gated_deltanet",
    "kimi_delta_attention_block_step": "kimi_delta_attention",
    "rwkv7_block_step": "rwkv7",
    "selective_scan_step": "selective_scan",
}

_TIER_ALIASES: dict[str, TierName] = {
    "M1": "TIER_M1",
    "TIER_M1": "TIER_M1",
    "M2_M4": "TIER_M2_M4",
    "M2-M4": "TIER_M2_M4",
    "TIER_M2_M4": "TIER_M2_M4",
    "M5": "TIER_M5",
    "TIER_M5": "TIER_M5",
}

_TRUTHY_VALUES: frozenset[str] = frozenset({"1", "true", "yes", "on"})
_FALSY_VALUES: frozenset[str] = frozenset({"0", "false", "no", "off", ""})


def normalize_tier(value: str | None) -> TierName | None:
    """Normalize hardware tier identifiers and short aliases (e.g. ``M1`` -> ``TIER_M1``)."""
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    normalized = _TIER_ALIASES.get(stripped.upper())
    if normalized is None:
        raise UnsupportedConfigurationError(
            f"Unknown hardware tier {value!r}; expected one of TIER_M1, TIER_M2_M4, TIER_M5 "
            "(or short aliases M1, M2_M4, M5).",
            tier=value,
            reason="invalid_tier",
        )
    return normalized


def _parse_bool_env(name: str, raw: str | None) -> bool:
    if raw is None:
        return False
    token = raw.strip().lower()
    if token in _TRUTHY_VALUES:
        return True
    if token in _FALSY_VALUES:
        return False
    raise UnsupportedConfigurationError(
        f"Invalid boolean value {raw!r} for {name}; expected 0/1 or true/false.",
        reason=f"invalid_env_{name.lower()}",
    )


def _normalize_fp32_matmul_precision(value: str | None) -> Fp32MatmulPrecision:
    if value is None:
        return "highest"
    token = value.strip().lower()
    if not token:
        return "highest"
    if token not in _VALID_FP32_MATMUL_PRECISIONS:
        raise UnsupportedConfigurationError(
            f"Invalid fp32_matmul_precision {value!r}; expected 'highest' (full fp32) "
            "or 'high' (allow TF32 matmuls on GPUs that support them).",
            reason="invalid_fp32_matmul_precision",
        )
    return token  # type: ignore[return-value]


def _normalize_chunk_block_mb(value: object) -> int | None:
    """``None`` / ``0`` / empty: no cap; otherwise a positive number of MiB."""
    if value is None:
        return None
    if isinstance(value, str):
        token = value.strip()
        if not token:
            return None
        try:
            value = int(token)
        except ValueError:
            value = -1
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise UnsupportedConfigurationError(
            f"Invalid chunk_block_mb {value!r}; expected a non-negative integer number of "
            "MiB (0 or unset: no cap).",
            reason="invalid_chunk_block_mb",
        )
    return value or None


def _normalize_disabled_ops(value: str | Iterable[str] | None) -> frozenset[str]:
    if value is None:
        return frozenset()
    if isinstance(value, str):
        raw_tokens = [tok.strip().lower() for tok in value.split(",") if tok.strip()]
    else:
        raw_tokens = [str(tok).strip().lower() for tok in value if str(tok).strip()]
    for tok in raw_tokens:
        if tok not in VALID_DISABLE_OPS:
            raise UnsupportedConfigurationError(
                f"Unknown operator {tok!r} in disabled_ops; "
                f"valid values: {sorted(VALID_DISABLE_OPS)}.",
                op=tok,
                reason="unknown_disable_op",
            )
    return frozenset(raw_tokens)


@dataclass(frozen=True)
class CheckpointPolicy:
    """Chunk-boundary state checkpoint compression policy for training passes."""

    quant_mode: QuantMode = "none"
    anchor_every_n_chunks: int = 8
    seed: int = 0

    def __post_init__(self) -> None:
        if self.quant_mode not in ("none", "int8_sym_g64"):
            raise UnsupportedConfigurationError(
                f"Unsupported training checkpoint quant_mode={self.quant_mode!r}; "
                "expected 'none' or 'int8_sym_g64'.",
                reason="invalid_checkpoint_quant_mode",
            )
        if self.anchor_every_n_chunks < 1:
            raise UnsupportedConfigurationError(
                f"anchor_every_n_chunks must be >= 1, got {self.anchor_every_n_chunks}.",
                reason="invalid_anchor_every_n_chunks",
            )


@dataclass(frozen=True)
class RuntimeConfig:
    """Immutable snapshot of runtime rollback switches and diagnostic flags."""

    disabled_ops: frozenset[str] = frozenset()
    force_tier: str | None = None
    disable_fused_tiles: bool = False
    disable_state_quant: bool = False
    freeze_cache: bool = False
    check_faults: bool = False
    profile_dispatch: bool = False
    fp32_matmul_precision: Fp32MatmulPrecision = "highest"
    chunk_block_mb: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "disabled_ops", _normalize_disabled_ops(self.disabled_ops))
        object.__setattr__(self, "force_tier", normalize_tier(self.force_tier))
        object.__setattr__(
            self,
            "fp32_matmul_precision",
            _normalize_fp32_matmul_precision(self.fp32_matmul_precision),
        )
        object.__setattr__(self, "chunk_block_mb", _normalize_chunk_block_mb(self.chunk_block_mb))


class _ConfigThreadLocal(threading.local):
    def __init__(self) -> None:
        super().__init__()
        self.overrides: list[dict[str, Any]] = []


_thread_local = _ConfigThreadLocal()
_env_cache_lock = threading.Lock()
_cached_env_snapshot: tuple[str | None, ...] | None = None
_cached_env_config: RuntimeConfig | None = None


def _read_env_config() -> RuntimeConfig:
    global _cached_env_snapshot, _cached_env_config
    snapshot = (
        os.environ.get("METAL_SSM_DISABLE_OPS"),
        os.environ.get("METAL_SSM_FORCE_TIER"),
        os.environ.get("METAL_SSM_DISABLE_FUSED_TILES"),
        os.environ.get("METAL_SSM_DISABLE_STATE_QUANT"),
        os.environ.get("METAL_SSM_FREEZE_CACHE"),
        os.environ.get("METAL_SSM_CHECK_FAULTS"),
        os.environ.get("METAL_SSM_PROFILE_DISPATCH"),
        os.environ.get("METAL_SSM_FP32_MATMUL_PRECISION"),
        os.environ.get("METAL_SSM_CHUNK_BLOCK_MB"),
    )
    if snapshot == _cached_env_snapshot and _cached_env_config is not None:
        return _cached_env_config

    parsed = RuntimeConfig(
        disabled_ops=_normalize_disabled_ops(snapshot[0]),
        force_tier=normalize_tier(snapshot[1]),
        disable_fused_tiles=_parse_bool_env("METAL_SSM_DISABLE_FUSED_TILES", snapshot[2]),
        disable_state_quant=_parse_bool_env("METAL_SSM_DISABLE_STATE_QUANT", snapshot[3]),
        freeze_cache=_parse_bool_env("METAL_SSM_FREEZE_CACHE", snapshot[4]),
        check_faults=_parse_bool_env("METAL_SSM_CHECK_FAULTS", snapshot[5]),
        profile_dispatch=_parse_bool_env("METAL_SSM_PROFILE_DISPATCH", snapshot[6]),
        fp32_matmul_precision=_normalize_fp32_matmul_precision(snapshot[7]),
        chunk_block_mb=_normalize_chunk_block_mb(snapshot[8]),
    )
    with _env_cache_lock:
        _cached_env_snapshot = snapshot
        _cached_env_config = parsed
    return parsed


_VALID_CONFIG_FIELDS: frozenset[str] = frozenset(
    {
        "disabled_ops",
        "force_pure_reference",
        "force_tier",
        "disable_fused_tiles",
        "disable_state_quant",
        "freeze_cache",
        "check_faults",
        "profile_dispatch",
        "fp32_matmul_precision",
        "chunk_block_mb",
    }
)


def get_config() -> RuntimeConfig:
    """Return the active ``RuntimeConfig`` (environment defaults + thread-local overrides)."""
    base = _read_env_config()
    overrides = _thread_local.overrides
    if not overrides:
        return base
    merged: dict[str, Any] = {}
    for layer in overrides:
        merged.update(layer)
    return replace(base, **merged)


@contextmanager
def override_config(**kwargs: Any) -> Iterator[RuntimeConfig]:
    """Temporarily override ``RuntimeConfig`` fields on the current thread."""
    unknown = set(kwargs.keys()) - _VALID_CONFIG_FIELDS
    if unknown:
        raise TypeError(
            f"Unknown RuntimeConfig override field(s): {sorted(unknown)}; "
            f"valid fields: {sorted(_VALID_CONFIG_FIELDS)}."
        )

    normalized: dict[str, Any] = {}
    if "force_pure_reference" in kwargs:
        normalized["disabled_ops"] = (
            frozenset({"all"}) if bool(kwargs["force_pure_reference"]) else frozenset()
        )
    if "disabled_ops" in kwargs:
        normalized["disabled_ops"] = _normalize_disabled_ops(kwargs["disabled_ops"])
    if "force_tier" in kwargs:
        normalized["force_tier"] = normalize_tier(kwargs["force_tier"])
    if "fp32_matmul_precision" in kwargs:
        normalized["fp32_matmul_precision"] = _normalize_fp32_matmul_precision(
            kwargs["fp32_matmul_precision"]
        )
    if "chunk_block_mb" in kwargs:
        normalized["chunk_block_mb"] = _normalize_chunk_block_mb(kwargs["chunk_block_mb"])
    for bool_field in (
        "disable_fused_tiles",
        "disable_state_quant",
        "freeze_cache",
        "check_faults",
        "profile_dispatch",
    ):
        if bool_field in kwargs:
            normalized[bool_field] = bool(kwargs[bool_field])

    _thread_local.overrides.append(normalized)
    try:
        yield get_config()
    finally:
        _thread_local.overrides.pop()


def is_op_disabled(op_name: str, config: RuntimeConfig | None = None) -> bool:
    """Return ``True`` if ``op_name`` (or ``all``) is disabled in ``config``."""
    cfg = config if config is not None else get_config()
    if not cfg.disabled_ops:
        return False
    if "all" in cfg.disabled_ops:
        return True
    key = op_name.strip().lower()
    if key in cfg.disabled_ops:
        return True
    parent = _STEP_OP_PARENTS.get(key)
    return parent is not None and parent in cfg.disabled_ops


def should_use_fused_tiles(
    head_dim: int,
    d_state: int,
    hw_chunk_size: int,
    config: RuntimeConfig | None = None,
) -> bool:
    """Return ``True`` when shapes qualify for the <= 24 KB SRAM fused intra-chunk kernel."""
    cfg = config if config is not None else get_config()
    return (
        hw_chunk_size == 64
        and head_dim in (64, 128)
        and d_state in (64, 128)
        and not cfg.disable_fused_tiles
    )
