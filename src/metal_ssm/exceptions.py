"""Exception hierarchy for ``metal_ssm``."""

from __future__ import annotations

__all__ = [
    "InvalidInputLayoutError",
    "MetalSSMError",
    "NumericalFaultError",
    "ShaderCacheFrozenError",
    "UnsupportedConfigurationError",
]


class MetalSSMError(RuntimeError):
    """Base exception for all ``metal_ssm`` runtime and validation errors."""


class UnsupportedConfigurationError(MetalSSMError):
    """Raised when an operator, dtype, framework, or hardware tier is unsupported."""

    op: str
    framework: str
    dtype: str
    tier: str
    reason: str

    def __init__(
        self,
        message: str = "",
        *,
        op: str = "",
        framework: str = "",
        dtype: str = "",
        tier: str = "",
        reason: str = "",
    ) -> None:
        self.op = op
        self.framework = framework
        self.dtype = dtype
        self.tier = tier
        self.reason = reason
        if not message:
            details = [
                f"{k}={v!r}"
                for k, v in (
                    ("op", op),
                    ("framework", framework),
                    ("dtype", dtype),
                    ("tier", tier),
                    ("reason", reason),
                )
                if v
            ]
            suffix = f" ({', '.join(details)})" if details else ""
            message = f"Unsupported metal_ssm configuration{suffix}"
        super().__init__(message)


class InvalidInputLayoutError(MetalSSMError):
    """Raised when input tensor shapes, strides, dtypes, or devices violate kernel contracts."""

    name: str
    tensor_name: str
    shape: tuple[int, ...] | None
    strides: tuple[int, ...] | None
    dtype: str
    device: str

    def __init__(
        self,
        message: str = "",
        *,
        name: str = "",
        tensor_name: str = "",
        shape: tuple[int, ...] | None = None,
        strides: tuple[int, ...] | None = None,
        dtype: str = "",
        device: str = "",
    ) -> None:
        resolved_name = name or tensor_name
        self.name = resolved_name
        self.tensor_name = resolved_name
        self.shape = tuple(shape) if shape is not None else None
        self.strides = tuple(strides) if strides is not None else None
        self.dtype = dtype
        self.device = device
        if not message:
            details: list[str] = []
            if resolved_name:
                details.append(f"tensor={resolved_name!r}")
            if self.shape is not None:
                details.append(f"shape={self.shape!r}")
            if self.strides is not None:
                details.append(f"strides={self.strides!r}")
            if dtype:
                details.append(f"dtype={dtype!r}")
            if device:
                details.append(f"device={device!r}")
            suffix = f" ({', '.join(details)})" if details else ""
            message = f"Invalid input tensor layout{suffix}"
        super().__init__(message)


class ShaderCacheFrozenError(MetalSSMError):
    """Raised when an uncached shader specialization is requested while ``freeze_cache=True``."""

    key: object

    def __init__(self, message: str = "", *, key: object = None) -> None:
        self.key = key
        if not message:
            suffix = f" for {key!r}" if key is not None else ""
            message = (
                f"Shader cache miss{suffix} while METAL_SSM_FREEZE_CACHE is enabled. "
                "Call metal_ssm.warmup(...) prior to freezing the cache."
            )
        super().__init__(message)


class NumericalFaultError(MetalSSMError):
    """Raised under ``METAL_SSM_CHECK_FAULTS=1`` on invalid indices or non-finite outputs."""

    op: str
    detail: str

    def __init__(self, message: str = "", *, op: str = "", detail: str = "") -> None:
        self.op = op
        self.detail = detail
        if not message:
            parts = [p for p in (f"op={op!r}" if op else "", detail) if p]
            suffix = f": {', '.join(parts)}" if parts else ""
            message = f"Numerical or bounds fault detected{suffix}"
        super().__init__(message)
