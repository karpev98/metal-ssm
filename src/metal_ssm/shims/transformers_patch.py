"""Import shims and reversible HuggingFace ``transformers`` MPS fast-path patcher."""

from __future__ import annotations

import functools
import importlib
import importlib.util
import sys
import types
from typing import Any, Self

from metal_ssm.shims import causal_conv1d as shim_conv1d
from metal_ssm.shims import fla as shim_fla
from metal_ssm.shims import mamba_ssm as shim_mamba

__all__ = [
    "TransformersPatchContext",
    "install_import_shims",
    "patch_transformers",
    "uninstall_import_shims",
    "unpatch_transformers",
]

_INSTALLED_SHIM_MODULES: set[str] = set()
_ACTIVE_PATCHES: list[TransformersPatchContext] = []


def _can_install_module(name: str, *, overwrite: bool) -> bool:
    if overwrite:
        return True
    existing = sys.modules.get(name)
    if existing is not None:
        return getattr(existing, "__metal_ssm_shim__", False) is True
    top_pkg = name.split(".", 1)[0]
    if top_pkg in sys.modules and sys.modules[top_pkg] is None:
        return True
    try:
        spec = importlib.util.find_spec(top_pkg)
    except (ImportError, ValueError):
        spec = None
    return spec is None


def _make_shim_module(
    name: str,
    *,
    is_pkg: bool = False,
    attrs: dict[str, Any] | None = None,
) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.__dict__["__metal_ssm_shim__"] = True
    if is_pkg:
        mod.__path__ = []
    if attrs:
        mod.__dict__.update(attrs)
    return mod


def install_import_shims(*, overwrite: bool = False) -> dict[str, types.ModuleType]:
    """Register ``causal_conv1d``, ``mamba_ssm``, and ``fla`` shims into ``sys.modules``."""
    installed: dict[str, types.ModuleType] = {}

    # 1. causal_conv1d
    if _can_install_module("causal_conv1d", overwrite=overwrite):
        cc_mod = _make_shim_module(
            "causal_conv1d",
            is_pkg=True,
            attrs={
                "causal_conv1d_fn": shim_conv1d.causal_conv1d_fn,
                "causal_conv1d_update": shim_conv1d.causal_conv1d_update,
            },
        )
        sys.modules["causal_conv1d"] = cc_mod
        _INSTALLED_SHIM_MODULES.add("causal_conv1d")
        installed["causal_conv1d"] = cc_mod

    # 2. mamba_ssm & triton submodules
    if _can_install_module("mamba_ssm", overwrite=overwrite):
        ssd_mod = _make_shim_module(
            "mamba_ssm.ops.triton.ssd_combined",
            attrs={
                "mamba_chunk_scan_combined": shim_mamba.mamba_chunk_scan_combined,
                "mamba_split_conv1d_scan_combined": shim_mamba.mamba_split_conv1d_scan_combined,
            },
        )
        ssu_mod = _make_shim_module(
            "mamba_ssm.ops.triton.selective_state_update",
            attrs={
                "selective_state_update": shim_mamba.selective_state_update,
            },
        )
        ln_mod = _make_shim_module(
            "mamba_ssm.ops.triton.layernorm_gated",
            attrs={
                "RMSNorm": shim_mamba.RMSNormGated,
                "RMSNormGated": shim_mamba.RMSNormGated,
            },
        )
        ssi_mod = _make_shim_module(
            "mamba_ssm.ops.selective_scan_interface",
            attrs={
                "selective_scan_fn": shim_mamba.selective_scan_fn,
            },
        )
        triton_pkg = _make_shim_module(
            "mamba_ssm.ops.triton",
            is_pkg=True,
            attrs={
                "ssd_combined": ssd_mod,
                "selective_state_update": ssu_mod,
                "layernorm_gated": ln_mod,
            },
        )
        ops_pkg = _make_shim_module(
            "mamba_ssm.ops",
            is_pkg=True,
            attrs={
                "triton": triton_pkg,
                "selective_scan_interface": ssi_mod,
            },
        )
        root_mamba = _make_shim_module(
            "mamba_ssm",
            is_pkg=True,
            attrs={
                "ops": ops_pkg,
                "mamba_chunk_scan_combined": shim_mamba.mamba_chunk_scan_combined,
                "mamba_split_conv1d_scan_combined": shim_mamba.mamba_split_conv1d_scan_combined,
                "selective_state_update": shim_mamba.selective_state_update,
                "selective_scan_fn": shim_mamba.selective_scan_fn,
                "RMSNormGated": shim_mamba.RMSNormGated,
            },
        )
        for mod_name, mod_obj in (
            ("mamba_ssm", root_mamba),
            ("mamba_ssm.ops", ops_pkg),
            ("mamba_ssm.ops.triton", triton_pkg),
            ("mamba_ssm.ops.triton.ssd_combined", ssd_mod),
            ("mamba_ssm.ops.triton.selective_state_update", ssu_mod),
            ("mamba_ssm.ops.triton.layernorm_gated", ln_mod),
            ("mamba_ssm.ops.selective_scan_interface", ssi_mod),
        ):
            sys.modules[mod_name] = mod_obj
            _INSTALLED_SHIM_MODULES.add(mod_name)
            installed[mod_name] = mod_obj

    # 3. fla & gated_delta_rule submodules
    if _can_install_module("fla", overwrite=overwrite):
        gdr_mod = _make_shim_module(
            "fla.ops.gated_delta_rule",
            attrs={
                "chunk_gated_delta_rule": shim_fla.chunk_gated_delta_rule,
                "fused_recurrent_gated_delta_rule": shim_fla.fused_recurrent_gated_delta_rule,
            },
        )
        fla_ops_pkg = _make_shim_module(
            "fla.ops",
            is_pkg=True,
            attrs={"gated_delta_rule": gdr_mod},
        )
        fla_modules_pkg = _make_shim_module(
            "fla.modules",
            is_pkg=True,
            attrs={
                "FusedRMSNormGated": shim_mamba.RMSNormGated,
                "RMSNormGated": shim_mamba.RMSNormGated,
            },
        )
        root_fla = _make_shim_module(
            "fla",
            is_pkg=True,
            attrs={
                "ops": fla_ops_pkg,
                "modules": fla_modules_pkg,
                "chunk_gated_delta_rule": shim_fla.chunk_gated_delta_rule,
                "fused_recurrent_gated_delta_rule": shim_fla.fused_recurrent_gated_delta_rule,
            },
        )
        for mod_name, mod_obj in (
            ("fla", root_fla),
            ("fla.ops", fla_ops_pkg),
            ("fla.ops.gated_delta_rule", gdr_mod),
            ("fla.modules", fla_modules_pkg),
        ):
            sys.modules[mod_name] = mod_obj
            _INSTALLED_SHIM_MODULES.add(mod_name)
            installed[mod_name] = mod_obj

    return installed


def uninstall_import_shims() -> None:
    """Remove any synthetic ``sys.modules`` entries registered by ``install_import_shims``."""
    for mod_name in list(_INSTALLED_SHIM_MODULES):
        existing = sys.modules.get(mod_name)
        if existing is not None and getattr(existing, "__metal_ssm_shim__", False):
            sys.modules.pop(mod_name, None)
        _INSTALLED_SHIM_MODULES.discard(mod_name)


_SENTINEL = object()

_TARGET_MODEL_MODULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("transformers.models.mamba2.modeling_mamba2", ("Mamba2Mixer",)),
    ("transformers.models.falcon_h1.modeling_falcon_h1", ("FalconH1Mixer",)),
    ("transformers.models.nemotron_h.modeling_nemotron_h", ("NemotronHMamba2Mixer",)),
    ("transformers.models.qwen3_next.modeling_qwen3_next", ("Qwen3NextGatedDeltaNet",)),
)


def _extract_hidden_states(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    if args:
        return args[0]
    return kwargs.get("hidden_states")


def _is_mps_tensor(tensor: Any) -> bool:
    dev = getattr(tensor, "device", None)
    return getattr(dev, "type", None) == "mps"


def _make_mamba_mixer_mps_forward(orig_forward: Any) -> Any:
    @functools.wraps(orig_forward)
    def _wrapped_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
        hidden_states = _extract_hidden_states(args, kwargs)
        if _is_mps_tensor(hidden_states) and hasattr(self, "cuda_kernels_forward"):
            return self.cuda_kernels_forward(*args, **kwargs)
        return orig_forward(self, *args, **kwargs)

    return _wrapped_forward


def _make_deltanet_mps_forward(orig_forward: Any) -> Any:
    @functools.wraps(orig_forward)
    def _wrapped_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
        hidden_states = _extract_hidden_states(args, kwargs)
        if not _is_mps_tensor(hidden_states):
            return orig_forward(self, *args, **kwargs)

        had_chunk = hasattr(self, "chunk_gated_delta_rule")
        orig_chunk = getattr(self, "chunk_gated_delta_rule", None)
        had_rec = hasattr(self, "fused_recurrent_gated_delta_rule")
        orig_rec = getattr(self, "fused_recurrent_gated_delta_rule", None)

        self.chunk_gated_delta_rule = shim_fla.chunk_gated_delta_rule
        self.fused_recurrent_gated_delta_rule = shim_fla.fused_recurrent_gated_delta_rule
        try:
            return orig_forward(self, *args, **kwargs)
        finally:
            if had_chunk:
                self.chunk_gated_delta_rule = orig_chunk
            if had_rec:
                self.fused_recurrent_gated_delta_rule = orig_rec

    return _wrapped_forward


class TransformersPatchContext:
    """Reversible handle returned by ``patch_transformers()`` (usable globally or via ``with``)."""

    def __init__(self) -> None:
        self._saved_module_attrs: list[tuple[types.ModuleType, str, Any]] = []
        self._saved_class_forwards: list[tuple[type[Any], Any]] = []
        self._active: bool = False
        self._apply()

    @property
    def active(self) -> bool:
        return self._active

    def _set_mod_attr(self, mod: types.ModuleType, attr: str, value: Any) -> None:
        prev = getattr(mod, attr, _SENTINEL)
        self._saved_module_attrs.append((mod, attr, prev))
        setattr(mod, attr, value)

    def _apply(self) -> None:
        if self._active:
            return
        install_import_shims(overwrite=False)

        kernel_bindings: dict[str, Any] = {
            "causal_conv1d_fn": shim_conv1d.causal_conv1d_fn,
            "causal_conv1d_update": shim_conv1d.causal_conv1d_update,
            "mamba_chunk_scan_combined": shim_mamba.mamba_chunk_scan_combined,
            "mamba_split_conv1d_scan_combined": shim_mamba.mamba_split_conv1d_scan_combined,
            "selective_state_update": shim_mamba.selective_state_update,
            "RMSNormGated": shim_mamba.RMSNormGated,
            "chunk_gated_delta_rule": shim_fla.chunk_gated_delta_rule,
            "fused_recurrent_gated_delta_rule": shim_fla.fused_recurrent_gated_delta_rule,
            "is_fast_path_available": True,
        }

        for mod_path, mixer_names in _TARGET_MODEL_MODULES:
            try:
                mod = importlib.import_module(mod_path)
            except ImportError:
                continue

            for sym_name, sym_val in kernel_bindings.items():
                if hasattr(mod, sym_name) or sym_name == "is_fast_path_available":
                    self._set_mod_attr(mod, sym_name, sym_val)

            for cls_name in mixer_names:
                mixer_cls = getattr(mod, cls_name, None)
                if mixer_cls is None or not hasattr(mixer_cls, "forward"):
                    continue
                orig_fwd = mixer_cls.forward
                self._saved_class_forwards.append((mixer_cls, orig_fwd))
                if cls_name == "Qwen3NextGatedDeltaNet":
                    mixer_cls.forward = _make_deltanet_mps_forward(orig_fwd)
                else:
                    mixer_cls.forward = _make_mamba_mixer_mps_forward(orig_fwd)

        self._active = True
        _ACTIVE_PATCHES.append(self)

    def unpatch(self) -> None:
        """Restore all patched ``transformers`` module globals and mixer ``forward`` methods."""
        if not self._active:
            return
        for mixer_cls, orig_fwd in reversed(self._saved_class_forwards):
            mixer_cls.forward = orig_fwd
        self._saved_class_forwards.clear()

        for mod, attr, prev in reversed(self._saved_module_attrs):
            if prev is _SENTINEL:
                delattr(mod, attr)
            else:
                setattr(mod, attr, prev)
        self._saved_module_attrs.clear()

        self._active = False
        if self in _ACTIVE_PATCHES:
            _ACTIVE_PATCHES.remove(self)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: types.TracebackType | None,
    ) -> None:
        _ = (exc_type, exc_val, exc_tb)
        self.unpatch()


def patch_transformers() -> TransformersPatchContext:
    """Patch HuggingFace ``transformers`` Mamba-2 / Falcon-H1 / Nemotron-H / Qwen3-Next for MPS."""
    return TransformersPatchContext()


def unpatch_transformers() -> None:
    """Revert all active ``patch_transformers()`` hooks."""
    for ctx in list(reversed(_ACTIVE_PATCHES)):
        ctx.unpatch()
