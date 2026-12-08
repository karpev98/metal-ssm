"""Import shims and reversible HuggingFace ``transformers`` MPS fast-path patcher."""

from __future__ import annotations

import contextlib
import functools
import importlib
import importlib.util
import inspect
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
                "mamba_inner_fn": shim_mamba.mamba_inner_fn,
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
                "mamba_inner_fn": shim_mamba.mamba_inner_fn,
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
        rwkv6_mod = _make_shim_module(
            "fla.ops.rwkv6",
            attrs={
                "chunk_rwkv6": shim_fla.chunk_rwkv6,
                "fused_recurrent_rwkv6": shim_fla.fused_recurrent_rwkv6,
            },
        )
        fla_ops_pkg = _make_shim_module(
            "fla.ops",
            is_pkg=True,
            attrs={"gated_delta_rule": gdr_mod, "rwkv6": rwkv6_mod},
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
            ("fla.ops.rwkv6", rwkv6_mod),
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
    ("transformers.models.mamba.modeling_mamba", ("MambaMixer",)),
    ("transformers.models.falcon_mamba.modeling_falcon_mamba", ("FalconMambaMixer",)),
    ("transformers.models.jamba.modeling_jamba", ("JambaMambaMixer",)),
    ("transformers.models.mamba2.modeling_mamba2", ("Mamba2Mixer",)),
    ("transformers.models.falcon_h1.modeling_falcon_h1", ("FalconH1Mixer",)),
    ("transformers.models.nemotron_h.modeling_nemotron_h", ("NemotronHMamba2Mixer",)),
    ("transformers.models.bamba.modeling_bamba", ("BambaMixer",)),
    ("transformers.models.zamba2.modeling_zamba2", ("Zamba2MambaMixer",)),
    (
        "transformers.models.granitemoehybrid.modeling_granitemoehybrid",
        ("GraniteMoeHybridMambaLayer",),
    ),
    ("transformers.models.qwen3_next.modeling_qwen3_next", ("Qwen3NextGatedDeltaNet",)),
)

# Gated DeltaNet layers bind their kernels as instance attributes in ``__init__``, so the
# patch swaps them for the duration of each MPS forward. Recent ``transformers`` names the
# decode kernel ``recurrent_gated_delta_rule``; older versions ``fused_recurrent_...``.
_DELTANET_INSTANCE_KERNELS: dict[str, Any] = {
    "causal_conv1d_fn": shim_conv1d.causal_conv1d_fn,
    "causal_conv1d_update": shim_conv1d.causal_conv1d_update,
    "chunk_gated_delta_rule": shim_fla.chunk_gated_delta_rule,
    "recurrent_gated_delta_rule": shim_fla.fused_recurrent_gated_delta_rule,
    "fused_recurrent_gated_delta_rule": shim_fla.fused_recurrent_gated_delta_rule,
}


class _CudaProxy:
    """``torch.cuda`` whose ``device(...)`` context is a no-op for non-CUDA devices."""

    def __init__(self, cuda: Any) -> None:
        self._cuda = cuda

    def __getattr__(self, name: str) -> Any:
        return getattr(self._cuda, name)

    def device(self, device: Any) -> Any:
        if getattr(device, "type", None) in ("mps", "cpu"):
            return contextlib.nullcontext()
        return self._cuda.device(device)


class _TorchProxy:
    """``torch`` as seen by a patched model module: only ``torch.cuda.device`` differs."""

    def __init__(self, torch_mod: types.ModuleType) -> None:
        self._torch = torch_mod
        self.cuda = _CudaProxy(torch_mod.cuda)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._torch, name)


def _lazy_load_causal_conv1d_shims() -> tuple[Any, Any]:
    """Stand-in for the Mamba-1 models' ``_lazy_load_causal_conv1d`` (``(update, fn)``)."""
    return shim_conv1d.causal_conv1d_update, shim_conv1d.causal_conv1d_fn


def _extract_hidden_states(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    if args:
        return args[0]
    return kwargs.get("hidden_states")


def _is_mps_tensor(tensor: Any) -> bool:
    dev = getattr(tensor, "device", None)
    return getattr(dev, "type", None) == "mps"


def _accepted_kwargs(fn: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Drop keyword arguments ``fn`` does not take (mixer ``forward`` may accept ``**kwargs``)."""
    params = inspect.signature(fn).parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in params}


def _make_mamba_mixer_mps_forward(orig_forward: Any) -> Any:
    @functools.wraps(orig_forward)
    def _wrapped_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
        hidden_states = _extract_hidden_states(args, kwargs)
        fast = getattr(self, "cuda_kernels_forward", None)
        if _is_mps_tensor(hidden_states) and fast is not None:
            return fast(*args, **_accepted_kwargs(fast, kwargs))
        return orig_forward(self, *args, **kwargs)

    return _wrapped_forward


def _make_deltanet_mps_forward(orig_forward: Any) -> Any:
    @functools.wraps(orig_forward)
    def _wrapped_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
        hidden_states = _extract_hidden_states(args, kwargs)
        if not _is_mps_tensor(hidden_states):
            return orig_forward(self, *args, **kwargs)

        saved = {name: self.__dict__.get(name, _SENTINEL) for name in _DELTANET_INSTANCE_KERNELS}
        for name, fn in _DELTANET_INSTANCE_KERNELS.items():
            setattr(self, name, fn)
        try:
            return orig_forward(self, *args, **kwargs)
        finally:
            for name, prev in saved.items():
                if prev is _SENTINEL:
                    delattr(self, name)
                else:
                    setattr(self, name, prev)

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
            "selective_scan_fn": shim_mamba.selective_scan_fn,
            "mamba_inner_fn": shim_mamba.mamba_inner_fn,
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

            # Bind every kernel name: without ``mamba_ssm`` some models never define them.
            for sym_name, sym_val in kernel_bindings.items():
                self._set_mod_attr(mod, sym_name, sym_val)
            if mod_path.endswith("modeling_falcon_mamba"):
                self._set_mod_attr(mod, "mamba_inner_fn", shim_mamba.falcon_mamba_inner_fn)
            # Mamba-1 models resolve the conv kernels lazily (``kernels`` hub or ``causal_conv1d``).
            if hasattr(mod, "_lazy_load_causal_conv1d"):
                self._set_mod_attr(mod, "_lazy_load_causal_conv1d", _lazy_load_causal_conv1d_shims)
            # The fast paths may enter ``torch.cuda.device(...)`` (Falcon-H1).
            torch_mod = getattr(mod, "torch", None)
            if isinstance(torch_mod, types.ModuleType):
                self._set_mod_attr(mod, "torch", _TorchProxy(torch_mod))
            # Qwen3-Next builds ``FusedRMSNormGated`` on ``torch.cuda.current_device()`` when the
            # import shims made it importable; keep its PyTorch norm instead.
            if hasattr(mod, "FusedRMSNormGated"):
                self._set_mod_attr(mod, "FusedRMSNormGated", None)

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
    """Patch HuggingFace ``transformers`` Mamba models and Qwen3-Next to use the Metal kernels on MPS.

    Covers Mamba, Falcon-Mamba, Jamba, Mamba-2, Falcon-H1, Nemotron-H, Bamba, Zamba2, Granite 4.0 hybrid and Qwen3-Next.
    Only inputs on ``mps`` take the Metal path. ``unpatch()`` restores the modules and mixer
    classes, but Qwen3-Next layers *built* while the patch is active keep the Metal kernels,
    since that model binds its kernels when the layer is constructed.  Falcon-Mamba training
    follows the model's own forward (RMS-norm on ``time_step``), not the upstream fused CUDA
    training kernel, which normalizes ``delta`` instead.
    """
    return TransformersPatchContext()


def unpatch_transformers() -> None:
    """Revert all active ``patch_transformers()`` hooks."""
    for ctx in list(reversed(_ACTIVE_PATCHES)):
        ctx.unpatch()
