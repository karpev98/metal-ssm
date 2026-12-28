"""Import shims and reversible HuggingFace ``transformers`` MPS fast-path patcher."""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import importlib
import importlib.util
import inspect
import re
import sys
import types
import warnings
import weakref
from typing import Any, Self

from metal_ssm.config import get_config, is_op_disabled
from metal_ssm.shims import causal_conv1d as shim_conv1d
from metal_ssm.shims import fla as shim_fla
from metal_ssm.shims import mamba_ssm as shim_mamba
from metal_ssm.shims._dtypes import as_dtype_of

__all__ = [
    "TransformersPatchContext",
    "install_import_shims",
    "patch_hf_models",
    "patch_transformers",
    "uninstall_import_shims",
    "unpatch_hf_models",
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


_RWKV7_MODEL_NAMES = frozenset(
    {"RWKV7Config", "RWKV7Model", "RWKV7ForCausalLM", "RWKV7PreTrainedModel"}
)


def _lazy_attr(module: str, names: frozenset[str]) -> Any:
    """Module-level ``__getattr__`` resolving ``names`` from ``module`` on first use."""

    def __getattr__(name: str) -> Any:
        if name in names:
            return getattr(importlib.import_module(module), name)
        raise AttributeError(name)

    return __getattr__


def install_import_shims(*, overwrite: bool = False) -> dict[str, types.ModuleType]:
    """Register ``causal_conv1d``, ``mamba_ssm``, and ``fla`` shims into ``sys.modules``.

    Besides kernels, ``fla.models.rwkv7`` provides ``RWKV7Config``, ``RWKV7Model`` and
    ``RWKV7ForCausalLM`` (``metal_ssm.models.rwkv7``), so the ``fla-hub`` RWKV-7
    checkpoints load with ``trust_remote_code=True``.
    """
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
        # ``fla.models.rwkv7`` (what the ``fla-hub/rwkv7-*`` remote code imports) is the
        # PyTorch port in ``metal_ssm.models.rwkv7``, imported on first attribute access
        # since it needs ``torch`` and ``transformers``.
        rwkv7_model_mod = _make_shim_module(
            "fla.models.rwkv7",
            attrs={"__getattr__": _lazy_attr("metal_ssm.models.rwkv7", _RWKV7_MODEL_NAMES)},
        )
        fla_models_pkg = _make_shim_module(
            "fla.models",
            is_pkg=True,
            attrs={
                "rwkv7": rwkv7_model_mod,
                "__getattr__": _lazy_attr("metal_ssm.models.rwkv7", _RWKV7_MODEL_NAMES),
            },
        )
        root_fla = _make_shim_module(
            "fla",
            is_pkg=True,
            attrs={
                "ops": fla_ops_pkg,
                "modules": fla_modules_pkg,
                "models": fla_models_pkg,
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
            ("fla.models", fla_models_pkg),
            ("fla.models.rwkv7", rwkv7_model_mod),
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

# Models patched only in the module layout of ``transformers`` 5 (Zamba is also in 4).
_V5_MODEL_MODULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("transformers.models.zamba.modeling_zamba", ("ZambaMambaMixer",)),
    ("transformers.models.qwen3_5.modeling_qwen3_5", ("Qwen3_5GatedDeltaNet",)),
    ("transformers.models.qwen3_5_moe.modeling_qwen3_5_moe", ("Qwen3_5MoeGatedDeltaNet",)),
    ("transformers.models.qwen4.modeling_qwen4", ("Qwen4TextGatedDeltaNet",)),
    ("transformers.models.qwen4_moe.modeling_qwen4_moe", ("Qwen4MoeTextGatedDeltaNet",)),
    ("transformers.models.qwen4_exp.modeling_qwen4_exp", ("Qwen4ExpTextGatedDeltaNet",)),
    ("transformers.models.lara_mini.modeling_lara_mini", ("LaraMiniGatedDeltaNet",)),
    ("transformers.models.olmo_hybrid.modeling_olmo_hybrid", ("OlmoHybridGatedDeltaNet",)),
    ("transformers.models.kimi_linear.modeling_kimi_linear", ("KimiLinearDeltaAttention",)),
    ("transformers.models.glm5_next.modeling_glm5_next", ("Glm5NextTextLinearAttention",)),
    (
        "transformers.models.bailing_hybrid.modeling_bailing_hybrid",
        ("BailingHybridDeltaAttention",),
    ),
)

# ``transformers`` 5 gives every model module its own kernel functions under fixed names,
# with a PyTorch fallback behind each; the conv and scan helpers of the module look them up
# when called.  name -> shim with the same calling convention.
_V5_KERNELS: dict[str, Any] = {
    "causal_conv1d_fn": shim_conv1d.causal_conv1d_fn,
    "causal_conv1d_update": shim_conv1d.causal_conv1d_update,
    "mamba_inner_fn": shim_mamba.mamba_inner_fn,
    "mamba_selective_state_update": shim_mamba.selective_state_update,
    "mamba_selective_scan": shim_mamba.selective_scan_fn,
    "mamba2_selective_state_update": shim_mamba.selective_state_update,
    "mamba2_chunk_scan": shim_mamba.mamba_chunk_scan_combined,
    "mamba2_split_conv1d_scan_combined": shim_mamba.mamba_split_conv1d_scan_combined,
    "torch_chunk_gated_delta_rule": shim_fla.chunk_gated_delta_rule,
    "torch_recurrent_gated_delta_rule": shim_fla.fused_recurrent_gated_delta_rule,
    "chunk_kimi_delta_attention": shim_fla.chunk_kimi_delta_attention,
}

# Arguments that keep the module's own function, with the value that does not.  (Its choice
# between scan algorithms, ``use_mambapy`` and ``use_associative_scan``, has no meaning here.)
_V5_FALLBACK_KWARGS: tuple[tuple[str, Any], ...] = (
    ("dilation", 1),
    ("cu_seqlens", None),
    ("seq_idx", None),
)


# The first ``transformers`` 5 release whose model modules have the layout patched here.
_V5_MIN_VERSION = (5, 26)


def _unsupported_version() -> str | None:
    """The installed ``transformers`` version if it is a 5.x older than the supported ones."""
    try:
        version = str(importlib.import_module("transformers").__version__)
        major, minor = (int(part) for part in version.split(".")[:2])
    except (ImportError, AttributeError, ValueError):
        return None
    return version if (5, 0) <= (major, minor) < _V5_MIN_VERSION else None


def _import_target(mod_path: str, unsupported: str | None) -> types.ModuleType:
    """Import a module to patch; the models of an unsupported ``transformers`` count as missing."""
    if unsupported is not None and mod_path.startswith("transformers."):
        raise ImportError(f"{mod_path} of transformers {unsupported} is not patched")
    return importlib.import_module(mod_path)


def _is_v5_module(mod: types.ModuleType) -> bool:
    """Whether ``mod`` is a ``transformers`` 5 model module (kernel functions, shared cache)."""
    return callable(getattr(mod, "causal_conv1d_forward", None))


def _make_v5_kernel(orig: Any, shim: Any) -> Any:
    """``shim`` for non-empty inputs on ``mps``, the module's own function otherwise."""
    accepted = frozenset(inspect.signature(shim).parameters)

    @functools.wraps(orig)
    def _kernel(*args: Any, **kwargs: Any) -> Any:
        if (
            not args
            or not _is_mps_tensor(args[0])
            or args[0].numel() == 0
            or any(kwargs.get(name, value) != value for name, value in _V5_FALLBACK_KWARGS)
        ):
            return orig(*args, **kwargs)
        return shim(*args, **{k: v for k, v in kwargs.items() if k in accepted})

    return _kernel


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


def _make_rwkv4_attention(orig: Any) -> Any:
    """``rwkv_linear_attention`` of ``transformers`` RWKV-4 routed to ``ops.rwkv4`` on MPS.

    ``state`` is the per-layer tuple ``(num, den, max)`` of ``(B, C)`` fp32 tensors.
    """

    @functools.wraps(orig)
    def _rwkv_linear_attention(
        time_decay: Any,
        time_first: Any,
        key: Any,
        value: Any,
        state: Any = None,
        return_state: bool = False,
    ) -> Any:
        if not _is_mps_tensor(key):
            return orig(time_decay, time_first, key, value, state=state, return_state=return_state)
        import torch

        ops = importlib.import_module("metal_ssm.ops")
        want_state = return_state or state is not None
        init = torch.stack([s.float() for s in state], 1) if state is not None else None
        res = ops.rwkv4(
            time_decay,
            time_first,
            key,
            value.to(key.dtype),
            initial_state=init,
            return_final_state=want_state,
        )
        if not want_state:
            return res, None
        out, final = res
        return out, [final[:, 0], final[:, 1], final[:, 2]]

    return _rwkv_linear_attention


def _make_rwkv6_remote_attention(orig: Any) -> Any:
    """``rwkv6_linear_attention`` of the Hub RWKV-6 (Finch) remote code, on ``ops.rwkv6``.

    The remote fallback computes in fp32 and keeps the state ``(B, H, K, V)``; so does
    this. Unlike that fallback, gradients flow through the recurrent state.
    """

    @functools.wraps(orig)
    def _rwkv6_linear_attention(
        training: Any,
        receptance: Any,
        key: Any,
        value: Any,
        time_decay: Any,
        time_first: Any,
        state: Any,
    ) -> Any:
        if not _is_mps_tensor(key):
            return orig(training, receptance, key, value, time_decay, time_first, state)
        import torch

        ops = importlib.import_module("metal_ssm.ops")
        batch, seq_len, _ = receptance.shape
        heads, head_size = time_first.shape

        def _heads(t: Any) -> Any:
            return t.float().reshape(batch, seq_len, heads, head_size)

        out, final = ops.rwkv6(
            _heads(receptance),
            -torch.exp(_heads(time_decay)),
            _heads(key),
            _heads(value),
            time_first.float(),
            scale=1.0,
            initial_state=state.float().clone() if state is not None else None,
            return_final_state=True,
        )
        return out, (final if state is not None else None)

    return _rwkv6_linear_attention


def _make_rwkv5_remote_attention(orig: Any) -> Any:
    """``rwkv_linear_attention`` of the Hub RWKV-5 (Eagle) remote code, on ``ops.rwkv5``.

    That function also applies the per-head GroupNorm, the gate and the output projection;
    they are reproduced here as the remote fallback computes them.
    """

    @functools.wraps(orig)
    def _rwkv5_linear_attention(
        B: int,
        H: int,
        S: int,
        T: int,
        n_head: int,
        hidden: Any,
        time_decay: Any,
        time_first: Any,
        receptance: Any,
        key: Any,
        value: Any,
        gate: Any,
        lxw: Any,
        lxb: Any,
        ow: Any,
        state: Any,
    ) -> Any:
        if not _is_mps_tensor(key):
            return orig(
                B, H, S, T, n_head, hidden, time_decay, time_first, receptance, key, value,
                gate, lxw, lxb, ow, state,
            )  # fmt: skip
        import torch
        import torch.nn.functional as F

        ops = importlib.import_module("metal_ssm.ops")

        def _heads(t: Any) -> Any:
            return t.float().reshape(B, T, H, S)

        out, final = ops.rwkv5(
            _heads(receptance),
            -torch.exp(time_decay.float().reshape(H, S)),
            _heads(key),
            _heads(value),
            time_first.float().reshape(H, S),
            scale=1.0,
            initial_state=state.float().clone() if state is not None else None,
            return_final_state=True,
        )
        out = out.reshape(B * T, H * S)
        out = F.group_norm(out, num_groups=H, weight=lxw.float(), bias=lxb.float())
        out = out.reshape(B, T, H * S).to(dtype=hidden.dtype) * gate
        return out @ ow, (final if state is not None else None)

    return _rwkv5_linear_attention


def _make_rwkv5_world_attention(orig: Any) -> Any:
    """``RWKV5_linear_attention`` of the Hub ``RWKV/rwkv-5-world-*`` remote code, on ``ops.rwkv5``.

    Returns the ``(B, T, H, S)`` fp32 output and state like its PyTorch fallback; the caller
    applies the GroupNorm, gate and output projection.
    """

    @functools.wraps(orig)
    def _rwkv5_world_linear_attention(
        training: bool,
        receptance: Any,
        key: Any,
        value: Any,
        time_decay: Any,
        time_first: Any,
        state: Any,
    ) -> Any:
        if not _is_mps_tensor(key):
            return orig(training, receptance, key, value, time_decay, time_first, state)
        import torch

        ops = importlib.import_module("metal_ssm.ops")
        B, T, _ = receptance.shape
        H, S = time_first.shape

        def _heads(t: Any) -> Any:
            return t.float().reshape(B, T, H, S)

        out, final = ops.rwkv5(
            _heads(receptance),
            -torch.exp(time_decay.float().reshape(H, S)),
            _heads(key),
            _heads(value),
            time_first.float().reshape(H, S),
            scale=1.0,
            initial_state=state.float().clone() if state is not None else None,
            return_final_state=True,
        )
        return out, (final if state is not None else None)

    return _rwkv5_world_linear_attention


# Hub remote-code modules (``trust_remote_code``), recognised by their PyTorch fallback:
# (marker attribute, function to replace, wrapper).
_REMOTE_CODE_FUNCTIONS: tuple[tuple[str, str, Any], ...] = (
    ("rwkv6_linear_attention_cpu", "rwkv6_linear_attention", _make_rwkv6_remote_attention),
    ("rwkv_linear_attention_v5_cpu", "rwkv_linear_attention", _make_rwkv5_remote_attention),
    ("rwkv5_linear_attention_cpu", "RWKV5_linear_attention", _make_rwkv5_world_attention),
)

_REMOTE_RWKV_FILES = frozenset({"modeling_rwkv5.py", "modeling_rwkv6.py"})

# Imports the Hub RWKV files need only for CUDA or 4-bit paths that never run on a Mac.
_REMOTE_RWKV_OPTIONAL_IMPORTS = frozenset({"bitsandbytes", "flash_rwkv", "pkg_resources"})

_FLASH_RWKV_STANDIN_VERSION = "0.2.1"


def _make_flash_rwkv_standin() -> types.ModuleType:
    """``flash_rwkv`` for the ``RWKV/rwkv-5-world-*`` files: the CUDA kernel is never reached,
    because the patch replaces the function that would call it."""
    mod = types.ModuleType("flash_rwkv")

    def rwkv5_cuda_linear_attention(*args: Any, **kwargs: Any) -> Any:
        _ = (args, kwargs)
        raise RuntimeError("flash-rwkv is not installed (metal-ssm import stand-in)")

    mod.rwkv5_cuda_linear_attention = rwkv5_cuda_linear_attention  # type: ignore[attr-defined]
    mod.__metal_ssm_shim__ = True  # type: ignore[attr-defined]
    return mod


def _make_pkg_resources_standin(real: Any) -> types.ModuleType:
    """``pkg_resources`` that reports the ``flash_rwkv`` stand-in's version (delegates the rest
    to the real module when setuptools is installed)."""
    from packaging.version import parse

    mod = types.ModuleType("pkg_resources")
    not_found = getattr(real, "DistributionNotFound", None)
    if not_found is None:
        not_found = type("DistributionNotFound", (Exception,), {})

    def get_distribution(name: str) -> Any:
        if name.replace("_", "-").lower() == "flash-rwkv":
            version = _FLASH_RWKV_STANDIN_VERSION
            return types.SimpleNamespace(
                project_name="flash-rwkv", version=version, parsed_version=parse(version)
            )
        if real is not None:
            return real.get_distribution(name)
        raise not_found(name)

    mod.parse_version = parse  # type: ignore[attr-defined]
    mod.DistributionNotFound = not_found  # type: ignore[attr-defined]
    mod.get_distribution = get_distribution  # type: ignore[attr-defined]
    if real is not None:
        mod.__dict__["__getattr__"] = lambda name: getattr(real, name)
    mod.__metal_ssm_shim__ = True  # type: ignore[attr-defined]
    return mod


def _fix_rwkv6_init(orig: Any) -> Any:
    """The Hub RWKV-6 ``_init_weights`` sets ``time_decay`` to ``(H, S)``; its forward reads
    ``(1, 1, C)``.  Restore that shape so models built with ``from_config`` run."""

    @functools.wraps(orig)
    def _init_weights(self: Any, module: Any) -> Any:
        result = orig(self, module)
        decay: Any = getattr(module, "time_decay", None)
        is_attn = type(module).__name__ == "Rwkv6SelfAttention"
        if is_attn and getattr(decay, "dim", None) and decay.dim() == 2:
            decay.data = decay.data.reshape(1, 1, -1)
        return result

    return _init_weights


@contextlib.contextmanager
def _remote_rwkv_import_standins(module_path: Any) -> Any:
    """While a Hub RWKV file is imported, provide ``flash_rwkv`` (and a ``pkg_resources`` that
    knows it) if the real package is missing; both are removed again afterwards."""
    name = str(module_path).replace("\\", "/").rsplit("/", 1)[-1]
    if (
        name not in _REMOTE_RWKV_FILES
        or "flash_rwkv" in sys.modules
        or importlib.util.find_spec("flash_rwkv") is not None
    ):
        yield
        return
    try:
        real_pkg: Any = importlib.import_module("pkg_resources")
    except ImportError:
        real_pkg = None
    standins = {
        "flash_rwkv": _make_flash_rwkv_standin(),
        "pkg_resources": _make_pkg_resources_standin(real_pkg),
    }
    saved: dict[str, Any] = {n: sys.modules.get(n, _SENTINEL) for n in standins}
    sys.modules.update(standins)
    try:
        yield
    finally:
        for n, prev in saved.items():
            if sys.modules.get(n) is standins[n]:
                if prev is _SENTINEL:
                    del sys.modules[n]
                else:
                    sys.modules[n] = prev


def _make_mlstm_backend_forward(orig_forward: Any) -> Any:
    """``forward`` of an xLSTM mLSTM backend module routed to ``ops.mlstm`` on MPS.

    Serves ``xLSTMBackend`` of ``transformers`` and ``mLSTMBackend`` of ``mlstm_kernels``
    (which ``transformers`` uses instead when the ``xlstm`` package is installed).  Both
    take ``(q, k, v, igate, fgate, c_initial, n_initial, m_initial, return_last_states,
    mode)`` with heads-first ``(B, NH, S, D)`` tensors and gates ``(B, NH, S)``; the state
    is ``(c (B, NH, DK, DV), n (B, NH, DK), m (B, NH, 1))``.  One op covers what the module
    splits into chunkwise, sequence and single-step kernels.
    """
    params = list(inspect.signature(orig_forward).parameters)[1:]

    @functools.wraps(orig_forward)
    def _forward(self: Any, *args: Any, **kwargs: Any) -> Any:
        given: dict[str, Any] = dict(zip(params, args, strict=False))
        given.update(kwargs)
        values: list[Any] = [given.get(name) for name in params]
        if len(values) < 10 or len(given) > len(params):
            return orig_forward(self, *args, **kwargs)
        query, key, value, igate, fgate, c_init, n_init, m_init = values[:8]
        return_last, mode = values[8], values[9]
        cfg = self.config
        mode = cfg.mode if mode is None else mode
        if "inference" in mode:
            want_states = True  # inference mode always returns the last states
        elif mode == "train":
            if return_last is None:
                return_last = getattr(cfg, "return_last_states", False)
            want_states = bool(return_last)
        else:  # "train_with_padding" pads to whole chunks: keep the module's own behaviour
            return orig_forward(self, *args, **kwargs)
        if (
            not all(_is_mps_tensor(t) for t in (query, key, value, igate, fgate))
            or query.ndim != 4
            or query.shape[2] == 0
            # ``mlstm_kernels`` also has sigmoid-input-gate kernels: another recurrence
            or "siging" in str(getattr(cfg, "chunkwise_kernel", ""))
        ):
            return orig_forward(self, *args, **kwargs)
        import torch

        ops = importlib.import_module("metal_ssm.ops")
        batch, heads, _seq_len, k_dim = query.shape
        v_dim = value.shape[-1]
        state = None
        if c_init is not None or n_init is not None or m_init is not None:
            f32, dev = torch.float32, query.device
            state = (
                c_init
                if c_init is not None
                else torch.zeros((batch, heads, k_dim, v_dim), dtype=f32, device=dev),
                n_init
                if n_init is not None
                else torch.zeros((batch, heads, k_dim), dtype=f32, device=dev),
                m_init.reshape(batch, heads)
                if m_init is not None
                else torch.zeros((batch, heads), dtype=f32, device=dev),
            )
            if torch.is_grad_enabled():
                # The backward keeps the states, which the model may overwrite in its cache.
                state = (state[0].clone(), state[1].clone(), state[2].clone())
        res = ops.mlstm(
            query.transpose(1, 2),
            key.to(query.dtype).transpose(1, 2),
            value.to(query.dtype).transpose(1, 2),
            igate.transpose(1, 2),
            fgate.transpose(1, 2),
            eps=float(getattr(cfg, "eps", 1e-6)),
            initial_state=state,
            return_final_state=want_states,
        )
        if not want_states:
            return res.transpose(1, 2)
        h, (c_fin, n_fin, m_fin) = res
        return h.transpose(1, 2), (c_fin, n_fin, m_fin[..., None])

    return _forward


# -- Mixture-of-experts routing ----------------------------------------------------------
#
# The sparse MoE blocks of the hybrid models wait for the GPU while they route: Qwen3-Next
# once to list the experts that were chosen and then twice for each of them (its index and
# its tokens), which costs more than the layers when one token is decoded.

# A call with more token rows keeps the model's own routing (the waits no longer matter).
_MOE_ROUTING_MAX_ROWS = 64


def _make_qwen3_next_moe_forward(orig_forward: Any) -> Any:
    """``Qwen3NextSparseMoeBlock.forward`` that reads the chosen experts once.

    The same experts see the same rows with the same weights as in the model; only the
    bookkeeping (which rows go to which expert) is done on the CPU from one read of the
    top-k indices.
    """

    @functools.wraps(orig_forward)
    def _forward(self: Any, hidden_states: Any) -> Any:
        if (
            not _is_mps_tensor(hidden_states)
            or hidden_states.ndim != 3
            or hidden_states.shape[0] * hidden_states.shape[1] > _MOE_ROUTING_MAX_ROWS
            or hidden_states.shape[0] * hidden_states.shape[1] == 0
            or _needs_grad(self, hidden_states)
        ):
            return orig_forward(self, hidden_states)
        torch = sys.modules["torch"]
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.reshape(-1, hidden_dim)
        router_logits = self.gate(hidden_states)
        routing_weights = torch.softmax(router_logits, dim=1, dtype=torch.float)
        routing_weights, selected_experts = torch.topk(routing_weights, self.top_k, dim=-1)
        if self.norm_topk_prob:
            routing_weights /= routing_weights.sum(dim=-1, keepdim=True)
        routing_weights = routing_weights.to(hidden_states.dtype)

        hits: dict[int, list[tuple[int, int]]] = {}
        for row, picks in enumerate(selected_experts.tolist()):
            for slot, expert_idx in enumerate(picks):
                hits.setdefault(expert_idx, []).append((row, slot))
        final_hidden_states = torch.zeros_like(hidden_states)
        for expert_idx in sorted(hits):  # the model's order
            expert_layer = self.experts[expert_idx]
            chosen = hits[expert_idx]
            if len(chosen) == 1:
                row, slot = chosen[0]
                weight = routing_weights[row : row + 1, slot : slot + 1]
                out = expert_layer(hidden_states[row : row + 1]) * weight
                final_hidden_states[row : row + 1] += out.to(hidden_states.dtype)
                continue
            # Several rows go through the expert in one call, in the model's order.
            chosen.sort(key=lambda hit: (hit[1], hit[0]))
            rows = torch.tensor([row for row, _ in chosen], device=hidden_states.device)
            slots = torch.tensor([slot for _, slot in chosen], device=hidden_states.device)
            out = expert_layer(hidden_states[rows]) * routing_weights[rows, slots, None]
            final_hidden_states.index_add_(0, rows, out.to(hidden_states.dtype))

        shared_expert_output = self.shared_expert(hidden_states)
        shared_expert_output = (
            torch.sigmoid(self.shared_expert_gate(hidden_states)) * shared_expert_output
        )
        final_hidden_states = final_hidden_states + shared_expert_output
        return final_hidden_states.reshape(batch_size, sequence_length, hidden_dim), router_logits

    return _forward


def _make_granite_parallel_experts_forward(orig_forward: Any) -> Any:
    """``GraniteMoeHybridParallelExperts.forward`` that skips the experts without rows.

    The model runs a linear layer for every expert, on an empty input for those that no
    token chose; ``expert_size`` (already on the CPU) says which ones have rows.
    """

    @functools.wraps(orig_forward)
    def _forward(self: Any, inputs: Any, expert_size: Any) -> Any:
        if (
            not _is_mps_tensor(inputs)
            or not isinstance(expert_size, list)
            or len(expert_size) != self.num_experts
            or sum(expert_size) != inputs.shape[0]
            or inputs.shape[0] == 0
        ):
            return orig_forward(self, inputs, expert_size)
        torch = sys.modules["torch"]
        linear = torch.nn.functional.linear
        outputs = []
        start = 0
        for expert_idx, rows in enumerate(expert_size):
            if rows:
                outputs.append(linear(inputs[start : start + rows], self.weight[expert_idx]))
                start += rows
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)

    return _forward


# Classes whose ``forward`` is replaced: (module, class name, wrapper).  The xLSTM backends
# hold the mLSTM recurrence; the MoE classes only route.
_TARGET_CLASS_FORWARDS: tuple[tuple[str, str, Any], ...] = (
    ("transformers.models.xlstm.modeling_xlstm", "xLSTMBackend", _make_mlstm_backend_forward),
    ("mlstm_kernels.torch.backend_module", "mLSTMBackend", _make_mlstm_backend_forward),
    (
        "transformers.models.qwen3_next.modeling_qwen3_next",
        "Qwen3NextSparseMoeBlock",
        _make_qwen3_next_moe_forward,
    ),
    (
        "transformers.models.granitemoehybrid.modeling_granitemoehybrid",
        "GraniteMoeHybridParallelExperts",
        _make_granite_parallel_experts_forward,
    ),
)

# Models whose ``nn.Linear`` layers are routed through ``metal_ssm.ops.linear``: the
# ``forward`` of a model class adopts the layers of the instance it runs on.  In the
# ``transformers`` modules these are the ``PreTrainedModel`` classes the module defines
# (base model, causal LM, classifiers); other packages name their classes.
_LINEAR_OWNER_MODULES: tuple[str, ...] = (
    *(mod_path for mod_path, _ in (*_TARGET_MODEL_MODULES, *_V5_MODEL_MODULES)),
    "transformers.models.rwkv.modeling_rwkv",
    "transformers.models.xlstm.modeling_xlstm",
)
_TARGET_LINEAR_OWNERS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("xlstm.xlstm_large.model", ("xLSTMLarge",)),
)


def _linear_owner_classes(mod: types.ModuleType) -> list[type[Any]]:
    """``PreTrainedModel`` classes defined in ``mod`` that have their own ``forward``."""
    try:
        base = importlib.import_module("transformers").PreTrainedModel
    except (ImportError, AttributeError):
        return []
    return [
        cls
        for cls in vars(mod).values()
        if isinstance(cls, type)
        and cls.__module__ == mod.__name__
        and issubclass(cls, base)
        and "forward" in vars(cls)
    ]


# Inputs with fewer rows (a decode step) go straight to ``F.linear``.
_METAL_LINEAR_MIN_ROWS = 16
_METAL_LINEAR: Any = None


def _metal_linear_class() -> Any:
    """``nn.Linear`` subclass whose large fp32 MPS forwards use ``metal_ssm.ops.linear``."""
    global _METAL_LINEAR
    if _METAL_LINEAR is None:
        import torch
        import torch.nn.functional as F

        ops = importlib.import_module("metal_ssm.ops")

        class MetalLinear(torch.nn.Linear):
            """``nn.Linear`` with the dense product on ``metal_ssm.ops.linear`` (same parameters)."""

            def forward(self, input: Any) -> Any:
                weight = self.weight
                if (
                    input.dtype == torch.float32
                    and weight.dtype == torch.float32
                    and input.device.type == "mps"
                    and weight.device.type == "mps"
                    and input.numel() >= _METAL_LINEAR_MIN_ROWS * self.in_features
                ):
                    return ops.linear(input, weight, self.bias)
                return F.linear(input, weight, self.bias)

        MetalLinear.__module__ = __name__
        MetalLinear.__qualname__ = "MetalLinear"
        _METAL_LINEAR = MetalLinear
    return _METAL_LINEAR


def __getattr__(name: str) -> Any:
    if name == "MetalLinear":  # importable by name, so adopted models still pickle
        return _metal_linear_class()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _make_linear_owner_forward(orig_forward: Any, ctx: TransformersPatchContext) -> Any:
    @functools.wraps(orig_forward)
    def _forward(self: Any, *args: Any, **kwargs: Any) -> Any:
        ctx._adopt_linears(self)
        return orig_forward(self, *args, **kwargs)

    return _forward


# Modules whose recurrence is a module-level function: (module, function name, wrapper).
_TARGET_MODULE_FUNCTIONS: tuple[tuple[str, str, Any], ...] = (
    ("transformers.models.rwkv.modeling_rwkv", "rwkv_linear_attention", _make_rwkv4_attention),
)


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


# -- Fused single-token decode -----------------------------------------------------------
#
# A cached one-token call runs everything between the input and output projections of the
# block in ``ops.mamba2_block_step`` / ``ops.gated_deltanet_block_step`` instead of the
# separate conv-update, state-update and norm calls.  The helpers below return
# ``_NOT_FUSED`` whenever the call is not exactly the model's own single-token branch (or
# the fused op cannot take it), and the caller then runs that branch unchanged.

_NOT_FUSED = object()


@dataclasses.dataclass(frozen=True)
class _Mamba2DecodeSpec:
    """When a Mamba-2 mixer class takes its cached single-token branch, and what precedes it."""

    needs_previous_state: bool = True  # ``cache_params.has_previous_state``
    needs_cache_position: bool = True  # ``cache_position[0] > 0``
    masks_input: bool = True  # ``apply_mask_to_padding_states`` before ``in_proj``
    scaled_projection: bool = False  # Falcon-H1 ``ssm_in_multiplier`` / ``mup_vector``


_MAMBA2_DECODE_SPECS: dict[str, _Mamba2DecodeSpec] = {
    "Mamba2Mixer": _Mamba2DecodeSpec(needs_previous_state=False),
    "FalconH1Mixer": _Mamba2DecodeSpec(scaled_projection=True),
    "BambaMixer": _Mamba2DecodeSpec(),
    "GraniteMoeHybridMambaLayer": _Mamba2DecodeSpec(),
    "NemotronHMamba2Mixer": _Mamba2DecodeSpec(),
    "Zamba2MambaMixer": _Mamba2DecodeSpec(needs_cache_position=False, masks_input=False),
}


def _needs_grad(module: Any, hidden_states: Any) -> bool:
    torch = sys.modules["torch"]
    if not torch.is_grad_enabled():
        return False
    return bool(hidden_states.requires_grad) or any(p.requires_grad for p in module.parameters())


# ``cache_position[0] > 0`` waits for the GPU, and every layer of the model asks it about the
# same tensor: (weak reference, tensor version, answer) of the last one read.
_POSITION_MEMO: list[tuple[Any, int, bool] | None] = [None]


def _past_first_position(cache_position: Any) -> bool:
    memo = _POSITION_MEMO[0]
    version = int(cache_position._version)
    if memo is not None and memo[0]() is cache_position and memo[1] == version:
        return memo[2]
    answer = bool(cache_position[0] > 0)
    _POSITION_MEMO[0] = (weakref.ref(cache_position), version, answer)
    return answer


def _commit_conv_state(conv_state: Any, next_window: Any, hist_len: int) -> None:
    """Write the fused step's ``KW - 1`` window back into a cache state of any length."""
    state_len = int(conv_state.shape[2])
    if state_len == hist_len:
        conv_state.copy_(next_window)
    else:
        torch = sys.modules["torch"]
        kept = conv_state[:, :, 1 : state_len - hist_len + 1]
        conv_state.copy_(torch.cat([kept, next_window], dim=2))


def _v5_decode_states(cache: Any, layer_idx: int, dtype: Any) -> tuple[Any, Any] | None:
    """The conv and recurrent state of a layer in a ``transformers`` 5 cache.

    None when the layer has no state yet, or records its past states (assisted decoding),
    which the module's own path stores.  The recurrent state may be fp32 when an unpatched
    call made it; the kernels take it in the dtype of the activations.
    """
    if cache.is_recording_past(layer_idx):
        return None
    conv_state = cache.get_conv_state(layer_idx, state_idx=0)
    state = cache.get_recurrent_state(layer_idx, state_idx=0)
    if conv_state is None or state is None:
        return None
    return conv_state, state.to(dtype)


def _mamba2_fused_decode(
    self: Any,
    spec: _Mamba2DecodeSpec,
    mod: types.ModuleType,
    hidden_states: Any,
    cache_params: Any,
    cache_position: Any,
    attention_mask: Any,
    v5: bool = False,
) -> Any:
    """The cached one-token branch of a Mamba-2 mixer on ``ops.mamba2_block_step``."""
    if cache_params is None or hidden_states.ndim != 3 or hidden_states.shape[1] != 1:
        return _NOT_FUSED
    if not v5:
        if spec.needs_previous_state and not getattr(cache_params, "has_previous_state", False):
            return _NOT_FUSED
        if spec.needs_cache_position and cache_position is None:
            return _NOT_FUSED
    cfg = get_config()
    if cfg.disabled_ops and is_op_disabled("mamba2_block_step", cfg):
        return _NOT_FUSED

    ops = importlib.import_module("metal_ssm.ops")
    io_dt = hidden_states.dtype
    if v5:
        states = _v5_decode_states(cache_params, self.layer_idx, io_dt)
        if states is None:
            return _NOT_FUSED
        conv_state, ssm_state = states
    else:
        conv_state = cache_params.conv_states[self.layer_idx]
        ssm_state = cache_params.ssm_states[self.layer_idx]
    weight = self.conv1d.weight  # (conv_dim, 1, KW)
    batch = int(hidden_states.shape[0])
    hist_len = int(weight.shape[-1]) - 1
    d_inner = int(self.intermediate_size)
    norm = getattr(self, "norm", None) if getattr(self, "mamba_rms_norm", True) else None
    if (
        ssm_state.ndim != 4
        or conv_state.ndim != 3
        or conv_state.shape[0] != batch
        or ssm_state.shape[0] != batch
        or not 1 <= hist_len <= 3
        or conv_state.shape[2] < hist_len
        or conv_state.dtype != io_dt
        or ssm_state.dtype != io_dt
        or weight.dtype != io_dt
        or self.activation not in ("silu", "swish")
        or self.in_proj.out_features != d_inner + int(self.conv_dim) + int(self.num_heads)
        or ssm_state.shape[3] > ops._BLOCK_STEP_MAX_D_STATE
        or batch * d_inner * int(ssm_state.shape[3]) >= ops._BLOCK_STEP_MAX_STATE_ELEMS
        or (norm is not None and tuple(norm.weight.shape) != (d_inner,))
        or _needs_grad(self, hidden_states)
    ):
        return _NOT_FUSED
    if not v5 and spec.needs_cache_position and not _past_first_position(cache_position):
        return _NOT_FUSED

    if spec.masks_input or v5:
        hidden_states = mod.apply_mask_to_padding_states(hidden_states, attention_mask)
        if hidden_states.shape[1] != 1:
            return _NOT_FUSED
    if spec.scaled_projection:
        hidden_states = hidden_states * self.ssm_in_multiplier
    zxbcdt = self.in_proj(hidden_states)
    if spec.scaled_projection:
        zxbcdt = zxbcdt * self.mup_vector
    zxbcdt = zxbcdt.squeeze(1)
    if zxbcdt.dtype != io_dt:  # autocast
        return _NOT_FUSED

    if norm is None:
        norm_kwargs: dict[str, Any] = {"rmsnorm": False}
    else:
        group_size = getattr(norm, "group_size", None)
        if group_size is None and getattr(norm, "n_groups", 1) != 1:
            group_size = d_inner // int(norm.n_groups)
        norm_kwargs = {
            "norm_weight": norm.weight,
            "norm_eps": float(norm.variance_epsilon),
            "norm_group_size": group_size,
            "norm_before_gate": bool(getattr(norm, "norm_before_gate", False)),
        }
    window = conv_state
    if conv_state.shape[2] != hist_len:
        window = conv_state[:, :, -hist_len:].contiguous()
    torch = sys.modules["torch"]
    y, next_window, next_ssm = ops.mamba2_block_step(
        zxbcdt,
        window,
        ssm_state,
        weight.squeeze(1),
        self.conv1d.bias,
        -torch.exp(self.A_log.float()),
        self.D,
        dt_bias=self.dt_bias,
        dt_softplus=True,
        conv_activation=self.activation,
        **norm_kwargs,
    )
    # The model's kernels update both cache states in place.
    _commit_conv_state(conv_state, next_window, hist_len)
    if v5:
        cache_params.increase_count(self.layer_idx, 0)
        cache_params.update_recurrent_state(next_ssm, self.layer_idx)
    else:
        ssm_state.copy_(next_ssm)
    return self.out_proj(y)[:, None]


@dataclasses.dataclass(frozen=True)
class _Mamba1DecodeSpec:
    """What sets a Mamba-1 mixer class apart in its cached single-token branch."""

    normalizes_parameters: bool = False  # FalconMamba ``rms_forward`` on dt, B and C
    needs_cache_position: bool = True  # else ``cache_params.has_previous_state``


_MAMBA1_DECODE_SPECS: dict[str, _Mamba1DecodeSpec] = {
    "MambaMixer": _Mamba1DecodeSpec(),
    "FalconMambaMixer": _Mamba1DecodeSpec(normalizes_parameters=True),
    "JambaMambaMixer": _Mamba1DecodeSpec(needs_cache_position=False),
}
_MAMBA1_V5_MIXERS = ("MambaMixer", "FalconMambaMixer", "JambaMambaMixer", "ZambaMambaMixer")


def _is_plain_linear(module: Any) -> bool:
    """Whether calling ``module`` is just the product with its weight: a quantized layer, an
    adapter around it or a hook on it does more (``accelerate`` replaces its ``forward``)."""
    return (
        type(module) in (sys.modules["torch"].nn.Linear, _METAL_LINEAR)
        and not module._forward_hooks
        and not module._forward_pre_hooks
        and "forward" not in vars(module)
    )


def _mamba1_projections(self: Any, xz: Any) -> tuple[Any, ...] | None:
    """``[x | z]``, the ``x_proj`` and ``dt_proj`` weights and the ``dt_proj`` bias."""
    if not hasattr(self, "x_proj_weight"):
        if not (_is_plain_linear(self.x_proj) and _is_plain_linear(self.dt_proj)):
            return None
        if self.x_proj.bias is not None:
            return None
        return xz, self.x_proj.weight, self.dt_proj.weight, self.dt_proj.bias
    # Zamba: weights per head, and x and z of a channel next to each other.
    xz = xz.view(xz.shape[0], -1, 2).transpose(1, 2).reshape(xz.shape[0], -1)
    dt_bias = self.dt_proj_bias
    return (
        xz,
        self.x_proj_weight,
        self.dt_proj_weight.reshape(-1, self.dt_proj_weight.shape[-1]),
        dt_bias.reshape(-1) if dt_bias is not None else None,
    )


def _mamba1_parameter_norm(self: Any) -> dict[str, Any]:
    """The norms of dt, B and C as arguments of ``ops.mamba1_block_step``."""
    if not hasattr(self, "dt_layernorm"):
        return {"param_norm_eps": getattr(self, "rms_eps", None)}
    norms = (self.dt_layernorm, self.b_layernorm, self.c_layernorm)
    torch = sys.modules["torch"]
    weights = [norm.weight for norm in norms]
    # FalconMamba has buffers of ones there that its norms do not read.
    weighted = isinstance(weights[0], torch.nn.Parameter)
    return {
        "param_norm_eps": float(norms[0].variance_epsilon),
        "param_norm_weight": torch.cat(weights) if weighted else None,
    }


def _mamba1_fused_decode(
    self: Any,
    mod: types.ModuleType,
    hidden_states: Any,
    cache: Any,
    cache_position: Any,
    attention_mask: Any,
    v5: bool = False,
) -> Any:
    """The cached one-token branch of a Mamba-1 mixer on ``ops.mamba1_block_step``.

    With ``transformers`` 4 the caller has checked that the cache holds a previous state.
    """
    del mod, cache_position
    # The models pass no mask to a cached one-token call.
    if hidden_states.ndim != 3 or hidden_states.shape[1] != 1 or attention_mask is not None:
        return _NOT_FUSED
    cfg = get_config()
    if cfg.disabled_ops and is_op_disabled("mamba1_block_step", cfg):
        return _NOT_FUSED
    torch = sys.modules["torch"]
    ops = importlib.import_module("metal_ssm.ops")
    io_dt = hidden_states.dtype
    if v5:
        states = _v5_decode_states(cache, self.layer_idx, torch.float32)
        if states is None:
            return _NOT_FUSED
        conv_state, ssm_state = states
    else:
        conv_state = cache.conv_states[self.layer_idx]
        ssm_state = cache.ssm_states[self.layer_idx]
    weight = self.conv1d.weight  # (Dm, 1, KW)
    batch, d_inner = int(hidden_states.shape[0]), int(weight.shape[0])
    hist_len = int(weight.shape[-1]) - 1
    d_state, rank = int(self.ssm_state_size), int(self.time_step_rank)
    if (
        conv_state.ndim != 3
        or conv_state.shape[0] != batch
        or ssm_state.shape[0] != batch
        or not 1 <= hist_len <= 3
        or conv_state.shape[2] < hist_len
        or conv_state.dtype != io_dt
        or self.activation not in ("silu", "swish")
        or d_state > ops._SELECTIVE_SCAN_MAX_D_STATE
        or rank + 2 * d_state > ops._MAMBA1_STEP_MAX_PROJ
        or _needs_grad(self, hidden_states)
    ):
        return _NOT_FUSED
    projections = _mamba1_projections(self, self.in_proj(hidden_states)[:, 0])
    if projections is None:
        return _NOT_FUSED
    xz, x_proj, dt_proj, dt_bias = projections
    if any(t.dtype != io_dt for t in (xz, weight, x_proj, dt_proj)):  # autocast, quantized
        return _NOT_FUSED

    window = conv_state
    if conv_state.shape[2] != hist_len:
        window = conv_state[:, :, -hist_len:].contiguous()
    y, next_window, next_state = ops.mamba1_block_step(
        xz,
        window,
        ssm_state.reshape(batch, d_inner, d_state),
        weight.squeeze(1),
        self.conv1d.bias,
        x_proj,
        dt_proj,
        self.A_log.reshape(d_inner, d_state),
        self.D.reshape(-1),
        dt_bias=dt_bias,
        conv_activation=self.activation,
        **_mamba1_parameter_norm(self),
    )
    _commit_conv_state(conv_state, next_window, hist_len)
    next_state = next_state.reshape(ssm_state.shape)
    if v5:
        cache.increase_count(self.layer_idx, 0)
        cache.update_recurrent_state(next_state, self.layer_idx)
    else:
        ssm_state.copy_(next_state)
    return self.out_proj(y)[:, None]


def _mamba1_decode(
    self: Any,
    spec: _Mamba1DecodeSpec,
    mod: types.ModuleType,
    hidden_states: Any,
    cache_params: Any,
    cache_position: Any,
    attention_mask: Any,
) -> Any:
    """The cached one-token branch of a ``transformers`` 4 Mamba-1 mixer.

    Runs the fused step, or else the kernels of the model's own branch without its waits for
    the GPU: the model asks ``cache_position[0] > 0`` twice in every layer; here the answer is
    read once per token (:func:`_past_first_position`).
    """
    if cache_params is None or hidden_states.ndim != 3 or hidden_states.shape[1] != 1:
        return _NOT_FUSED
    if not spec.needs_cache_position:
        if not cache_params.has_previous_state:
            return _NOT_FUSED
    elif cache_position is None or not _past_first_position(cache_position):
        return _NOT_FUSED
    out = _mamba1_fused_decode(
        self, mod, hidden_states, cache_params, cache_position, attention_mask
    )
    if out is not _NOT_FUSED or not spec.needs_cache_position:
        return out
    if spec.normalizes_parameters and hasattr(self.config, "_pre_quantization_dtype"):
        return _NOT_FUSED

    torch = sys.modules["torch"]
    x, gate = self.in_proj(hidden_states).transpose(1, 2).chunk(2, dim=1)
    if attention_mask is not None:
        x = x * attention_mask.unsqueeze(1)
    weight = self.conv1d.weight
    x = shim_conv1d.causal_conv1d_update(
        x.squeeze(-1),
        cache_params.conv_states[self.layer_idx],
        weight.view(weight.size(0), weight.size(2)),
        self.conv1d.bias,
        self.activation,
    ).unsqueeze(-1)
    if attention_mask is not None:
        x = x * attention_mask.unsqueeze(1)

    time_step, B, C = torch.split(
        self.x_proj(x.transpose(1, 2)),
        [self.time_step_rank, self.ssm_state_size, self.ssm_state_size],
        dim=-1,
    )
    if spec.normalizes_parameters:
        B = mod.rms_forward(B, variance_epsilon=self.rms_eps)
        C = mod.rms_forward(C, variance_epsilon=self.rms_eps)
        time_step = mod.rms_forward(time_step, variance_epsilon=self.rms_eps)
    dt = self.dt_proj.weight @ time_step.transpose(1, 2)
    dt_bias = self.dt_proj.bias.float() if hasattr(self.dt_proj, "bias") else None
    y = shim_mamba.selective_state_update(
        cache_params.ssm_states[self.layer_idx],
        x[..., 0],
        dt[..., 0],
        -torch.exp(self.A_log.float()),
        B[:, 0],
        C[:, 0],
        self.D,
        gate[..., 0],
        dt_bias,
        dt_softplus=True,
    ).unsqueeze(-1)
    return self.out_proj(y.transpose(1, 2))


def _forward_arg(names: tuple[str, ...], name: str, args: tuple[Any, ...], kwargs: Any) -> Any:
    if name in kwargs:
        return kwargs[name]
    try:
        idx = names.index(name)
    except ValueError:
        return None
    return args[idx] if idx < len(args) else None


def _make_mamba_mixer_mps_forward(
    orig_forward: Any,
    spec: _Mamba2DecodeSpec | None = None,
    mod: types.ModuleType | None = None,
    mamba1_spec: _Mamba1DecodeSpec | None = None,
) -> Any:
    names = tuple(inspect.signature(orig_forward).parameters)[1:]

    @functools.wraps(orig_forward)
    def _wrapped_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
        hidden_states = _extract_hidden_states(args, kwargs)
        fast = getattr(self, "cuda_kernels_forward", None)
        if _is_mps_tensor(hidden_states) and fast is not None:
            if spec is not None and mod is not None:
                out = _mamba2_fused_decode(
                    self,
                    spec,
                    mod,
                    hidden_states,
                    _forward_arg(names, "cache_params", args, kwargs),
                    _forward_arg(names, "cache_position", args, kwargs),
                    _forward_arg(names, "attention_mask", args, kwargs),
                )
                if out is not _NOT_FUSED:
                    return out
            elif mamba1_spec is not None and mod is not None:
                out = _mamba1_decode(
                    self,
                    mamba1_spec,
                    mod,
                    hidden_states,
                    _forward_arg(names, "cache_params", args, kwargs),
                    _forward_arg(names, "cache_position", args, kwargs),
                    _forward_arg(names, "attention_mask", args, kwargs),
                )
                if out is not _NOT_FUSED:
                    return out
            return fast(*args, **_accepted_kwargs(fast, kwargs))
        return orig_forward(self, *args, **kwargs)

    return _wrapped_forward


def _qwen3_next_projections(self: Any, hidden_states: Any) -> tuple[Any, ...]:
    query, key, value, z, b, a = self.fix_query_key_value_ordering(
        self.in_proj_qkvz(hidden_states), self.in_proj_ba(hidden_states)
    )
    batch = hidden_states.shape[0]
    torch = sys.modules["torch"]
    qkv = torch.cat([t.reshape(batch, -1) for t in (query, key, value)], dim=-1)
    return qkv, z, b, a


def _split_projections(self: Any, hidden_states: Any) -> tuple[Any, ...]:
    """The inputs of Qwen3.5, whose four projections need no reordering."""
    return (
        self.in_proj_qkv(hidden_states),
        self.in_proj_z(hidden_states),
        self.in_proj_b(hidden_states),
        self.in_proj_a(hidden_states),
    )


# Gated DeltaNet layers that take the fused block step: their input projections.  (OLMo
# Hybrid scales beta by 2, which the block step does not do.)
_DELTANET_DECODE_PROJECTIONS: dict[str, Any] = {
    "Qwen3NextGatedDeltaNet": _qwen3_next_projections,
    "Qwen3_5GatedDeltaNet": _split_projections,
    "Qwen3_5MoeGatedDeltaNet": _split_projections,
    "Qwen4TextGatedDeltaNet": _split_projections,
    "Qwen4MoeTextGatedDeltaNet": _split_projections,
    "Qwen4ExpTextGatedDeltaNet": _split_projections,
    "LaraMiniGatedDeltaNet": _split_projections,
}
_DELTANET_DECODE_NORMS = frozenset(
    name.replace("GatedDeltaNet", "RMSNormGated") for name in _DELTANET_DECODE_PROJECTIONS
)


def _deltanet_fused_decode(
    self: Any,
    mod: types.ModuleType,
    hidden_states: Any,
    cache_params: Any,
    cache_position: Any,
    attention_mask: Any,
    v5: bool = False,
    projections: Any = _qwen3_next_projections,
) -> Any:
    """The cached one-token branch of a Gated DeltaNet layer on the fused block step.

    ``projections(self, hidden_states)`` gives the layer's qkv, z, b and a.
    """
    if cache_params is None or hidden_states.ndim != 3 or hidden_states.shape[1] != 1:
        return _NOT_FUSED
    if not v5 and (cache_position is None or not cache_params.has_previous_state):
        return _NOT_FUSED
    cfg = get_config()
    if cfg.disabled_ops and is_op_disabled("gated_deltanet_block_step", cfg):
        return _NOT_FUSED

    ops = importlib.import_module("metal_ssm.ops")
    io_dt = hidden_states.dtype
    if v5:
        states = _v5_decode_states(cache_params, self.layer_idx, io_dt)
        if states is None:
            return _NOT_FUSED
        conv_state, state = states
    else:
        conv_state = cache_params.conv_states[self.layer_idx]
        state = cache_params.recurrent_states[self.layer_idx]
    weight = self.conv1d.weight  # (conv_dim, 1, KW)
    batch = int(hidden_states.shape[0])
    hist_len = int(weight.shape[-1]) - 1
    k_dim, v_dim = int(self.head_k_dim), int(self.head_v_dim)
    norm = self.norm
    if (
        conv_state is None
        or state is None
        or state.ndim != 4
        or conv_state.ndim != 3
        or tuple(state.shape) != (batch, int(self.num_v_heads), k_dim, v_dim)
        or conv_state.shape[0] != batch
        or not 1 <= hist_len <= 3
        or conv_state.shape[2] < hist_len
        or conv_state.dtype != io_dt
        or state.dtype != io_dt
        or weight.dtype != io_dt
        or self.activation not in ("silu", "swish")
        or type(norm).__name__ not in _DELTANET_DECODE_NORMS
        # Qwen4 can gate its output with another activation.
        or getattr(norm, "activation", "silu") not in ("silu", "swish")
        or k_dim > ops._BLOCK_STEP_MAX_D_STATE
        or batch * int(self.value_dim) * k_dim >= ops._BLOCK_STEP_MAX_STATE_ELEMS
        or _needs_grad(self, hidden_states)
    ):
        return _NOT_FUSED

    hidden_states = mod.apply_mask_to_padding_states(hidden_states, attention_mask)
    if hidden_states.shape[1] != 1:
        return _NOT_FUSED
    qkv, z, b, a = projections(self, hidden_states)
    torch = sys.modules["torch"]
    if qkv.dtype != io_dt:  # autocast
        return _NOT_FUSED
    window = conv_state
    if conv_state.shape[2] != hist_len:
        window = conv_state[:, :, -hist_len:].contiguous()
    out, next_window, next_state = ops.gated_deltanet_block_step(
        qkv.reshape(batch, -1),
        a.reshape(batch, -1),
        b.reshape(batch, -1),
        window,
        state,
        weight.squeeze(1),
        self.conv1d.bias,
        z.reshape(batch, -1),
        A=-torch.exp(self.A_log.float()),
        dt_bias=self.dt_bias,
        conv_activation=self.activation,
        use_qk_l2norm_in_kernel=True,
        norm_weight=norm.weight,
        norm_eps=float(norm.variance_epsilon),
    )
    # As in the model: the conv state is updated in place, the recurrent state replaced.
    _commit_conv_state(conv_state, next_window, hist_len)
    if v5:
        cache_params.increase_count(self.layer_idx, 0)
        cache_params.update_recurrent_state(next_state, self.layer_idx)
    else:
        cache_params.recurrent_states[self.layer_idx] = next_state
    return self.out_proj(out[:, None])


def _low_rank_projections(self: Any, hidden_states: Any) -> tuple[Any, Any]:
    """The decay and output gate inputs of Kimi Linear and GLM-5-Next."""
    forget = self.forget_gate
    return (
        forget.f_b_proj(forget.f_a_proj(hidden_states)),
        self.g_b_proj(self.g_a_proj(hidden_states)),
    )


def _full_rank_projections(self: Any, hidden_states: Any) -> tuple[Any, Any]:
    """The decay and output gate inputs of Bailing Hybrid."""
    return self.forget_gate.f_proj(hidden_states), self.g_proj(hidden_states)


# Kimi Delta Attention layers: the projections of their gates, and the lower bound of their
# log decay (None for the unbounded softplus form).
_KIMI_DELTA_DECODE_SPECS: dict[str, tuple[Any, Any]] = {
    "KimiLinearDeltaAttention": (_low_rank_projections, lambda gate: None),
    "Glm5NextTextLinearAttention": (
        _low_rank_projections,
        lambda gate: gate.safe_gate_lower_bound,
    ),
    "BailingHybridDeltaAttention": (
        _full_rank_projections,
        lambda gate: gate.lower_bound if gate.safe_gate else None,
    ),
}


def _kimi_delta_fused_decode(
    self: Any,
    spec: tuple[Any, Any],
    mod: types.ModuleType,
    hidden_states: Any,
    cache: Any,
    cache_position: Any,
    attention_mask: Any,
    v5: bool = True,
) -> Any:
    """The cached one-token branch of a Kimi Delta Attention layer on the fused block step."""
    del cache_position, v5  # only ``transformers`` 5 has these models
    if hidden_states.ndim != 3 or hidden_states.shape[1] != 1:
        return _NOT_FUSED
    cfg = get_config()
    if cfg.disabled_ops and is_op_disabled("kimi_delta_attention_block_step", cfg):
        return _NOT_FUSED
    torch = sys.modules["torch"]
    # The models cache the recurrent state in fp32, and so does the block step.
    states = _v5_decode_states(cache, self.layer_idx, torch.float32)
    if states is None:
        return _NOT_FUSED
    conv_state, state = states
    ops = importlib.import_module("metal_ssm.ops")
    io_dt = hidden_states.dtype
    batch, dim = int(hidden_states.shape[0]), int(self.head_dim)
    weight, bias = self.conv1d.weight, self.conv1d.bias  # (conv_dim, 1, KW)
    hist_len = int(weight.shape[-1]) - 1
    norm, forget = self.o_norm, self.forget_gate
    if (
        tuple(state.shape) != (batch, int(self.num_heads), dim, dim)
        or conv_state.ndim != 3
        or conv_state.shape[0] != batch
        or not 1 <= hist_len <= 3
        or conv_state.shape[2] < hist_len
        or conv_state.dtype != io_dt
        or self.activation not in ("silu", "swish")
        or norm.activation != "sigmoid"
        or dim > ops._BLOCK_STEP_MAX_D_STATE
        or state.numel() >= ops._BLOCK_STEP_MAX_STATE_ELEMS
        or _needs_grad(self, hidden_states)
    ):
        return _NOT_FUSED

    hidden_states = mod.apply_mask_to_padding_states(hidden_states, attention_mask)
    if hidden_states.shape[1] != 1:
        return _NOT_FUSED
    x = hidden_states[:, 0]
    qkv = torch.cat([self.q_proj(x), self.k_proj(x), self.v_proj(x)], dim=-1)
    if qkv.dtype != io_dt:  # autocast
        return _NOT_FUSED
    gates, lower_bound = spec
    decay_in, gate = gates(self, x)
    window = conv_state
    if conv_state.shape[2] != hist_len:
        window = conv_state[:, :, -hist_len:].contiguous()
    # Two of the models keep the convolution weight in fp32.
    weight, bias = as_dtype_of(qkv, weight.squeeze(1), bias)
    out, next_window, next_state = ops.kimi_delta_attention_block_step(
        qkv,
        decay_in,
        self.b_proj(x),
        window,
        state,
        weight,
        bias,
        gate,
        decay_rate=torch.exp(forget.A_log.float()).reshape(-1),
        dt_bias=forget.dt_bias,
        decay_lower_bound=lower_bound(forget),
        conv_activation=self.activation,
        norm_weight=norm.weight,
        norm_eps=float(norm.variance_epsilon),
    )
    _commit_conv_state(conv_state, next_window, hist_len)
    cache.increase_count(self.layer_idx, 0)
    cache.update_recurrent_state(next_state, self.layer_idx)
    return self.o_proj(out[:, None])


def _make_deltanet_mps_forward(orig_forward: Any, mod: types.ModuleType | None = None) -> Any:
    names = tuple(inspect.signature(orig_forward).parameters)[1:]

    @functools.wraps(orig_forward)
    def _wrapped_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
        hidden_states = _extract_hidden_states(args, kwargs)
        if not _is_mps_tensor(hidden_states):
            return orig_forward(self, *args, **kwargs)

        if mod is not None:
            out = _deltanet_fused_decode(
                self,
                mod,
                hidden_states,
                _forward_arg(names, "cache_params", args, kwargs),
                _forward_arg(names, "cache_position", args, kwargs),
                _forward_arg(names, "attention_mask", args, kwargs),
            )
            if out is not _NOT_FUSED:
                return out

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


def _make_v5_mixer_forward(orig_forward: Any, mod: types.ModuleType, decode: Any) -> Any:
    """A ``transformers`` 5 mixer ``forward`` with its cached one-token call on ``decode``.

    Every other call runs the model's own ``forward``, whose kernels the patch rebound.
    """
    names = tuple(inspect.signature(orig_forward).parameters)[1:]

    @functools.wraps(orig_forward)
    def _wrapped_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
        hidden_states = _extract_hidden_states(args, kwargs)
        cache = _forward_arg(names, "cache", args, kwargs)
        if cache is None:
            cache = kwargs.get("cache_params")  # deprecated name
        if cache is not None and _is_mps_tensor(hidden_states):
            mask = _forward_arg(names, "attention_mask", args, kwargs)
            out = decode(self, mod, hidden_states, cache, None, mask, v5=True)
            if out is not _NOT_FUSED:
                return out
        return orig_forward(self, *args, **kwargs)

    return _wrapped_forward


def _v5_decode_function(cls_name: str) -> Any:
    """The fused one-token step for a mixer class, or None if it has none."""
    projections = _DELTANET_DECODE_PROJECTIONS.get(cls_name)
    if projections is not None:
        return functools.partial(_deltanet_fused_decode, projections=projections)
    kda_spec = _KIMI_DELTA_DECODE_SPECS.get(cls_name)
    if kda_spec is not None:

        def _kda_decode(self: Any, *args: Any, **kwargs: Any) -> Any:
            return _kimi_delta_fused_decode(self, kda_spec, *args, **kwargs)

        return _kda_decode
    if cls_name in _MAMBA1_V5_MIXERS:
        return _mamba1_fused_decode
    spec = _MAMBA2_DECODE_SPECS.get(cls_name)
    if spec is None:
        return None

    def _decode(self: Any, *args: Any, **kwargs: Any) -> Any:
        return _mamba2_fused_decode(self, spec, *args, **kwargs)

    return _decode


class TransformersPatchContext:
    """Reversible handle returned by ``patch_hf_models()`` (usable globally or via ``with``)."""

    def __init__(self) -> None:
        self._saved_module_attrs: list[tuple[types.ModuleType, str, Any]] = []
        self._saved_class_forwards: list[tuple[type[Any], Any]] = []
        self._patched_remote: set[int] = set()
        self._linear_models: weakref.WeakSet[Any] = weakref.WeakSet()
        self._adopted_linears: weakref.WeakSet[Any] = weakref.WeakSet()
        self._active: bool = False
        self._apply()

    @property
    def active(self) -> bool:
        return self._active

    def _patch_remote_module(self, mod: Any) -> None:
        if not isinstance(mod, types.ModuleType) or id(mod) in self._patched_remote:
            return
        for marker, fn_name, make in _REMOTE_CODE_FUNCTIONS:
            orig_fn = mod.__dict__.get(fn_name)
            if marker in mod.__dict__ and orig_fn is not None:
                self._set_mod_attr(mod, fn_name, make(orig_fn))
                self._patched_remote.add(id(mod))
                self._fix_remote_rwkv_classes(mod)

    def _fix_remote_rwkv_classes(self, mod: types.ModuleType) -> None:
        """Let the Hub RWKV-5/6 classes (written for ``transformers`` 4.34) load and generate.

        Their ``_keep_in_fp32_modules`` names ``time_first``, which recent ``transformers``
        rejects since the parameter is ``time_faaaa``; and their causal-LM classes predate
        ``GenerationMixin`` becoming opt-in.  Both are restored by ``unpatch()``.
        """
        try:
            from transformers import GenerationMixin
        except ImportError:  # pragma: no cover
            return
        for obj in list(mod.__dict__.values()):
            if not isinstance(obj, type) or obj.__module__ != mod.__name__:
                continue
            keep = obj.__dict__.get("_keep_in_fp32_modules")
            if isinstance(keep, list) and "time_first" in keep:
                fixed = ["time_faaaa" if n == "time_first" else n for n in keep]
                self._set_mod_attr(obj, "_keep_in_fp32_modules", fixed)  # type: ignore[arg-type]
            if obj.__name__.endswith("ForCausalLM") and not issubclass(obj, GenerationMixin):
                bases = (*obj.__bases__, GenerationMixin)
                self._set_mod_attr(obj, "__bases__", bases)  # type: ignore[arg-type]
            init = obj.__dict__.get("_init_weights")
            if init is not None and "rwkv6_linear_attention_cpu" in mod.__dict__:
                self._set_mod_attr(obj, "_init_weights", _fix_rwkv6_init(init))

    def _hook_remote_code(self) -> None:
        """Patch remote-code modules already imported, and those loaded while active."""
        for name, mod in list(sys.modules.items()):
            if name.startswith("transformers_modules."):
                self._patch_remote_module(mod)
        try:
            dmu = importlib.import_module("transformers.dynamic_module_utils")
        except ImportError:
            return
        orig_get = getattr(dmu, "get_class_in_module", None)
        if orig_get is None:
            return

        @functools.wraps(orig_get)
        def _get_class_in_module(*args: Any, **kwargs: Any) -> Any:
            path = args[1] if len(args) > 1 else kwargs.get("module_path", "")
            if self._active:
                with _remote_rwkv_import_standins(path):
                    cls = orig_get(*args, **kwargs)
            else:
                cls = orig_get(*args, **kwargs)
            if self._active:
                self._patch_remote_module(sys.modules.get(getattr(cls, "__module__", "")))
            return cls

        self._set_mod_attr(dmu, "get_class_in_module", _get_class_in_module)

        orig_check = getattr(dmu, "check_imports", None)
        get_relative = getattr(dmu, "get_relative_imports", None)
        if orig_check is None or get_relative is None:
            return

        # The Hub RWKV-5/6 files import ``bitsandbytes`` only for their 4-bit rescale path, and
        # ``RWKV/rwkv-5-world-*`` checks for ``flash_rwkv`` through ``pkg_resources``.
        @functools.wraps(orig_check)
        def _check_imports(filename: Any) -> Any:
            try:
                return orig_check(filename)
            except ImportError as exc:
                name = str(filename).replace("\\", "/").rsplit("/", 1)[-1]
                match = re.search(r"environment: (.+?)\. Run", str(exc))
                missing = {m.strip() for m in match.group(1).split(",")} if match else set()
                optional = missing and missing <= _REMOTE_RWKV_OPTIONAL_IMPORTS
                if self._active and optional and name in _REMOTE_RWKV_FILES:
                    return get_relative(filename)
                raise

        self._set_mod_attr(dmu, "check_imports", _check_imports)

    def _adopt_linears(self, model: Any) -> None:
        """Switch the plain ``nn.Linear`` layers of ``model`` to ``MetalLinear`` (once)."""
        if not self._active or model in self._linear_models:
            return
        import torch

        cls = _metal_linear_class()
        for module in model.modules():
            if type(module) is torch.nn.Linear:
                module.__class__ = cls
                self._adopted_linears.add(module)
        self._linear_models.add(model)

    def _set_mod_attr(self, mod: types.ModuleType, attr: str, value: Any) -> None:
        prev = getattr(mod, attr, _SENTINEL)
        self._saved_module_attrs.append((mod, attr, prev))
        setattr(mod, attr, value)

    def _patch_v5_module(self, mod: types.ModuleType, mixer_names: tuple[str, ...]) -> None:
        for sym_name, shim in _V5_KERNELS.items():
            orig_kernel = getattr(mod, sym_name, None)
            if orig_kernel is not None:
                self._set_mod_attr(mod, sym_name, _make_v5_kernel(orig_kernel, shim))
        for cls_name in mixer_names:
            mixer_cls = getattr(mod, cls_name, None)
            decode = _v5_decode_function(cls_name)
            if mixer_cls is None or decode is None:
                continue
            orig_fwd = mixer_cls.forward
            self._saved_class_forwards.append((mixer_cls, orig_fwd))
            mixer_cls.forward = _make_v5_mixer_forward(orig_fwd, mod, decode)

    def _apply(self) -> None:
        if self._active:
            return
        install_import_shims(overwrite=False)
        unsupported = _unsupported_version()
        if unsupported is not None:
            warnings.warn(
                f"metal_ssm.patch_hf_models() does not support transformers {unsupported}: its "
                f"models stay on PyTorch. Use transformers 4.48 to 4.57, or 5.26 or newer.",
                UserWarning,
                stacklevel=4,
            )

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

        for mod_path, mixer_names in (*_TARGET_MODEL_MODULES, *_V5_MODEL_MODULES):
            try:
                mod = _import_target(mod_path, unsupported)
            except ImportError:
                continue

            if _is_v5_module(mod):
                self._patch_v5_module(mod, mixer_names)
                continue

            if (mod_path, mixer_names) in _V5_MODEL_MODULES:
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
                    mixer_cls.forward = _make_deltanet_mps_forward(orig_fwd, mod)
                else:
                    mixer_cls.forward = _make_mamba_mixer_mps_forward(
                        orig_fwd,
                        _MAMBA2_DECODE_SPECS.get(cls_name),
                        mod,
                        _MAMBA1_DECODE_SPECS.get(cls_name),
                    )

        for mod_path, fn_name, make in _TARGET_MODULE_FUNCTIONS:
            try:
                mod = _import_target(mod_path, unsupported)
            except ImportError:
                continue
            orig_fn = getattr(mod, fn_name, None)
            if orig_fn is not None:
                self._set_mod_attr(mod, fn_name, make(orig_fn))

        for mod_path, cls_name, make in _TARGET_CLASS_FORWARDS:
            try:
                mod = _import_target(mod_path, unsupported)
            except ImportError:
                continue
            backend_cls = getattr(mod, cls_name, None)
            if backend_cls is None or not hasattr(backend_cls, "forward"):
                continue
            if _is_v5_module(mod):  # its experts run on PyTorch's grouped matmul on mps
                continue
            orig_fwd = backend_cls.forward
            self._saved_class_forwards.append((backend_cls, orig_fwd))
            backend_cls.forward = make(orig_fwd)

        owners: list[type[Any]] = []
        for mod_path in _LINEAR_OWNER_MODULES:
            try:
                owners.extend(_linear_owner_classes(_import_target(mod_path, unsupported)))
            except ImportError:
                continue
        for mod_path, cls_names in _TARGET_LINEAR_OWNERS:
            try:
                mod = _import_target(mod_path, unsupported)
            except ImportError:
                continue
            for cls_name in cls_names:
                owner_cls = getattr(mod, cls_name, None)
                if owner_cls is not None and hasattr(owner_cls, "forward"):
                    owners.append(owner_cls)
        for owner_cls in owners:
            orig_fwd = owner_cls.forward
            self._saved_class_forwards.append((owner_cls, orig_fwd))
            owner_cls.forward = _make_linear_owner_forward(orig_fwd, self)

        self._active = True
        self._hook_remote_code()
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
        self._patched_remote.clear()
        if self._adopted_linears:
            import torch

            for module in list(self._adopted_linears):
                if type(module) is _METAL_LINEAR:
                    module.__class__ = torch.nn.Linear
        self._adopted_linears = weakref.WeakSet()
        self._linear_models = weakref.WeakSet()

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


def patch_hf_models() -> TransformersPatchContext:
    """Patch the RWKV, Mamba, Qwen3-Next and xLSTM models of the Hugging Face ``transformers``
    library to use the Metal kernels on MPS.

    Only the state-space and recurrent layers listed below are replaced: attention models
    are untouched, and in hybrid models the attention layers stay on PyTorch.

    Covers RWKV-4, the Hub RWKV-5 (Eagle and World) / RWKV-6 remote-code models (``trust_remote_code``,
    whether loaded before or while the patch is active), the ``fla-hub`` RWKV-7 models
    (their ``fla.models.rwkv7`` import resolves to ``metal_ssm.models.rwkv7``), Mamba, Falcon-Mamba, Jamba, Mamba-2, Falcon-H1, Nemotron-H, Bamba, Zamba2, Granite 4.0 hybrid, Qwen3-Next and
    xLSTM (the mLSTM backend of ``transformers`` and of the ``xlstm`` package).  With
    ``transformers`` 5 also Zamba, Qwen3.5, Qwen4, Lara Mini, OLMo Hybrid, Kimi Linear,
    GLM-5-Next and Bailing Hybrid.

    The ``nn.Linear`` layers of the ``transformers`` models above (not the Hub remote-code
    RWKV-5 / RWKV-6 / RWKV-7 ones) also go through ``metal_ssm.ops.linear``: PyTorch's own
    product unless ``fp32_matmul_precision="high"``, which runs large fp32 layers on a
    TF32 tensor-op kernel on M5 -- see there.  That includes the projections and MLPs of
    the attention layers of hybrid models; the attention product itself stays on PyTorch.

    Supports ``transformers`` 4.48 to 4.57 and 5.26 or newer.  The models of 5.0 to 5.25 have
    other kernel and cache interfaces: they stay on PyTorch, with a warning.

    A cached one-token call of the Mamba-2 models (Mamba-2, Falcon-H1, Bamba, Zamba2, Granite
    4.0 hybrid, Nemotron-H), Qwen3-Next, Qwen3.5, Qwen4, Lara Mini and the
    Kimi Delta Attention models (Kimi Linear, GLM-5-Next, Bailing Hybrid) runs on the fused
    ``ops.mamba2_block_step`` / ``ops.gated_deltanet_block_step`` /
    ``ops.kimi_delta_attention_block_step`` when no gradient is needed; disabling that op
    (``disabled_ops``) keeps the separate conv-update, state-update and norm kernels.  A
    cached one-token call of Mamba and Falcon-Mamba runs the model's branch with the cache
    position read once per token instead of twice per layer (``transformers`` 4 only; 5 does
    not read it).

    The sparse mixture-of-experts MLP of Qwen3-Next reads the chosen experts once per call
    (up to 64 token rows, no gradient needed) instead of waiting for the GPU for every
    expert, with the same result bit for bit; the Granite one skips experts without rows.
    That is for ``transformers`` 4: version 5 runs the experts on a grouped matmul.

    Under ``torch.autocast`` the kernels take the dtype of the activations: parameters and
    cache states are cast to it.

    Only inputs on ``mps`` take the Metal path. ``unpatch()`` restores the modules and mixer
    classes, but Qwen3-Next layers *built* while the patch is active keep the Metal kernels,
    since that model binds its kernels when the layer is constructed.  Falcon-Mamba training
    follows the model's own forward (RMS-norm on ``time_step``), not the upstream fused CUDA
    training kernel, which normalizes ``delta`` instead.
    """
    return TransformersPatchContext()


def unpatch_hf_models() -> None:
    """Revert all active ``patch_hf_models()`` hooks."""
    for ctx in list(reversed(_ACTIVE_PATCHES)):
        ctx.unpatch()


def _warn_renamed(old: str, new: str) -> None:
    warnings.warn(
        f"metal_ssm.{old}() has been renamed to metal_ssm.{new}() and will be removed in a "
        f"future release; it patches the supported models of the Hugging Face transformers "
        f"library, not transformer architectures in general.",
        FutureWarning,
        stacklevel=3,
    )


def patch_transformers() -> TransformersPatchContext:
    """Deprecated name of :func:`patch_hf_models`; it will be removed in a future release."""
    _warn_renamed("patch_transformers", "patch_hf_models")
    return patch_hf_models()


def unpatch_transformers() -> None:
    """Deprecated name of :func:`unpatch_hf_models`; it will be removed in a future release."""
    _warn_renamed("unpatch_transformers", "unpatch_hf_models")
    unpatch_hf_models()
