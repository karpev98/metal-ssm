"""Drop-in ecosystem shims for ``causal_conv1d``, ``mamba_ssm``, ``fla``, and ``transformers``."""

from __future__ import annotations

from metal_ssm.shims import causal_conv1d, fla, mamba_ssm
from metal_ssm.shims.transformers_patch import (
    TransformersPatchContext,
    install_import_shims,
    patch_hf_models,
    patch_transformers,
    uninstall_import_shims,
    unpatch_hf_models,
    unpatch_transformers,
)

__all__ = [
    "TransformersPatchContext",
    "causal_conv1d",
    "fla",
    "install_import_shims",
    "mamba_ssm",
    "patch_hf_models",
    "patch_transformers",
    "uninstall_import_shims",
    "unpatch_hf_models",
    "unpatch_transformers",
]
