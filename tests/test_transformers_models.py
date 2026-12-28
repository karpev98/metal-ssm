"""``patch_hf_models()`` on real Hugging Face model classes (small random-weight configs).

Each test checks that the patched model runs on the Metal kernels (dispatch telemetry) and
matches the unpatched PyTorch path, for prefill, cached decode and a training step.
"""

from __future__ import annotations

import collections
import contextlib
import inspect
import sys
from collections.abc import Callable, Iterator
from typing import Any
from unittest import mock

import pytest

import metal_ssm
from metal_ssm.config import override_config
from metal_ssm.shims import uninstall_import_shims, unpatch_hf_models

pytestmark = pytest.mark.requires_torch_mps

transformers = pytest.importorskip("transformers")

# ``transformers`` 5 has other kernel hooks, another cache and another MoE implementation.
_V5 = int(transformers.__version__.split(".")[0]) >= 5
_v4_only = pytest.mark.skipif(_V5, reason="covers a branch that only transformers 4 has")
_v5_only = pytest.mark.skipif(not _V5, reason="needs the cache of transformers 5")

_BASE = {"vocab_size": 512, "hidden_size": 256, "intermediate_size": 512}
_SSM = {
    "mamba_n_heads": 8,
    "mamba_d_head": 64,
    "mamba_d_state": 64,
    "mamba_n_groups": 1,
    "mamba_chunk_size": 64,
    "mamba_d_conv": 4,
    "mamba_expand": 2,
}
_ATTN = {"num_attention_heads": 4, "num_key_value_heads": 2}


def _rwkv() -> Any:
    cfg = transformers.RwkvConfig(
        vocab_size=512,
        hidden_size=256,
        num_hidden_layers=2,
        attention_hidden_size=256,
        intermediate_size=512,
        context_length=256,
    )
    return transformers.RwkvForCausalLM(cfg)


def _mamba() -> Any:
    cfg = transformers.MambaConfig(
        vocab_size=512, hidden_size=256, state_size=16, num_hidden_layers=2, expand=2
    )
    return transformers.MambaForCausalLM(cfg)


def _falcon_mamba() -> Any:
    cfg = transformers.FalconMambaConfig(
        vocab_size=512, hidden_size=256, state_size=16, num_hidden_layers=2, expand=2
    )
    return transformers.FalconMambaForCausalLM(cfg)


def _jamba() -> Any:
    cfg = transformers.JambaConfig(
        **_BASE,
        **_ATTN,
        num_hidden_layers=2,
        attn_layer_period=2,
        attn_layer_offset=1,
        num_experts=2,
        expert_layer_period=2,
        expert_layer_offset=1,
        mamba_d_state=16,
        mamba_expand=2,
        use_mamba_kernels=False,  # unpatched reference runs on MPS
    )
    return transformers.JambaForCausalLM(cfg)


def _mamba2(**overrides: Any) -> Any:
    kwargs: dict[str, Any] = {
        "vocab_size": 512,
        "hidden_size": 256,
        "num_hidden_layers": 2,
        "num_heads": 8,
        "head_dim": 64,
        "state_size": 64,
        "n_groups": 1,
        "expand": 2,
        "chunk_size": 64,
    }
    return transformers.Mamba2ForCausalLM(transformers.Mamba2Config(**{**kwargs, **overrides}))


def _falcon_h1(**overrides: Any) -> Any:
    kwargs = {**_BASE, **_ATTN, **_SSM, "num_hidden_layers": 2, "head_dim": 64, "mamba_d_ssm": 512}
    return transformers.FalconH1ForCausalLM(transformers.FalconH1Config(**{**kwargs, **overrides}))


def _bamba() -> Any:
    cfg = transformers.BambaConfig(
        **_BASE, **_ATTN, **_SSM, num_hidden_layers=2, attn_layer_indices=[1]
    )
    return transformers.BambaForCausalLM(cfg)


def _zamba2(**overrides: Any) -> Any:
    kwargs: dict[str, Any] = {
        "vocab_size": 512,
        "hidden_size": 256,
        "intermediate_size": 512,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "mamba_d_state": 64,
        "mamba_headdim": 64,
        "n_mamba_heads": 8,
        "mamba_ngroups": 1,
        "chunk_size": 64,
        "mamba_expand": 2,
        "layers_block_type": ["mamba", "hybrid"],
        "hybrid_layer_ids": [1],
        "use_mem_rope": False,
    }
    return transformers.Zamba2ForCausalLM(transformers.Zamba2Config(**{**kwargs, **overrides}))


def _granite_hybrid(num_experts_per_tok: int = 2) -> Any:
    cfg = transformers.GraniteMoeHybridConfig(
        **_BASE,
        **_ATTN,
        **_SSM,
        num_hidden_layers=2,
        layer_types=["mamba", "attention"],
        num_local_experts=4,
        num_experts_per_tok=num_experts_per_tok,
        shared_intermediate_size=256,
    )
    return transformers.GraniteMoeHybridForCausalLM(cfg)


def _nemotron_h() -> Any:
    cfg = transformers.NemotronHConfig(
        **_BASE,
        **_ATTN,
        head_dim=64,
        layers_block_type=["mamba", "attention", "mlp"],
        ssm_state_size=64,
        mamba_num_heads=8,
        mamba_head_dim=64,
        n_groups=2,
        chunk_size=64,
    )
    return transformers.NemotronHForCausalLM(cfg)


def _qwen3_next(**overrides: Any) -> Any:
    kwargs: dict[str, Any] = {
        **_BASE,
        **_ATTN,
        "num_hidden_layers": 2,
        "head_dim": 64,
        "linear_num_key_heads": 4,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 64,
        "linear_value_head_dim": 64,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 128,
        "shared_expert_intermediate_size": 128,
        "layer_types": ["linear_attention", "full_attention"],
    }
    return transformers.Qwen3NextForCausalLM(
        transformers.Qwen3NextConfig(**{**kwargs, **overrides})
    )


_DELTANET: dict[str, Any] = {
    **_BASE,
    **_ATTN,
    "num_hidden_layers": 2,
    "head_dim": 64,
    "linear_num_key_heads": 4,
    "linear_num_value_heads": 4,
    "linear_key_head_dim": 64,
    "linear_value_head_dim": 64,
    "layer_types": ["linear_attention", "full_attention"],
}
_MOE = {
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 128,
    "shared_expert_intermediate_size": 128,
}
_QWEN4 = {
    "layer_types": ["linear_attention", "indexed_attention"],
    "hc_count": 2,
    "hc_lowrank": 16,
    "indexer_n_heads": 2,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 64,
    "indexer_budget": 64,
    "indexer_compress_ratio": 4,
}


def _v5_model(config: str, model: str, *parts: dict[str, Any]) -> Callable[..., Any]:
    """Builder of a model that only ``transformers`` 5 has."""

    def _build(**overrides: Any) -> Any:
        kwargs = {k: v for part in (*parts, overrides) for k, v in part.items()}
        cfg = getattr(transformers, config)(**kwargs)
        return getattr(transformers, model)(cfg)

    return _build


_ZAMBA = {
    **_BASE,
    "num_hidden_layers": 3,  # the hybrid layers share a transformer, tied from the second on
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "n_mamba_heads": 2,
    "layers_block_type": ["mamba", "hybrid", "hybrid"],
}
_V5_DELTANET = {
    "qwen3_5": _v5_model("Qwen3_5TextConfig", "Qwen3_5ForCausalLM", _DELTANET),
    "qwen3_5_moe": _v5_model("Qwen3_5MoeTextConfig", "Qwen3_5MoeForCausalLM", _DELTANET, _MOE),
    "qwen4": _v5_model("Qwen4TextConfig", "Qwen4ForCausalLM", _DELTANET, _QWEN4),
    "qwen4_moe": _v5_model("Qwen4MoeTextConfig", "Qwen4MoeForCausalLM", _DELTANET, _MOE, _QWEN4),
    "qwen4_exp": _v5_model("Qwen4ExpTextConfig", "Qwen4ExpForCausalLM", _DELTANET, _MOE, _QWEN4),
    "lara_mini": _v5_model("LaraMiniConfig", "LaraMiniForCausalLM", _DELTANET, _MOE),
}


_KDA = {
    **_BASE,
    **_ATTN,
    "num_hidden_layers": 2,
    "layer_types": ["linear_attention", "full_attention"],
    "mlp_layer_types": ["dense", "sparse"],
    "linear_num_heads": 4,
    "linear_head_dim": 64,
    "kv_lora_rank": 32,
    "qk_rope_head_dim": 32,
    "qk_nope_head_dim": 32,
    "v_head_dim": 64,
    "num_experts": 4,
    "num_experts_per_token": 2,
    "moe_intermediate_size": 128,
    "num_expert_group": 1,
    "topk_group": 1,
    "pad_token_id": 0,
}


def _glm5_next(**overrides: Any) -> Any:
    text: dict[str, Any] = {
        **_KDA,
        "layer_types": ["linear_attention", "indexed_attention"],
        "num_key_value_heads": 4,
        "qk_rope_head_dim": 0,
        "qk_nope_head_dim": 64,
        "q_lora_rank": 32,
        "n_routed_experts": 4,
        "num_experts_per_tok": 2,
        "n_group": 1,
        "index_n_heads": 2,
        "index_head_dim": 64,
        "index_topk": 64,
        "index_kpool": 4,
        "indexer_types": ["full", "full"],
        **overrides,
    }
    del text["num_experts"], text["num_experts_per_token"], text["num_expert_group"]
    vision = {"depth": 1, "hidden_size": 64, "num_heads": 2, "intermediate_size": 64}
    cfg = transformers.Glm5NextConfig(
        text_config=text, vision_config={**vision, "out_hidden_size": text["hidden_size"]}
    )
    return transformers.Glm5NextForConditionalGeneration(cfg)


_V5_KDA = {
    "kimi_linear": _v5_model("KimiLinearConfig", "KimiLinearForCausalLM", _KDA),
    "glm5_next": _glm5_next,
    "bailing_hybrid": _v5_model("BailingHybridConfig", "BailingHybridForCausalLM", _KDA),
}


def _xlstm(chunk_size: int = 256) -> Any:
    # chunk_size above the test lengths: the unpatched reference then runs the
    # token-by-token kernel (see test_xlstm_default_chunk_size).
    cfg = transformers.xLSTMConfig(
        vocab_size=512,
        hidden_size=256,
        embedding_dim=256,
        num_hidden_layers=2,
        num_blocks=2,
        num_heads=4,
        chunk_size=chunk_size,
    )
    return transformers.xLSTMForCausalLM(cfg)


# name -> (builder, prefill ops, decode ops)
# RWKV-4 decodes through the same op (one token), so its decode step has no "step" pass.
_RWKV4_OPS: tuple[set[str], set[str]] = ({"rwkv4"}, set())
# Mamba and Gated DeltaNet models decode one token on the fused block step.
_MAMBA1_OPS = ({"causal_conv1d", "selective_scan"}, {"mamba1_block_step"})
_MAMBA2_OPS = ({"causal_conv1d", "mamba2_ssd"}, {"mamba2_block_step"})
_DELTANET_OPS = ({"causal_conv1d", "gated_deltanet"}, {"gated_deltanet_block_step"})
_KDA_OPS = ({"causal_conv1d", "kimi_delta_attention"}, {"kimi_delta_attention_block_step"})
_MODELS: dict[str, tuple[Callable[[], Any], tuple[set[str], set[str]]]] = {
    "rwkv": (_rwkv, _RWKV4_OPS),
    "mamba": (_mamba, _MAMBA1_OPS),
    "falcon_mamba": (_falcon_mamba, _MAMBA1_OPS),
    "jamba": (_jamba, _MAMBA1_OPS),
    "mamba2": (_mamba2, _MAMBA2_OPS),
    "falcon_h1": (_falcon_h1, _MAMBA2_OPS),
    "bamba": (_bamba, _MAMBA2_OPS),
    "zamba2": (_zamba2, _MAMBA2_OPS),
    "granitemoehybrid": (_granite_hybrid, _MAMBA2_OPS),
    "qwen3_next": (_qwen3_next, _DELTANET_OPS),
}
if hasattr(transformers, "NemotronHConfig"):
    _MODELS["nemotron_h"] = (_nemotron_h, _MAMBA2_OPS)
if _V5:
    _MODELS.update((name, (build, _DELTANET_OPS)) for name, build in _V5_DELTANET.items())
    _MODELS.update((name, (build, _KDA_OPS)) for name, build in _V5_KDA.items())
    _MODELS["olmo_hybrid"] = (
        _v5_model("OlmoHybridConfig", "OlmoHybridForCausalLM", _DELTANET, {"pad_token_id": 0}),
        ({"causal_conv1d", "gated_deltanet"}, {"causal_conv1d_update", "gated_deltanet_step"}),
    )
    _MODELS["zamba"] = (_v5_model("ZambaConfig", "ZambaForCausalLM", _ZAMBA), _MAMBA1_OPS)
if hasattr(transformers, "xLSTMConfig"):
    _MODELS["xlstm"] = (_xlstm, ({"mlstm"}, {"mlstm"}))


@pytest.fixture(autouse=True)
def _restore_patches() -> Iterator[None]:
    yield
    unpatch_hf_models()
    uninstall_import_shims()


def _ops(decode: bool) -> set[str]:
    counts: collections.Counter[str] = collections.Counter()
    for key, n in metal_ssm.get_dispatch_telemetry().items():
        if (key[1] in ("step", "block_step")) == decode:
            counts[key[0]] += n
    return set(counts)


def _cache_name(model: Any) -> str:
    """The argument (and output field) of ``model`` that holds the cache."""
    params = inspect.signature(model.forward).parameters
    return next(n for n in ("cache", "past_key_values", "cache_params") if n in params)


def _rel(a: Any, b: Any) -> float:
    return float((a.float() - b.float()).abs().max() / b.float().abs().max())


@pytest.mark.parametrize("name", list(_MODELS))
def test_patched_inference_matches_and_uses_metal(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch

    build, (prefill_ops, decode_ops) = _MODELS[name]
    if _V5 and name == "xlstm":
        # ``generate(return_dict_in_generate=True)`` on mps reads this from every cache, and
        # the one of xLSTM lacks it (transformers 5.27, with or without the patch).
        from transformers.models.xlstm.modeling_xlstm import xLSTMCache

        monkeypatch.setattr(xLSTMCache, "is_croppable", False, raising=False)
    torch.manual_seed(0)
    model = build().to("mps").eval()
    ids = torch.randint(0, 512, (2, 96), device="mps")
    gen = {
        "max_new_tokens": 4,
        "do_sample": False,
        "return_dict_in_generate": True,
        "output_logits": True,
        "attention_mask": torch.ones_like(ids),
        "pad_token_id": 0,
    }
    with torch.no_grad():
        ref = model(ids).logits
        ref_gen = model.generate(ids, **gen)
        with metal_ssm.patch_hf_models(), override_config(profile_dispatch=True):
            metal_ssm.reset_dispatch_telemetry()
            out = model(ids).logits
            assert prefill_ops <= _ops(decode=False), metal_ssm.get_dispatch_telemetry()
            metal_ssm.reset_dispatch_telemetry()
            got_gen = model.generate(ids, **gen)
            assert decode_ops <= _ops(decode=True), metal_ssm.get_dispatch_telemetry()

    assert _rel(out, ref) < 1e-4
    for got, want in zip(got_gen.logits, ref_gen.logits, strict=True):
        assert _rel(got, want) < 1e-4
    assert torch.equal(got_gen.sequences, ref_gen.sequences)


_MIXERS = (
    "MambaMixer",
    "FalconMambaMixer",
    "JambaMambaMixer",
    "Mamba2Mixer",
    "FalconH1Mixer",
    "BambaMixer",
    "Zamba2MambaMixer",
    "GraniteMoeHybridMambaLayer",
    "NemotronHMamba2Mixer",
    "Qwen3NextGatedDeltaNet",
    "Qwen3_5GatedDeltaNet",
    "Qwen3_5MoeGatedDeltaNet",
    "Qwen4TextGatedDeltaNet",
    "Qwen4MoeTextGatedDeltaNet",
    "Qwen4ExpTextGatedDeltaNet",
    "LaraMiniGatedDeltaNet",
    "OlmoHybridGatedDeltaNet",
    "ZambaMambaMixer",
    "KimiLinearDeltaAttention",
    "Glm5NextTextLinearAttention",
    "BailingHybridDeltaAttention",
)
_MAMBA2_SEPARATE = {"causal_conv1d_update", "mamba2_step"}
_MAMBA1_SEPARATE = {"causal_conv1d_update", "selective_scan"}
_DELTANET_SEPARATE = {"causal_conv1d_update", "gated_deltanet_step"}
# name -> (builder, config overrides, fused op, the separate decode ops it replaces)
_FUSED_DECODE: dict[str, tuple[Callable[..., Any], dict[str, Any], str, set[str]]] = {
    "mamba": (_mamba, {}, "mamba1_block_step", _MAMBA1_SEPARATE),
    "falcon_mamba": (_falcon_mamba, {}, "mamba1_block_step", _MAMBA1_SEPARATE),
    "jamba": (_jamba, {}, "mamba1_block_step", _MAMBA1_SEPARATE),
    "mamba2": (_mamba2, {}, "mamba2_block_step", _MAMBA2_SEPARATE),
    "mamba2_groups": (_mamba2, {"n_groups": 2}, "mamba2_block_step", _MAMBA2_SEPARATE),
    # Falcon-H1 has no RMSNorm in the mixer by default; its norm is per group and may
    # come before or after the gate.
    "falcon_h1": (_falcon_h1, {}, "mamba2_block_step", _MAMBA2_SEPARATE),
    "falcon_h1_norm": (
        _falcon_h1,
        {"mamba_rms_norm": True, "mamba_n_groups": 2},
        "mamba2_block_step",
        _MAMBA2_SEPARATE,
    ),
    "falcon_h1_gate_first": (
        _falcon_h1,
        {"mamba_rms_norm": True, "mamba_norm_before_gate": False},
        "mamba2_block_step",
        _MAMBA2_SEPARATE,
    ),
    "bamba": (_bamba, {}, "mamba2_block_step", _MAMBA2_SEPARATE),
    "zamba2": (_zamba2, {}, "mamba2_block_step", _MAMBA2_SEPARATE),
    "zamba2_groups": (_zamba2, {"mamba_ngroups": 2}, "mamba2_block_step", _MAMBA2_SEPARATE),
    "granitemoehybrid": (_granite_hybrid, {}, "mamba2_block_step", _MAMBA2_SEPARATE),
    "qwen3_next": (_qwen3_next, {}, "gated_deltanet_block_step", _DELTANET_SEPARATE),
    "qwen3_next_value_heads": (
        _qwen3_next,
        {"linear_num_value_heads": 8},
        "gated_deltanet_block_step",
        _DELTANET_SEPARATE,
    ),
}
if hasattr(transformers, "NemotronHConfig"):
    _FUSED_DECODE["nemotron_h"] = (_nemotron_h, {}, "mamba2_block_step", _MAMBA2_SEPARATE)
if _V5:
    _FUSED_DECODE.update(
        (name, (build, {}, "gated_deltanet_block_step", _DELTANET_SEPARATE))
        for name, build in _V5_DELTANET.items()
    )
    _FUSED_DECODE["zamba"] = (_MODELS["zamba"][0], {}, "mamba1_block_step", _MAMBA1_SEPARATE)
    _FUSED_DECODE["qwen3_5_value_heads"] = (
        _V5_DELTANET["qwen3_5"],
        {"linear_num_value_heads": 8},
        "gated_deltanet_block_step",
        _DELTANET_SEPARATE,
    )
    # The recurrence of a non-fused step stays the model's own.
    _FUSED_DECODE.update(
        (name, (build, overrides, "kimi_delta_attention_block_step", {"causal_conv1d_update"}))
        for name, build, overrides in (
            ("kimi_linear", _V5_KDA["kimi_linear"], {}),
            ("glm5_next", _V5_KDA["glm5_next"], {}),
            ("glm5_next_unbounded", _V5_KDA["glm5_next"], {"linear_lower_bound": None}),
            ("bailing_hybrid", _V5_KDA["bailing_hybrid"], {}),
            ("bailing_hybrid_unbounded", _V5_KDA["bailing_hybrid"], {"kda_safe_gate": False}),
        )
    )
# Largest difference of a mixer output from the separate kernels, relative to its largest
# entry: accumulation order in fp32, one rounding per fused stage in the half dtypes.
_FUSED_DECODE_TOL = {"float32": 1e-5, "bfloat16": 5e-2, "float16": 1e-2}


def _forced_decode(model: Any, ids: Any, mask: Any, forced: Any) -> list[Any]:
    """Outputs of every SSM mixer call while ``model`` decodes the ``forced`` tokens.

    Greedy decoding of a random-weight model flips tokens on rounding differences, so the
    tokens are fixed: every path sees the same inputs.
    """
    import torch

    class _Force(transformers.LogitsProcessor):
        def __init__(self) -> None:
            self.step = 0

        def __call__(self, input_ids: Any, scores: Any) -> Any:
            out = torch.full_like(scores, float("-inf"))
            out.scatter_(1, forced[self.step][:, None], 0.0)
            self.step += 1
            return out

    outs: list[Any] = []
    hooks = [
        m.register_forward_hook(lambda _m, _inp, out: outs.append(out.detach().float()))
        for m in model.modules()
        if type(m).__name__ in _MIXERS
    ]
    try:
        seq = model.generate(
            ids,
            attention_mask=mask,
            max_new_tokens=len(forced),
            do_sample=False,
            pad_token_id=0,
            logits_processor=transformers.LogitsProcessorList([_Force()]),
        )
    finally:
        for hook in hooks:
            hook.remove()
    assert torch.equal(seq[:, ids.shape[1] :], forced.T)
    return outs


@pytest.mark.parametrize("dtype", list(_FUSED_DECODE_TOL))
@pytest.mark.parametrize("name", list(_FUSED_DECODE))
def test_cached_decode_runs_on_fused_block_step(name: str, dtype: str) -> None:
    """One-token cached calls take the fused block step and match the separate kernels,
    on a left-padded batch."""
    import torch

    build, overrides, fused_op, separate_ops = _FUSED_DECODE[name]
    torch.manual_seed(0)
    model = build(**overrides).to("mps").to(getattr(torch, dtype)).eval()
    ids = torch.randint(1, 512, (2, 48), device="mps")
    mask = torch.ones_like(ids)
    mask[0, :9] = 0
    forced = torch.randint(1, 512, (5, 2), device="mps")

    def decode_ops() -> dict[str, set[str]]:
        seen: dict[str, set[str]] = {}
        for key in metal_ssm.get_dispatch_telemetry():
            if key[1] in ("step", "block_step"):
                seen.setdefault(key[0], set()).add(key[5])
        return seen

    with torch.no_grad(), metal_ssm.patch_hf_models(), override_config(profile_dispatch=True):
        with override_config(disabled_ops=(fused_op,)):
            metal_ssm.reset_dispatch_telemetry()
            want = _forced_decode(model, ids, mask, forced)
            assert set(decode_ops()) == separate_ops
        metal_ssm.reset_dispatch_telemetry()
        got = _forced_decode(model, ids, mask, forced)
        assert decode_ops() == {fused_op: {"metal"}}

    assert len(got) == len(want) >= len(forced)
    worst = 0.0
    for g, w in zip(got, want, strict=True):
        assert g.shape == w.shape
        assert bool(torch.isfinite(g).all())
        worst = max(worst, float((g - w).abs().max() / w.abs().max()))
    assert worst <= _FUSED_DECODE_TOL[dtype], worst


def test_mamba1_decode_runs_hooked_projections() -> None:
    """The fused step multiplies with the weights of ``x_proj`` and ``dt_proj`` itself, so it
    leaves a layer alone when one of them is more than its weight (an adapter, a hook)."""
    import torch

    torch.manual_seed(0)
    model = _mamba().to("mps").eval()
    layers = model.backbone.layers
    layers[0].mixer.x_proj.register_forward_hook(lambda _m, _inp, out: 2 * out)
    ids = torch.randint(1, 512, (2, 12), device="mps")
    forced = torch.randint(1, 512, (4, 2), device="mps")
    mask = torch.ones_like(ids)
    with torch.no_grad(), metal_ssm.patch_hf_models(), override_config(profile_dispatch=True):
        with override_config(disabled_ops=("mamba1_block_step",)):
            want = _forced_decode(model, ids, mask, forced)
        metal_ssm.reset_dispatch_telemetry()
        got = _forced_decode(model, ids, mask, forced)
    ops_seen = {key[0] for key in metal_ssm.get_dispatch_telemetry()}
    assert {"mamba1_block_step", "causal_conv1d_update"} <= ops_seen
    for g, w in zip(got, want, strict=True):
        assert float((g - w).abs().max() / w.abs().max()) < 1e-5


def test_cached_decode_needing_gradients_keeps_separate_kernels() -> None:
    """The fused step has no backward: a cached call that needs gradients keeps the model's
    own branch, and gives the same output."""
    import torch

    torch.manual_seed(0)
    model = _mamba2().to("mps").eval()
    ids = torch.randint(0, 512, (2, 32), device="mps")
    tok = torch.randint(0, 512, (2, 1), device="mps")
    name = _cache_name(model)
    position = {} if _V5 else {"cache_position": torch.tensor([32], device="mps")}

    def step(grad: bool) -> tuple[Any, set[str]]:
        with torch.no_grad():
            cache = getattr(model(ids, use_cache=True), name)
        metal_ssm.reset_dispatch_telemetry()
        with torch.set_grad_enabled(grad):
            logits = model(tok, **{name: cache}, **position, use_cache=True).logits
        return logits.detach(), _ops(decode=True)

    with metal_ssm.patch_hf_models(), override_config(profile_dispatch=True):
        fused, fused_ops = step(grad=False)
        separate, separate_ops = step(grad=True)
    assert fused_ops == {"mamba2_block_step"}
    assert separate_ops == _MAMBA2_SEPARATE
    assert _rel(fused, separate) < 1e-5


@_v5_only
@pytest.mark.parametrize("name", ["mamba", "mamba2", "qwen3_next", "kimi_linear"])
def test_cache_recording_past_states_can_be_cropped(name: str) -> None:
    """A cache that records its past (assisted decoding) keeps the model's own branch, so a
    rolled-back cache continues like the unpatched one."""
    import torch

    torch.manual_seed(0)
    model = _MODELS[name][0]().to("mps").eval()
    ids = torch.randint(0, 512, (2, 41), device="mps")
    cache_name = _cache_name(model)

    def run() -> list[Any]:
        with torch.no_grad():
            cache = transformers.DynamicCache(config=model.config)
            cache.activate_past_recording(recurrent_states_to_keep=3)
            kwargs = {cache_name: cache, "use_cache": True}
            outs = [model(ids[:, :32], **kwargs).logits]
            outs += [model(ids[:, i : i + 1], **kwargs).logits for i in range(32, 36)]
            cache.crop(-2)
            outs += [model(ids[:, i : i + 1], **kwargs).logits for i in range(36, 41)]
        return outs

    want = run()
    with metal_ssm.patch_hf_models(), override_config(profile_dispatch=True):
        metal_ssm.reset_dispatch_telemetry()
        got = run()
        ops = _ops(decode=True)
    # Kimi Delta Attention has no kernel for a separate step.
    assert not {op for op in ops if op.endswith("_block_step")}
    assert ops or name == "kimi_linear"
    for g, w in zip(got, want, strict=True):
        assert _rel(g, w) < 1e-4


@_v5_only
def test_v5_cache_filled_by_the_unpatched_model() -> None:
    """The fused step continues a cache that the unpatched model filled (fp32 states)."""
    import torch

    torch.manual_seed(0)
    model = _mamba2().to("mps", torch.bfloat16).eval()
    ids = torch.randint(0, 512, (2, 33), device="mps")

    def step(patched: bool) -> tuple[Any, set[str], int]:
        with torch.no_grad(), override_config(profile_dispatch=True):
            cache = model(ids[:, :32], use_cache=True).cache
            metal_ssm.reset_dispatch_telemetry()
            with metal_ssm.patch_hf_models() if patched else contextlib.nullcontext():
                logits = model(ids[:, 32:], cache=cache, use_cache=True).logits
        return logits, _ops(decode=True), int(cache.get_seq_length())

    want, _, want_len = step(patched=False)
    got, ops, got_len = step(patched=True)
    assert ops == {"mamba2_block_step"}
    assert got_len == want_len == 33
    assert _rel(got, want) < 5e-2


@_v5_only
def test_qwen4_sigmoid_output_gate_keeps_separate_kernels() -> None:
    """The fused step gates with SiLU only."""
    import torch

    torch.manual_seed(0)
    model = _V5_DELTANET["qwen4"](output_gate_type="sigmoid").to("mps").eval()
    ids = torch.randint(0, 512, (2, 33), device="mps")

    def decode() -> Any:
        with torch.no_grad():
            cache = model(ids[:, :-1], use_cache=True).cache
            metal_ssm.reset_dispatch_telemetry()
            return model(ids[:, -1:], cache=cache, use_cache=True).logits

    want = decode()
    with metal_ssm.patch_hf_models(), override_config(profile_dispatch=True):
        got = decode()
        assert _ops(decode=True) >= _DELTANET_SEPARATE
        assert "gated_deltanet_block_step" not in _ops(decode=True)
    assert _rel(got, want) < 1e-4


def test_older_v5_models_stay_on_pytorch(monkeypatch):
    """The 5.x releases before the supported layout are left alone, with a warning."""
    from transformers.models.mamba2 import modeling_mamba2 as mod

    before, forward = dict(vars(mod)), mod.Mamba2Mixer.forward
    monkeypatch.setattr(sys.modules["transformers"], "__version__", "5.25.1")
    with pytest.warns(UserWarning, match="does not support transformers 5.25.1"):
        ctx = metal_ssm.patch_hf_models()
    try:
        assert dict(vars(mod)) == before
        assert mod.Mamba2Mixer.forward is forward
    finally:
        ctx.unpatch()


@_v4_only
@pytest.mark.parametrize("name", ["mamba", "falcon_mamba"])
def test_mamba1_cached_decode_skips_position_waits(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without the fused step, one-token cached Mamba-1 calls bypass the model's branch, which
    asks the GPU for the cache position twice per layer, and give the same outputs."""
    import torch

    from metal_ssm.shims import transformers_patch as tp

    torch.manual_seed(0)
    model = _MODELS[name][0]().to("mps").eval()
    mixers = [m for m in model.modules() if type(m).__name__ in _MIXERS]
    ids = torch.randint(1, 512, (2, 48), device="mps")
    mask = torch.ones_like(ids)
    mask[0, :9] = 0
    forced = torch.randint(1, 512, (5, 2), device="mps")
    tok = torch.randint(1, 512, (2, 1), device="mps")
    pos = torch.tensor([48], device="mps")

    def run() -> tuple[list[Any], int, Any]:
        with metal_ssm.patch_hf_models(), override_config(disabled_ops=("mamba1_block_step",)):
            branch = type(mixers[0]).cuda_kernels_forward
            with mock.patch.object(
                type(mixers[0]), "cuda_kernels_forward", autospec=True, side_effect=branch
            ) as spy:
                with torch.no_grad():
                    outs = _forced_decode(model, ids, mask, forced)
                    cache = model(ids, use_cache=True).cache_params
                calls = spy.call_count
            # With gradients enabled the step runs the same kernels.
            logits = model(tok, cache_params=cache, cache_position=pos, use_cache=True).logits
        return outs, calls, logits.detach()

    got, got_calls, got_logits = run()
    monkeypatch.setattr(tp, "_MAMBA1_DECODE_SPECS", {})
    want, want_calls, want_logits = run()

    # Two prefills in each run (the first one gives the first token); the model's branch
    # also takes the remaining decode steps.
    steps = len(forced) - 1
    assert got_calls == 2 * len(mixers)
    assert want_calls == (2 + steps) * len(mixers)
    assert len(got) == len(want) == (1 + steps) * len(mixers)
    for g, w in zip(got, want, strict=True):
        assert torch.equal(g, w)
    assert bool(torch.isfinite(got_logits).all())
    assert torch.equal(got_logits, want_logits)


@pytest.mark.parametrize("name", list(_MODELS))
def test_patched_training_step_matches(name: str) -> None:
    import torch

    build, _ = _MODELS[name]
    torch.manual_seed(0)
    model = build().to("mps").train()
    ids = torch.randint(0, 512, (2, 128), device="mps")

    model(ids, labels=ids).loss.backward()
    ref = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad()
    with metal_ssm.patch_hf_models():
        model(ids, labels=ids).loss.backward()

    scale = max(float(g.abs().max()) for g in ref.values())
    for n, p in model.named_parameters():
        if n in ref:
            assert p.grad is not None, n
            assert float((p.grad - ref[n]).abs().max()) <= 1e-4 * scale, n


@_v4_only
@pytest.mark.parametrize("dtype", ["float32", "bfloat16", "float16"])
def test_qwen3_next_moe_routing_reads_experts_once(dtype: str) -> None:
    """Few token rows: the experts are routed from one read of the top-k indices, with
    the model's exact result.  More rows keep the model's routing."""
    import torch
    from transformers.models.qwen3_next import modeling_qwen3_next

    cfg = transformers.Qwen3NextConfig(
        hidden_size=256,
        num_experts=8,
        num_experts_per_tok=3,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
    )
    torch.manual_seed(0)
    block = modeling_qwen3_next.Qwen3NextSparseMoeBlock(cfg).to("mps", getattr(torch, dtype))
    block.eval()
    one_hot = torch.nn.functional.one_hot  # only the model's routing builds an expert mask
    for shape, routed_by_patch in (
        ((1, 1), True),
        ((3, 1), True),
        ((2, 7), True),
        ((2, 40), False),
    ):
        x = torch.randn(*shape, 256, device="mps", dtype=getattr(torch, dtype))
        with torch.no_grad():
            want, want_logits = block(x)
            with (
                metal_ssm.patch_hf_models(),
                mock.patch.object(torch.nn.functional, "one_hot", wraps=one_hot) as spy,
            ):
                got, got_logits = block(x)
        assert spy.called != routed_by_patch, shape
        assert torch.equal(got, want), shape
        assert torch.equal(got_logits, want_logits), shape

    # A call that needs gradients keeps the model's routing.
    x = torch.randn(1, 1, 256, device="mps", dtype=getattr(torch, dtype))
    with (
        metal_ssm.patch_hf_models(),
        mock.patch.object(torch.nn.functional, "one_hot", wraps=one_hot) as spy,
    ):
        block(x)[0].sum().backward()
    assert spy.called
    assert block.gate.weight.grad is not None


@_v4_only
def test_granite_moe_skips_experts_without_rows() -> None:
    """The patched Granite MoE runs a linear layer only for the experts that got rows."""
    import torch
    from transformers.models.granitemoehybrid import modeling_granitemoehybrid

    cfg = transformers.GraniteMoeHybridConfig(
        hidden_size=256, intermediate_size=64, num_local_experts=16, num_experts_per_tok=3
    )
    torch.manual_seed(0)
    moe = modeling_granitemoehybrid.GraniteMoeHybridMoE(cfg).to("mps").eval()
    for param in moe.parameters():  # the expert weights are allocated uninitialized
        torch.nn.init.normal_(param, std=0.05)
    linear = torch.nn.functional.linear
    for shape in ((1, 1), (2, 1), (2, 9)):
        x = torch.randn(*shape, 256, device="mps")
        with torch.no_grad():
            with mock.patch.object(torch.nn.functional, "linear", wraps=linear) as spy:
                want, want_logits = moe(x)
            assert spy.call_count == 1 + 2 * 16  # the router and two layers per expert
            with (
                metal_ssm.patch_hf_models(),
                mock.patch.object(torch.nn.functional, "linear", wraps=linear) as spy,
            ):
                got, got_logits = moe(x)
        hit = int(want_logits.topk(3, dim=1).indices.unique().numel())
        assert spy.call_count == 1 + 2 * hit, shape
        # Not bit for bit: ``index_add`` of several experts into one row is not
        # deterministic on MPS, in the unpatched model either.
        assert _rel(got, want) < 1e-6, shape
        assert torch.equal(got_logits, want_logits), shape

    x = torch.randn(2, 5, 256, device="mps", requires_grad=True)
    moe(x)[0].sum().backward()
    want_grad = x.grad.clone()
    x.grad = None
    with metal_ssm.patch_hf_models():
        moe(x)[0].sum().backward()
    assert _rel(x.grad, want_grad) < 1e-6


_AUTOCAST = [n for n in _MODELS if n not in ("rwkv", "xlstm")]


@pytest.mark.parametrize("name", _AUTOCAST)
def test_patched_under_autocast(name: str) -> None:
    """Under ``torch.autocast`` the kernels get half activations with the fp32 weights and
    cache states of the model: inference, cached decoding and a training step match the
    unpatched model."""
    import torch

    build, (prefill_ops, _) = _MODELS[name]
    torch.manual_seed(0)
    # Every token takes every expert, and GLM-5-Next attends to every token: half rounding
    # decides a near-tied choice, which the unpatched model does not repeat in fp32 either.
    overrides = {
        "granitemoehybrid": {"num_experts_per_tok": 4},
        "glm5_next": {"num_experts_per_tok": 4, "index_topk": 128},
        "kimi_linear": {"num_experts_per_token": 4},
        "bailing_hybrid": {"num_experts_per_token": 4},
    }.get(name, {})
    model = build(**overrides).to("mps").eval()
    ids = torch.randint(0, 512, (2, 96), device="mps")
    forced = torch.randint(1, 512, (3, 2), device="mps")

    def run() -> tuple[Any, list[Any], dict[str, Any]]:
        with torch.autocast("mps", dtype=torch.float16):
            with torch.no_grad():
                logits = model(ids).logits
                decoded = _forced_decode(model, ids, torch.ones_like(ids), forced)
            model.zero_grad()
            model(ids, labels=ids).loss.backward()
        grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
        return logits, decoded, grads

    ref, ref_decoded, ref_grads = run()
    with metal_ssm.patch_hf_models(), override_config(profile_dispatch=True):
        metal_ssm.reset_dispatch_telemetry()
        out, decoded, grads = run()
        assert prefill_ops <= _ops(decode=False), metal_ssm.get_dispatch_telemetry()
        assert _ops(decode=True), metal_ssm.get_dispatch_telemetry()

    assert _rel(out, ref) < 5e-3
    assert len(decoded) == len(ref_decoded) > 0
    for got, want in zip(decoded, ref_decoded, strict=True):
        assert _rel(got, want) < 1e-2
    scale = max(float(g.abs().max()) for g in ref_grads.values())
    assert set(grads) == set(ref_grads)
    for n, g in grads.items():
        assert float((g - ref_grads[n]).abs().max()) <= 1e-2 * scale, n


@pytest.mark.parametrize("name", ["qwen3_next", "bamba"])
def test_model_built_while_patched(name: str) -> None:
    import torch

    build, (prefill_ops, _) = _MODELS[name]
    with metal_ssm.patch_hf_models(), override_config(profile_dispatch=True):
        torch.manual_seed(0)
        model = build().to("mps").eval()
        metal_ssm.reset_dispatch_telemetry()
        with torch.no_grad():
            logits = model(torch.randint(0, 512, (1, 64), device="mps")).logits
        assert prefill_ops <= _ops(decode=False)
    assert bool(torch.isfinite(logits).all())


@pytest.mark.skipif(not hasattr(transformers, "xLSTMConfig"), reason="transformers without xLSTM")
def test_xlstm_default_chunk_size() -> None:
    """Sequences of at least ``chunk_size`` tokens (64 by default), which the unpatched
    model splits into chunks: the patched model gives the token-by-token result."""
    import torch

    torch.manual_seed(0)
    reference = _xlstm().to("mps").eval()
    model = _xlstm(chunk_size=64).to("mps").eval()
    model.load_state_dict(reference.state_dict())
    ids = torch.randint(0, 512, (2, 200), device="mps")
    with torch.no_grad():
        ref = reference(ids).logits
        with metal_ssm.patch_hf_models(), override_config(profile_dispatch=True):
            metal_ssm.reset_dispatch_telemetry()
            out = model(ids).logits
            assert "mlstm" in _ops(decode=False)
    assert _rel(out, ref) < 1e-4


@pytest.mark.parametrize("name", list(_MODELS))
def test_dense_layers(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The model's ``nn.Linear`` layers run through ``ops.linear`` while patched: the same
    numbers by default, the tensor-op kernel with ``fp32_matmul_precision="high"`` on M5."""
    import pickle

    import torch

    from metal_ssm.shims import transformers_patch
    from metal_ssm.torch_backend import dispatch

    def linears(model: Any) -> list[Any]:
        return [m for m in model.modules() if isinstance(m, torch.nn.Linear)]

    def paths() -> set[str]:
        return {k[5] for k in metal_ssm.get_dispatch_telemetry() if k[0] == "linear"}

    build, _ = _MODELS[name]
    torch.manual_seed(0)
    model = build().to("mps").eval()
    assert linears(model)
    ids = torch.randint(0, 512, (2, 96), device="mps")
    with torch.no_grad():
        ref = model(ids).logits
        with metal_ssm.patch_hf_models(), override_config(profile_dispatch=True):
            metal_ssm.reset_dispatch_telemetry()
            out = model(ids).logits
            assert paths() == {"framework"}
            assert all(type(m) is transformers_patch.MetalLinear for m in linears(model))
            assert pickle.loads(pickle.dumps(linears(model)[0])).weight.shape == (
                linears(model)[0].weight.shape
            )

            # every layer of these small models is below the kernel's size threshold
            monkeypatch.setattr(dispatch, "_LINEAR_TC_MIN_WORK", 0)
            with override_config(fp32_matmul_precision="high"):
                metal_ssm.reset_dispatch_telemetry()
                fast = model(ids).logits
                on_tensor_ops = "tensor_ops" in paths()
                # a decode step has too few rows for the kernel
                metal_ssm.reset_dispatch_telemetry()
                model(ids[:1, :1])
                assert paths() <= {"framework"}
            with override_config(fp32_matmul_precision="high", force_tier="TIER_M1"):
                metal_ssm.reset_dispatch_telemetry()
                slow = model(ids).logits
                assert paths() == {"framework"}
        assert all(type(m) is torch.nn.Linear for m in linears(model))
        after = model(ids).logits

    assert _rel(out, ref) < 1e-4
    assert _rel(slow, ref) < 1e-4
    assert torch.equal(after, ref)
    with override_config(fp32_matmul_precision="high"):
        _, tier = dispatch.resolve_tier("torch", metal_ssm.get_config())
        expect_tc = tier in dispatch._TORCH_LINEAR_TC_TIERS and dispatch._linear_tc_verify()
    assert on_tensor_ops == expect_tc
    if expect_tc:
        # TF32 layers.  With random weights a mixture-of-experts model sends a few tokens to
        # another expert, and the indexed attention of Qwen4 picks a few other ones, so only
        # the typical position is bounded there.
        per_position = (fast - ref).abs().amax(-1) / ref.abs().max()
        assert float(per_position.median()) < 1e-2
        discrete = name in ("qwen3_next", "lara_mini") or name.startswith("qwen4")
        discrete = discrete or name.endswith("_moe")
        assert discrete or float(per_position.max()) < 2e-2
        assert float((fast.argmax(-1) == ref.argmax(-1)).float().mean()) > 0.95
    else:
        assert _rel(fast, ref) < 1e-4

    # training through the adopted layers: gradients as without the patch
    model.train()
    model(ids, labels=ids).loss.backward()
    want = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad()
    with metal_ssm.patch_hf_models(), override_config(fp32_matmul_precision="high"):
        model(ids, labels=ids).loss.backward()
    scale = max(float(g.abs().max()) for g in want.values())
    for n, p in model.named_parameters():
        if n in want:
            assert float((p.grad - want[n]).abs().max()) <= 1e-4 * scale, n


# Hub RWKV-5 / RWKV-6 models run remote code; pin the reviewed revisions. Only the Python
# files and config are fetched (no weights); the test skips when the Hub is unreachable.
_REMOTE_RWKV = {
    "rwkv5": ("RWKV/v5-Eagle-7B-HF", "bb01ae9434eb9f4934c1ebe486eb7d3e25883d72"),
    "rwkv6": ("RWKV/v6-Finch-1B6-HF", "ba89236d95b2be90e20dcb4779271403e8b1d745"),
    # needs the flash_rwkv / pkg_resources import stand-ins
    "rwkv5_world": ("RWKV/rwkv-5-world-1b5", "5e4ae736346d42e5c0fefaad5276271b04957aed"),
}


def _remote_rwkv_dir(name: str) -> str:
    hub = pytest.importorskip("huggingface_hub")
    repo, revision = _REMOTE_RWKV[name]
    try:
        return str(
            hub.snapshot_download(repo, revision=revision, allow_patterns=["*.py", "config.json"])
        )
    except Exception as exc:  # noqa: BLE001 - offline, rate-limited, ...
        pytest.skip(f"cannot fetch {repo}: {exc}")


@pytest.mark.parametrize("name", list(_REMOTE_RWKV))
def test_remote_code_rwkv_models(name: str) -> None:
    """Load the Hub RWKV-5 / RWKV-6 remote code while patched (it needs the compatibility
    fixes to load and generate on current ``transformers``); compare with its PyTorch path.
    """
    import torch

    path = _remote_rwkv_dir(name)
    small = {
        "hidden_size": 256,
        "attention_hidden_size": 256,
        "num_hidden_layers": 2,
        "vocab_size": 512,
        "head_size": 64,
        "context_length": 256,
    }
    if name == "rwkv6":  # RWKV-5's config uses this field for the head size
        small["num_attention_heads"] = 4
    ids = torch.randint(0, 512, (2, 80), device="mps")
    with metal_ssm.patch_hf_models(), override_config(profile_dispatch=True):
        cfg = transformers.AutoConfig.from_pretrained(path, trust_remote_code=True)
        cfg.update(small)
        torch.manual_seed(0)
        model = transformers.AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
        if name == "rwkv6":  # upstream _init_weights leaves (H, S); the patch restores this
            assert model.rwkv.blocks[0].attention.time_decay.shape == (1, 1, 256)
        with torch.no_grad():
            for pname, p in model.named_parameters():
                if "time_" in pname and "_w1" not in pname and "_w2" not in pname:
                    p.copy_(torch.randn_like(p) * 0.5)
        model = model.to("mps").eval()

        metal_ssm.reset_dispatch_telemetry()
        with torch.no_grad():
            out = model(ids).logits
            pre = model(ids[:, :-1], use_cache=True)
            step = model(ids[:, -1:], state=pre.state, use_cache=True).logits
            gen = model.generate(ids, max_new_tokens=3, do_sample=False, pad_token_id=0)
        assert {"rwkv7"} <= _ops(decode=False), metal_ssm.get_dispatch_telemetry()
        assert gen.shape == (2, 83)

        model.train()
        grads = []
        for disabled in ((), ("rwkv7",)):  # Metal, then the fp32 reference ops
            model.zero_grad()
            with override_config(disabled_ops=disabled):
                model(ids, labels=ids).loss.backward()
            grads.append(
                {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
            )
        model.eval()

    with torch.no_grad():  # unpatched: the remote code's own PyTorch fallback
        ref = model(ids).logits
        pre_ref = model(ids[:, :-1], use_cache=True)
        step_ref = model(ids[:, -1:], state=pre_ref.state, use_cache=True).logits
    assert _rel(out, ref) < 1e-4
    assert _rel(step, step_ref) < 1e-4
    # The remote fallback updates its state under no_grad, so training is compared with the
    # reference ops instead: the decay parameters get gradients only on these paths.
    metal, refg = grads
    assert any("time_decay" in n for n in refg)
    scale = max(float(g.abs().max()) for g in refg.values())
    for n, g in refg.items():
        assert float((metal[n] - g).abs().max()) <= 1e-4 * scale, n
