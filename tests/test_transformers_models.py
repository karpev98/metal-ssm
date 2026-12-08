"""``patch_transformers()`` on real Hugging Face model classes (small random-weight configs).

Each test checks that the patched model runs on the Metal kernels (dispatch telemetry) and
matches the unpatched PyTorch path, for prefill, cached decode and a training step.
"""

from __future__ import annotations

import collections
from collections.abc import Callable, Iterator
from typing import Any

import pytest

import metal_ssm
from metal_ssm.config import override_config
from metal_ssm.shims import uninstall_import_shims, unpatch_transformers

pytestmark = pytest.mark.requires_torch_mps

transformers = pytest.importorskip("transformers")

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


def _mamba2() -> Any:
    cfg = transformers.Mamba2Config(
        vocab_size=512,
        hidden_size=256,
        num_hidden_layers=2,
        num_heads=8,
        head_dim=64,
        state_size=64,
        n_groups=1,
        expand=2,
        chunk_size=64,
    )
    return transformers.Mamba2ForCausalLM(cfg)


def _falcon_h1() -> Any:
    cfg = transformers.FalconH1Config(
        **_BASE, **_ATTN, **_SSM, num_hidden_layers=2, head_dim=64, mamba_d_ssm=512
    )
    return transformers.FalconH1ForCausalLM(cfg)


def _bamba() -> Any:
    cfg = transformers.BambaConfig(
        **_BASE, **_ATTN, **_SSM, num_hidden_layers=2, attn_layer_indices=[1]
    )
    return transformers.BambaForCausalLM(cfg)


def _zamba2() -> Any:
    cfg = transformers.Zamba2Config(
        vocab_size=512,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        mamba_d_state=64,
        mamba_headdim=64,
        n_mamba_heads=8,
        mamba_ngroups=1,
        chunk_size=64,
        mamba_expand=2,
        layers_block_type=["mamba", "hybrid"],
        hybrid_layer_ids=[1],
        use_mem_rope=False,
    )
    return transformers.Zamba2ForCausalLM(cfg)


def _granite_hybrid() -> Any:
    cfg = transformers.GraniteMoeHybridConfig(
        **_BASE,
        **_ATTN,
        **_SSM,
        num_hidden_layers=2,
        layer_types=["mamba", "attention"],
        num_local_experts=4,
        num_experts_per_tok=2,
        shared_intermediate_size=256,
    )
    return transformers.GraniteMoeHybridForCausalLM(cfg)


def _qwen3_next() -> Any:
    cfg = transformers.Qwen3NextConfig(
        **_BASE,
        **_ATTN,
        num_hidden_layers=2,
        head_dim=64,
        linear_num_key_heads=4,
        linear_num_value_heads=4,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        layer_types=["linear_attention", "full_attention"],
    )
    return transformers.Qwen3NextForCausalLM(cfg)


# name -> (builder, prefill ops, decode ops)
_MAMBA1_OPS = ({"causal_conv1d", "selective_scan"}, {"causal_conv1d_update", "selective_scan"})
_MAMBA2_OPS = ({"causal_conv1d", "mamba2_ssd"}, {"causal_conv1d_update", "mamba2_step"})
_DELTANET_OPS = (
    {"causal_conv1d", "gated_deltanet"},
    {"causal_conv1d_update", "gated_deltanet_step"},
)
_MODELS: dict[str, tuple[Callable[[], Any], tuple[set[str], set[str]]]] = {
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


@pytest.fixture(autouse=True)
def _restore_patches() -> Iterator[None]:
    yield
    unpatch_transformers()
    uninstall_import_shims()


def _ops(decode: bool) -> set[str]:
    counts: collections.Counter[str] = collections.Counter()
    for key, n in metal_ssm.get_dispatch_telemetry().items():
        if (key[1] == "step") == decode:
            counts[key[0]] += n
    return set(counts)


def _rel(a: Any, b: Any) -> float:
    return float((a.float() - b.float()).abs().max() / b.float().abs().max())


@pytest.mark.parametrize("name", list(_MODELS))
def test_patched_inference_matches_and_uses_metal(name: str) -> None:
    import torch

    build, (prefill_ops, decode_ops) = _MODELS[name]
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
        with metal_ssm.patch_transformers(), override_config(profile_dispatch=True):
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
    with metal_ssm.patch_transformers():
        model(ids, labels=ids).loss.backward()

    scale = max(float(g.abs().max()) for g in ref.values())
    for n, p in model.named_parameters():
        if n in ref:
            assert p.grad is not None, n
            assert float((p.grad - ref[n]).abs().max()) <= 1e-4 * scale, n


@pytest.mark.parametrize("name", ["qwen3_next", "bamba"])
def test_model_built_while_patched(name: str) -> None:
    import torch

    build, (prefill_ops, _) = _MODELS[name]
    with metal_ssm.patch_transformers(), override_config(profile_dispatch=True):
        torch.manual_seed(0)
        model = build().to("mps").eval()
        metal_ssm.reset_dispatch_telemetry()
        with torch.no_grad():
            logits = model(torch.randint(0, 512, (1, 64), device="mps")).logits
        assert prefill_ops <= _ops(decode=False)
    assert bool(torch.isfinite(logits).all())
