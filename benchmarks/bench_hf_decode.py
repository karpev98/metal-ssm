"""Hugging Face Mamba / Nemotron-H / Qwen3-Next cached decode: separate kernels vs the fused block step.

Builds a randomly initialized ``transformers`` model on ``mps``, patches it with
``metal_ssm.patch_hf_models()`` and lets ``generate`` decode fixed tokens (batch 1, one
synchronization per token) after a short prefill.  Every state-space layer then runs its
one-token step as the separate conv-update, state-update and norm calls (the block step
disabled) or as one ``mamba1_block_step`` / ``mamba2_block_step`` /
``gated_deltanet_block_step`` (the default).
The unpatched model is timed on the same tokens.  Nemotron-H needs ``transformers`` 5.

The time per token is what ``generate`` takes between two tokens: embedding, the layers'
projections and MLPs, the LM head and the generation loop are included in both figures.
Both forms decode the same tokens, so their logits can be compared.

The Qwen3-Next model has dense MLPs by default.  ``--experts N`` gives it the sparse
mixture-of-experts MLPs of the released checkpoints (two of ``N`` experts per token).  The
model's own routing synchronizes with the GPU for every expert; the patch reads the chosen
experts once per MoE layer, and a third row then times the fused step with the model's
routing (``transformers`` 4 only: 5 runs the experts on a grouped matmul).  A rounding difference that changes the chosen expert changes the logits.

Examples::

    python benchmarks/bench_hf_decode.py --arch mamba2 --d-model 1024 --dtype fp32
    python benchmarks/bench_hf_decode.py --arch qwen3_next --d-model 2048 --dtype bf16
    python benchmarks/bench_hf_decode.py --arch qwen3_next --d-model 2048 --experts 8
"""

from __future__ import annotations

import argparse
import contextlib
import statistics
import time
import warnings
from typing import Any

import torch
import transformers

import metal_ssm
from metal_ssm.config import override_config
from metal_ssm.shims import transformers_patch

_DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
_FUSED_OP = {
    "mamba": "mamba1_block_step",
    "falcon_mamba": "mamba1_block_step",
    "mamba2": "mamba2_block_step",
    "nemotron_h": "mamba2_block_step",
    "qwen3_next": "gated_deltanet_block_step",
}
_V5 = int(transformers.__version__.split(".")[0]) >= 5


def _build(arch: str, d_model: int, layers: int, vocab: int, experts: int = 0) -> Any:
    if arch in ("mamba", "falcon_mamba"):
        name = "Mamba" if arch == "mamba" else "FalconMamba"
        cfg = getattr(transformers, f"{name}Config")(
            vocab_size=vocab, hidden_size=d_model, num_hidden_layers=layers, expand=2, state_size=16
        )
        return getattr(transformers, f"{name}ForCausalLM")(cfg)
    if arch == "mamba2":
        cfg = transformers.Mamba2Config(
            vocab_size=vocab,
            hidden_size=d_model,
            num_hidden_layers=layers,
            expand=2,
            head_dim=64,
            num_heads=2 * d_model // 64,
            state_size=128,
            n_groups=1,
        )
        return transformers.Mamba2ForCausalLM(cfg)
    if arch == "nemotron_h":
        # Every fourth layer is full attention.
        cfg = transformers.NemotronHConfig(
            vocab_size=vocab,
            hidden_size=d_model,
            intermediate_size=2 * d_model,
            num_attention_heads=8,
            num_key_value_heads=2,
            head_dim=d_model // 8,
            layer_types=["attention" if i % 4 == 3 else "mamba" for i in range(layers)],
            ssm_state_size=128,
            mamba_num_heads=2 * d_model // 64,
            mamba_head_dim=64,
            mamba_n_groups=1,
            mamba_d_conv=4,
            mamba_expand=2,
        )
        return transformers.NemotronHForCausalLM(cfg)
    # Qwen3-Next proportions: key width d_model, value width 2 * d_model, heads of 128, and
    # every fourth layer full attention (its cache needs at least one).
    cfg = transformers.Qwen3NextConfig(
        vocab_size=vocab,
        hidden_size=d_model,
        intermediate_size=2 * d_model,
        num_hidden_layers=layers,
        num_attention_heads=max(d_model // 128, 2),
        num_key_value_heads=2,
        head_dim=128,
        linear_num_key_heads=d_model // 128,
        linear_num_value_heads=2 * d_model // 128,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        num_experts=experts,
        num_experts_per_tok=min(2, experts),
        moe_intermediate_size=d_model // 4,
        shared_expert_intermediate_size=d_model // 4,
        layer_types=["full_attention" if i % 4 == 3 else "linear_attention" for i in range(layers)],
    )
    return transformers.Qwen3NextForCausalLM(cfg)


class _Clock(transformers.LogitsProcessor):
    """Feeds the fixed tokens and records when each step's logits are ready."""

    def __init__(self, forced: torch.Tensor) -> None:
        self.forced = forced
        self.stamps: list[float] = []

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        torch.mps.synchronize()
        self.stamps.append(time.perf_counter())
        out = torch.full_like(scores, float("-inf"))
        out[:, self.forced[len(self.stamps) - 1]] = 0.0
        return out


def _decode(
    model: Any,
    prompt: torch.Tensor,
    forced: torch.Tensor,
    warmup: int,
    disabled: tuple[str, ...],
    model_routing: bool = False,
) -> tuple[list[float], torch.Tensor]:
    """Times per token (s) and the logits of every timed step."""
    clock = _Clock(forced)
    # The patch routes MoE calls of up to this many token rows itself; 0 leaves them all
    # to the model.
    max_rows = transformers_patch._MOE_ROUTING_MAX_ROWS
    if model_routing:
        transformers_patch._MOE_ROUTING_MAX_ROWS = 0
    try:
        with override_config(disabled_ops=disabled), torch.no_grad():
            out = model.generate(
                prompt,
                attention_mask=torch.ones_like(prompt),
                max_new_tokens=len(forced),
                do_sample=False,
                pad_token_id=0,
                logits_processor=transformers.LogitsProcessorList([clock]),
                return_dict_in_generate=True,
                output_logits=True,
            )
    finally:
        transformers_patch._MOE_ROUTING_MAX_ROWS = max_rows
    stamps = clock.stamps
    times = [b - a for a, b in zip(stamps[warmup:-1], stamps[warmup + 1 :], strict=True)]
    logits = torch.stack([step[0].float() for step in out.logits[warmup + 1 :]])
    return times, logits.cpu()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--arch", choices=sorted(_FUSED_OP), default="mamba2")
    p.add_argument("--d-model", type=int, default=1024)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--vocab", type=int, default=32768)
    p.add_argument("--experts", type=int, default=0, help="Qwen3-Next MoE experts (0: dense)")
    p.add_argument("--dtype", choices=sorted(_DTYPES), default="fp32")
    p.add_argument("--prompt", type=int, default=16, help="prefill length")
    p.add_argument("--tokens", type=int, default=540)
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--reps", type=int, default=3)
    args = p.parse_args(argv)

    if not torch.backends.mps.is_available():
        raise SystemExit("This benchmark needs the mps device.")
    warnings.simplefilter("ignore")
    transformers.logging.set_verbosity_error()
    torch.manual_seed(0)
    model = _build(args.arch, args.d_model, args.layers, args.vocab, args.experts)
    model = model.to("mps", _DTYPES[args.dtype]).eval()
    prompt = torch.randint(1, args.vocab, (1, args.prompt), device="mps")
    forced = torch.randint(1, args.vocab, (args.warmup + args.tokens + 1,), device="mps")
    forms: list[tuple[str, tuple[str, ...], bool]] = [
        ("separate", (_FUSED_OP[args.arch],), False),
        ("fused", (), False),
    ]
    if args.arch == "qwen3_next" and args.experts and not _V5:
        forms.append(("fused, model routing", (), True))

    mlp = f", {args.experts} experts" if args.arch == "qwen3_next" and args.experts else ""
    print(
        f"{args.arch} generate: d_model {args.d_model}, {args.layers} layers{mlp}, vocab "
        f"{args.vocab}, {args.dtype}, {args.tokens} tokens x {args.reps}; "
        f"microseconds per token"
    )
    best: dict[str, tuple[float, float]] = {}
    last: dict[str, torch.Tensor] = {}
    forms.insert(0, ("unpatched", (), False))
    for _ in range(args.reps):
        for name, disabled, model_routing in forms:
            patch = contextlib.nullcontext if name == "unpatched" else metal_ssm.patch_hf_models
            with patch():
                times, logits = _decode(model, prompt, forced, args.warmup, disabled, model_routing)
            lo, med = min(times) * 1e6, statistics.median(times) * 1e6
            prev = best.get(name, (lo, med))
            best[name] = (min(lo, prev[0]), min(med, prev[1]))
            last[name] = logits
    for name, _disabled, _model_routing in forms:
        print(f"  {name:21s} min {best[name][0]:7.0f}  median {best[name][1]:7.0f}")
    sep, fused = best["separate"], best["fused"]
    print(f"  {'speedup':21s} min {sep[0] / fused[0]:.2f}x  median {sep[1] / fused[1]:.2f}x")
    if "fused, model routing" in last:
        same_bits = bool(torch.equal(last["fused, model routing"], last["fused"]))
        print(f"  patched routing gives the model's logits bit for bit: {same_bits}")
    want, got = last["separate"], last["fused"]
    diff = float((got - want).abs().max() / want.abs().max())
    same = float((got.argmax(-1) == want.argmax(-1)).float().mean())
    print(f"  logits: relative difference {diff:.1e}, same argmax on {100 * same:.1f}% of tokens")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
