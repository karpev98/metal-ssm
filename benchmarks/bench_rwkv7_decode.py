"""Whole-model RWKV-7 cached decode: separate ops vs the fused block step.

Decodes a randomly initialized ``metal_ssm.models.rwkv7.RWKV7ForCausalLM`` on ``mps``
token by token (batch 1, one synchronization per token) after a short prefill, with the
time mixing of every layer as ``rwkv7`` with ``T = 1`` and the framework ops around it
(``rwkv7_block_step`` disabled) or as one ``rwkv7_block_step`` (the default). Embedding,
LayerNorms, channel mixing and the LM head are included in both figures.

Both forms decode the same tokens (those the first run picks greedily), so their logits
can be compared.

Examples::

    python benchmarks/bench_rwkv7_decode.py --d-model 768 --dtype bf16
    python benchmarks/bench_rwkv7_decode.py --d-model 2048 --layers 4 --dtype fp32
"""

from __future__ import annotations

import argparse
import statistics
import time
import warnings
from typing import Any

import torch

from metal_ssm.config import override_config
from metal_ssm.models.rwkv7 import RWKV7Config, RWKV7ForCausalLM

_DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
_FORMS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("separate", ("rwkv7_block_step",)),
    ("fused", ()),
)


def _decode(
    model: Any,
    prompt: torch.Tensor,
    steps: int,
    warmup: int,
    disabled: tuple[str, ...],
    forced: torch.Tensor | None,
) -> tuple[list[float], torch.Tensor, torch.Tensor]:
    """Times per token (s), the tokens fed and the logits of every timed step."""
    times: list[float] = []
    fed: list[torch.Tensor] = []
    logits: list[torch.Tensor] = []
    with override_config(disabled_ops=disabled), torch.no_grad():
        out = model(prompt, use_cache=True)
        cache = out.past_key_values
        tok = out.logits[:, -1].argmax(-1, keepdim=True)
        for i in range(warmup + steps):
            if forced is not None:
                tok = forced[:, i : i + 1]
            fed.append(tok)
            torch.mps.synchronize()
            t0 = time.perf_counter()
            out = model(tok, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            tok = out.logits[:, -1].argmax(-1, keepdim=True)
            torch.mps.synchronize()
            if i >= warmup:
                times.append(time.perf_counter() - t0)
                logits.append(out.logits[:, -1].float())
    return times, torch.cat(fed, 1), torch.stack(logits, 1).cpu()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--d-model", type=int, default=768)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--head-dim", type=int, default=64)
    p.add_argument("--vocab", type=int, default=65536)
    p.add_argument("--dtype", choices=sorted(_DTYPES), default="fp32")
    p.add_argument("--prompt", type=int, default=16, help="prefill length")
    p.add_argument("--tokens", type=int, default=540)
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--reps", type=int, default=3)
    args = p.parse_args(argv)

    if not torch.backends.mps.is_available():
        raise SystemExit("This benchmark needs the mps device.")
    warnings.simplefilter("ignore")
    torch.manual_seed(0)
    config = RWKV7Config(
        hidden_size=args.d_model,
        num_hidden_layers=args.layers,
        head_dim=args.head_dim,
        vocab_size=args.vocab,
    )
    model = RWKV7ForCausalLM(config)
    with torch.no_grad():  # the RWKV-7 init zeroes several parameters
        for param in model.parameters():
            param.add_(torch.randn_like(param) * 0.02)
    model = model.to("mps", _DTYPES[args.dtype]).eval()
    prompt = torch.randint(0, args.vocab, (1, args.prompt), device="mps")

    print(
        f"RWKV-7 model decode: d_model {args.d_model}, {args.layers} layers, heads of "
        f"{args.head_dim}, vocab {args.vocab}, {args.dtype}, {args.tokens} tokens "
        f"x {args.reps}; microseconds per token"
    )
    best: dict[str, tuple[float, float]] = {}
    last: dict[str, torch.Tensor] = {}
    forced: torch.Tensor | None = None
    for _ in range(args.reps):
        for name, disabled in _FORMS:
            times, fed, logits = _decode(model, prompt, args.tokens, args.warmup, disabled, forced)
            forced = fed if forced is None else forced
            lo, med = min(times) * 1e6, statistics.median(times) * 1e6
            prev = best.get(name, (lo, med))
            best[name] = (min(lo, prev[0]), min(med, prev[1]))
            last[name] = logits
    for name, _disabled in _FORMS:
        print(f"  {name:9s} min {best[name][0]:7.0f}  median {best[name][1]:7.0f}")
    sep, fused = best["separate"], best["fused"]
    print(f"  speedup   min {sep[0] / fused[0]:.2f}x  median {sep[1] / fused[1]:.2f}x")
    want, got = last["separate"], last["fused"]
    diff = float((got - want).abs().max() / want.abs().max())
    same = float((got.argmax(-1) == want.argmax(-1)).float().mean())
    print(f"  logits: relative difference {diff:.1e}, same argmax on {100 * same:.1f}% of tokens")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
