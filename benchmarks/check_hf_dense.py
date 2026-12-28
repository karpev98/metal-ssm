"""Prefill of a Hugging Face checkpoint on ``mps``: unpatched, patched, patched with TF32 dense layers.

For any model ``patch_hf_models()`` supports (hybrids such as Granite 4.0 H or Falcon-H1
included), times a prefill three ways and compares the logits with the unpatched model:

- unpatched ``transformers``,
- ``patch_hf_models()`` (Metal recurrences, PyTorch dense layers),
- ``patch_hf_models()`` with ``fp32_matmul_precision="high"`` (fp32 dense layers on the
  tensor-op kernel of ``ops.linear``; M5).

``--profile`` adds where a patched prefill spends its time: dense layers, the attention
product, the ``metal_ssm`` ops and the rest.  Per-call synchronization inflates the total,
so read the shares, not the sum.

Examples::

    python benchmarks/check_hf_dense.py --model ibm-granite/granite-4.0-h-micro --profile
    python benchmarks/check_hf_dense.py --model tiiuae/Falcon-H1-1.5B-Instruct --dtype bf16
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import time
from collections.abc import Callable, Iterator
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

import metal_ssm

TEXT = (
    "The history of the steam engine is a history of small improvements. The first engines "
    "were built to pump water out of mines, and they burned enormous amounts of coal for "
    "very little useful work. Thomas Newcomen's engine of 1712 condensed steam inside the "
    "working cylinder, which meant that the cylinder was heated and cooled again on every "
    "stroke. James Watt noticed how wasteful this was while repairing a model of a Newcomen "
    "engine, and in 1765 he had the idea of condensing the steam in a separate vessel, so "
    "that the cylinder could stay hot all the time. This single change cut the fuel "
    "consumption by roughly three quarters. Later he added a rotary motion, a governor that "
    "kept the speed constant, and a double-acting cylinder in which steam pushed the piston "
    "in both directions. By the end of the eighteenth century, engines built by Boulton and "
    "Watt were driving cotton mills, breweries and iron works all over Britain. "
)
METAL_OPS = (
    "causal_conv1d",
    "causal_conv1d_update",
    "rmsnorm_gated",
    "mamba2_ssd",
    "mamba2_step",
    "selective_scan",
    "selective_scan_step",
    "gated_deltanet",
    "gated_deltanet_step",
    "rwkv4",
    "rwkv7",
    "mlstm",
)


def _sync() -> None:
    torch.mps.synchronize()


def _best_ms(fn: Callable[[], Any], repeats: int = 3) -> float:
    fn()
    _sync()
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        _sync()
        best = min(best, time.perf_counter() - start)
    return best * 1e3


def _linear_paths() -> dict[str, int]:
    out: dict[str, int] = {}
    for key, count in metal_ssm.get_dispatch_telemetry().items():
        if key[0] == "linear":
            out[key[5]] = out.get(key[5], 0) + count
    return out


@contextlib.contextmanager
def _timed_parts(model: Any) -> Iterator[dict[str, float]]:
    """Accumulate synchronized time per part of the forward into the yielded dict."""
    acc: dict[str, float] = collections.defaultdict(float)
    starts: dict[int, float] = {}
    handles = []

    def pre(mod: Any, _inp: Any) -> None:
        _sync()
        starts[id(mod)] = time.perf_counter()

    def post(mod: Any, _inp: Any, _out: Any) -> None:
        _sync()
        acc["dense layers (nn.Linear)"] += time.perf_counter() - starts[id(mod)]

    for mod in model.modules():
        if isinstance(mod, torch.nn.Linear):
            handles.append(mod.register_forward_pre_hook(pre))
            handles.append(mod.register_forward_hook(post))

    def timed(fn: Callable[..., Any], label: str) -> Callable[..., Any]:
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            _sync()
            start = time.perf_counter()
            out = fn(*args, **kwargs)
            _sync()
            acc[label] += time.perf_counter() - start
            return out

        return wrapper

    ops = metal_ssm.ops
    saved_ops = {name: getattr(ops, name) for name in METAL_OPS}
    saved_sdpa = F.scaled_dot_product_attention
    for name, fn in saved_ops.items():
        setattr(ops, name, timed(fn, f"metal_ssm.ops.{name}"))
    F.scaled_dot_product_attention = timed(saved_sdpa, "attention product (SDPA)")
    try:
        yield acc
    finally:
        F.scaled_dot_product_attention = saved_sdpa
        for name, fn in saved_ops.items():
            setattr(ops, name, fn)
        for handle in handles:
            handle.remove()


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--model", required=True, help="Hub id or local directory")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--tokens", default="512,2048", help="comma list of prefill lengths")
    parser.add_argument("--new-tokens", type=int, default=32, help="greedy tokens to generate")
    parser.add_argument("--profile", action="store_true", help="time the parts of a prefill")
    args = parser.parse_args()
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype]

    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    begin = time.perf_counter()
    model = (
        AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=dtype)
        .to("mps")
        .eval()
    )
    n_linear = sum(isinstance(m, torch.nn.Linear) for m in model.modules())
    print(
        f"{args.model}: {type(model).__name__}, "
        f"{sum(p.numel() for p in model.parameters()) / 1e9:.2f} B parameters, "
        f"{n_linear} nn.Linear layers, dtype {args.dtype}, "
        f"loaded in {time.perf_counter() - begin:.0f} s",
        flush=True,
    )
    base = tok(TEXT, return_tensors="pt")["input_ids"][0]

    def ids_of(length: int) -> torch.Tensor:
        return base.repeat(length // len(base) + 1)[:length][None].to("mps")

    variants: dict[str, Callable[[], Any]] = {
        "unpatched": contextlib.nullcontext,
        "patched": metal_ssm.patch_hf_models,
        "patched, high": lambda: _stack(
            metal_ssm.override_config(fp32_matmul_precision="high"), metal_ssm.patch_hf_models()
        ),
    }

    with torch.no_grad():
        for length in (int(t) for t in args.tokens.split(",")):
            ids = ids_of(length)

            def nll(logits: torch.Tensor, ids: torch.Tensor = ids) -> float:
                return float(F.cross_entropy(logits[0, :-1].float(), ids[0, 1:]))

            def prefill(ids: torch.Tensor = ids) -> torch.Tensor:
                return model(ids, use_cache=False).logits

            ref, ref_name = None, ""
            for name, ctx in variants.items():
                try:
                    with ctx(), metal_ssm.override_config(profile_dispatch=True):
                        metal_ssm.reset_dispatch_telemetry()
                        logits = prefill().float()
                        paths = _linear_paths()
                    with ctx():
                        ms = _best_ms(prefill)
                except (RuntimeError, NotImplementedError, TypeError) as exc:
                    # e.g. the PyTorch Mamba-2 scan of a long prompt exceeds MPS tensor limits
                    print(f"{length} tokens, {name}: FAILS ({type(exc).__name__}: {str(exc)[:90]})")
                    continue
                line = f"{length} tokens, {name}: {ms:.0f} ms ({length / ms * 1e3:.0f} tok/s)"
                if ref is None:
                    ref, ref_name = logits, name
                else:
                    diff = (logits - ref).abs()
                    line += (
                        f"; logits vs {ref_name}: max {float(diff.max() / ref.abs().max()):.2e}, "
                        f"mean abs {float(diff.mean()):.4f}, "
                        f"argmax agreement {float((logits.argmax(-1) == ref.argmax(-1)).float().mean()):.4f}"
                    )
                line += f"; loss {nll(logits):.4f}"
                if paths:
                    line += f"; ops.linear {paths}"
                print(line, flush=True)

            if args.profile:
                for name in ("patched", "patched, high"):
                    with variants[name](), _timed_parts(model) as acc:
                        prefill()
                        _sync()
                        acc.clear()
                        start = time.perf_counter()
                        prefill()
                        _sync()
                        total = time.perf_counter() - start
                        parts = dict(acc)
                    print(f"  profile, {length} tokens, {name}: {total * 1e3:.0f} ms with sync")
                    rest = total - sum(parts.values())
                    parts["everything else (norms, activations, glue)"] = rest
                    for label, sec in sorted(parts.items(), key=lambda kv: -kv[1]):
                        print(f"    {sec * 1e3:8.1f} ms {100 * sec / total:5.1f}%  {label}")

        if args.new_tokens > 0:
            prompt = ids_of(64)

            def generate() -> tuple[torch.Tensor, float]:
                _sync()
                start = time.perf_counter()
                seq = model.generate(
                    prompt,
                    max_new_tokens=args.new_tokens,
                    min_new_tokens=args.new_tokens,
                    do_sample=False,
                    attention_mask=torch.ones_like(prompt),
                    pad_token_id=tok.pad_token_id or tok.eos_token_id or 0,
                )
                _sync()
                return seq, args.new_tokens / (time.perf_counter() - start)

            ref_seq, ref_name = None, ""
            for name, ctx in variants.items():
                try:
                    with ctx():
                        generate()
                        seq, tps = max((generate() for _ in range(2)), key=lambda r: r[1])
                except (RuntimeError, NotImplementedError, TypeError) as exc:
                    print(f"generate, {name}: FAILS ({type(exc).__name__}: {str(exc)[:90]})")
                    continue
                line = f"generate {args.new_tokens} greedy tokens, {name}: {tps:.1f} tok/s"
                if ref_seq is None:
                    ref_seq, ref_name = seq, name
                else:
                    line += f"; identical to {ref_name}: {bool(torch.equal(seq, ref_seq))}"
                print(line, flush=True)


def _stack(*contexts: Any) -> contextlib.ExitStack:
    stack = contextlib.ExitStack()
    for ctx in contexts:
        stack.enter_context(ctx)
    return stack


if __name__ == "__main__":
    main()
