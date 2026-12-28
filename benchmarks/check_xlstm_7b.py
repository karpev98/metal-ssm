"""Check the patched xLSTM-7B checkpoint against unpatched ``transformers`` on ``mps``.

Loads ``NX-AI/xLSTM-7b`` (27.5 GB download, 6.87 B parameters) and compares the model
under ``patch_transformers()`` with the unpatched one: logits of a short prompt, greedy
generation, a ~320-token prompt against a token-by-token reference through the cache,
prefill speed, and the gradients of a training step.

With only ``transformers`` installed, the built-in mLSTM backend is the reference; it
cannot run 64 tokens or more in one call, so those steps report a failure for the
unpatched model.  With the ``xlstm`` package installed, ``transformers`` uses its
``mlstm_kernels`` backend, and the script selects the ``native`` kernels (the Triton
kernels the checkpoint config names don't exist on a Mac).

Examples::

    python benchmarks/check_xlstm_7b.py                      # fp32, every step
    python benchmarks/check_xlstm_7b.py --dtype bf16 --steps short,gen,long

    # fp32 weights with TF32 dense layers (M5): faster prefill, ~1e-3 logit differences
    python benchmarks/check_xlstm_7b.py --matmul-precision high --steps short,gen,long,speed

    # bf16 against fp32 logits rather than against another bf16 computation
    python benchmarks/check_xlstm_7b.py --steps long --save-logits /tmp/xlstm7b_fp32.pt
    python benchmarks/check_xlstm_7b.py --dtype bf16 --steps long \
        --reference-logits /tmp/xlstm7b_fp32.pt
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import time
from collections.abc import Callable
from typing import Any

import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

import metal_ssm

MODEL_ID = "NX-AI/xLSTM-7b"
REVISION = "9dc507bd0939cf372a4a4f667335651d8e49dddb"
STEPS = ("short", "gen", "long", "speed", "grad")

SHORT_PROMPT = "Explain quantum computing in simple terms."
LONG_PROMPT = (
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
    "High-pressure engines followed, first in Cornwall and then on rails and ships, and "
    "they were smaller, lighter and more powerful than anything Watt had been willing to "
    "build. Engineers learned to measure what happened inside the cylinder with an "
    "indicator diagram, and physicists such as Sadi Carnot began to ask how much work could "
    "be obtained from a given amount of heat. The answer to that question became the "
    "science of thermodynamics, which in turn told the engineers where the remaining losses "
    "were. Each generation of machines was a little more efficient than the one before, and "
    "the people who built them rarely knew the theory that explained why."
)


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max() / b.float().abs().max())


def _agree(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.argmax(-1) == b.argmax(-1)).float().mean())


def _attempt(fn: Callable[[], Any]) -> tuple[Any, str | None]:
    try:
        return fn(), None
    except Exception as exc:  # noqa: BLE001 - the unpatched model is expected to fail
        return None, f"{type(exc).__name__}: {str(exc)[:90]}"


def _paths() -> dict[str, int]:
    out: dict[str, int] = {}
    for key, count in metal_ssm.get_dispatch_telemetry().items():
        if key[0] in ("mlstm", "rwkv7", "linear"):
            name = f"{key[0]}/{key[1]}/{key[5]}"
            out[name] = out.get(name, 0) + count
    return out


def _best_ms(fn: Callable[[], Any], repeats: int = 3) -> float:
    fn()
    torch.mps.synchronize()
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        torch.mps.synchronize()
        best = min(best, time.perf_counter() - start)
    return best * 1e3


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument(
        "--steps", default=",".join(STEPS), help="comma list of " + ", ".join(STEPS)
    )
    parser.add_argument("--model", default=MODEL_ID, help="Hub id or local directory")
    parser.add_argument("--revision", default=None, help="defaults to the pinned revision")
    parser.add_argument(
        "--save-logits", default=None, help="write the patched long-prompt logits to this file"
    )
    parser.add_argument(
        "--reference-logits",
        default=None,
        help="logits saved by an fp32 run; the long step reports every variant against them",
    )
    parser.add_argument(
        "--matmul-precision",
        choices=("highest", "high"),
        default="highest",
        help="fp32_matmul_precision of the patched model; 'high' runs its fp32 dense layers "
        "and recurrence in TF32 on Metal 4 tensor ops (M5)",
    )
    args = parser.parse_args()
    steps = set(args.steps.split(","))
    revision = args.revision or (REVISION if args.model == MODEL_ID else None)
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype]
    external = importlib.util.find_spec("xlstm") is not None
    print(
        f"dtype {args.dtype}; fp32_matmul_precision {args.matmul_precision}; "
        f"xlstm package installed: {external}; "
        f"transformers {transformers.__version__}; torch {torch.__version__}",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(args.model, revision=revision)
    cfg = AutoConfig.from_pretrained(args.model, revision=revision)
    if external:
        cfg.step_kernel = "native"
        cfg.chunkwise_kernel = "chunkwise--native_autograd"
        cfg.sequence_kernel = "native_sequence__native"
    start = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=revision, config=cfg, dtype=dtype
    )
    model = model.to("mps").eval()
    backend = type(model.backbone.blocks[0].mlstm_layer.mlstm_backend).__module__
    print(
        f"loaded in {time.perf_counter() - start:.0f} s; "
        f"{sum(p.numel() for p in model.parameters()) / 1e9:.2f} B parameters; "
        f"{cfg.num_hidden_layers} blocks, {cfg.num_heads} heads of "
        f"{cfg.qk_head_dim} x {cfg.v_head_dim}; chunk_size {cfg.chunk_size}; backend {backend}",
        flush=True,
    )

    def encode(text: str) -> torch.Tensor:
        ids = tok(text, return_tensors="pt")["input_ids"]
        return torch.cat([torch.tensor([[tok.bos_token_id]]), ids], dim=1).to("mps")

    def stepwise(ids: torch.Tensor) -> torch.Tensor:
        """Unpatched reference for any length: one token at a time through the cache."""
        cache, outs = None, []
        for t in range(ids.shape[1]):
            out = model(ids[:, t : t + 1], cache_params=cache, use_cache=True)
            cache = out.cache_params
            outs.append(out.logits)
        return torch.cat(outs, dim=1)

    def patched() -> Any:
        stack = contextlib.ExitStack()
        stack.enter_context(metal_ssm.override_config(fp32_matmul_precision=args.matmul_precision))
        stack.enter_context(metal_ssm.patch_transformers())
        return stack

    def profiled() -> Any:
        return metal_ssm.override_config(profile_dispatch=True)

    short, long_ids = encode(SHORT_PROMPT), encode(LONG_PROMPT)
    print(f"short prompt {short.shape[1]} tokens, long prompt {long_ids.shape[1]} tokens")

    with torch.no_grad():
        if "short" in steps:
            ref = model(short).logits
            with patched(), profiled():
                metal_ssm.reset_dispatch_telemetry()
                out = model(short).logits
                print("short: dispatch", _paths())
            print(
                f"short: patched vs unpatched logits rel {_rel(out, ref):.2e}, "
                f"argmax agreement {_agree(out, ref):.4f}",
                flush=True,
            )

        if "gen" in steps:

            def generate() -> tuple[torch.Tensor, float]:
                torch.mps.synchronize()
                begin = time.perf_counter()
                seq = model.generate(
                    short,
                    max_new_tokens=64,
                    do_sample=False,
                    pad_token_id=cfg.pad_token_id,
                    attention_mask=torch.ones_like(short),
                )
                torch.mps.synchronize()
                return seq, (seq.shape[1] - short.shape[1]) / (time.perf_counter() - begin)

            generate()
            ref_seq, ref_tps = max((generate() for _ in range(2)), key=lambda r: r[1])
            with patched(), profiled():
                generate()
                metal_ssm.reset_dispatch_telemetry()
                generate()
                print("gen: dispatch", _paths())
            with patched():
                got_seq, got_tps = max((generate() for _ in range(2)), key=lambda r: r[1])
            same = ref_seq.shape == got_seq.shape and bool(torch.equal(ref_seq, got_seq))
            print(
                f"gen: 64 greedy tokens identical: {same}; "
                f"unpatched {ref_tps:.1f} tok/s, patched {got_tps:.1f} tok/s"
            )
            print("gen: patched text:", repr(tok.decode(got_seq[0, 1:])), flush=True)
            if not same:
                print("gen: unpatched text:", repr(tok.decode(ref_seq[0, 1:])), flush=True)

        if "long" in steps:

            def nll(logits: torch.Tensor) -> float:
                return float(
                    torch.nn.functional.cross_entropy(logits[0, :-1].float(), long_ids[0, 1:])
                )

            ref_full, err = _attempt(lambda: model(long_ids).logits)
            print("long: unpatched full forward:", "ok" if err is None else f"FAILS ({err})")
            ref_step = stepwise(long_ids)
            with patched(), profiled():
                metal_ssm.reset_dispatch_telemetry()
                out = model(long_ids).logits
                print("long: dispatch", _paths())
                half = long_ids.shape[1] // 2
                first = model(long_ids[:, :half], use_cache=True)
                second = model(long_ids[:, half:], cache_params=first.cache_params, use_cache=True)
                split = torch.cat([first.logits, second.logits], dim=1)
            print(
                f"long: patched vs unpatched token-by-token logits rel {_rel(out, ref_step):.2e}, "
                f"argmax agreement {_agree(out, ref_step):.4f}"
            )
            if ref_full is not None:
                print(
                    f"long: patched vs unpatched full logits rel {_rel(out, ref_full):.2e}, "
                    f"argmax agreement {_agree(out, ref_full):.4f}"
                )
            print(
                f"long: patched, two halves through the cache vs one call rel {_rel(split, out):.2e}"
            )
            losses = f"patched {nll(out):.4f}, unpatched token-by-token {nll(ref_step):.4f}"
            if ref_full is not None:
                losses += f", unpatched full {nll(ref_full):.4f}"
            print("long: next-token loss (nats):", losses, flush=True)
            if args.save_logits:
                torch.save(out.float().cpu(), args.save_logits)
            if args.reference_logits:
                truth = torch.load(args.reference_logits).to(out.device)
                variants = {"patched": out, "unpatched token-by-token": ref_step}
                if ref_full is not None:
                    variants["unpatched full"] = ref_full
                for name, logits in variants.items():
                    print(
                        f"long: {name} vs reference logits: rel {_rel(logits, truth):.2e}, "
                        f"mean abs {float((logits.float() - truth).abs().mean()):.3f}, "
                        f"argmax agreement {_agree(logits, truth):.4f}",
                        flush=True,
                    )

        if "speed" in steps:
            for reps in (1, 6):
                ids = torch.cat([long_ids] + [long_ids[:, 1:]] * (reps - 1), dim=1)

                def prefill(ids: torch.Tensor = ids) -> float:
                    return float(model(ids, use_cache=False).logits[0, -1, 0])

                t_ref, err = _attempt(lambda prefill=prefill: _best_ms(prefill))
                with patched():
                    t_got = _best_ms(prefill)
                print(
                    f"speed: prefill of {ids.shape[1]} tokens: "
                    f"unpatched {'FAILS' if err is not None else f'{t_ref:.0f} ms'}, "
                    f"patched {t_got:.0f} ms ({ids.shape[1] / t_got * 1e3:.0f} tok/s)",
                    flush=True,
                )

    if "grad" in steps:
        # Gradients of the first and the last block only: the whole model would need the
        # memory of a second copy of the weights.
        ids = long_ids[:, :48]
        model.train()
        for p in model.parameters():
            p.requires_grad_(False)
        blocks = model.backbone.blocks
        watched = {
            f"blocks.{i}.{name}": p
            for i in (0, len(blocks) - 1)
            for name, p in blocks[i].named_parameters()
        }
        for p in watched.values():
            p.requires_grad_(True)

        def grads() -> tuple[float, dict[str, torch.Tensor]]:
            model.zero_grad()
            loss = model(ids, labels=ids).loss
            loss.backward()
            found = {
                name: p.grad.detach().float().clone()
                for name, p in watched.items()
                if p.grad is not None
            }
            return float(loss.detach()), found

        res, err = _attempt(grads)
        with patched(), profiled():
            metal_ssm.reset_dispatch_telemetry()
            loss_got, g_got = grads()
            print("grad: dispatch", _paths())
        finite = all(bool(torch.isfinite(g).all()) for g in g_got.values())
        if err is None:
            loss_ref, g_ref = res
            scale = max(float(g.abs().max()) for g in g_ref.values())
            worst = max(float((g_got[name] - g_ref[name]).abs().max()) for name in g_ref)
            print(
                f"grad: 48 tokens, loss unpatched {loss_ref:.5f}, patched {loss_got:.5f}; "
                f"{len(g_ref)} tensors, max abs difference / max gradient {worst / scale:.2e}; "
                f"all finite: {finite}"
            )
        else:
            print(f"grad: unpatched training step FAILS ({err})")
            print(f"grad: patched loss {loss_got:.5f}, {len(g_got)} tensors, all finite: {finite}")


if __name__ == "__main__":
    main()
