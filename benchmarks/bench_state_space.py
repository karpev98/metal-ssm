"""Compare the sequence-mixing ops (``mamba2_ssd``, ``gated_deltanet``, ``rwkv7``).

All ops run at the same per-head state size (``--state`` x ``--state``) with one batch
row, so the numbers compare the cost of the recurrences themselves:

* ``mamba2_ssd``:     x (1, T, H, P = state), B / C (1, T, 1, N = state) (``ngroups`` = 1),
                      dt softplus'd in-kernel with a bias, fp32 ``A`` and ``D``.
* ``gated_deltanet``: q, k, v (1, T, H, state), in-kernel q/k L2 norm, log gate and beta.
* ``rwkv7``:          r, w, k, v, a, b (1, T, H, state), FLA convention (a = -kk, b = kk * a_lr).

For every op and length it prints forward time, forward+backward time (gradients of
all non-parameter inputs) and, on MLX, the peak memory of the forward+backward step.
``--num-seqs N`` packs N sequences of random lengths into the T tokens and passes
``cu_seqlens``.

Examples::

    python benchmarks/bench_state_space.py --heads 32 --state 64
    python benchmarks/bench_state_space.py --heads 16 --state 128 --num-seqs 16
    python benchmarks/bench_state_space.py --framework torch --ops rwkv7
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

import metal_ssm

OPS = ("mamba2_ssd", "gated_deltanet", "rwkv7")


def _cu_seqlens(total: int, num_seqs: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    cuts = np.sort(rng.choice(np.arange(1, total), size=num_seqs - 1, replace=False))
    return np.concatenate([[0], cuts, [total]]).astype(np.int32)


def _make_inputs(seq_len: int, heads: int, state: int, rng: np.random.Generator) -> dict[str, Any]:
    """Return numpy fp32 inputs for every op (cast and moved by the framework runner)."""
    s = (1, seq_len, heads, state)

    def n(shape: tuple[int, ...], scale: float = 1.0) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    def sig(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-x))

    kk = rng.standard_normal(s)
    kk /= np.linalg.norm(kk, axis=-1, keepdims=True)
    return {
        "mamba2_ssd": {
            "x": n(s),
            "dt": n((1, seq_len, heads), 0.5),
            "B": n((1, seq_len, 1, state)),
            "C": n((1, seq_len, 1, state)),
            "A": -np.exp(n((heads,), 0.5)),
            "D": np.ones((heads,), np.float32),
            "dt_bias": np.full((heads,), -2.0, np.float32),
        },
        "gated_deltanet": {
            "q": n(s),
            "k": n(s),
            "v": n(s),
            "g": np.log(sig(rng.standard_normal((1, seq_len, heads)) + 3)).astype(np.float32),
            "beta": sig(rng.standard_normal((1, seq_len, heads))).astype(np.float32),
        },
        "rwkv7": {
            "r": n(s, 0.5),
            "w": (-0.6065 * sig(rng.standard_normal(s))).astype(np.float32),
            "k": n(s, 0.3),
            "v": n(s),
            "a": (-kk).astype(np.float32),
            "b": (kk * sig(rng.standard_normal(s))).astype(np.float32),
        },
    }


# Trainable (differentiated) inputs per op; the rest are fixed parameters.
_DIFF = {
    "mamba2_ssd": ("x", "dt", "B", "C"),
    "gated_deltanet": ("q", "k", "v", "g", "beta"),
    "rwkv7": ("r", "w", "k", "v", "a", "b"),
}


def _call(op: str, args: Sequence[Any], fixed: dict[str, Any], cu: Any) -> Any:
    ops = metal_ssm.ops
    if op == "mamba2_ssd":
        x, dt, b_mat, c_mat = args
        return ops.mamba2_ssd(
            x, dt, fixed["A"], b_mat, c_mat, fixed["D"],
            dt_bias=fixed["dt_bias"], dt_softplus=True, cu_seqlens=cu,
        )  # fmt: skip
    if op == "gated_deltanet":
        return ops.gated_deltanet(*args, use_qk_l2norm_in_kernel=True, cu_seqlens=cu)
    return ops.rwkv7(*args, cu_seqlens=cu)


def _bench_mlx(
    op: str, data: dict[str, Any], cu_np: np.ndarray | None, iters: int, warmup: int
) -> tuple[float, float, float | None]:
    import mlx.core as mx

    args = [mx.array(data[k]).astype(mx.bfloat16) for k in _DIFF[op]]
    fixed = {k: mx.array(v) for k, v in data.items() if k not in _DIFF[op]}
    cu = mx.array(cu_np) if cu_np is not None else None
    mx.eval(args, list(fixed.values()))

    def timed(fn: Callable[[], Any], n: int) -> float:
        for _ in range(warmup):
            mx.eval(fn())
        t = time.perf_counter()
        for _ in range(n):
            mx.eval(fn())
        return (time.perf_counter() - t) / n * 1e3

    fwd = timed(lambda: _call(op, args, fixed, cu), iters)
    # value_and_grad as in training (mx.grad may skip work the loss value needs).
    grad = mx.value_and_grad(
        lambda *p: _call(op, p, fixed, cu).astype(mx.float32).sum(),
        argnums=list(range(len(args))),
    )
    mx.eval(grad(*args))
    mx.reset_peak_memory()
    fwd_bwd = timed(lambda: grad(*args), max(1, iters // 2))
    return fwd, fwd_bwd, mx.get_peak_memory() / 2**30


def _bench_torch(
    op: str, data: dict[str, Any], cu_np: np.ndarray | None, iters: int, warmup: int
) -> tuple[float, float, float | None]:
    import torch

    dev = "mps"
    args = [torch.from_numpy(data[k]).to(dev, torch.bfloat16).requires_grad_() for k in _DIFF[op]]
    fixed = {k: torch.from_numpy(v).to(dev) for k, v in data.items() if k not in _DIFF[op]}
    cu = torch.from_numpy(cu_np).to(dev) if cu_np is not None else None

    def timed(fn: Callable[[], Any], n: int) -> float:
        for _ in range(warmup):
            fn()
        torch.mps.synchronize()
        t = time.perf_counter()
        for _ in range(n):
            fn()
        torch.mps.synchronize()
        return (time.perf_counter() - t) / n * 1e3

    with torch.no_grad():
        fwd = timed(lambda: _call(op, args, fixed, cu), iters)

    def step() -> None:
        for x in args:
            x.grad = None
        _call(op, args, fixed, cu).float().sum().backward()

    fwd_bwd = timed(step, max(1, iters // 2))
    return fwd, fwd_bwd, None


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--framework", choices=("mlx", "torch"), default="mlx")
    p.add_argument("--heads", type=int, default=32)
    p.add_argument("--state", type=int, default=64, help="per-head state is state x state")
    p.add_argument("--seq-lengths", type=int, nargs="+", default=[1024, 4096, 16384, 32768])
    p.add_argument("--num-seqs", type=int, default=0, help="pack N sequences (cu_seqlens)")
    p.add_argument("--ops", nargs="+", choices=OPS, default=list(OPS))
    p.add_argument(
        "--rwkv7-both",
        action="store_true",
        help="MLX: time rwkv7 with the recurrent and the chunk-parallel backward "
        "(default: the dispatcher's choice, chunk-parallel on M5)",
    )
    p.add_argument("--iters", type=int, default=6)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--output-json", default="")
    args = p.parse_args(argv)

    bench = _bench_mlx if args.framework == "mlx" else _bench_torch
    layout = f"{args.num_seqs} packed sequences" if args.num_seqs else "one sequence"
    print(
        f"{args.framework} bf16, {layout}, H={args.heads}, per-head state "
        f"{args.state}x{args.state}; ms; peak GB during fwd+bwd (MLX only)",
        flush=True,
    )
    rows = []
    for seq_len in args.seq_lengths:
        data = _make_inputs(seq_len, args.heads, args.state, np.random.default_rng(0))
        cu = _cu_seqlens(seq_len, args.num_seqs) if args.num_seqs else None
        variants: list[tuple[str, str, bool | None]] = [(op, op, None) for op in args.ops]
        if args.rwkv7_both and args.framework == "mlx" and "rwkv7" in args.ops:
            variants.remove(("rwkv7", "rwkv7", None))
            variants += [
                ("rwkv7", "rwkv7 (recurrent bwd)", False),
                ("rwkv7", "rwkv7 (chunked bwd)", True),
            ]
        for op, name, chunked in variants:
            if chunked is not None:
                from metal_ssm.mlx_backend import dispatch as mlx_dispatch

                mlx_dispatch._MLX_RWKV7_CHUNKED = chunked
            fwd, fwd_bwd, peak = bench(op, data[op], cu, args.iters, args.warmup)
            peak_s = f"{peak:5.2f}" if peak is not None else "    -"
            print(
                f"T={seq_len:6d} {name:20s} fwd {fwd:7.1f}  fwd+bwd {fwd_bwd:8.1f}  peak {peak_s}",
                flush=True,
            )
            rows.append(
                {"seq_len": seq_len, "op": name, "fwd_ms": fwd, "fwd_bwd_ms": fwd_bwd,
                 "peak_gb": peak}
            )  # fmt: skip
    if args.output_json:
        with open(args.output_json, "w") as f:
            json.dump({"args": vars(args), "rows": rows}, f, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
