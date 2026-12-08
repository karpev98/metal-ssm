"""Per-stage timing of one MLX ``rwkv7`` forward+backward step.

Wraps the dispatcher's helpers so that every stage first evaluates its inputs (untimed)
and then its outputs (timed).  "glue" is the rest of the step (packing, padding,
transposes, casts).  Synchronizing between stages adds some overhead, so the stages sum
to a little more than the uninstrumented step, which is printed first.

Examples::

    python benchmarks/profile_rwkv7.py --heads 32 --state 64 --seq-len 32768
    python benchmarks/profile_rwkv7.py --heads 16 --state 128 --backward recurrent
"""

from __future__ import annotations

import argparse
import time
from collections import defaultdict
from collections.abc import Callable
from typing import Any

import mlx.core as mx

from metal_ssm.config import get_config
from metal_ssm.device import resolve_tier
from metal_ssm.mlx_backend import dispatch as D
from metal_ssm.mlx_backend import mlx_rwkv7


def _flat(x: Any) -> list[Any]:
    if isinstance(x, (list, tuple)):
        return [y for e in x for y in _flat(e)]
    if isinstance(x, dict):
        return [y for e in x.values() for y in _flat(e)]
    return [x] if isinstance(x, mx.array) else []


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--heads", type=int, default=32)
    p.add_argument("--state", type=int, default=64, help="K = V = state")
    p.add_argument("--seq-len", type=int, default=32768)
    p.add_argument(
        "--backward",
        choices=("default", "recurrent", "chunked"),
        default="default",
        help="backward path (default: the dispatcher's choice, chunked on M5)",
    )
    p.add_argument("--iters", type=int, default=4)
    args = p.parse_args(argv)
    if args.backward != "default":
        D._MLX_RWKV7_CHUNKED = args.backward == "chunked"

    acc: dict[str, float] = defaultdict(float)

    def timed(name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
        def wrapper(*a: Any, **k: Any) -> Any:
            mx.eval(_flat(a) + _flat(k))
            t = time.perf_counter()
            out = fn(*a, **k)
            mx.eval(_flat(out))
            acc[name] += time.perf_counter() - t
            return out

        return wrapper

    fwd_orig, scan_orig = D._run_mlx_rwkv7_fwd, D._mlx_rwkv7_scan_kernels

    def fwd_wrap(*a: Any, aug: int = 0, **k: Any) -> Any:
        if aug:
            name = "fwd kernel (chunk transitions)"
        elif k.get("save_ckpt"):
            name = "fwd kernel (rerun in backward for checkpoints)"
        else:
            name = "fwd kernel (model forward)"
        return timed(name, fwd_orig)(*a, aug=aug, **k)

    def scan_wrap(k_dim: int, v_dim: int, relaxed: bool, pass_kind: str) -> tuple[Any, Any]:
        kern, extra = scan_orig(k_dim, v_dim, relaxed, pass_kind)
        name = "tensor-op state scan" if pass_kind == "fwd" else "tensor-op co-state scan"
        return (lambda *a, **k: timed(name, kern)(*a, **k)), extra

    mx.random.seed(0)
    shape = (1, args.seq_len, args.heads, args.state)
    kk = mx.random.normal(shape)
    kk = kk / mx.linalg.norm(kk, axis=-1, keepdims=True)
    xs = [
        mx.random.normal(shape) * 0.5,
        -0.6065 * mx.sigmoid(mx.random.normal(shape)),
        mx.random.normal(shape) * 0.3,
        mx.random.normal(shape),
        -kk,
        kk * mx.sigmoid(mx.random.normal(shape)),
    ]
    xs = [x.astype(mx.bfloat16) for x in xs]
    mx.eval(xs)
    grad = mx.grad(lambda *q: mlx_rwkv7(*q).astype(mx.float32).sum(), argnums=list(range(6)))

    def run() -> float:
        mx.eval(grad(*xs))
        acc.clear()
        t = time.perf_counter()
        for _ in range(args.iters):
            mx.eval(grad(*xs))
        return float((time.perf_counter() - t) / args.iters * 1e3)

    total = run()
    D._run_mlx_rwkv7_fwd = fwd_wrap
    D._mlx_rwkv7_scan_kernels = scan_wrap
    setattr(D, "_mlx_matmul", timed("E^T dY matmul", getattr(D, "_mlx_matmul")))  # noqa: B009, B010
    D._run_mlx_rwkv7_bwd = timed("bwd kernel", D._run_mlx_rwkv7_bwd)
    tc_orig = D._mlx_rwkv7_tc_launch

    def tc_wrap(pass_kind: str, *a: Any, **k: Any) -> Any:
        return timed(f"tensor-op chunk {pass_kind} kernel", tc_orig)(pass_kind, *a, **k)

    D._mlx_rwkv7_tc_launch = tc_wrap
    instrumented = run()

    tier = resolve_tier("mlx", get_config())[1]
    chunked = D._mlx_rwkv7_use_chunk_bwd(tier, args.state, args.state, 1)
    mode = "chunked" if chunked else "recurrent"
    print(
        f"H={args.heads} K=V={args.state} T={args.seq_len} bf16 ({mode} backward): "
        f"fwd+bwd {total:.1f} ms (instrumented {instrumented:.1f} ms)"
    )
    staged = 0.0
    for name, sec in sorted(acc.items(), key=lambda kv: -kv[1]):
        ms = sec / args.iters * 1e3
        staged += ms
        print(f"  {name:48s} {ms:7.1f} ms  {ms / instrumented * 100:5.1f}%")
    glue = instrumented - staged
    print(f"  {'glue':48s} {glue:7.1f} ms  {glue / instrumented * 100:5.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
