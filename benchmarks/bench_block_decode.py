"""Per-token block decode: separate ops vs the fused block step.

``--arch mamba1``: each layer is ``RMSNorm -> in_proj -> [conv update, x_proj, dt_proj, state
update, gate] -> out_proj`` with ``d_inner = 2 * d_model`` and a dt rank of ``d_model / 16``.
The bracketed part is ``causal_conv1d_update`` + ``selective_scan_step`` and the framework
matmuls between them, or one ``mamba1_block_step``.

``--arch mamba2``: each layer is ``RMSNorm -> in_proj -> [conv update, SSD step, gated
RMSNorm] -> out_proj`` with a residual connection. The bracketed part runs either as
``causal_conv1d_update`` + ``mamba2_step`` + ``rmsnorm_gated`` or as one
``mamba2_block_step`` call.

``--arch gated_deltanet``: each layer is ``RMSNorm -> q/k/v, gate, a, b projections ->
[conv update, decay and beta activations, delta-rule step, per-head gated RMSNorm] ->
o_proj``; the bracketed part is ``causal_conv1d_update`` + ``gated_deltanet_step`` +
``rmsnorm_gated`` plus the framework activations, or one ``gated_deltanet_block_step``.

``--arch rwkv7``: each layer is the RWKV-7 time mixing ``RMSNorm -> token shift and six
mixes -> r/k/v projections and w/a/v/g LoRAs -> [decay, learning-rate and value-mix
activations, key normalization, state update, per-head GroupNorm, output correction, gate]
-> o_proj`` with ``d_model / head_dim`` heads; the bracketed part is the framework ops
around ``rwkv7`` with ``T = 1``, or one ``rwkv7_block_step``.

The other projections are framework matmuls in both cases. Every token is synchronized, as in
generation.

Examples::

    python benchmarks/bench_block_decode.py --framework mlx --layers 4 --dtype bf16
    python benchmarks/bench_block_decode.py --framework torch --layers 12 --dtype fp32
    python benchmarks/bench_block_decode.py --arch gated_deltanet --d-model 2048 \\
        --heads 32 --key-heads 16 --head-dim 128 --d-state 128
    python benchmarks/bench_block_decode.py --arch mamba1 --d-model 1024 --d-state 16
    python benchmarks/bench_block_decode.py --arch rwkv7 --d-model 768 --head-dim 64
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from metal_ssm import ops
from metal_ssm.reference.pure_ops import RWKV7_W_SCALE


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument(
        "--arch", choices=("mamba1", "mamba2", "gated_deltanet", "rwkv7"), default="mamba2"
    )
    p.add_argument("--framework", choices=("mlx", "torch"), default="mlx")
    p.add_argument("--dtype", choices=("fp32", "fp16", "bf16"), default="fp32")
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--d-model", type=int, default=1024)
    p.add_argument("--heads", type=int, default=32, help="value heads for gated_deltanet")
    p.add_argument("--key-heads", type=int, default=None, help="gated_deltanet; default: heads")
    p.add_argument("--head-dim", type=int, default=64, help="V for gated_deltanet, K = V for rwkv7")
    p.add_argument("--d-state", type=int, default=None, help="K for gated_deltanet; default: 64")
    p.add_argument("--conv-width", type=int, default=4)
    p.add_argument("--norm-group", type=int, default=None, help="default: all of d_inner")
    p.add_argument("--tokens", type=int, default=200)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--reps", type=int, default=3)
    args = p.parse_args(argv)

    batch, nheads, head_dim, d_state = args.batch, args.heads, args.head_dim, args.d_state or 64
    deltanet = args.arch == "gated_deltanet"
    rwkv = args.arch == "rwkv7"
    mamba1 = args.arch == "mamba1"
    if mamba1:
        nheads, head_dim, d_state = 1, 2 * args.d_model, args.d_state or 16
    if rwkv:
        if args.d_model % head_dim:
            p.error("--arch rwkv7 needs --d-model divisible by --head-dim")
        nheads, d_state = args.d_model // head_dim, head_dim
    key_heads = (args.key_heads or nheads) if deltanet else 1
    d_inner = nheads * head_dim
    key_dim = key_heads * d_state
    conv_ch = 2 * key_dim + d_inner if deltanet else d_inner + 2 * d_state
    d_proj = d_inner + conv_ch + nheads
    rank = max(args.d_model // 16, 1)
    if mamba1:
        conv_ch, d_proj = d_inner, 2 * d_inner
    group = args.norm_group

    arr: Callable[[np.ndarray], Any]
    f32: Callable[[Any], Any]
    sigmoid: Callable[[Any], Any]
    tanh: Callable[[Any], Any]
    exp: Callable[[Any], Any]
    l2norm: Callable[[Any], Any]
    rowsum: Callable[[Any], Any]
    groupnorm: Callable[[Any, Any, Any, float], Any]
    zeros_f32: Callable[[tuple[int, ...]], Any]
    softplus: Callable[[Any], Any]
    zeros: Callable[[tuple[int, ...]], Any]
    sync: Callable[[Any, Any], None]
    rms: Callable[[Any], Any]
    npy: Callable[[Any], np.ndarray]
    if args.framework == "mlx":
        import mlx.core as mx

        mdt = {"fp32": mx.float32, "fp16": mx.float16, "bf16": mx.bfloat16}[args.dtype]

        def arr(a: np.ndarray) -> Any:
            return mx.array(a).astype(mdt)

        def zeros(shape: tuple[int, ...]) -> Any:
            return mx.zeros(shape, dtype=mdt)

        def sync(h: Any, st: Any) -> None:
            mx.eval(h, st)

        def rms(h: Any) -> Any:
            return h * mx.rsqrt(mx.mean(h * h, axis=-1, keepdims=True) + 1e-5)

        def npy(t: Any) -> np.ndarray:
            return np.array(t.astype(mx.float32))

        def f32(t: Any) -> Any:
            return t.astype(mx.float32)

        def softplus(t: Any) -> Any:
            return mx.logaddexp(t, mx.zeros_like(t))

        def zeros_f32(shape: tuple[int, ...]) -> Any:
            return mx.zeros(shape, dtype=mx.float32)

        def l2norm(t: Any) -> Any:
            return t / mx.maximum(mx.sqrt(mx.sum(t * t, axis=-1, keepdims=True)), 1e-12)

        def rowsum(t: Any) -> Any:
            return mx.sum(t, axis=-1, keepdims=True)

        def groupnorm(y: Any, weight: Any, bias: Any, eps: float) -> Any:
            # y: (B, H, V), one group per head, as nn.GroupNorm(H, H * V).
            d = y - mx.mean(y, axis=-1, keepdims=True)
            d = d * mx.rsqrt(mx.mean(d * d, axis=-1, keepdims=True) + eps)
            return d.reshape(y.shape[0], -1) * weight + bias

        sigmoid = mx.sigmoid
        tanh = mx.tanh
        exp = mx.exp
    else:
        import torch

        tdt = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[args.dtype]
        torch.set_grad_enabled(False)

        def arr(a: np.ndarray) -> Any:
            return torch.tensor(a, device="mps").to(tdt)

        def zeros(shape: tuple[int, ...]) -> Any:
            return torch.zeros(shape, dtype=tdt, device="mps")

        def sync(h: Any, st: Any) -> None:
            torch.mps.synchronize()

        def rms(h: Any) -> Any:
            return h * torch.rsqrt((h * h).mean(dim=-1, keepdim=True) + 1e-5)

        def npy(t: Any) -> np.ndarray:
            return t.float().cpu().numpy()

        def f32(t: Any) -> Any:
            return t.float()

        def zeros_f32(shape: tuple[int, ...]) -> Any:
            return torch.zeros(shape, dtype=torch.float32, device="mps")

        def l2norm(t: Any) -> Any:
            return torch.nn.functional.normalize(t, dim=-1, p=2.0)

        def rowsum(t: Any) -> Any:
            return t.sum(-1, keepdim=True)

        def groupnorm(y: Any, weight: Any, bias: Any, eps: float) -> Any:
            return torch.nn.functional.group_norm(
                y.reshape(y.shape[0], -1), y.shape[1], weight, bias, eps
            )

        sigmoid = torch.sigmoid
        tanh = torch.tanh
        exp = torch.exp
        softplus = torch.nn.functional.softplus

    rng = np.random.default_rng(0)

    def rand(shape: tuple[int, ...], scale: float) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    weights = [
        {
            "in_proj": arr(
                rand((d_proj + (nheads if deltanet else 0), args.d_model), args.d_model**-0.5)
            ),
            "conv_w": arr(rand((conv_ch, args.conv_width), 0.4)),
            "conv_b": arr(rand((conv_ch,), 0.1)),
            "A": arr(-np.exp(rand((nheads,), 0.5))),
            "D": arr(1.0 + rand((nheads,), 0.1)),
            "dt_bias": arr(rand((nheads,), 1.0) - 2.0),
            "norm_w": arr(1.0 + rand((d_inner,), 0.1)),
            "out_proj": arr(rand((args.d_model, d_inner), 0.5 * d_inner**-0.5)),
        }
        for _ in range(0 if rwkv else args.layers)
    ]
    inputs = [arr(rand((batch, args.d_model), 1.0)) for _ in range(16)]

    def step_three_ops(h: Any, states: list[tuple[Any, Any]]) -> tuple[Any, list[tuple[Any, Any]]]:
        new = []
        for w, (conv_state, ssm_state) in zip(weights, states, strict=True):
            zx = rms(h) @ w["in_proj"].T
            xbc, conv_state = ops.causal_conv1d_update(
                zx[:, d_inner : d_inner + conv_ch], conv_state, w["conv_w"], w["conv_b"]
            )
            y, ssm_state = ops.mamba2_step(
                xbc[:, :d_inner].reshape(batch, nheads, head_dim),
                zx[:, d_inner + conv_ch :],
                w["A"],
                xbc[:, d_inner : d_inner + d_state].reshape(batch, 1, d_state),
                xbc[:, d_inner + d_state :].reshape(batch, 1, d_state),
                ssm_state,
                w["D"],
                dt_bias=w["dt_bias"],
                dt_softplus=True,
            )
            y = ops.rmsnorm_gated(
                y.reshape(batch, d_inner),
                zx[:, :d_inner],
                w["norm_w"],
                group_size=group,
                norm_before_gate=False,
            )
            h = h + y @ w["out_proj"].T
            new.append((conv_state, ssm_state))
        return h, new

    def step_fused(h: Any, states: list[tuple[Any, Any]]) -> tuple[Any, list[tuple[Any, Any]]]:
        new = []
        for w, (conv_state, ssm_state) in zip(weights, states, strict=True):
            zx = rms(h) @ w["in_proj"].T
            y, conv_state, ssm_state = ops.mamba2_block_step(
                zx,
                conv_state,
                ssm_state,
                w["conv_w"],
                w["conv_b"],
                w["A"],
                w["D"],
                dt_bias=w["dt_bias"],
                norm_weight=w["norm_w"],
                norm_group_size=group,
            )
            h = h + y @ w["out_proj"].T
            new.append((conv_state, ssm_state))
        return h, new

    # Mamba-1 layers: in_proj rows are [x | z], x_proj rows are [dt | B | C].
    m1_weights = [
        {
            "x_proj": arr(rand((rank + 2 * d_state, d_inner), d_inner**-0.5)),
            "dt_proj": arr(rand((d_inner, rank), rank**-0.5)),
            "A_log": arr(
                np.log(np.arange(1, d_state + 1, dtype=np.float32)) + rand((d_inner, 1), 0.1)
            ),
            "D": arr(1.0 + rand((d_inner,), 0.1)),
            "dt_bias": arr(rand((d_inner,), 1.0) - 4.0),
        }
        for _ in range(args.layers if mamba1 else 0)
    ]

    def m1_separate(h: Any, states: list[tuple[Any, Any]]) -> tuple[Any, list[tuple[Any, Any]]]:
        new = []
        for w, mw, (conv_state, state) in zip(weights, m1_weights, states, strict=True):
            xz = rms(h) @ w["in_proj"].T
            x, conv_state = ops.causal_conv1d_update(
                xz[:, :d_inner], conv_state, w["conv_w"], w["conv_b"]
            )
            params = x @ mw["x_proj"].T
            y, state = ops.selective_scan_step(
                x,
                params[:, :rank] @ mw["dt_proj"].T,
                -exp(f32(mw["A_log"])),
                params[:, rank : rank + d_state],
                params[:, rank + d_state :],
                state,
                mw["D"],
                xz[:, d_inner:],
                dt_bias=mw["dt_bias"],
                dt_softplus=True,
            )
            h = h + y @ w["out_proj"].T
            new.append((conv_state, state))
        return h, new

    def m1_fused(h: Any, states: list[tuple[Any, Any]]) -> tuple[Any, list[tuple[Any, Any]]]:
        new = []
        for w, mw, (conv_state, state) in zip(weights, m1_weights, states, strict=True):
            y, conv_state, state = ops.mamba1_block_step(
                rms(h) @ w["in_proj"].T,
                conv_state,
                state,
                w["conv_w"],
                w["conv_b"],
                mw["x_proj"],
                mw["dt_proj"],
                mw["A_log"],
                mw["D"],
                dt_bias=mw["dt_bias"],
            )
            h = h + y @ w["out_proj"].T
            new.append((conv_state, state))
        return h, new

    # Gated DeltaNet layers: in_proj rows are [gate | q | k | v | a | b].
    dn_weights = [
        {
            "norm_w": arr(1.0 + rand((head_dim,), 0.1)),
            "A": arr(-np.exp(rand((nheads,), 0.5))),
            "dt_bias": arr(rand((nheads,), 1.0)),
        }
        for _ in range(args.layers if deltanet else 0)
    ]

    def dn_three_ops(h: Any, states: list[tuple[Any, Any]]) -> tuple[Any, list[tuple[Any, Any]]]:
        new = []
        for w, dw, (conv_state, state) in zip(weights, dn_weights, states, strict=True):
            proj = rms(h) @ w["in_proj"].T
            gate = proj[:, :d_inner]
            qkv, conv_state = ops.causal_conv1d_update(
                proj[:, d_inner : d_inner + conv_ch], conv_state, w["conv_w"], w["conv_b"]
            )
            a = proj[:, d_inner + conv_ch : d_inner + conv_ch + nheads]
            b = proj[:, d_inner + conv_ch + nheads :]
            y, state = ops.gated_deltanet_step(
                qkv[:, :key_dim].reshape(batch, key_heads, d_state),
                qkv[:, key_dim : 2 * key_dim].reshape(batch, key_heads, d_state),
                qkv[:, 2 * key_dim :].reshape(batch, nheads, head_dim),
                f32(dw["A"]) * softplus(f32(a) + f32(dw["dt_bias"])),
                sigmoid(b),
                state,
                use_qk_l2norm_in_kernel=True,
            )
            y = ops.rmsnorm_gated(
                y.reshape(batch * nheads, head_dim),
                gate.reshape(batch * nheads, head_dim),
                dw["norm_w"],
                norm_before_gate=True,
            )
            h = h + y.reshape(batch, d_inner) @ w["out_proj"].T
            new.append((conv_state, state))
        return h, new

    def dn_fused(h: Any, states: list[tuple[Any, Any]]) -> tuple[Any, list[tuple[Any, Any]]]:
        new = []
        for w, dw, (conv_state, state) in zip(weights, dn_weights, states, strict=True):
            proj = rms(h) @ w["in_proj"].T
            y, conv_state, state = ops.gated_deltanet_block_step(
                proj[:, d_inner : d_inner + conv_ch],
                proj[:, d_inner + conv_ch : d_inner + conv_ch + nheads],
                proj[:, d_inner + conv_ch + nheads :],
                conv_state,
                state,
                w["conv_w"],
                w["conv_b"],
                proj[:, :d_inner],
                A=dw["A"],
                dt_bias=dw["dt_bias"],
                norm_weight=dw["norm_w"],
            )
            h = h + y @ w["out_proj"].T
            new.append((conv_state, state))
        return h, new

    # RWKV-7 time mixing, as metal_ssm.models.rwkv7.RWKV7Attention with its default LoRA
    # ranks. The layer state is (previous input for the token shift, fp32 recurrent state).
    d_model = args.d_model
    root, factor = d_model**0.5, head_dim / 64
    rank_w = max(32, int(round(2.5 * root * factor / 32) * 32))
    rank_g = max(32, int(round(5 * root / 32) * 32))
    rank_v = max(32, int(round(1.7 * root * factor / 32) * 32))
    rk_eps = head_dim * 1e-5

    def lora(rank: int, bias: bool) -> dict[str, Any]:
        return {
            "down": arr(rand((rank, d_model), d_model**-0.5)),
            "up": arr(rand((d_model, rank), rank**-0.5)),
            "bias": arr(rand((d_model,), 0.5)) if bias else None,
        }

    rk_weights = [
        {
            "mix": [arr(rng.uniform(0.0, 1.0, (d_model,)).astype(np.float32)) for _ in range(6)],
            "r_proj": arr(rand((d_model, d_model), d_model**-0.5)),
            "k_proj": arr(rand((d_model, d_model), d_model**-0.5)),
            "v_proj": arr(rand((d_model, d_model), d_model**-0.5)),
            "o_proj": arr(rand((d_model, d_model), 0.5 * d_model**-0.5)),
            "w_lora": lora(rank_w, True),
            "a_lora": lora(rank_w, True),
            "v_lora": lora(rank_v, True),
            "g_lora": lora(rank_g, False),
            "k_k": arr(0.71 + rand((d_model,), 0.05)),
            "k_a": arr(1.02 + rand((d_model,), 0.05)),
            "r_k": arr(-0.04 + rand((nheads, head_dim), 0.02)),
            "norm_w": arr(1.0 + rand((d_model,), 0.1)),
            "norm_b": arr(rand((d_model,), 0.1)),
        }
        for _ in range(args.layers if rwkv else 0)
    ]

    def run_lora(x: Any, lw: dict[str, Any], act: Callable[[Any], Any] | None) -> Any:
        low = x @ lw["down"].T
        out = (low if act is None else act(low)) @ lw["up"].T
        return out if lw["bias"] is None else out + lw["bias"]

    def rk_projections(h: Any, w: dict[str, Any], prev: Any, first: bool) -> tuple[Any, ...]:
        x = rms(h)
        delta = prev - x
        xr, xw, xk, xv, xa, xg = (x + delta * m for m in w["mix"])
        return (
            x,
            xr @ w["r_proj"].T,
            run_lora(xw, w["w_lora"], tanh),
            xk @ w["k_proj"].T,
            xv @ w["v_proj"].T,
            run_lora(xa, w["a_lora"], None),
            run_lora(xg, w["g_lora"], sigmoid),
            None if first else run_lora(xv, w["v_lora"], None),
        )

    def rk_separate(h: Any, states: list[tuple[Any, Any]]) -> tuple[Any, list[tuple[Any, Any]]]:
        new = []
        v_first = None
        for i, (w, (prev, state)) in enumerate(zip(rk_weights, states, strict=True)):
            x, r, w_raw, k, v, a_raw, g, v_gate = rk_projections(h, w, prev, i == 0)
            decay = RWKV7_W_SCALE * sigmoid(w_raw)
            if v_gate is None:
                v_first = v
            else:
                v = v + (v_first - v) * sigmoid(v_gate)
            a = sigmoid(a_raw)
            kk = l2norm((k * w["k_k"]).reshape(batch, nheads, head_dim))
            k = k + k * (a - 1) * w["k_a"]
            r4, w4, k4, a4 = (t.reshape(batch, 1, nheads, head_dim) for t in (r, decay, k, a))
            kk4 = kk.reshape(batch, 1, nheads, head_dim)
            v4 = v.reshape(batch, 1, nheads, head_dim)
            y, state = ops.rwkv7(
                r4, w4, k4, v4, -kk4, kk4 * a4,
                scale=1.0, initial_state=state, return_final_state=True,
            )  # fmt: skip
            o = groupnorm(y.reshape(batch, nheads, head_dim), w["norm_w"], w["norm_b"], rk_eps)
            corr = (rowsum(r4 * k4 * w["r_k"]) * v4).reshape(batch, d_model)
            h = h + ((o + corr) * g) @ w["o_proj"].T
            new.append((x, state))
        return h, new

    def rk_fused(h: Any, states: list[tuple[Any, Any]]) -> tuple[Any, list[tuple[Any, Any]]]:
        new = []
        v_first = None
        for i, (w, (prev, state)) in enumerate(zip(rk_weights, states, strict=True)):
            x, r, w_raw, k, v, a_raw, g, v_gate = rk_projections(h, w, prev, i == 0)
            if v_gate is None:
                v_first = v
            y, state = ops.rwkv7_block_step(
                r, w_raw, k, v, a_raw, state, w["k_k"], w["k_a"], w["r_k"], g,
                v_first=None if v_gate is None else v_first,
                v_gate=v_gate,
                norm_weight=w["norm_w"],
                norm_bias=w["norm_b"],
                norm_eps=rk_eps,
            )  # fmt: skip
            h = h + y @ w["o_proj"].T
            new.append((x, state))
        return h, new

    state_shape = (
        (batch, nheads, d_state, head_dim) if deltanet else (batch, nheads, head_dim, d_state)
    )

    def init_states() -> list[tuple[Any, Any]]:
        if rwkv:
            return [
                (zeros((batch, d_model)), zeros_f32((batch, nheads, head_dim, head_dim)))
                for _ in range(args.layers)
            ]
        if mamba1:
            return [
                (
                    zeros((batch, d_inner, args.conv_width - 1)),
                    zeros_f32((batch, d_inner, d_state)),
                )
                for _ in range(args.layers)
            ]
        return [
            (zeros((batch, conv_ch, args.conv_width - 1)), zeros(state_shape))
            for _ in range(args.layers)
        ]

    def run(fn: Callable[..., Any]) -> tuple[np.ndarray, np.ndarray]:
        states = init_states()
        times, last = [], None
        for t in range(args.tokens):
            t0 = time.perf_counter()
            h, states = fn(inputs[t % len(inputs)], states)
            sync(h, states)
            times.append(time.perf_counter() - t0)
            last = h
        return np.array(times[args.warmup :]) * 1e6, npy(last)

    base = "separate" if rwkv or mamba1 else "three ops"
    base_fn, fused_fn = step_three_ops, step_fused
    if deltanet:
        base_fn, fused_fn = dn_three_ops, dn_fused
    elif rwkv:
        base_fn, fused_fn = rk_separate, rk_fused
    elif mamba1:
        base_fn, fused_fn = m1_separate, m1_fused
    results: dict[str, list[np.ndarray]] = {base: [], "fused": []}
    outputs: dict[str, np.ndarray] = {}
    for _ in range(args.reps):
        for name, fn in ((base, base_fn), ("fused", fused_fn)):
            times, outputs[name] = run(fn)
            results[name].append(times)

    sep, fused = np.concatenate(results[base]), np.concatenate(results["fused"])
    diff = np.abs(outputs[base] - outputs["fused"]).max()
    diff /= np.abs(outputs[base]).max()
    print(
        f"{args.arch} {args.framework} {args.dtype}, {args.layers} layers, batch {batch}, "
        f"d_inner {d_inner}, d_state {d_state}: per token, microseconds"
    )
    for name, t in ((base, sep), ("fused", fused)):
        print(f"  {name:9s} min {t.min():7.0f}  median {np.median(t):7.0f}")
    print(
        f"  speedup   min {sep.min() / fused.min():.2f}x  "
        f"median {np.median(sep) / np.median(fused):.2f}x"
    )
    print(f"  relative difference after {args.tokens} tokens: {diff:.1e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
