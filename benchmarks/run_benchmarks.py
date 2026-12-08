"""Performance, unified-memory, and release-gate benchmark CLI for ``metal_ssm``."""

from __future__ import annotations

import argparse
import importlib
import json
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import metal_ssm
from metal_ssm import override_config
from metal_ssm.device import has_live_metal_device

DEFAULT_SEQ_LENGTHS: tuple[int, ...] = (1024, 4096, 8192, 32768)
STAGE3_QUANT_DECODE_THRESHOLD = 1.15


@dataclass(frozen=True)
class BenchmarkRow:
    """Measured latency, throughput, memory, and parity metrics for one configuration."""

    framework: str
    op_name: str
    seq_len: int
    dtype: str
    tier: str
    prefill_ms_fused: float
    prefill_ms_fallback: float
    prefill_speedup: float
    fwd_bwd_ms_fused: float
    fwd_bwd_ms_fallback: float
    fwd_bwd_speedup: float
    decode_toks_per_sec: float
    peak_mem_mb_fused: float
    peak_mem_mb_fallback: float
    mem_reduction_fraction: float
    cosine_similarity_vs_fp32: float


@dataclass(frozen=True)
class Stage3QuantDecodeReport:
    """Non-failing Stage 3 report evaluating ``L = 1`` quantized decode fusion."""

    framework: str
    tier: str
    native_quant_gemv_plus_step_ms: float
    fused_quant_decode_step_ms: float
    speedup: float
    threshold: float
    exceeds_threshold: bool
    recommended_default_enabled: bool


def _is_available(framework: str) -> bool:
    if not has_live_metal_device():
        return False
    if framework == "mlx":
        try:
            mx = importlib.import_module("mlx.core")
            return bool(mx.metal.is_available())
        except (ImportError, AttributeError, RuntimeError, OSError):
            return False
    if framework == "torch":
        try:
            torch_mod = importlib.import_module("torch")
            return bool(torch_mod.backends.mps.is_available())
        except (ImportError, AttributeError, RuntimeError, OSError):
            return False
    return False


def _torch_cosine_sim(a: Any, b: Any) -> float:
    torch_mod = importlib.import_module("torch")
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    denom = float(torch_mod.linalg.norm(af).item() * torch_mod.linalg.norm(bf).item())
    if denom <= 1e-30:
        return 1.0
    return float(torch_mod.dot(af, bf).item() / denom)


def _mlx_cosine_sim(a: Any, b: Any) -> float:
    mx = importlib.import_module("mlx.core")
    af = mx.reshape(a.astype(mx.float32), (-1,))
    bf = mx.reshape(b.astype(mx.float32), (-1,))
    dot = mx.sum(af * bf)
    na = mx.sqrt(mx.sum(af * af))
    nb = mx.sqrt(mx.sum(bf * bf))
    mx.eval(dot, na, nb)
    denom = float(na.item()) * float(nb.item())
    if denom <= 1e-30:
        return 1.0
    return float(dot.item()) / denom


def _bench_torch_mamba2(
    seq_len: int,
    *,
    dtype_name: str,
    warmup_iters: int,
    bench_iters: int,
) -> BenchmarkRow:
    torch_mod = importlib.import_module("torch")
    ops = importlib.import_module("metal_ssm.ops")
    dt_map = {
        "fp16": torch_mod.float16,
        "bf16": torch_mod.bfloat16,
        "fp32": torch_mod.float32,
    }
    t_dtype = dt_map[dtype_name]
    info = metal_ssm.get_device_info()

    batch, nheads, ngroups, head_dim, d_state = 1, 16, 4, 64, 64
    torch_mod.manual_seed(42)
    x_base = torch_mod.randn((batch, seq_len, nheads, head_dim), device="mps", dtype=t_dtype)
    dt_base = torch_mod.rand((batch, seq_len, nheads), device="mps", dtype=t_dtype) * 0.05
    a_base = -torch_mod.ones((nheads,), device="mps", dtype=torch_mod.float32)
    b_base = torch_mod.randn((batch, seq_len, ngroups, d_state), device="mps", dtype=t_dtype) * 0.1
    c_base = torch_mod.randn((batch, seq_len, ngroups, d_state), device="mps", dtype=t_dtype) * 0.1
    d_base = torch_mod.ones((nheads,), device="mps", dtype=t_dtype)

    # Numerical cosine similarity vs fp32 reference
    with torch_mod.no_grad():
        y_fused = ops.mamba2_ssd(x_base, dt_base, a_base, b_base, c_base, D=d_base)
        with override_config(disabled_ops=frozenset({"all"})):
            y_ref32 = ops.mamba2_ssd(
                x_base.float(),
                dt_base.float(),
                a_base.float(),
                b_base.float(),
                c_base.float(),
                D=d_base.float(),
            )
        torch_mod.mps.synchronize()
        cos_sim = _torch_cosine_sim(y_fused, y_ref32)

    def _time_prefill(disable_all: bool) -> float:
        disabled = frozenset({"all"}) if disable_all else frozenset()
        with override_config(disabled_ops=disabled), torch_mod.no_grad():
            for _ in range(warmup_iters):
                _ = ops.mamba2_ssd(x_base, dt_base, a_base, b_base, c_base, D=d_base)
            torch_mod.mps.synchronize()
            samples: list[float] = []
            for _ in range(bench_iters):
                t0 = time.perf_counter()
                _ = ops.mamba2_ssd(x_base, dt_base, a_base, b_base, c_base, D=d_base)
                torch_mod.mps.synchronize()
                samples.append((time.perf_counter() - t0) * 1000.0)
            return statistics.median(samples)

    def _time_fwd_bwd_and_mem(disable_all: bool) -> tuple[float, float]:
        disabled = frozenset({"all"}) if disable_all else frozenset()
        with override_config(disabled_ops=disabled):
            for _ in range(warmup_iters):
                x = x_base.detach().clone().requires_grad_(True)
                dt = dt_base.detach().clone().requires_grad_(True)
                b = b_base.detach().clone().requires_grad_(True)
                c = c_base.detach().clone().requires_grad_(True)
                out = ops.mamba2_ssd(x, dt, a_base, b, c, D=d_base)
                out.sum().backward()
                del x, dt, b, c, out
            torch_mod.mps.synchronize()
            torch_mod.mps.empty_cache()

            samples: list[float] = []
            peak_delta_bytes = 0.0
            for _ in range(bench_iters):
                x = x_base.detach().clone().requires_grad_(True)
                dt = dt_base.detach().clone().requires_grad_(True)
                b = b_base.detach().clone().requires_grad_(True)
                c = c_base.detach().clone().requires_grad_(True)
                in_mem = float(torch_mod.mps.current_allocated_memory())
                t0 = time.perf_counter()
                out = ops.mamba2_ssd(x, dt, a_base, b, c, D=d_base)
                mid_mem = float(torch_mod.mps.current_allocated_memory())
                out.sum().backward()
                torch_mod.mps.synchronize()
                samples.append((time.perf_counter() - t0) * 1000.0)
                end_mem = float(torch_mod.mps.current_allocated_memory())
                peak_delta_bytes = max(
                    peak_delta_bytes,
                    max(0.0, mid_mem - in_mem),
                    max(0.0, end_mem - in_mem),
                )
                del x, dt, b, c, out
            return statistics.median(samples), peak_delta_bytes / (1024.0 * 1024.0)

    prefill_fused = _time_prefill(False)
    prefill_fb = _time_prefill(True)
    fwdbwd_fused, mem_fused = _time_fwd_bwd_and_mem(False)
    fwdbwd_fb, mem_fb = _time_fwd_bwd_and_mem(True)

    # Single-token decode throughput
    with torch_mod.no_grad():
        st = torch_mod.zeros((batch, nheads, head_dim, d_state), device="mps", dtype=t_dtype)
        x_step = x_base[:, 0]
        dt_step = dt_base[:, 0]
        b_step = b_base[:, 0]
        c_step = c_base[:, 0]
        for _ in range(warmup_iters):
            _, st = ops.mamba2_step(x_step, dt_step, a_base, b_step, c_step, st, D=d_base)
        torch_mod.mps.synchronize()
        steps = max(16, bench_iters * 8)
        t0 = time.perf_counter()
        for _ in range(steps):
            _, st = ops.mamba2_step(x_step, dt_step, a_base, b_step, c_step, st, D=d_base)
        torch_mod.mps.synchronize()
        elapsed_s = max(1e-9, time.perf_counter() - t0)
        decode_tps = (steps * batch) / elapsed_s

    mem_reduction = ((mem_fb - mem_fused) / mem_fb) if mem_fb > 0.0 else 0.0
    return BenchmarkRow(
        framework="torch",
        op_name="mamba2_ssd",
        seq_len=seq_len,
        dtype=dtype_name,
        tier=info.effective_tier,
        prefill_ms_fused=prefill_fused,
        prefill_ms_fallback=prefill_fb,
        prefill_speedup=prefill_fb / max(1e-9, prefill_fused),
        fwd_bwd_ms_fused=fwdbwd_fused,
        fwd_bwd_ms_fallback=fwdbwd_fb,
        fwd_bwd_speedup=fwdbwd_fb / max(1e-9, fwdbwd_fused),
        decode_toks_per_sec=decode_tps,
        peak_mem_mb_fused=mem_fused,
        peak_mem_mb_fallback=mem_fb,
        mem_reduction_fraction=mem_reduction,
        cosine_similarity_vs_fp32=cos_sim,
    )


def _bench_mlx_mamba2(
    seq_len: int,
    *,
    dtype_name: str,
    warmup_iters: int,
    bench_iters: int,
) -> BenchmarkRow:
    mx = importlib.import_module("mlx.core")
    ops = importlib.import_module("metal_ssm.ops")
    dt_map = {
        "fp16": mx.float16,
        "bf16": mx.bfloat16,
        "fp32": mx.float32,
    }
    m_dtype = dt_map[dtype_name]
    info = metal_ssm.get_device_info()

    batch, nheads, ngroups, head_dim, d_state = 1, 16, 4, 64, 64
    mx.random.seed(42)
    x_base = mx.random.normal((batch, seq_len, nheads, head_dim)).astype(m_dtype)
    dt_base = (mx.random.uniform(shape=(batch, seq_len, nheads)) * 0.05).astype(m_dtype)
    a_base = -mx.ones((nheads,), dtype=mx.float32)
    b_base = (mx.random.normal((batch, seq_len, ngroups, d_state)) * 0.1).astype(m_dtype)
    c_base = (mx.random.normal((batch, seq_len, ngroups, d_state)) * 0.1).astype(m_dtype)
    d_base = mx.ones((nheads,), dtype=m_dtype)
    mx.eval(x_base, dt_base, a_base, b_base, c_base, d_base)

    y_fused = ops.mamba2_ssd(x_base, dt_base, a_base, b_base, c_base, D=d_base)
    with override_config(disabled_ops=frozenset({"all"})):
        y_ref32 = ops.mamba2_ssd(
            x_base.astype(mx.float32),
            dt_base.astype(mx.float32),
            a_base,
            b_base.astype(mx.float32),
            c_base.astype(mx.float32),
            D=d_base.astype(mx.float32),
        )
    mx.eval(y_fused, y_ref32)
    cos_sim = _mlx_cosine_sim(y_fused, y_ref32)

    def _time_prefill(disable_all: bool) -> float:
        disabled = frozenset({"all"}) if disable_all else frozenset()
        with override_config(disabled_ops=disabled):
            for _ in range(warmup_iters):
                out = ops.mamba2_ssd(x_base, dt_base, a_base, b_base, c_base, D=d_base)
                mx.eval(out)
            samples: list[float] = []
            for _ in range(bench_iters):
                t0 = time.perf_counter()
                out = ops.mamba2_ssd(x_base, dt_base, a_base, b_base, c_base, D=d_base)
                mx.eval(out)
                samples.append((time.perf_counter() - t0) * 1000.0)
            return statistics.median(samples)

    def _time_fwd_bwd_and_mem(disable_all: bool) -> tuple[float, float]:
        disabled = frozenset({"all"}) if disable_all else frozenset()
        with override_config(disabled_ops=disabled):

            def _loss_fn(x: Any, dt: Any, b: Any, c: Any) -> Any:
                return mx.sum(ops.mamba2_ssd(x, dt, a_base, b, c, D=d_base))

            vg = mx.value_and_grad(_loss_fn, argnums=(0, 1, 2, 3))
            for _ in range(warmup_iters):
                loss, grads = vg(x_base, dt_base, b_base, c_base)
                mx.eval(loss, grads)

            if hasattr(mx, "reset_peak_memory"):
                mx.reset_peak_memory()
            elif hasattr(mx.metal, "reset_peak_memory"):
                mx.metal.reset_peak_memory()

            samples: list[float] = []
            for _ in range(bench_iters):
                t0 = time.perf_counter()
                loss, grads = vg(x_base, dt_base, b_base, c_base)
                mx.eval(loss, grads)
                samples.append((time.perf_counter() - t0) * 1000.0)

            peak_bytes = float(
                mx.get_peak_memory()
                if hasattr(mx, "get_peak_memory")
                else mx.metal.get_peak_memory()
            )
            return statistics.median(samples), peak_bytes / (1024.0 * 1024.0)

    prefill_fused = _time_prefill(False)
    prefill_fb = _time_prefill(True)
    fwdbwd_fused, mem_fused = _time_fwd_bwd_and_mem(False)
    fwdbwd_fb, mem_fb = _time_fwd_bwd_and_mem(True)

    st = mx.zeros((batch, nheads, head_dim, d_state), dtype=m_dtype)
    x_step = x_base[:, 0]
    dt_step = dt_base[:, 0]
    b_step = b_base[:, 0]
    c_step = c_base[:, 0]
    mx.eval(st, x_step, dt_step, b_step, c_step)
    for _ in range(warmup_iters):
        out_s, st = ops.mamba2_step(x_step, dt_step, a_base, b_step, c_step, st, D=d_base)
        mx.eval(out_s, st)
    steps = max(16, bench_iters * 8)
    t0 = time.perf_counter()
    for _ in range(steps):
        out_s, st = ops.mamba2_step(x_step, dt_step, a_base, b_step, c_step, st, D=d_base)
        mx.eval(out_s, st)
    decode_tps = (steps * batch) / max(1e-9, time.perf_counter() - t0)

    mem_reduction = ((mem_fb - mem_fused) / mem_fb) if mem_fb > 0.0 else 0.0
    return BenchmarkRow(
        framework="mlx",
        op_name="mamba2_ssd",
        seq_len=seq_len,
        dtype=dtype_name,
        tier=info.effective_tier,
        prefill_ms_fused=prefill_fused,
        prefill_ms_fallback=prefill_fb,
        prefill_speedup=prefill_fb / max(1e-9, prefill_fused),
        fwd_bwd_ms_fused=fwdbwd_fused,
        fwd_bwd_ms_fallback=fwdbwd_fb,
        fwd_bwd_speedup=fwdbwd_fb / max(1e-9, fwdbwd_fused),
        decode_toks_per_sec=decode_tps,
        peak_mem_mb_fused=mem_fused,
        peak_mem_mb_fallback=mem_fb,
        mem_reduction_fraction=mem_reduction,
        cosine_similarity_vs_fp32=cos_sim,
    )


def evaluate_stage3_quantized_decode_gate(
    *,
    warmup_iters: int = 5,
    bench_iters: int = 20,
) -> list[Stage3QuantDecodeReport]:
    """Evaluate the Stage 3 ``> 1.15x`` ``L = 1`` quantized decode threshold (non-failing)."""
    reports: list[Stage3QuantDecodeReport] = []
    info = metal_ssm.get_device_info()

    if _is_available("mlx"):
        mx = importlib.import_module("mlx.core")
        ops = importlib.import_module("metal_ssm.ops")
        d_model, d_proj = 1024, 2192
        w_f16 = mx.random.normal((d_proj, d_model)).astype(mx.float16) * 0.02
        wq, scales, biases = mx.quantize(w_f16, group_size=64, bits=4)
        x_in = mx.random.normal((1, d_model)).astype(mx.float16)
        st = mx.zeros((1, 16, 64, 64), dtype=mx.float16)
        a = -mx.ones((16,), dtype=mx.float32)
        d = mx.ones((16,), dtype=mx.float16)
        mx.eval(wq, scales, biases, x_in, st, a, d)

        def _native_gemv_plus_step() -> Any:
            proj = mx.quantized_matmul(
                x_in, wq, scales, biases, transpose=True, group_size=64, bits=4
            )
            x_s = mx.reshape(proj[:, :1024], (1, 16, 64))
            b_s = mx.reshape(proj[:, 1024:1536], (1, 8, 64))
            c_s = mx.reshape(proj[:, 1536:2048], (1, 8, 64))
            dt_s = proj[:, 2048:2064]
            out_s, _ = ops.mamba2_step(x_s, dt_s, a, b_s, c_s, st, D=d)
            return out_s

        for _ in range(warmup_iters):
            mx.eval(_native_gemv_plus_step())
        native_samples: list[float] = []
        for _ in range(bench_iters):
            t0 = time.perf_counter()
            mx.eval(_native_gemv_plus_step())
            native_samples.append((time.perf_counter() - t0) * 1000.0)
        native_ms = statistics.median(native_samples)

        quant_step_fn = getattr(ops, "mamba2_quant_step", None)
        if quant_step_fn is not None:
            for _ in range(warmup_iters):
                mx.eval(quant_step_fn(x_in, wq, scales, biases, a, st, D=d, ngroups=8)[0])
            fused_samples: list[float] = []
            for _ in range(bench_iters):
                t0 = time.perf_counter()
                mx.eval(quant_step_fn(x_in, wq, scales, biases, a, st, D=d, ngroups=8)[0])
                fused_samples.append((time.perf_counter() - t0) * 1000.0)
            fused_ms = statistics.median(fused_samples)
        else:
            fused_ms = native_ms

        speedup = native_ms / max(1e-9, fused_ms)
        exceeds = speedup > STAGE3_QUANT_DECODE_THRESHOLD
        reports.append(
            Stage3QuantDecodeReport(
                framework="mlx",
                tier=info.effective_tier,
                native_quant_gemv_plus_step_ms=native_ms,
                fused_quant_decode_step_ms=fused_ms,
                speedup=speedup,
                threshold=STAGE3_QUANT_DECODE_THRESHOLD,
                exceeds_threshold=exceeds,
                recommended_default_enabled=exceeds,
            )
        )

    if _is_available("torch"):
        torch_mod = importlib.import_module("torch")
        ops = importlib.import_module("metal_ssm.ops")
        ref_mod = importlib.import_module("metal_ssm.reference")
        with torch_mod.no_grad():
            d_model, d_proj = 1024, 2064
            qw_t = torch_mod.randint(
                0, 256, (d_proj, d_model // 2), device="mps", dtype=torch_mod.uint8
            )
            sc_t = (
                torch_mod.randn(
                    (d_proj, d_model // 64), device="mps", dtype=torch_mod.float16
                ).abs()
                * 0.01
            )
            zp_t = (
                torch_mod.randn((d_proj, d_model // 64), device="mps", dtype=torch_mod.float16)
                * 0.01
            )
            u_t = torch_mod.randn((1, d_model), device="mps", dtype=torch_mod.float16)
            st_t = torch_mod.zeros((1, 16, 64, 64), device="mps", dtype=torch_mod.float16)
            a_t = -torch_mod.ones((16,), device="mps", dtype=torch_mod.float32)
            d_t = torch_mod.ones((16,), device="mps", dtype=torch_mod.float16)

            def _torch_deq_plus_step() -> Any:
                return ref_mod.ref_mamba2_quant_step(
                    u_t, qw_t, sc_t, zp_t, a_t, st_t, D=d_t, ngroups=8
                )[0]

            for _ in range(warmup_iters):
                _torch_deq_plus_step()
            torch_mod.mps.synchronize()
            t_native_samples: list[float] = []
            for _ in range(bench_iters):
                t0 = time.perf_counter()
                _torch_deq_plus_step()
                torch_mod.mps.synchronize()
                t_native_samples.append((time.perf_counter() - t0) * 1000.0)
            t_native_ms = statistics.median(t_native_samples)

            for _ in range(warmup_iters):
                ops.mamba2_quant_step(u_t, qw_t, sc_t, zp_t, a_t, st_t, D=d_t, ngroups=8)
            torch_mod.mps.synchronize()
            t_fused_samples: list[float] = []
            for _ in range(bench_iters):
                t0 = time.perf_counter()
                ops.mamba2_quant_step(u_t, qw_t, sc_t, zp_t, a_t, st_t, D=d_t, ngroups=8)
                torch_mod.mps.synchronize()
                t_fused_samples.append((time.perf_counter() - t0) * 1000.0)
            t_fused_ms = statistics.median(t_fused_samples)

            t_speedup = t_native_ms / max(1e-9, t_fused_ms)
            t_exceeds = t_speedup > STAGE3_QUANT_DECODE_THRESHOLD
            reports.append(
                Stage3QuantDecodeReport(
                    framework="torch",
                    tier=info.effective_tier,
                    native_quant_gemv_plus_step_ms=t_native_ms,
                    fused_quant_decode_step_ms=t_fused_ms,
                    speedup=t_speedup,
                    threshold=STAGE3_QUANT_DECODE_THRESHOLD,
                    exceeds_threshold=t_exceeds,
                    recommended_default_enabled=t_exceeds,
                )
            )

    return reports


def verify_release_gates(rows: list[BenchmarkRow]) -> list[str]:
    """Check mandatory release gates at ``L = 8192`` and across all benchmarked rows."""
    failures: list[str] = []
    for r in rows:
        if r.cosine_similarity_vs_fp32 < 0.999:
            failures.append(
                f"[{r.framework} L={r.seq_len}] "
                f"cosine_similarity={r.cosine_similarity_vs_fp32:.6f} < 0.999"
            )
        if r.seq_len == 8192 and r.framework == "torch":
            if r.fwd_bwd_speedup < 3.0:
                failures.append(
                    f"[torch L=8192] fwd+bwd speedup={r.fwd_bwd_speedup:.2f}x < 3.0x gate"
                )
            if r.mem_reduction_fraction < 0.50:
                pct = r.mem_reduction_fraction * 100.0
                failures.append(f"[torch L=8192] peak memory reduction={pct:.1f}% < 50.0% gate")
        if r.seq_len == 8192 and r.framework == "mlx" and r.fwd_bwd_speedup < 1.5:
            failures.append(f"[mlx L=8192] fwd+bwd speedup={r.fwd_bwd_speedup:.2f}x < 1.5x gate")
    return failures


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark metal_ssm prefill, decode, training step, and memory gates."
    )
    parser.add_argument(
        "--seq-lengths",
        type=int,
        nargs="+",
        default=list(DEFAULT_SEQ_LENGTHS),
        help="Sequence lengths to benchmark (default: 1024 4096 8192 32768).",
    )
    parser.add_argument(
        "--frameworks",
        choices=("auto", "mlx", "torch"),
        default="auto",
        help="Framework(s) to benchmark.",
    )
    parser.add_argument(
        "--dtype",
        choices=("bf16", "fp16", "fp32"),
        default="bf16",
        help="Activation dtype (default: bf16).",
    )
    parser.add_argument("--warmup-iters", type=int, default=3, help="Warmup iterations.")
    parser.add_argument("--bench-iters", type=int, default=5, help="Measured iterations.")
    parser.add_argument(
        "--verify-gates",
        action="store_true",
        help="Assert mandatory release gates (>=3x PyTorch MPS speedup & >=50%% memory "
        "reduction at L=8192; >=1.5x MLX speedup; cosine similarity >= 0.999) and emit "
        "a separate non-failing Stage 3 L=1 quantized decode report.",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default="",
        help="Optional output path for JSON benchmark report.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    target_fws: list[str] = []
    if args.frameworks in ("auto", "torch") and _is_available("torch"):
        target_fws.append("torch")
    if args.frameworks in ("auto", "mlx") and _is_available("mlx"):
        target_fws.append("mlx")

    if not target_fws:
        print("No GPU framework (torch MPS or MLX Metal) available in current environment.")
        return 1 if args.verify_gates else 0

    metal_ssm.warmup()

    seq_lengths = list(args.seq_lengths)
    if args.verify_gates and 8192 not in seq_lengths:
        seq_lengths.append(8192)
        seq_lengths.sort()

    rows: list[BenchmarkRow] = []
    for fw in target_fws:
        for seq_len in seq_lengths:
            row = (
                _bench_torch_mamba2(
                    seq_len,
                    dtype_name=args.dtype,
                    warmup_iters=args.warmup_iters,
                    bench_iters=args.bench_iters,
                )
                if fw == "torch"
                else _bench_mlx_mamba2(
                    seq_len,
                    dtype_name=args.dtype,
                    warmup_iters=args.warmup_iters,
                    bench_iters=args.bench_iters,
                )
            )
            rows.append(row)
            print(
                f"[{row.framework:5s} | {row.tier} | L={row.seq_len:5d} | {row.dtype}] "
                f"prefill={row.prefill_ms_fused:7.2f}ms ({row.prefill_speedup:5.2f}x) | "
                f"fwd+bwd={row.fwd_bwd_ms_fused:7.2f}ms ({row.fwd_bwd_speedup:5.2f}x) | "
                f"decode={row.decode_toks_per_sec:8.1f} tok/s | "
                f"mem_red={row.mem_reduction_fraction * 100:5.1f}% | "
                f"cos={row.cosine_similarity_vs_fp32:.6f}"
            )

    stage3_reports = evaluate_stage3_quantized_decode_gate(
        warmup_iters=args.warmup_iters,
        bench_iters=args.bench_iters,
    )
    for s3 in stage3_reports:
        status = (
            "ENABLE BY DEFAULT (> 1.15x)"
            if s3.exceeds_threshold
            else "KEEP OPT-IN (<= 1.15x; non-failing Stage 3 report)"
        )
        print(
            f"[Stage 3 Quantized L=1 Decode Report | {s3.framework} | {s3.tier}] "
            f"native={s3.native_quant_gemv_plus_step_ms:.3f}ms "
            f"fused={s3.fused_quant_decode_step_ms:.3f}ms "
            f"speedup={s3.speedup:.2f}x -> {status}"
        )

    gate_failures = verify_release_gates(rows) if args.verify_gates else []

    if args.output_json:
        payload = {
            "device": asdict(metal_ssm.get_device_info()),
            "benchmarks": [asdict(r) for r in rows],
            "stage3_quant_decode_report": [asdict(s) for s in stage3_reports],
            "gate_failures": gate_failures,
        }
        Path(args.output_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if gate_failures:
        print("RELEASE GATE FAILURES:", file=sys.stderr)
        for msg in gate_failures:
            print(f"  - {msg}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
