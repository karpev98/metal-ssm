"""Kimi Delta Attention on PyTorch MPS: Gated DeltaNet with one decay per key channel."""

from __future__ import annotations

from typing import Any

import torch
from torch.autograd.function import once_differentiable
from torch.nn import functional as F

from metal_ssm.config import RuntimeConfig, get_config
from metal_ssm.device import resolve_tier
from metal_ssm.telemetry import record_dispatch
from metal_ssm.torch_backend.dispatch import (
    _TORCH_BLOCK_STEP_PARAMS,
    _alloc_kernel_io,
    _ceil_div,
    _check_torch_finite,
    _delta_chunk_scan,
    _ensure_mps_tensor,
    _f32_to_u32_bits,
    _from_kernel_io,
    _get_torch_shader,
    _make_params_tensor,
    _needs_bf16_bitcast,
    _to_kernel_io,
    _torch_dtype_to_io_name,
)

_SHADER = "kimi_delta.metal"
_CHUNK = 64
_SCAN_MAX_K = 256  # the scan kernel keeps K / 4 values of the state in every thread


def _l2norm(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.square().sum(dim=-1, keepdim=True) + 1e-6)


def _gram_shader(entry: str, pass_kind: str, k_dim: int, tier: str) -> tuple[Any, bool]:
    return _get_torch_shader(
        "kimi_delta_attention",
        pass_kind,
        _SHADER,
        entry,
        effective_tier=tier,
        io_dtype="fp32",
        head_dim=_CHUNK,
        d_state=k_dim,
    )


class _DecayedProducts(torch.autograd.Function):
    """``(q_i, k_j)`` and ``(k_i, k_j)`` under the decay from token j to i, per chunk.

    Takes fp32 ``(N, 64, K)`` tensors and returns two ``(N, 64, 64)`` lower triangles, the
    second one without its diagonal.
    """

    @staticmethod
    def forward(
        ctx: Any, q: torch.Tensor, k: torch.Tensor, g: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q, k, g = q.contiguous(), k.contiguous(), g.contiguous()
        ctx.save_for_backward(q, k, g)
        n = int(q.shape[0])
        tier = resolve_tier("torch", get_config())[1]
        lib, _ = _gram_shader("kda_gram_fwd", "fwd", int(q.shape[2]), tier)
        qk = torch.empty((n, _CHUNK, _CHUNK), dtype=torch.float32, device=q.device)
        kk = torch.empty_like(qk)
        lib.kda_gram_fwd(q, k, g, qk, kk, threads=n * 256, group_size=256)
        return qk, kk

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, x_qk: torch.Tensor, x_kk: torch.Tensor) -> tuple[torch.Tensor, ...]:
        q, k, g = ctx.saved_tensors
        n, _, k_dim = (int(d) for d in q.shape)
        cfg = get_config()
        requested_tier, tier = resolve_tier("torch", cfg)
        lib, cache_hit = _gram_shader("kda_gram_bwd", "bwd", k_dim, tier)
        record_dispatch(
            op_name="kimi_delta_attention",
            pass_kind="bwd",
            framework="torch",
            requested_tier=requested_tier,
            executed_tier=tier,
            execution_path="metal",
            cache_hit=cache_hit,
        )
        grads = tuple(torch.empty_like(q) for _ in range(3))
        lib.kda_gram_bwd(
            q,
            k,
            g,
            x_qk.contiguous(),
            x_kk.contiguous(),
            *grads,
            threads=(_ceil_div(k_dim, 128) * 128, n, 1),
            group_size=(128, 1, 1),
        )
        return grads


def _scan_is_faster(batch: int, seq_len: int, heads: int, k_dim: int) -> bool:
    """Whether the token scan beats the chunks, as measured on M1 Pro and M5 Max.

    It does for all shapes but long sequences of a single wide head.
    """
    if k_dim > _SCAN_MAX_K:
        return False
    return seq_len <= _CHUNK or k_dim <= 192 or batch * heads > 1


def _token_scan(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    *,
    scale: float,
    normalize: bool,
    cfg: RuntimeConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The recurrence token by token in one kernel, without a gradient."""
    f32, device = torch.float32, q.device
    batch, seq_len, heads, k_dim = (int(d) for d in q.shape)
    v_dim = int(v.shape[3])
    dtype = v.dtype if q.dtype == k.dtype == v.dtype else f32
    io_dtype = _torch_dtype_to_io_name(dtype, "kimi_delta_attention")
    requested_tier, tier = resolve_tier("torch", cfg)
    bitcast = _needs_bf16_bitcast(io_dtype, tier)
    lib, cache_hit = _get_torch_shader(
        "kimi_delta_attention",
        "scan_fwd",
        _SHADER,
        "kda_scan_fwd",
        effective_tier=tier,
        io_dtype=io_dtype,
        head_dim=v_dim,
        d_state=k_dim,
    )
    record_dispatch(
        op_name="kimi_delta_attention",
        pass_kind="fwd",
        framework="torch",
        requested_tier=requested_tier,
        executed_tier=tier,
        execution_path="metal",
        cache_hit=cache_hit,
    )

    def io(t: torch.Tensor) -> torch.Tensor:
        return _to_kernel_io(t.to(dtype), bitcast_bf16=bitcast, force_contiguous=True)

    with torch.no_grad():
        out = _alloc_kernel_io(v.shape, orig_dtype=dtype, bitcast_bf16=bitcast, device=device)
        next_state = torch.empty_like(state, memory_format=torch.contiguous_format)
        lib.kda_scan_fwd(
            io(q),
            io(k),
            io(v),
            g.to(f32).contiguous(),
            beta.to(f32).contiguous(),
            state.contiguous(),
            _make_params_tensor(
                [seq_len, heads, _f32_to_u32_bits(scale), int(normalize)], device=device
            ),
            out,
            next_state,
            threads=(_ceil_div(v_dim, 32) * 128, batch * heads),
            group_size=(128, 1),
        )
        out = _from_kernel_io(out, orig_dtype=dtype, bitcast_bf16=bitcast)
        return out.to(v.dtype), next_state


def torch_kimi_delta_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    return_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    cfg: RuntimeConfig | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Kimi Delta Attention in fp32: a scan over the tokens, or chunks when a gradient is needed.

    In chunks, each chunk of 64 tokens solves ``(I + L) W = [beta * v, beta * decayed k]``
    with ``L_ij = beta_i <k_i, k_j> decay_ij`` (``i > j``), for all chunks at once; only the state
    then goes from chunk to chunk.  A decay per channel does not factor out of the products
    ``L`` is made of, so a kernel computes them; the rest are framework ops.
    """
    if initial_state is not None:
        _ensure_mps_tensor(initial_state, "initial_state")
    if cfg is None:
        cfg = get_config()
    f32 = torch.float32
    batch, seq_len, heads, k_dim = (int(d) for d in q.shape)
    v_dim = int(v.shape[3])
    state = (
        torch.zeros((batch, heads, k_dim, v_dim), dtype=f32, device=q.device)
        if initial_state is None
        else initial_state.to(f32)
    )
    if batch == 0 or seq_len == 0 or heads == 0:
        empty = torch.empty(v.shape, dtype=v.dtype, device=v.device)
        return (empty, state) if return_final_state else empty

    factor = k_dim**-0.5 if scale is None else float(scale)
    needs_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v, g, beta, state))
    if not needs_grad and _scan_is_faster(batch, seq_len, heads, k_dim):
        with torch.autograd.profiler.record_function("metal_ssm::kimi_delta_attention"):
            out, state = _token_scan(
                q, k, v, g, beta, state, scale=factor, normalize=use_qk_l2norm_in_kernel, cfg=cfg
            )
        if cfg.check_faults:
            _check_torch_finite((out, state), "kimi_delta_attention")
        return (out, state) if return_final_state else out

    requested_tier, effective_tier = resolve_tier("torch", cfg)
    _, cache_hit = _gram_shader("kda_gram_fwd", "fwd", k_dim, effective_tier)
    record_dispatch(
        op_name="kimi_delta_attention",
        pass_kind="fwd",
        framework="torch",
        requested_tier=requested_tier,
        executed_tier=effective_tier,
        execution_path="metal",
        cache_hit=cache_hit,
    )

    pad = -seq_len % _CHUNK

    def chunked(t: torch.Tensor) -> torch.Tensor:
        """(B, L, H, D) -> (B, H, chunks, 64, D)"""
        t = F.pad(t.to(f32), (0, 0, 0, 0, 0, pad))
        return t.reshape(batch, -1, _CHUNK, t.shape[2], t.shape[3]).permute(0, 3, 1, 2, 4)

    with torch.autograd.profiler.record_function("metal_ssm::kimi_delta_attention"):
        qc, kc, vc = chunked(q), chunked(k), chunked(v)
        if use_qk_l2norm_in_kernel:
            qc, kc = _l2norm(qc), _l2norm(kc)
        qc = qc * factor
        gc, bc = chunked(g), chunked(beta.unsqueeze(-1))

        qk, kk = _DecayedProducts.apply(*(t.reshape(-1, _CHUNK, k_dim) for t in (qc, kc, gc)))
        square = (batch, heads, -1, _CHUNK, _CHUNK)
        cum = gc.cumsum(dim=3)
        cum_exp = cum.exp()
        solved = torch.linalg.solve_triangular(
            kk.reshape(square) * bc,
            torch.cat((vc * bc, kc * (bc * cum_exp)), dim=-1),
            upper=False,
            unitriangular=True,
        )
        w_v, w_k = solved.split((v_dim, k_dim), dim=-1)
        out, state = _delta_chunk_scan(
            w_v,
            w_k,
            qc * cum_exp,
            kc * (cum[..., -1:, :] - cum).exp(),
            qk.reshape(square),
            cum_exp[..., -1, :].unsqueeze(-1),
            state,
        )
        out = out[:, :, :seq_len].transpose(1, 2)
        out = out.to(v.dtype, memory_format=torch.contiguous_format)
    if cfg.check_faults:
        _check_torch_finite((out, state), "kimi_delta_attention")
    return (out, state) if return_final_state else out


def torch_kimi_delta_attention_block_step(
    qkv: torch.Tensor,
    f: torch.Tensor,
    b: torch.Tensor,
    conv_state: torch.Tensor,
    state: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor | None = None,
    gate: torch.Tensor | None = None,
    *,
    decay_rate: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    decay_lower_bound: float | None = None,
    beta_sigmoid: bool = True,
    conv_activation: str = "silu",
    scale: float | None = None,
    use_qk_l2norm_in_kernel: bool = True,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-5,
    cfg: RuntimeConfig | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dispatch the fused Kimi Delta Attention block decode step on MPS.

    One kernel replaces the convolution update over ``[q | k | v]``, the decay and beta
    activations and the delta-rule step; the RMSNorm and the gate are framework ops, because
    the reduction of the norm spans threadgroups.
    """
    _ensure_mps_tensor(state, "state")
    if cfg is None:
        cfg = get_config()
    f32 = torch.float32
    dtype, device = qkv.dtype, qkv.device
    io_dtype = _torch_dtype_to_io_name(dtype, "kimi_delta_attention_block_step")
    requested_tier, effective_tier = resolve_tier("torch", cfg)
    bitcast = _needs_bf16_bitcast(io_dtype, effective_tier)

    batch, heads, k_dim, v_dim = (int(d) for d in state.shape)
    conv_ch, conv_width = int(conv_weight.shape[0]), int(conv_weight.shape[1])
    lib, cache_hit = _get_torch_shader(
        "kimi_delta_attention",
        "block_step",
        _SHADER,
        "kda_block_decode_step",
        effective_tier=effective_tier,
        io_dtype=io_dtype,
        head_dim=v_dim,
        d_state=k_dim,
    )
    if cfg.profile_dispatch:
        record_dispatch(
            op_name="kimi_delta_attention_block_step",
            pass_kind="block_step",
            framework="torch",
            requested_tier=requested_tier,
            executed_tier=effective_tier,
            execution_path="metal",
            cache_hit=cache_hit,
        )
    if batch == 0:
        out = torch.empty((0, heads * v_dim), dtype=dtype, device=device)
        return out, conv_state.clone(), state.to(f32, copy=True)

    if decay_rate is None:
        decay_mode = 0
    else:
        decay_mode = 1 if decay_lower_bound is None else 2
    values = (
        batch,
        conv_width,
        int(conv_bias is not None),
        int(conv_activation != "none"),
        heads,
        _f32_to_u32_bits(k_dim**-0.5 if scale is None else float(scale)),
        int(use_qk_l2norm_in_kernel),
        decay_mode,
        _f32_to_u32_bits(float(decay_lower_bound or 0.0)),
        int(dt_bias is not None),
        int(beta_sigmoid),
    )
    params_key = ("kda", device, *values)
    params = _TORCH_BLOCK_STEP_PARAMS.get(params_key)
    if params is None:
        params = _make_params_tensor(list(values), device=device)
        if len(_TORCH_BLOCK_STEP_PARAMS) >= 64:
            _TORCH_BLOCK_STEP_PARAMS.clear()
        _TORCH_BLOCK_STEP_PARAMS[params_key] = params

    def alloc(*shape: int) -> torch.Tensor:
        return _alloc_kernel_io(shape, orig_dtype=dtype, bitcast_bf16=bitcast, device=device)

    def io(t: torch.Tensor | None) -> torch.Tensor:
        if t is None:
            return alloc(1)
        return _to_kernel_io(t.to(dtype), bitcast_bf16=bitcast, force_contiguous=True)

    def fp32(t: torch.Tensor | None) -> torch.Tensor:
        if t is None:
            return torch.empty((1,), dtype=f32, device=device)
        return t.to(f32).contiguous()

    with torch.no_grad():
        u = torch.empty((batch, heads, v_dim), dtype=f32, device=device)
        conv_k = alloc(batch, conv_ch, conv_width - 1)
        next_state = torch.empty((batch, heads, k_dim, v_dim), dtype=f32, device=device)
        lib.kda_block_decode_step(
            io(qkv),
            io(f),
            io(b),
            io(conv_state),
            io(conv_weight),
            io(conv_bias),
            fp32(decay_rate),
            fp32(dt_bias),
            fp32(state),
            params,
            u,
            conv_k,
            next_state,
            threads=(_ceil_div(v_dim, 8) * 32, heads * 8, batch),
            group_size=(32, 8, 1),
        )
        next_conv = _from_kernel_io(conv_k, orig_dtype=dtype, bitcast_bf16=bitcast)
        u = u * torch.rsqrt(u.square().mean(dim=-1, keepdim=True) + norm_eps)
        if norm_weight is not None:
            u = u * norm_weight.to(f32)
        u = u.reshape(batch, heads * v_dim)
        if gate is not None:
            u = u * torch.sigmoid(gate.to(f32))
        out = u.to(dtype)
    if cfg.check_faults:
        _check_torch_finite((out, next_state), "kimi_delta_attention_block_step")
    return out, next_conv, next_state
