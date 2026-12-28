"""Pure-framework fp32-accumulating reference & fallback implementations."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Literal

from metal_ssm.config import get_config
from metal_ssm.exceptions import (
    InvalidInputLayoutError,
    UnsupportedConfigurationError,
)

if TYPE_CHECKING:
    from metal_ssm.config import CheckpointPolicy

ActivationMode = Literal["none", "silu", "swish"]


def _detect_framework(x: Any) -> Literal["torch", "mlx"]:
    mod = type(x).__module__
    if mod.startswith("torch"):
        return "torch"
    if mod.startswith("mlx"):
        return "mlx"
    raise InvalidInputLayoutError(
        f"Expected a torch.Tensor or mlx.core.array, got {type(x).__qualname__} ({mod})"
    )


def _validate_activation(activation: str, op_name: str, framework: str) -> None:
    if activation not in ("none", "silu", "swish"):
        raise UnsupportedConfigurationError(
            f"Unsupported activation {activation!r} for {op_name}",
            op=op_name,
            framework=framework,
            reason=f"activation must be one of 'none', 'silu', 'swish', got {activation!r}",
        )


def _mlx_silu(x: Any) -> Any:
    import mlx.core as mx

    return x * mx.sigmoid(x)


def _mlx_softplus(x: Any) -> Any:
    import mlx.core as mx

    return mx.maximum(x, 0.0) + mx.log1p(mx.exp(-mx.abs(x)))


# =============================================================================
# 1. causal_conv1d & causal_conv1d_update
# =============================================================================


def _torch_causal_conv1d_dense(
    x: Any,
    weight: Any,
    bias: Any | None,
    activation: ActivationMode,
    initial_state: Any | None,
    return_final_state: bool,
) -> Any:
    import torch
    import torch.nn.functional as F

    orig_dtype = x.dtype
    acc_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32

    bsz, seq_len, channels = x.shape
    conv_width = int(weight.shape[1])
    state_len = max(conv_width - 1, 0)

    if state_len > 0:
        if initial_state is not None:
            init_blc = initial_state.transpose(1, 2)
        else:
            init_blc = torch.zeros((bsz, state_len, channels), dtype=orig_dtype, device=x.device)
        x_pad_orig = torch.cat([init_blc, x], dim=1)
    else:
        x_pad_orig = x

    if seq_len == 0:
        out = torch.empty((bsz, 0, channels), dtype=orig_dtype, device=x.device)
        if return_final_state:
            final_state = (
                x_pad_orig.transpose(1, 2).contiguous()
                if state_len > 0
                else (
                    initial_state.clone()
                    if initial_state is not None
                    else torch.empty((bsz, channels, 0), dtype=orig_dtype, device=x.device)
                )
            )
            return out, final_state
        return out

    x_pad_acc = x_pad_orig.to(acc_dtype)
    w_acc = weight.to(acc_dtype)

    pre = x_pad_acc[:, 0:seq_len, :] * w_acc[:, 0]
    for k in range(1, conv_width):
        pre = pre + x_pad_acc[:, k : k + seq_len, :] * w_acc[:, k]

    if bias is not None:
        pre = pre + bias.to(acc_dtype)

    out_acc = F.silu(pre) if activation in ("silu", "swish") else pre
    out = out_acc.to(orig_dtype)
    if not return_final_state:
        return out

    if state_len > 0:
        final_state = x_pad_orig[:, seq_len : seq_len + state_len, :].transpose(1, 2).contiguous()
    else:
        final_state = (
            initial_state.clone()
            if initial_state is not None
            else torch.empty((bsz, channels, 0), dtype=orig_dtype, device=x.device)
        )
    return out, final_state


def _torch_causal_conv1d(
    x: Any,
    weight: Any,
    bias: Any | None,
    activation: ActivationMode,
    initial_state: Any | None,
    return_final_state: bool,
    cu_seqlens: Any | None,
    seq_idx: Any | None,
) -> Any:
    import torch
    import torch.nn.functional as F

    if cu_seqlens is None and seq_idx is None:
        return _torch_causal_conv1d_dense(
            x, weight, bias, activation, initial_state, return_final_state
        )

    orig_dtype = x.dtype
    acc_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    bsz, seq_len, channels = x.shape
    conv_width = int(weight.shape[1])
    state_len = max(conv_width - 1, 0)

    if cu_seqlens is not None:
        if bsz != 1:
            raise InvalidInputLayoutError(
                f"cu_seqlens requires batch size 1, got x.shape={tuple(x.shape)}"
            )
        cu_list = [int(v) for v in cu_seqlens.detach().cpu().tolist()]
        num_seqs = len(cu_list) - 1
        valid_cu = (
            len(cu_list) >= 1
            and cu_list[0] == 0
            and cu_list[-1] <= seq_len
            and all(cu_list[i + 1] >= cu_list[i] for i in range(num_seqs))
        )
        if not valid_cu:
            out_zero = torch.zeros_like(x)
            if return_final_state:
                fstate_zero = torch.zeros(
                    (max(num_seqs, 0), channels, state_len),
                    dtype=orig_dtype,
                    device=x.device,
                )
                return out_zero, fstate_zero
            return out_zero

        out_chunks: list[Any] = []
        final_states: list[Any] = []
        for s in range(num_seqs):
            start, end = cu_list[s], cu_list[s + 1]
            init_s = initial_state[s : s + 1] if initial_state is not None else None
            res_s = _torch_causal_conv1d_dense(
                x[:, start:end, :],
                weight,
                bias,
                activation,
                init_s,
                return_final_state,
            )
            if return_final_state:
                out_s, fin_s = res_s
                out_chunks.append(out_s)
                final_states.append(fin_s)
            else:
                out_chunks.append(res_s)

        if cu_list[-1] < seq_len:
            tail = torch.zeros(
                (1, seq_len - cu_list[-1], channels), dtype=orig_dtype, device=x.device
            )
            out_chunks.append(tail)

        out_all = torch.cat(out_chunks, dim=1) if out_chunks else torch.zeros_like(x)
        if return_final_state:
            fin_all = (
                torch.cat(final_states, dim=0)
                if final_states
                else torch.zeros((0, channels, state_len), dtype=orig_dtype, device=x.device)
            )
            return out_all, fin_all
        return out_all

    assert seq_idx is not None
    x_acc = x.to(acc_dtype)
    w_acc = weight.to(acc_dtype)
    if initial_state is not None:
        valid_tok = (seq_idx >= 0) & (seq_idx < int(initial_state.shape[0]))
    else:
        valid_tok = (seq_idx >= 0) & (seq_idx <= 0x7FFFFFFF)

    seg_start = valid_tok.clone()
    if seq_len > 1:
        seg_start[:, 1:] = valid_tok[:, 1:] & (seq_idx[:, 1:] != seq_idx[:, :-1])

    pre = torch.zeros((bsz, seq_len, channels), dtype=acc_dtype, device=x.device)
    for d in range(conv_width):
        k = conv_width - 1 - d
        wk = w_acc[:, k]
        if d == 0:
            tap = torch.where(valid_tok.unsqueeze(-1), x_acc, torch.zeros_like(x_acc))
        else:
            tap = torch.zeros_like(x_acc)
            if seq_len > d:
                same_seq = valid_tok[:, d:] & (seq_idx[:, d:] == seq_idx[:, :-d])
                tap[:, d:, :] = torch.where(same_seq.unsqueeze(-1), x_acc[:, :-d, :], tap[:, d:, :])
            if initial_state is not None and state_len > 0 and int(initial_state.shape[0]) > 0:
                init_acc = initial_state.to(acc_dtype)
                max_slot = int(initial_state.shape[0]) - 1
                for m in range(min(d, seq_len)):
                    init_tap_idx = state_len - (d - m)
                    if 0 <= init_tap_idx < state_len:
                        if m == 0:
                            at_offset = seg_start
                        else:
                            at_offset = torch.zeros_like(valid_tok)
                            if seq_len > m:
                                same_m = valid_tok[:, m:] & (seq_idx[:, m:] == seq_idx[:, :-m])
                                at_offset[:, m:] = seg_start[:, :-m] & same_m
                        if bool(at_offset.any()):
                            safe_s = seq_idx.clamp(min=0, max=max_slot).long()
                            gathered = init_acc[safe_s, :, init_tap_idx]
                            tap = torch.where(at_offset.unsqueeze(-1), gathered, tap)
        pre = pre + tap * wk

    if bias is not None:
        pre = pre + torch.where(
            valid_tok.unsqueeze(-1),
            bias.to(acc_dtype).view(1, 1, channels),
            torch.zeros((1, 1, channels), dtype=acc_dtype, device=x.device),
        )

    if activation in ("silu", "swish"):
        out_acc = torch.where(valid_tok.unsqueeze(-1), F.silu(pre), torch.zeros_like(pre))
    else:
        out_acc = torch.where(valid_tok.unsqueeze(-1), pre, torch.zeros_like(pre))

    out = out_acc.to(orig_dtype)
    if not return_final_state:
        return out

    if initial_state is None:
        fin = torch.zeros((bsz, channels, state_len), dtype=orig_dtype, device=x.device)
        if state_len > 0 and seq_len > 0:
            for b_i in range(bsz):
                s_last = int(seq_idx[b_i, seq_len - 1].item())
                if s_last < 0 or s_last > 0x7FFFFFFF:
                    continue
                vals: list[Any] = []
                cur = seq_len - 1
                while (
                    cur >= 0 and len(vals) < state_len and int(seq_idx[b_i, cur].item()) == s_last
                ):
                    vals.append(x[b_i, cur, :])
                    cur -= 1
                vals.reverse()
                need = state_len - len(vals)
                if need > 0:
                    prefix = [
                        torch.zeros((channels,), dtype=orig_dtype, device=x.device)
                        for _ in range(need)
                    ]
                    vals = prefix + vals
                fin[b_i] = torch.stack(vals, dim=-1)
        return out, fin

    num_out_seqs = int(initial_state.shape[0])
    fin = initial_state.clone()
    if state_len > 0 and seq_len > 0 and num_out_seqs > 0:
        for b_i in range(bsz):
            for t_i in range(seq_len):
                s_id = int(seq_idx[b_i, t_i].item())
                if s_id < 0 or s_id >= num_out_seqs:
                    continue
                is_end = (t_i + 1 == seq_len) or (int(seq_idx[b_i, t_i + 1].item()) != s_id)
                if is_end:
                    vals_init: list[Any] = []
                    cur = t_i
                    while (
                        cur >= 0
                        and len(vals_init) < state_len
                        and int(seq_idx[b_i, cur].item()) == s_id
                    ):
                        vals_init.append(x[b_i, cur, :])
                        cur -= 1
                    vals_init.reverse()
                    need = state_len - len(vals_init)
                    if need > 0:
                        prefix_init = [
                            initial_state[s_id, :, state_len - need + j] for j in range(need)
                        ]
                        vals_init = prefix_init + vals_init
                    fin[s_id] = torch.stack(vals_init, dim=-1)
    return out, fin


def _mlx_causal_conv1d_dense(
    x: Any,
    weight: Any,
    bias: Any | None,
    activation: ActivationMode,
    initial_state: Any | None,
    return_final_state: bool,
) -> Any:
    import mlx.core as mx

    orig_dtype = x.dtype
    bsz, seq_len, channels = x.shape
    conv_width = int(weight.shape[1])
    state_len = max(conv_width - 1, 0)

    if state_len > 0:
        if initial_state is not None:
            init_blc = mx.transpose(initial_state, (0, 2, 1))
        else:
            init_blc = mx.zeros((bsz, state_len, channels), dtype=orig_dtype)
        x_pad_orig = mx.concatenate([init_blc, x], axis=1)
    else:
        x_pad_orig = x

    if seq_len == 0:
        out = mx.zeros((bsz, 0, channels), dtype=orig_dtype)
        if return_final_state:
            final_state = (
                mx.transpose(x_pad_orig, (0, 2, 1))
                if state_len > 0
                else mx.zeros((bsz, channels, 0), dtype=orig_dtype)
            )
            return out, final_state
        return out

    x_pad_f32 = x_pad_orig.astype(mx.float32)
    w_f32 = weight.astype(mx.float32)

    pre = x_pad_f32[:, 0:seq_len, :] * w_f32[:, 0]
    for k in range(1, conv_width):
        pre = pre + x_pad_f32[:, k : k + seq_len, :] * w_f32[:, k]

    if bias is not None:
        pre = pre + bias.astype(mx.float32)

    out_f32 = _mlx_silu(pre) if activation in ("silu", "swish") else pre
    out = out_f32.astype(orig_dtype)
    if not return_final_state:
        return out

    if state_len > 0:
        final_state = mx.transpose(x_pad_orig[:, seq_len : seq_len + state_len, :], (0, 2, 1))
    else:
        final_state = mx.zeros((bsz, channels, 0), dtype=orig_dtype)
    return out, final_state


def _mlx_causal_conv1d(
    x: Any,
    weight: Any,
    bias: Any | None,
    activation: ActivationMode,
    initial_state: Any | None,
    return_final_state: bool,
    cu_seqlens: Any | None,
    seq_idx: Any | None,
) -> Any:
    import mlx.core as mx

    if cu_seqlens is None and seq_idx is None:
        return _mlx_causal_conv1d_dense(
            x, weight, bias, activation, initial_state, return_final_state
        )

    orig_dtype = x.dtype
    bsz, seq_len, channels = x.shape
    conv_width = int(weight.shape[1])
    state_len = max(conv_width - 1, 0)

    if cu_seqlens is not None:
        if bsz != 1:
            raise InvalidInputLayoutError(
                f"cu_seqlens requires batch size 1, got x.shape={tuple(x.shape)}"
            )
        cu_list = [int(v) for v in cu_seqlens.tolist()]
        num_seqs = len(cu_list) - 1
        valid_cu = (
            len(cu_list) >= 1
            and cu_list[0] == 0
            and cu_list[-1] <= seq_len
            and all(cu_list[i + 1] >= cu_list[i] for i in range(num_seqs))
        )
        if not valid_cu:
            out_zero = mx.zeros_like(x)
            if return_final_state:
                fstate_zero = mx.zeros((max(num_seqs, 0), channels, state_len), dtype=orig_dtype)
                return out_zero, fstate_zero
            return out_zero

        out_chunks: list[Any] = []
        final_states: list[Any] = []
        for s in range(num_seqs):
            start, end = cu_list[s], cu_list[s + 1]
            init_s = initial_state[s : s + 1] if initial_state is not None else None
            res_s = _mlx_causal_conv1d_dense(
                x[:, start:end, :],
                weight,
                bias,
                activation,
                init_s,
                return_final_state,
            )
            if return_final_state:
                out_s, fin_s = res_s
                out_chunks.append(out_s)
                final_states.append(fin_s)
            else:
                out_chunks.append(res_s)

        if cu_list[-1] < seq_len:
            out_chunks.append(mx.zeros((1, seq_len - cu_list[-1], channels), dtype=orig_dtype))

        out_all = mx.concatenate(out_chunks, axis=1) if out_chunks else mx.zeros_like(x)
        if return_final_state:
            fin_all = (
                mx.concatenate(final_states, axis=0)
                if final_states
                else mx.zeros((0, channels, state_len), dtype=orig_dtype)
            )
            return out_all, fin_all
        return out_all

    assert seq_idx is not None
    x_f32 = x.astype(mx.float32)
    w_f32 = weight.astype(mx.float32)
    if initial_state is not None:
        valid_tok = (seq_idx >= 0) & (seq_idx < int(initial_state.shape[0]))
    else:
        valid_tok = (seq_idx >= 0) & (seq_idx <= 0x7FFFFFFF)
    if seq_len > 1:
        seg_start = mx.concatenate(
            [
                valid_tok[:, :1],
                valid_tok[:, 1:] & (seq_idx[:, 1:] != seq_idx[:, :-1]),
            ],
            axis=1,
        )
    else:
        seg_start = valid_tok

    zeros_x = mx.zeros_like(x_f32)
    pre = mx.zeros((bsz, seq_len, channels), dtype=mx.float32)
    for d in range(conv_width):
        k = conv_width - 1 - d
        wk = w_f32[:, k]
        if d == 0:
            tap = mx.where(mx.expand_dims(valid_tok, -1), x_f32, zeros_x)
        else:
            if seq_len > d:
                same_seq = valid_tok[:, d:] & (seq_idx[:, d:] == seq_idx[:, :-d])
                shifted = mx.where(
                    mx.expand_dims(same_seq, -1), x_f32[:, :-d, :], zeros_x[:, d:, :]
                )
                zero_pad = mx.zeros((bsz, d, channels), dtype=mx.float32)
                tap = mx.concatenate([zero_pad, shifted], axis=1)
            else:
                tap = zeros_x
            if initial_state is not None and state_len > 0 and int(initial_state.shape[0]) > 0:
                init_f32 = initial_state.astype(mx.float32)
                safe_s = mx.clip(seq_idx, 0, int(initial_state.shape[0]) - 1)
                for m in range(min(d, seq_len)):
                    init_tap_idx = state_len - (d - m)
                    if 0 <= init_tap_idx < state_len:
                        if m == 0:
                            at_offset = seg_start
                        else:
                            same_m = valid_tok[:, m:] & (seq_idx[:, m:] == seq_idx[:, :-m])
                            at_offset = mx.concatenate(
                                [
                                    mx.zeros((bsz, m), dtype=mx.bool_),
                                    seg_start[:, :-m] & same_m,
                                ],
                                axis=1,
                            )
                        gathered = init_f32[safe_s, :, init_tap_idx]
                        tap = mx.where(mx.expand_dims(at_offset, -1), gathered, tap)
        pre = pre + tap * wk

    if bias is not None:
        b_f32 = bias.astype(mx.float32).reshape(1, 1, channels)
        pre = pre + mx.where(mx.expand_dims(valid_tok, -1), b_f32, 0.0)

    out_f32 = _mlx_silu(pre) if activation in ("silu", "swish") else pre
    out_f32 = mx.where(mx.expand_dims(valid_tok, -1), out_f32, 0.0)
    out = out_f32.astype(orig_dtype)
    if not return_final_state:
        return out

    s_nested = seq_idx.tolist()
    if initial_state is None:
        fin_rows_b: list[Any] = [
            mx.zeros((1, channels, state_len), dtype=orig_dtype) for _ in range(bsz)
        ]
        if state_len > 0 and seq_len > 0:
            for b_i in range(bsz):
                s_last = int(s_nested[b_i][seq_len - 1])
                if s_last < 0 or s_last > 0x7FFFFFFF:
                    continue
                vals: list[Any] = []
                cur = seq_len - 1
                while cur >= 0 and len(vals) < state_len and int(s_nested[b_i][cur]) == s_last:
                    vals.append(x[b_i, cur, :])
                    cur -= 1
                vals.reverse()
                need = state_len - len(vals)
                if need > 0:
                    prefix = [mx.zeros((channels,), dtype=orig_dtype) for _ in range(need)]
                    vals = prefix + vals
                fin_rows_b[b_i] = mx.expand_dims(mx.stack(vals, axis=-1), axis=0)
        fin_all_b = (
            mx.concatenate(fin_rows_b, axis=0)
            if fin_rows_b
            else mx.zeros((0, channels, state_len), dtype=orig_dtype)
        )
        return out, fin_all_b

    num_out_seqs = int(initial_state.shape[0])
    fin_rows: list[Any] = [
        initial_state[s : s + 1]
        if state_len > 0
        else mx.zeros((1, channels, state_len), dtype=orig_dtype)
        for s in range(num_out_seqs)
    ]
    if state_len > 0 and seq_len > 0 and num_out_seqs > 0:
        for b_i in range(bsz):
            for t_i in range(seq_len):
                s_id = int(s_nested[b_i][t_i])
                if s_id < 0 or s_id >= num_out_seqs:
                    continue
                is_end = (t_i + 1 == seq_len) or (int(s_nested[b_i][t_i + 1]) != s_id)
                if is_end:
                    vals_i: list[Any] = []
                    cur = t_i
                    while cur >= 0 and len(vals_i) < state_len and int(s_nested[b_i][cur]) == s_id:
                        vals_i.append(x[b_i, cur, :])
                        cur -= 1
                    vals_i.reverse()
                    need = state_len - len(vals_i)
                    if need > 0:
                        prefix_i = [
                            initial_state[s_id, :, state_len - need + j] for j in range(need)
                        ]
                        vals_i = prefix_i + vals_i
                    fin_rows[s_id] = mx.expand_dims(mx.stack(vals_i, axis=-1), axis=0)
    fin_all = (
        mx.concatenate(fin_rows, axis=0)
        if fin_rows
        else mx.zeros((0, channels, state_len), dtype=orig_dtype)
    )
    return out, fin_all


def ref_causal_conv1d(
    x: Any,
    weight: Any,
    bias: Any | None = None,
    *,
    activation: ActivationMode = "silu",
    initial_state: Any | None = None,
    return_final_state: bool = False,
    cu_seqlens: Any | None = None,
    seq_idx: Any | None = None,
) -> Any:
    """Reference causal 1D depthwise convolution with fp32 accumulation."""
    fw = _detect_framework(x)
    _validate_activation(activation, "causal_conv1d", fw)
    if cu_seqlens is not None and seq_idx is not None:
        raise InvalidInputLayoutError(
            "cu_seqlens and seq_idx are mutually exclusive in causal_conv1d"
        )
    if fw == "torch":
        return _torch_causal_conv1d(
            x,
            weight,
            bias,
            activation,
            initial_state,
            return_final_state,
            cu_seqlens,
            seq_idx,
        )
    return _mlx_causal_conv1d(
        x,
        weight,
        bias,
        activation,
        initial_state,
        return_final_state,
        cu_seqlens,
        seq_idx,
    )


def ref_causal_conv1d_update(
    x: Any,
    conv_state: Any,
    weight: Any,
    bias: Any | None = None,
    *,
    activation: ActivationMode = "silu",
) -> tuple[Any, Any]:
    """Reference single-step causal 1D convolution state update in fp32 accumulation."""
    fw = _detect_framework(x)
    _validate_activation(activation, "causal_conv1d_update", fw)
    squeeze_seq = x.ndim == 3

    if fw == "torch":
        import torch
        import torch.nn.functional as F

        orig_dtype = x.dtype
        acc_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
        x_2d = x[:, 0, :] if squeeze_seq else x
        conv_width = int(weight.shape[1])
        state_len = max(conv_width - 1, 0)

        if state_len > 0:
            window_orig = torch.cat([conv_state, x_2d.unsqueeze(-1)], dim=-1)
            next_state = window_orig[:, :, 1:].contiguous()
        else:
            window_orig = x_2d.unsqueeze(-1)
            next_state = conv_state.contiguous()

        pre = (window_orig.to(acc_dtype) * weight.to(acc_dtype).unsqueeze(0)).sum(dim=-1)
        if bias is not None:
            pre = pre + bias.to(acc_dtype).unsqueeze(0)
        out_acc = F.silu(pre) if activation in ("silu", "swish") else pre
        out_2d = out_acc.to(orig_dtype)
        out = out_2d.unsqueeze(1) if squeeze_seq else out_2d
        return out, next_state

    import mlx.core as mx

    mx_dtype = x.dtype
    x_2d_mx = x[:, 0, :] if squeeze_seq else x
    conv_width = int(weight.shape[1])
    state_len = max(conv_width - 1, 0)

    if state_len > 0:
        win_mx = mx.concatenate([conv_state, mx.expand_dims(x_2d_mx, axis=-1)], axis=-1)
        next_state_mx = win_mx[:, :, 1:]
    else:
        win_mx = mx.expand_dims(x_2d_mx, axis=-1)
        next_state_mx = conv_state

    pre_mx = mx.sum(
        win_mx.astype(mx.float32) * mx.expand_dims(weight.astype(mx.float32), axis=0),
        axis=-1,
    )
    if bias is not None:
        pre_mx = pre_mx + mx.expand_dims(bias.astype(mx.float32), axis=0)
    out_f32_mx = _mlx_silu(pre_mx) if activation in ("silu", "swish") else pre_mx
    out_2d_mx = out_f32_mx.astype(mx_dtype)
    out_mx = mx.expand_dims(out_2d_mx, axis=1) if squeeze_seq else out_2d_mx
    return out_mx, next_state_mx


# =============================================================================
# 2. rmsnorm_gated
# =============================================================================


def ref_rmsnorm_gated(
    x: Any,
    z: Any | None = None,
    weight: Any | None = None,
    *,
    eps: float = 1e-5,
    group_size: int | None = None,
    norm_before_gate: bool = True,
) -> Any:
    """Reference gated RMSNorm across arbitrary group_size with fp32 sum-of-squares."""
    fw = _detect_framework(x)
    cols = int(x.shape[-1])
    eff_group_size = cols if group_size is None else int(group_size)
    if eff_group_size <= 0 or cols % eff_group_size != 0:
        raise InvalidInputLayoutError(
            f"group_size ({eff_group_size}) must be > 0 and divide last dim ({cols})"
        )
    num_groups = cols // eff_group_size
    grouped_shape = (*x.shape[:-1], num_groups, eff_group_size)

    if fw == "torch":
        import torch
        import torch.nn.functional as F

        orig_dtype = x.dtype
        acc_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
        x_acc = x.to(acc_dtype)
        gate = F.silu(z.to(acc_dtype)) if z is not None else None
        w_acc = weight.to(acc_dtype) if weight is not None else None

        if norm_before_gate:
            u = x_acc.reshape(grouped_shape)
            rstd = torch.rsqrt(u.pow(2).mean(dim=-1, keepdim=True) + eps)
            y = (u * rstd).reshape(x.shape)
            if w_acc is not None:
                y = y * w_acc
            if gate is not None:
                y = y * gate
        else:
            u_flat = x_acc * gate if gate is not None else x_acc
            u = u_flat.reshape(grouped_shape)
            rstd = torch.rsqrt(u.pow(2).mean(dim=-1, keepdim=True) + eps)
            y = (u * rstd).reshape(x.shape)
            if w_acc is not None:
                y = y * w_acc
        return y.to(orig_dtype)

    import mlx.core as mx

    mx_dtype = x.dtype
    x_f32 = x.astype(mx.float32)
    gate_mx = _mlx_silu(z.astype(mx.float32)) if z is not None else None
    w_f32 = weight.astype(mx.float32) if weight is not None else None

    if norm_before_gate:
        u_mx = x_f32.reshape(grouped_shape)
        rstd_mx = mx.rsqrt(mx.mean(u_mx * u_mx, axis=-1, keepdims=True) + eps)
        y_mx = (u_mx * rstd_mx).reshape(x.shape)
        if w_f32 is not None:
            y_mx = y_mx * w_f32
        if gate_mx is not None:
            y_mx = y_mx * gate_mx
    else:
        u_flat_mx = x_f32 * gate_mx if gate_mx is not None else x_f32
        u_mx = u_flat_mx.reshape(grouped_shape)
        rstd_mx = mx.rsqrt(mx.mean(u_mx * u_mx, axis=-1, keepdims=True) + eps)
        y_mx = (u_mx * rstd_mx).reshape(x.shape)
        if w_f32 is not None:
            y_mx = y_mx * w_f32
    return y_mx.astype(mx_dtype)


# =============================================================================
# 3. Shared Checkpoint Boundary Quantization Helpers (int8_sym_g64 + STE)
# =============================================================================


def _torch_fake_quant_int8_g64(state: Any, *, seed: int, chunk_idx: int) -> Any:
    import torch

    orig_shape = state.shape
    flat = state.reshape(-1)
    numel = int(flat.numel())
    if numel == 0:
        return state
    pad = (64 - (numel % 64)) % 64
    if pad > 0:
        flat = torch.cat([flat, torch.zeros((pad,), dtype=state.dtype, device=state.device)], dim=0)
    grouped = flat.view(-1, 64)
    amax = grouped.abs().amax(dim=-1, keepdim=True)
    scale = torch.clamp(amax / 127.0, min=1e-8).to(torch.float16).to(state.dtype)
    # Deterministic Philox-like integer hash noise in (-0.5, 0.5) without mutating global RNG
    idx = torch.arange(grouped.shape[0] * 64, dtype=torch.int64, device=state.device)
    h = (idx ^ ((seed & 0xFFFFFFFF) * 0x9E3779B9 + (chunk_idx + 1) * 0x85EBCA6B)) & 0xFFFFFFFF
    h = ((h ^ (h >> 16)) * 0x7FEB352D) & 0xFFFFFFFF
    h = ((h ^ (h >> 15)) * 0x846CA68B) & 0xFFFFFFFF
    h = (h ^ (h >> 16)) & 0xFFFFFF
    noise = (h.to(state.dtype) / float(1 << 24) - 0.5).view_as(grouped)
    q = torch.clamp(torch.floor(grouped / scale + 0.5 + noise), -127.0, 127.0)
    deq = (q * scale).reshape(-1)[:numel].view(orig_shape)
    return state + (deq - state).detach()


def _mlx_fake_quant_int8_g64(state: Any, *, seed: int, chunk_idx: int) -> Any:
    import mlx.core as mx

    orig_shape = state.shape
    flat = state.reshape(-1)
    numel = int(flat.size)
    if numel == 0:
        return state
    pad = (64 - (numel % 64)) % 64
    if pad > 0:
        flat = mx.concatenate([flat, mx.zeros((pad,), dtype=state.dtype)], axis=0)
    grouped = flat.reshape(-1, 64)
    amax = mx.max(mx.abs(grouped), axis=-1, keepdims=True)
    scale = mx.maximum(amax / 127.0, 1e-8).astype(mx.float16).astype(state.dtype)

    idx = mx.arange(grouped.size, dtype=mx.uint32)
    mix = uint_mix = ((seed & 0xFFFFFFFF) * 0x9E3779B9 + (chunk_idx + 1) * 0x85EBCA6B) & 0xFFFFFFFF
    h = mx.bitwise_xor(idx, mx.array(uint_mix, dtype=mx.uint32))
    h = mx.bitwise_xor(h, mx.right_shift(h, 16)) * mx.array(0x7FEB352D, dtype=mx.uint32)
    h = mx.bitwise_xor(h, mx.right_shift(h, 15)) * mx.array(0x846CA68B, dtype=mx.uint32)
    mask24 = mx.array(0xFFFFFF, dtype=mx.uint32)
    h = mx.bitwise_and(mx.bitwise_xor(h, mx.right_shift(h, 16)), mask24)
    del mix
    noise = (h.astype(state.dtype) / float(1 << 24) - 0.5).reshape(grouped.shape)
    q = mx.clip(mx.floor(grouped / scale + 0.5 + noise), -127.0, 127.0)
    deq = (q * scale).reshape(-1)[:numel].reshape(orig_shape)
    return state + mx.stop_gradient(deq - state)


# =============================================================================
# 4. Mamba-2 Chunked SSD & Single-Step Decode
# =============================================================================


def _torch_preprocess_dt(
    dt: Any,
    dt_bias: Any | None,
    dt_softplus: bool,
    dt_limit: tuple[float, float],
    acc_dtype: Any,
) -> Any:
    import torch
    import torch.nn.functional as F

    dt_acc = dt.to(acc_dtype)
    if dt_bias is not None:
        dt_acc = dt_acc + dt_bias.to(acc_dtype)
    if dt_softplus:
        dt_acc = F.softplus(dt_acc)
    dt_min, dt_max = float(dt_limit[0]), float(dt_limit[1])
    if dt_min != -math.inf or dt_max != math.inf:
        min_v = dt_min if math.isfinite(dt_min) else None
        max_v = dt_max if math.isfinite(dt_max) else None
        dt_acc = torch.clamp(dt_acc, min=min_v, max=max_v)
    return dt_acc


def _mlx_preprocess_dt(
    dt: Any,
    dt_bias: Any | None,
    dt_softplus: bool,
    dt_limit: tuple[float, float],
) -> Any:
    import mlx.core as mx

    dt_f32 = dt.astype(mx.float32)
    if dt_bias is not None:
        dt_f32 = dt_f32 + dt_bias.astype(mx.float32)
    if dt_softplus:
        dt_f32 = _mlx_softplus(dt_f32)
    dt_min, dt_max = float(dt_limit[0]), float(dt_limit[1])
    if math.isfinite(dt_min):
        dt_f32 = mx.maximum(dt_f32, dt_min)
    if math.isfinite(dt_max):
        dt_f32 = mx.minimum(dt_f32, dt_max)
    return dt_f32


def _torch_mamba2_ssd_dense(
    x: Any,
    dt: Any,
    A: Any,
    B: Any,
    C: Any,
    D: Any | None,
    z: Any | None,
    *,
    dt_bias: Any | None,
    dt_softplus: bool,
    dt_limit: tuple[float, float],
    initial_state: Any | None,
    return_final_state: bool,
    checkpoint_policy: CheckpointPolicy | None,
) -> Any:
    import torch
    import torch.nn.functional as F

    orig_dtype = x.dtype
    acc_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    bsz, seq_len, nheads, head_dim = (int(d) for d in x.shape)
    ngroups, d_state = int(B.shape[2]), int(B.shape[3])
    heads_per_group = nheads // ngroups

    if seq_len == 0:
        empty_out = torch.empty_like(x)
        if return_final_state:
            fin = (
                initial_state.clone()
                if initial_state is not None
                else torch.zeros(
                    (bsz, nheads, head_dim, d_state), dtype=orig_dtype, device=x.device
                )
            )
            return empty_out, fin
        return empty_out

    hw_chunk = 64
    pad_len = (hw_chunk - (seq_len % hw_chunk)) % hw_chunk
    t_pad = seq_len + pad_len
    num_chunks = t_pad // hw_chunk

    x_acc = x.to(acc_dtype)
    dt_eff = _torch_preprocess_dt(dt, dt_bias, dt_softplus, dt_limit, acc_dtype)
    A_acc = A.to(acc_dtype)
    B_acc = B.to(acc_dtype)
    C_acc = C.to(acc_dtype)
    if heads_per_group > 1:
        B_acc = B_acc.repeat_interleave(heads_per_group, dim=2)
        C_acc = C_acc.repeat_interleave(heads_per_group, dim=2)

    if pad_len > 0:
        x_pad = F.pad(x_acc, (0, 0, 0, 0, 0, pad_len))
        dt_pad = F.pad(dt_eff, (0, 0, 0, pad_len))
        B_pad = F.pad(B_acc, (0, 0, 0, 0, 0, pad_len))
        C_pad = F.pad(C_acc, (0, 0, 0, 0, 0, pad_len))
    else:
        x_pad, dt_pad, B_pad, C_pad = x_acc, dt_eff, B_acc, C_acc

    # Shapes: (B, num_chunks, H, 64, ...)
    x_c = x_pad.view(bsz, num_chunks, hw_chunk, nheads, head_dim).permute(0, 1, 3, 2, 4)
    dt_c = dt_pad.view(bsz, num_chunks, hw_chunk, nheads).permute(0, 1, 3, 2)
    B_c = B_pad.view(bsz, num_chunks, hw_chunk, nheads, d_state).permute(0, 1, 3, 2, 4)
    C_c = C_pad.view(bsz, num_chunks, hw_chunk, nheads, d_state).permute(0, 1, 3, 2, 4)

    dA_c = torch.clamp(dt_c * A_acc.view(1, 1, nheads, 1), min=-88.0, max=0.0)
    cs = torch.cumsum(dA_c, dim=-1)

    tril_mask = torch.tril(torch.ones((hw_chunk, hw_chunk), dtype=torch.bool, device=x.device))
    diff = torch.where(
        tril_mask,
        cs.unsqueeze(-1) - cs.unsqueeze(-2),
        torch.zeros((1,), dtype=acc_dtype, device=x.device),
    )
    L_decay = torch.exp(torch.clamp(diff, min=-88.0, max=0.0)) * tril_mask.to(acc_dtype)

    CB = torch.matmul(C_c, B_c.transpose(-1, -2))
    y_intra = torch.matmul(CB * L_decay, dt_c.unsqueeze(-1) * x_c)

    cs_end = cs[..., -1]
    decay_to_end = torch.exp(torch.clamp(cs_end.unsqueeze(-1) - cs, min=-88.0, max=0.0))
    x_end_scaled = (decay_to_end * dt_c).unsqueeze(-1) * x_c
    delta_h = torch.matmul(x_end_scaled.transpose(-1, -2), B_c)
    chunk_decay = torch.exp(torch.clamp(cs_end, min=-88.0, max=0.0))

    h = (
        initial_state.to(acc_dtype)
        if initial_state is not None
        else torch.zeros((bsz, nheads, head_dim, d_state), dtype=acc_dtype, device=x.device)
    )
    use_int8 = (
        checkpoint_policy is not None
        and checkpoint_policy.quant_mode == "int8_sym_g64"
        and not get_config().disable_state_quant
    )

    y_chunks: list[Any] = []
    for c_idx in range(num_chunks):
        exp_cs = torch.exp(torch.clamp(cs[:, c_idx], min=-88.0, max=0.0)).unsqueeze(-1)
        y_cross_c = exp_cs * torch.matmul(C_c[:, c_idx], h.transpose(-1, -2))
        y_chunks.append(y_intra[:, c_idx] + y_cross_c)
        h = chunk_decay[:, c_idx].unsqueeze(-1).unsqueeze(-1) * h + delta_h[:, c_idx]
        if (
            use_int8
            and checkpoint_policy is not None
            and (c_idx + 1) < num_chunks
            and ((c_idx + 1) % checkpoint_policy.anchor_every_n_chunks != 0)
        ):
            h = _torch_fake_quant_int8_g64(h, seed=checkpoint_policy.seed, chunk_idx=c_idx)

    y_all = (
        torch.stack(y_chunks, dim=1)
        .permute(0, 1, 3, 2, 4)
        .reshape(bsz, t_pad, nheads, head_dim)[:, :seq_len, :, :]
    )
    if D is not None:
        D_acc = D.to(acc_dtype)
        if D_acc.ndim == 1:
            y_all = y_all + D_acc.view(1, 1, nheads, 1) * x_acc
        else:
            y_all = y_all + D_acc.view(1, 1, nheads, head_dim) * x_acc
    if z is not None:
        y_all = y_all * F.silu(z.to(acc_dtype))

    out = y_all.to(orig_dtype)
    if return_final_state:
        fin_dt = initial_state.dtype if initial_state is not None else orig_dtype
        return out, h.to(fin_dt)
    return out


def _mlx_mamba2_ssd_dense(
    x: Any,
    dt: Any,
    A: Any,
    B: Any,
    C: Any,
    D: Any | None,
    z: Any | None,
    *,
    dt_bias: Any | None,
    dt_softplus: bool,
    dt_limit: tuple[float, float],
    initial_state: Any | None,
    return_final_state: bool,
    checkpoint_policy: CheckpointPolicy | None,
) -> Any:
    import mlx.core as mx

    from metal_ssm._mlx_precision import mlx_matmul, use_exact_fp32_matmul

    orig_dtype = x.dtype
    exact_fp32 = use_exact_fp32_matmul(orig_dtype)

    def _mm(a: Any, b: Any) -> Any:
        return mlx_matmul(a, b, exact_fp32=exact_fp32)

    bsz, seq_len, nheads, head_dim = (int(d) for d in x.shape)
    ngroups, d_state = int(B.shape[2]), int(B.shape[3])
    heads_per_group = nheads // ngroups

    if seq_len == 0:
        empty_out = mx.zeros_like(x)
        if return_final_state:
            fin = (
                initial_state
                if initial_state is not None
                else mx.zeros((bsz, nheads, head_dim, d_state), dtype=orig_dtype)
            )
            return empty_out, fin
        return empty_out

    hw_chunk = 64
    pad_len = (hw_chunk - (seq_len % hw_chunk)) % hw_chunk
    t_pad = seq_len + pad_len
    num_chunks = t_pad // hw_chunk

    x_f32 = x.astype(mx.float32)
    dt_eff = _mlx_preprocess_dt(dt, dt_bias, dt_softplus, dt_limit)
    A_f32 = A.astype(mx.float32)
    B_f32 = B.astype(mx.float32)
    C_f32 = C.astype(mx.float32)
    if heads_per_group > 1:
        B_f32 = mx.repeat(B_f32, heads_per_group, axis=2)
        C_f32 = mx.repeat(C_f32, heads_per_group, axis=2)

    if pad_len > 0:
        x_pad = mx.pad(x_f32, [(0, 0), (0, pad_len), (0, 0), (0, 0)])
        dt_pad = mx.pad(dt_eff, [(0, 0), (0, pad_len), (0, 0)])
        B_pad = mx.pad(B_f32, [(0, 0), (0, pad_len), (0, 0), (0, 0)])
        C_pad = mx.pad(C_f32, [(0, 0), (0, pad_len), (0, 0), (0, 0)])
    else:
        x_pad, dt_pad, B_pad, C_pad = x_f32, dt_eff, B_f32, C_f32

    x_c = mx.transpose(x_pad.reshape(bsz, num_chunks, hw_chunk, nheads, head_dim), (0, 1, 3, 2, 4))
    dt_c = mx.transpose(dt_pad.reshape(bsz, num_chunks, hw_chunk, nheads), (0, 1, 3, 2))
    B_c = mx.transpose(B_pad.reshape(bsz, num_chunks, hw_chunk, nheads, d_state), (0, 1, 3, 2, 4))
    C_c = mx.transpose(C_pad.reshape(bsz, num_chunks, hw_chunk, nheads, d_state), (0, 1, 3, 2, 4))

    dA_c = mx.clip(dt_c * A_f32.reshape(1, 1, nheads, 1), -88.0, 0.0)
    cs = mx.cumsum(dA_c, axis=-1)

    idx = mx.arange(hw_chunk)
    tril_mask = idx[:, None] >= idx[None, :]
    diff = mx.where(tril_mask, cs[..., :, None] - cs[..., None, :], 0.0)
    L_decay = mx.exp(mx.clip(diff, -88.0, 0.0)) * tril_mask.astype(mx.float32)

    CB = _mm(C_c, mx.swapaxes(B_c, -1, -2))
    y_intra = _mm(CB * L_decay, mx.expand_dims(dt_c, -1) * x_c)

    cs_end = cs[..., -1]
    decay_to_end = mx.exp(mx.clip(mx.expand_dims(cs_end, -1) - cs, -88.0, 0.0))
    x_end_scaled = mx.expand_dims(decay_to_end * dt_c, -1) * x_c
    delta_h = _mm(mx.swapaxes(x_end_scaled, -1, -2), B_c)
    chunk_decay = mx.exp(mx.clip(cs_end, -88.0, 0.0))

    h = (
        initial_state.astype(mx.float32)
        if initial_state is not None
        else mx.zeros((bsz, nheads, head_dim, d_state), dtype=mx.float32)
    )
    use_int8 = (
        checkpoint_policy is not None
        and checkpoint_policy.quant_mode == "int8_sym_g64"
        and not get_config().disable_state_quant
    )

    y_chunks: list[Any] = []
    for c_idx in range(num_chunks):
        exp_cs = mx.expand_dims(mx.exp(mx.clip(cs[:, c_idx], -88.0, 0.0)), -1)
        y_cross_c = exp_cs * _mm(C_c[:, c_idx], mx.swapaxes(h, -1, -2))
        y_chunks.append(y_intra[:, c_idx] + y_cross_c)
        h = chunk_decay[:, c_idx, :, None, None] * h + delta_h[:, c_idx]
        if (
            use_int8
            and checkpoint_policy is not None
            and (c_idx + 1) < num_chunks
            and ((c_idx + 1) % checkpoint_policy.anchor_every_n_chunks != 0)
        ):
            h = _mlx_fake_quant_int8_g64(h, seed=checkpoint_policy.seed, chunk_idx=c_idx)

    y_all = mx.transpose(mx.stack(y_chunks, axis=1), (0, 1, 3, 2, 4)).reshape(
        bsz, t_pad, nheads, head_dim
    )[:, :seq_len, :, :]

    if D is not None:
        D_f32 = D.astype(mx.float32)
        if D_f32.ndim == 1:
            y_all = y_all + D_f32.reshape(1, 1, nheads, 1) * x_f32
        else:
            y_all = y_all + D_f32.reshape(1, 1, nheads, head_dim) * x_f32
    if z is not None:
        y_all = y_all * _mlx_silu(z.astype(mx.float32))

    out = y_all.astype(orig_dtype)
    if return_final_state:
        fin_dt = initial_state.dtype if initial_state is not None else orig_dtype
        return out, h.astype(fin_dt)
    return out


def ref_mamba2_step(
    x: Any,
    dt: Any,
    A: Any,
    B: Any,
    C: Any,
    state: Any,
    D: Any | None = None,
    z: Any | None = None,
    *,
    dt_bias: Any | None = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = (0.0, math.inf),
) -> tuple[Any, Any]:
    """Reference single-step Mamba-2 SSD recurrent decode update in fp32."""
    fw = _detect_framework(x)
    squeeze_seq = int(x.ndim) == 4

    if fw == "torch":
        import torch
        import torch.nn.functional as F

        orig_dtype = x.dtype
        acc_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
        x_3d = x[:, 0] if squeeze_seq else x
        dt_2d = dt[:, 0] if int(dt.ndim) == 3 else dt
        B_3d = B[:, 0] if int(B.ndim) == 4 else B
        C_3d = C[:, 0] if int(C.ndim) == 4 else C
        z_3d = (z[:, 0] if int(z.ndim) == 4 else z) if z is not None else None

        nheads = int(x_3d.shape[1])
        ngroups = int(B_3d.shape[1])
        heads_per_group = nheads // ngroups

        x_acc = x_3d.to(acc_dtype)
        dt_eff = _torch_preprocess_dt(dt_2d, dt_bias, dt_softplus, dt_limit, acc_dtype)
        B_exp = (
            B_3d.to(acc_dtype).repeat_interleave(heads_per_group, dim=1)
            if heads_per_group > 1
            else B_3d.to(acc_dtype)
        )
        C_exp = (
            C_3d.to(acc_dtype).repeat_interleave(heads_per_group, dim=1)
            if heads_per_group > 1
            else C_3d.to(acc_dtype)
        )
        decay = torch.exp(torch.clamp(dt_eff * A.to(acc_dtype).unsqueeze(0), min=-88.0, max=0.0))
        h_new = decay.unsqueeze(-1).unsqueeze(-1) * state.to(acc_dtype) + (
            dt_eff.unsqueeze(-1) * x_acc
        ).unsqueeze(-1) * B_exp.unsqueeze(-2)
        y_raw = (h_new * C_exp.unsqueeze(-2)).sum(dim=-1)
        if D is not None:
            D_acc = D.to(acc_dtype)
            y_raw = y_raw + (
                D_acc.view(1, nheads, 1) * x_acc if D_acc.ndim == 1 else D_acc.unsqueeze(0) * x_acc
            )
        if z_3d is not None:
            y_raw = y_raw * F.silu(z_3d.to(acc_dtype))
        out = y_raw.to(orig_dtype)
        return (out.unsqueeze(1) if squeeze_seq else out), h_new.to(state.dtype)

    import mlx.core as mx

    mx_dtype = x.dtype
    x_3d_mx = x[:, 0] if squeeze_seq else x
    dt_2d_mx = dt[:, 0] if int(dt.ndim) == 3 else dt
    B_3d_mx = B[:, 0] if int(B.ndim) == 4 else B
    C_3d_mx = C[:, 0] if int(C.ndim) == 4 else C
    z_3d_mx = (z[:, 0] if int(z.ndim) == 4 else z) if z is not None else None

    nheads = int(x_3d_mx.shape[1])
    ngroups = int(B_3d_mx.shape[1])
    heads_per_group = nheads // ngroups

    x_f32 = x_3d_mx.astype(mx.float32)
    dt_eff_mx = _mlx_preprocess_dt(dt_2d_mx, dt_bias, dt_softplus, dt_limit)
    B_exp_mx = (
        mx.repeat(B_3d_mx.astype(mx.float32), heads_per_group, axis=1)
        if heads_per_group > 1
        else B_3d_mx.astype(mx.float32)
    )
    C_exp_mx = (
        mx.repeat(C_3d_mx.astype(mx.float32), heads_per_group, axis=1)
        if heads_per_group > 1
        else C_3d_mx.astype(mx.float32)
    )
    decay_mx = mx.exp(mx.clip(dt_eff_mx * A.astype(mx.float32)[None, :], -88.0, 0.0))
    h_new_mx = (
        decay_mx[:, :, None, None] * state.astype(mx.float32)
        + (dt_eff_mx[:, :, None] * x_f32)[:, :, :, None] * B_exp_mx[:, :, None, :]
    )
    y_raw_mx = mx.sum(h_new_mx * C_exp_mx[:, :, None, :], axis=-1)
    if D is not None:
        D_f32 = D.astype(mx.float32)
        y_raw_mx = y_raw_mx + (
            D_f32.reshape(1, nheads, 1) * x_f32 if D_f32.ndim == 1 else D_f32[None, :, :] * x_f32
        )
    if z_3d_mx is not None:
        y_raw_mx = y_raw_mx * _mlx_silu(z_3d_mx.astype(mx.float32))
    out_mx = y_raw_mx.astype(mx_dtype)
    return (mx.expand_dims(out_mx, axis=1) if squeeze_seq else out_mx), h_new_mx.astype(state.dtype)


def ref_mamba2_ssd(
    x: Any,
    dt: Any,
    A: Any,
    B: Any,
    C: Any,
    D: Any | None = None,
    z: Any | None = None,
    *,
    dt_bias: Any | None = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = (0.0, math.inf),
    initial_state: Any | None = None,
    return_final_state: bool = False,
    chunk_size: int = 64,
    cu_seqlens: Any | None = None,
    seq_idx: Any | None = None,
    checkpoint_policy: CheckpointPolicy | None = None,
) -> Any:
    """Reference Mamba-2 Chunked SSD with fp32 state accumulation."""
    if x is None:
        raise UnsupportedConfigurationError(
            "mamba2_ssd requires valid tensor arguments.",
            op="mamba2_ssd",
            reason="none_input",
        )
    fw = _detect_framework(x)
    if chunk_size < 64 or chunk_size % 64 != 0:
        raise UnsupportedConfigurationError(
            f"chunk_size must be a positive multiple of 64, got {chunk_size}.",
            op="mamba2_ssd",
            framework=fw,
            reason="invalid_chunk_size",
        )
    if cu_seqlens is not None and seq_idx is not None:
        raise InvalidInputLayoutError("cu_seqlens and seq_idx are mutually exclusive.")

    if cu_seqlens is None and seq_idx is None:
        if fw == "torch":
            return _torch_mamba2_ssd_dense(
                x,
                dt,
                A,
                B,
                C,
                D,
                z,
                dt_bias=dt_bias,
                dt_softplus=dt_softplus,
                dt_limit=dt_limit,
                initial_state=initial_state,
                return_final_state=return_final_state,
                checkpoint_policy=checkpoint_policy,
            )
        return _mlx_mamba2_ssd_dense(
            x,
            dt,
            A,
            B,
            C,
            D,
            z,
            dt_bias=dt_bias,
            dt_softplus=dt_softplus,
            dt_limit=dt_limit,
            initial_state=initial_state,
            return_final_state=return_final_state,
            checkpoint_policy=checkpoint_policy,
        )

    bsz, seq_len, nheads, head_dim = (int(d) for d in x.shape)
    d_state = int(B.shape[3])

    if cu_seqlens is not None:
        if bsz != 1:
            raise InvalidInputLayoutError("cu_seqlens requires batch size == 1.")
        if fw == "torch":
            import torch

            cu_list = [int(v) for v in cu_seqlens.detach().cpu().tolist()]
            num_seqs = len(cu_list) - 1
            valid_cu = (
                len(cu_list) >= 1
                and cu_list[0] == 0
                and cu_list[-1] <= seq_len
                and all(cu_list[i + 1] >= cu_list[i] for i in range(num_seqs))
            )
            if not valid_cu:
                out_z = torch.zeros_like(x)
                if return_final_state:
                    fin_z = torch.zeros(
                        (max(num_seqs, 0), nheads, head_dim, d_state),
                        dtype=x.dtype,
                        device=x.device,
                    )
                    return out_z, fin_z
                return out_z

            outs: list[Any] = []
            fins: list[Any] = []
            for s in range(num_seqs):
                st, en = cu_list[s], cu_list[s + 1]
                init_s = initial_state[s : s + 1] if initial_state is not None else None
                z_s = z[:, st:en] if z is not None else None
                res_s = _torch_mamba2_ssd_dense(
                    x[:, st:en],
                    dt[:, st:en],
                    A,
                    B[:, st:en],
                    C[:, st:en],
                    D,
                    z_s,
                    dt_bias=dt_bias,
                    dt_softplus=dt_softplus,
                    dt_limit=dt_limit,
                    initial_state=init_s,
                    return_final_state=return_final_state,
                    checkpoint_policy=checkpoint_policy,
                )
                if return_final_state:
                    outs.append(res_s[0])
                    fins.append(res_s[1])
                else:
                    outs.append(res_s)
            if cu_list[-1] < seq_len:
                outs.append(
                    torch.zeros(
                        (1, seq_len - cu_list[-1], nheads, head_dim),
                        dtype=x.dtype,
                        device=x.device,
                    )
                )
            out_cat = torch.cat(outs, dim=1) if outs else torch.zeros_like(x)
            if return_final_state:
                fin_cat = (
                    torch.cat(fins, dim=0)
                    if fins
                    else torch.zeros((0, nheads, head_dim, d_state), dtype=x.dtype, device=x.device)
                )
                return out_cat, fin_cat
            return out_cat

        import mlx.core as mx

        cu_list = [int(v) for v in cu_seqlens.tolist()]
        num_seqs = len(cu_list) - 1
        valid_cu = (
            len(cu_list) >= 1
            and cu_list[0] == 0
            and cu_list[-1] <= seq_len
            and all(cu_list[i + 1] >= cu_list[i] for i in range(num_seqs))
        )
        if not valid_cu:
            out_z_mx = mx.zeros_like(x)
            if return_final_state:
                fin_z_mx = mx.zeros((max(num_seqs, 0), nheads, head_dim, d_state), dtype=x.dtype)
                return out_z_mx, fin_z_mx
            return out_z_mx

        outs_mx: list[Any] = []
        fins_mx: list[Any] = []
        for s in range(num_seqs):
            st, en = cu_list[s], cu_list[s + 1]
            init_s = initial_state[s : s + 1] if initial_state is not None else None
            z_s = z[:, st:en] if z is not None else None
            res_s = _mlx_mamba2_ssd_dense(
                x[:, st:en],
                dt[:, st:en],
                A,
                B[:, st:en],
                C[:, st:en],
                D,
                z_s,
                dt_bias=dt_bias,
                dt_softplus=dt_softplus,
                dt_limit=dt_limit,
                initial_state=init_s,
                return_final_state=return_final_state,
                checkpoint_policy=checkpoint_policy,
            )
            if return_final_state:
                outs_mx.append(res_s[0])
                fins_mx.append(res_s[1])
            else:
                outs_mx.append(res_s)
        if cu_list[-1] < seq_len:
            outs_mx.append(mx.zeros((1, seq_len - cu_list[-1], nheads, head_dim), dtype=x.dtype))
        out_cat_mx = mx.concatenate(outs_mx, axis=1) if outs_mx else mx.zeros_like(x)
        if return_final_state:
            fin_cat_mx = (
                mx.concatenate(fins_mx, axis=0)
                if fins_mx
                else mx.zeros((0, nheads, head_dim, d_state), dtype=x.dtype)
            )
            return out_cat_mx, fin_cat_mx
        return out_cat_mx

    # 2D seq_idx path
    assert seq_idx is not None
    if fw == "torch":
        import torch

        sid_list = seq_idx.detach().cpu().tolist()
        num_s = int(initial_state.shape[0]) if initial_state is not None else bsz
        fin_list: list[Any] = [
            initial_state[s : s + 1]
            if initial_state is not None
            else torch.zeros((1, nheads, head_dim, d_state), dtype=x.dtype, device=x.device)
            for s in range(num_s)
        ]
        batch_outs: list[Any] = []
        for b_i in range(bsz):
            row_ids = [int(v) for v in sid_list[b_i]]
            tok_outs: list[Any] = []
            t_i = 0
            while t_i < seq_len:
                s_id = row_ids[t_i]
                t_end = t_i + 1
                while t_end < seq_len and row_ids[t_end] == s_id:
                    t_end += 1
                if s_id < 0 or s_id > 0x7FFFFFFF or (initial_state is not None and s_id >= num_s):
                    tok_outs.append(
                        torch.zeros(
                            (1, t_end - t_i, nheads, head_dim),
                            dtype=x.dtype,
                            device=x.device,
                        )
                    )
                    if initial_state is None and t_end == seq_len:
                        fin_list[b_i] = torch.zeros(
                            (1, nheads, head_dim, d_state), dtype=x.dtype, device=x.device
                        )
                else:
                    init_seg = initial_state[s_id : s_id + 1] if initial_state is not None else None
                    z_seg = z[b_i : b_i + 1, t_i:t_end] if z is not None else None
                    out_seg, fin_seg = _torch_mamba2_ssd_dense(
                        x[b_i : b_i + 1, t_i:t_end],
                        dt[b_i : b_i + 1, t_i:t_end],
                        A,
                        B[b_i : b_i + 1, t_i:t_end],
                        C[b_i : b_i + 1, t_i:t_end],
                        D,
                        z_seg,
                        dt_bias=dt_bias,
                        dt_softplus=dt_softplus,
                        dt_limit=dt_limit,
                        initial_state=init_seg,
                        return_final_state=True,
                        checkpoint_policy=checkpoint_policy,
                    )
                    tok_outs.append(out_seg)
                    if initial_state is not None:
                        fin_list[s_id] = fin_seg
                    elif t_end == seq_len:
                        fin_list[b_i] = fin_seg
                t_i = t_end
            batch_outs.append(
                torch.cat(tok_outs, dim=1)
                if tok_outs
                else torch.zeros((1, 0, nheads, head_dim), dtype=x.dtype, device=x.device)
            )
        out_all_t = torch.cat(batch_outs, dim=0)
        if return_final_state:
            fin_all_t = (
                torch.cat(fin_list, dim=0)
                if fin_list
                else torch.zeros((0, nheads, head_dim, d_state), dtype=x.dtype, device=x.device)
            )
            return out_all_t, fin_all_t
        return out_all_t

    import mlx.core as mx

    sid_list = seq_idx.tolist()
    num_s = int(initial_state.shape[0]) if initial_state is not None else bsz
    fin_list_mx: list[Any] = [
        initial_state[s : s + 1]
        if initial_state is not None
        else mx.zeros((1, nheads, head_dim, d_state), dtype=x.dtype)
        for s in range(num_s)
    ]
    batch_outs_mx: list[Any] = []
    for b_i in range(bsz):
        row_ids = [int(v) for v in sid_list[b_i]]
        tok_outs_mx: list[Any] = []
        t_i = 0
        while t_i < seq_len:
            s_id = row_ids[t_i]
            t_end = t_i + 1
            while t_end < seq_len and row_ids[t_end] == s_id:
                t_end += 1
            if s_id < 0 or s_id > 0x7FFFFFFF or (initial_state is not None and s_id >= num_s):
                tok_outs_mx.append(mx.zeros((1, t_end - t_i, nheads, head_dim), dtype=x.dtype))
                if initial_state is None and t_end == seq_len:
                    fin_list_mx[b_i] = mx.zeros((1, nheads, head_dim, d_state), dtype=x.dtype)
            else:
                init_seg = initial_state[s_id : s_id + 1] if initial_state is not None else None
                z_seg = z[b_i : b_i + 1, t_i:t_end] if z is not None else None
                out_seg, fin_seg = _mlx_mamba2_ssd_dense(
                    x[b_i : b_i + 1, t_i:t_end],
                    dt[b_i : b_i + 1, t_i:t_end],
                    A,
                    B[b_i : b_i + 1, t_i:t_end],
                    C[b_i : b_i + 1, t_i:t_end],
                    D,
                    z_seg,
                    dt_bias=dt_bias,
                    dt_softplus=dt_softplus,
                    dt_limit=dt_limit,
                    initial_state=init_seg,
                    return_final_state=True,
                    checkpoint_policy=checkpoint_policy,
                )
                tok_outs_mx.append(out_seg)
                if initial_state is not None:
                    fin_list_mx[s_id] = fin_seg
                elif t_end == seq_len:
                    fin_list_mx[b_i] = fin_seg
            t_i = t_end
        batch_outs_mx.append(
            mx.concatenate(tok_outs_mx, axis=1)
            if tok_outs_mx
            else mx.zeros((1, 0, nheads, head_dim), dtype=x.dtype)
        )
    out_all_mx = mx.concatenate(batch_outs_mx, axis=0)
    if return_final_state:
        fin_all_mx = (
            mx.concatenate(fin_list_mx, axis=0)
            if fin_list_mx
            else mx.zeros((0, nheads, head_dim, d_state), dtype=x.dtype)
        )
        return out_all_mx, fin_all_mx
    return out_all_mx


# =============================================================================
# 5. Gated DeltaNet Chunked WY & Single-Step Decode
# =============================================================================


def _torch_gated_deltanet_dense(
    q: Any,
    k: Any,
    v: Any,
    g: Any,
    beta: Any,
    *,
    scale: float | None,
    initial_state: Any | None,
    return_final_state: bool,
    use_qk_l2norm_in_kernel: bool,
    checkpoint_policy: CheckpointPolicy | None,
) -> Any:
    import torch
    import torch.nn.functional as F

    orig_dtype = v.dtype
    acc_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    bsz, seq_len, h_k, k_dim = (int(d) for d in q.shape)
    h_v, v_dim = int(v.shape[2]), int(v.shape[3])
    heads_per_group = h_v // h_k
    eff_scale = (k_dim**-0.5) if scale is None else float(scale)

    if seq_len == 0:
        empty_out = torch.empty_like(v)
        if return_final_state:
            fin = (
                initial_state.clone()
                if initial_state is not None
                else torch.zeros((bsz, h_v, k_dim, v_dim), dtype=orig_dtype, device=v.device)
            )
            return empty_out, fin
        return empty_out

    q_acc = q.to(acc_dtype)
    k_acc = k.to(acc_dtype)
    v_acc = v.to(acc_dtype)
    g_acc = torch.clamp(g.to(acc_dtype), min=-88.0, max=0.0)
    beta_acc = beta.to(acc_dtype)

    if use_qk_l2norm_in_kernel:
        q_acc = q_acc * torch.rsqrt(q_acc.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
        k_acc = k_acc * torch.rsqrt(k_acc.pow(2).sum(dim=-1, keepdim=True) + 1e-6)

    q_scaled = q_acc * eff_scale
    if heads_per_group > 1:
        q_scaled = q_scaled.repeat_interleave(heads_per_group, dim=2)
        k_acc = k_acc.repeat_interleave(heads_per_group, dim=2)

    hw_chunk = 64
    pad_len = (hw_chunk - (seq_len % hw_chunk)) % hw_chunk
    t_pad = seq_len + pad_len
    num_chunks = t_pad // hw_chunk

    if pad_len > 0:
        q_pad = F.pad(q_scaled, (0, 0, 0, 0, 0, pad_len))
        k_pad = F.pad(k_acc, (0, 0, 0, 0, 0, pad_len))
        v_pad = F.pad(v_acc, (0, 0, 0, 0, 0, pad_len))
        g_pad = F.pad(g_acc, (0, 0, 0, pad_len))
        beta_pad = F.pad(beta_acc, (0, 0, 0, pad_len))
    else:
        q_pad, k_pad, v_pad, g_pad, beta_pad = q_scaled, k_acc, v_acc, g_acc, beta_acc

    Q_c = q_pad.view(bsz, num_chunks, hw_chunk, h_v, k_dim).permute(0, 1, 3, 2, 4)
    K_c = k_pad.view(bsz, num_chunks, hw_chunk, h_v, k_dim).permute(0, 1, 3, 2, 4)
    V_c = v_pad.view(bsz, num_chunks, hw_chunk, h_v, v_dim).permute(0, 1, 3, 2, 4)
    gamma = torch.cumsum(g_pad.view(bsz, num_chunks, hw_chunk, h_v).permute(0, 1, 3, 2), dim=-1)
    beta_c = beta_pad.view(bsz, num_chunks, hw_chunk, h_v).permute(0, 1, 3, 2)

    idx = torch.arange(hw_chunk, device=q.device)
    strict_mask = idx.unsqueeze(1) > idx.unsqueeze(0)
    incl_mask = idx.unsqueeze(1) >= idx.unsqueeze(0)
    zero_s = torch.zeros((1,), dtype=acc_dtype, device=q.device)

    diff_strict = torch.where(strict_mask, gamma.unsqueeze(-1) - gamma.unsqueeze(-2), zero_s)
    decay_strict = torch.exp(torch.clamp(diff_strict, min=-88.0, max=0.0)) * strict_mask.to(
        acc_dtype
    )

    diff_incl = torch.where(incl_mask, gamma.unsqueeze(-1) - gamma.unsqueeze(-2), zero_s)
    decay_incl = torch.exp(torch.clamp(diff_incl, min=-88.0, max=0.0)) * incl_mask.to(acc_dtype)

    KK = torch.matmul(K_c, K_c.transpose(-1, -2))
    A_mat = beta_c.unsqueeze(-1) * KK * decay_strict

    # Exact forward substitution:
    #   (I + A_mat) @ W_c = diag(beta_c * exp(gamma)) @ K_c
    #   (I + A_mat) @ U_c = diag(beta_c) @ V_c
    exp_gamma_all = torch.exp(torch.clamp(gamma, min=-88.0, max=0.0)).unsqueeze(-1)
    rhs = torch.cat(
        [beta_c.unsqueeze(-1) * exp_gamma_all * K_c, beta_c.unsqueeze(-1) * V_c], dim=-1
    )
    sol = rhs[..., 0:1, :]
    for row_i in range(1, hw_chunk):
        next_row = rhs[..., row_i : row_i + 1, :] - torch.matmul(
            A_mat[..., row_i : row_i + 1, :row_i], sol
        )
        sol = torch.cat([sol, next_row], dim=-2)

    W_c = sol[..., :k_dim]
    U_c = sol[..., k_dim:]
    QK_masked = torch.matmul(Q_c, K_c.transpose(-1, -2)) * decay_incl

    S = (
        initial_state.to(acc_dtype)
        if initial_state is not None
        else torch.zeros((bsz, h_v, k_dim, v_dim), dtype=acc_dtype, device=q.device)
    )
    use_int8 = (
        checkpoint_policy is not None
        and checkpoint_policy.quant_mode == "int8_sym_g64"
        and not get_config().disable_state_quant
    )

    out_chunks: list[Any] = []
    for c_idx in range(num_chunks):
        gam_c = gamma[:, c_idx]
        exp_gam = exp_gamma_all[:, c_idx]
        v_corr = U_c[:, c_idx] - torch.matmul(W_c[:, c_idx], S)
        o_c = torch.matmul(Q_c[:, c_idx] * exp_gam, S) + torch.matmul(QK_masked[:, c_idx], v_corr)
        out_chunks.append(o_c)

        gam_end = gam_c[..., -1]
        k_decay_end = K_c[:, c_idx] * torch.exp(
            torch.clamp(gam_end.unsqueeze(-1) - gam_c, min=-88.0, max=0.0)
        ).unsqueeze(-1)
        S = torch.exp(torch.clamp(gam_end, min=-88.0, max=0.0)).unsqueeze(-1).unsqueeze(
            -1
        ) * S + torch.matmul(k_decay_end.transpose(-1, -2), v_corr)

        if (
            use_int8
            and checkpoint_policy is not None
            and (c_idx + 1) < num_chunks
            and ((c_idx + 1) % checkpoint_policy.anchor_every_n_chunks != 0)
        ):
            S = _torch_fake_quant_int8_g64(S, seed=checkpoint_policy.seed, chunk_idx=c_idx)

    out_all = (
        torch.stack(out_chunks, dim=1)
        .permute(0, 1, 3, 2, 4)
        .reshape(bsz, t_pad, h_v, v_dim)[:, :seq_len, :, :]
    ).to(orig_dtype)

    if return_final_state:
        fin_dt = initial_state.dtype if initial_state is not None else orig_dtype
        return out_all, S.to(fin_dt)
    return out_all


def _mlx_gated_deltanet_dense(
    q: Any,
    k: Any,
    v: Any,
    g: Any,
    beta: Any,
    *,
    scale: float | None,
    initial_state: Any | None,
    return_final_state: bool,
    use_qk_l2norm_in_kernel: bool,
    checkpoint_policy: CheckpointPolicy | None,
) -> Any:
    import mlx.core as mx

    from metal_ssm._mlx_precision import mlx_matmul, use_exact_fp32_matmul

    orig_dtype = v.dtype
    exact_fp32 = use_exact_fp32_matmul(orig_dtype)

    def _mm(a: Any, b: Any) -> Any:
        return mlx_matmul(a, b, exact_fp32=exact_fp32)

    bsz, seq_len, h_k, k_dim = (int(d) for d in q.shape)
    h_v, v_dim = int(v.shape[2]), int(v.shape[3])
    heads_per_group = h_v // h_k
    eff_scale = (k_dim**-0.5) if scale is None else float(scale)

    if seq_len == 0:
        empty_out = mx.zeros_like(v)
        if return_final_state:
            fin = (
                initial_state
                if initial_state is not None
                else mx.zeros((bsz, h_v, k_dim, v_dim), dtype=orig_dtype)
            )
            return empty_out, fin
        return empty_out

    q_f32 = q.astype(mx.float32)
    k_f32 = k.astype(mx.float32)
    v_f32 = v.astype(mx.float32)
    g_f32 = mx.clip(g.astype(mx.float32), -88.0, 0.0)
    beta_f32 = beta.astype(mx.float32)

    if use_qk_l2norm_in_kernel:
        q_f32 = q_f32 * mx.rsqrt(mx.sum(q_f32 * q_f32, axis=-1, keepdims=True) + 1e-6)
        k_f32 = k_f32 * mx.rsqrt(mx.sum(k_f32 * k_f32, axis=-1, keepdims=True) + 1e-6)

    q_scaled = q_f32 * eff_scale
    if heads_per_group > 1:
        q_scaled = mx.repeat(q_scaled, heads_per_group, axis=2)
        k_f32 = mx.repeat(k_f32, heads_per_group, axis=2)

    hw_chunk = 64
    pad_len = (hw_chunk - (seq_len % hw_chunk)) % hw_chunk
    t_pad = seq_len + pad_len
    num_chunks = t_pad // hw_chunk

    if pad_len > 0:
        q_pad = mx.pad(q_scaled, [(0, 0), (0, pad_len), (0, 0), (0, 0)])
        k_pad = mx.pad(k_f32, [(0, 0), (0, pad_len), (0, 0), (0, 0)])
        v_pad = mx.pad(v_f32, [(0, 0), (0, pad_len), (0, 0), (0, 0)])
        g_pad = mx.pad(g_f32, [(0, 0), (0, pad_len), (0, 0)])
        beta_pad = mx.pad(beta_f32, [(0, 0), (0, pad_len), (0, 0)])
    else:
        q_pad, k_pad, v_pad, g_pad, beta_pad = q_scaled, k_f32, v_f32, g_f32, beta_f32

    Q_c = mx.transpose(q_pad.reshape(bsz, num_chunks, hw_chunk, h_v, k_dim), (0, 1, 3, 2, 4))
    K_c = mx.transpose(k_pad.reshape(bsz, num_chunks, hw_chunk, h_v, k_dim), (0, 1, 3, 2, 4))
    V_c = mx.transpose(v_pad.reshape(bsz, num_chunks, hw_chunk, h_v, v_dim), (0, 1, 3, 2, 4))
    gamma = mx.cumsum(
        mx.transpose(g_pad.reshape(bsz, num_chunks, hw_chunk, h_v), (0, 1, 3, 2)),
        axis=-1,
    )
    beta_c = mx.transpose(beta_pad.reshape(bsz, num_chunks, hw_chunk, h_v), (0, 1, 3, 2))

    idx = mx.arange(hw_chunk)
    strict_mask = idx[:, None] > idx[None, :]
    incl_mask = idx[:, None] >= idx[None, :]

    diff_strict = mx.where(strict_mask, gamma[..., :, None] - gamma[..., None, :], 0.0)
    decay_strict = mx.exp(mx.clip(diff_strict, -88.0, 0.0)) * strict_mask.astype(mx.float32)

    diff_incl = mx.where(incl_mask, gamma[..., :, None] - gamma[..., None, :], 0.0)
    decay_incl = mx.exp(mx.clip(diff_incl, -88.0, 0.0)) * incl_mask.astype(mx.float32)

    KK = _mm(K_c, mx.swapaxes(K_c, -1, -2))
    A_mat = mx.expand_dims(beta_c, -1) * KK * decay_strict

    exp_gamma_all = mx.expand_dims(mx.exp(mx.clip(gamma, -88.0, 0.0)), -1)
    rhs = mx.concatenate(
        [mx.expand_dims(beta_c, -1) * exp_gamma_all * K_c, mx.expand_dims(beta_c, -1) * V_c],
        axis=-1,
    )
    sol = rhs[..., 0:1, :]
    for row_i in range(1, hw_chunk):
        next_row = rhs[..., row_i : row_i + 1, :] - _mm(A_mat[..., row_i : row_i + 1, :row_i], sol)
        sol = mx.concatenate([sol, next_row], axis=-2)

    W_c = sol[..., :k_dim]
    U_c = sol[..., k_dim:]
    QK_masked = _mm(Q_c, mx.swapaxes(K_c, -1, -2)) * decay_incl

    S = (
        initial_state.astype(mx.float32)
        if initial_state is not None
        else mx.zeros((bsz, h_v, k_dim, v_dim), dtype=mx.float32)
    )
    use_int8 = (
        checkpoint_policy is not None
        and checkpoint_policy.quant_mode == "int8_sym_g64"
        and not get_config().disable_state_quant
    )

    out_chunks: list[Any] = []
    for c_idx in range(num_chunks):
        gam_c = gamma[:, c_idx]
        exp_gam = exp_gamma_all[:, c_idx]
        v_corr = U_c[:, c_idx] - _mm(W_c[:, c_idx], S)
        o_c = _mm(Q_c[:, c_idx] * exp_gam, S) + _mm(QK_masked[:, c_idx], v_corr)
        out_chunks.append(o_c)

        gam_end = gam_c[..., -1]
        k_decay_end = K_c[:, c_idx] * mx.expand_dims(
            mx.exp(mx.clip(mx.expand_dims(gam_end, -1) - gam_c, -88.0, 0.0)), -1
        )
        S = mx.exp(mx.clip(gam_end, -88.0, 0.0))[:, :, None, None] * S + _mm(
            mx.swapaxes(k_decay_end, -1, -2), v_corr
        )

        if (
            use_int8
            and checkpoint_policy is not None
            and (c_idx + 1) < num_chunks
            and ((c_idx + 1) % checkpoint_policy.anchor_every_n_chunks != 0)
        ):
            S = _mlx_fake_quant_int8_g64(S, seed=checkpoint_policy.seed, chunk_idx=c_idx)

    out_all = mx.transpose(mx.stack(out_chunks, axis=1), (0, 1, 3, 2, 4)).reshape(
        bsz, t_pad, h_v, v_dim
    )[:, :seq_len, :, :]
    out = out_all.astype(orig_dtype)
    if return_final_state:
        fin_dt = initial_state.dtype if initial_state is not None else orig_dtype
        return out, S.astype(fin_dt)
    return out


def ref_gated_deltanet_step(
    q: Any,
    k: Any,
    v: Any,
    g: Any,
    beta: Any,
    state: Any,
    *,
    scale: float | None = None,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[Any, Any]:
    """Reference single-step Gated DeltaNet recurrent decode update in fp32."""
    fw = _detect_framework(q)
    squeeze_seq = int(q.ndim) == 4

    if fw == "torch":
        import torch

        orig_dtype = v.dtype
        acc_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
        q_3d = q[:, 0] if squeeze_seq else q
        k_3d = k[:, 0] if int(k.ndim) == 4 else k
        v_3d = v[:, 0] if int(v.ndim) == 4 else v
        g_2d = g[:, 0] if int(g.ndim) == 3 else g
        beta_2d = beta[:, 0] if int(beta.ndim) == 3 else beta

        h_k, k_dim = int(q_3d.shape[1]), int(q_3d.shape[2])
        h_v = int(v_3d.shape[1])
        heads_per_group = h_v // h_k
        eff_scale = (k_dim**-0.5) if scale is None else float(scale)

        q_acc = q_3d.to(acc_dtype)
        k_acc = k_3d.to(acc_dtype)
        v_acc = v_3d.to(acc_dtype)
        if use_qk_l2norm_in_kernel:
            q_acc = q_acc * torch.rsqrt(q_acc.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
            k_acc = k_acc * torch.rsqrt(k_acc.pow(2).sum(dim=-1, keepdim=True) + 1e-6)

        q_scaled = q_acc * eff_scale
        if heads_per_group > 1:
            q_scaled = q_scaled.repeat_interleave(heads_per_group, dim=1)
            k_acc = k_acc.repeat_interleave(heads_per_group, dim=1)

        decay = torch.exp(torch.clamp(g_2d.to(acc_dtype), min=-88.0, max=0.0))
        s_decayed = decay.unsqueeze(-1).unsqueeze(-1) * state.to(acc_dtype)
        pred_v = (s_decayed * k_acc.unsqueeze(-1)).sum(dim=-2)
        delta_v = v_acc - pred_v
        s_new = s_decayed + (beta_2d.to(acc_dtype).unsqueeze(-1) * k_acc).unsqueeze(
            -1
        ) * delta_v.unsqueeze(-2)
        out_3d = (s_new * q_scaled.unsqueeze(-1)).sum(dim=-2).to(orig_dtype)
        return (out_3d.unsqueeze(1) if squeeze_seq else out_3d), s_new.to(state.dtype)

    import mlx.core as mx

    mx_dtype = v.dtype
    q_3d_mx = q[:, 0] if squeeze_seq else q
    k_3d_mx = k[:, 0] if int(k.ndim) == 4 else k
    v_3d_mx = v[:, 0] if int(v.ndim) == 4 else v
    g_2d_mx = g[:, 0] if int(g.ndim) == 3 else g
    beta_2d_mx = beta[:, 0] if int(beta.ndim) == 3 else beta

    h_k, k_dim = int(q_3d_mx.shape[1]), int(q_3d_mx.shape[2])
    h_v = int(v_3d_mx.shape[1])
    heads_per_group = h_v // h_k
    eff_scale = (k_dim**-0.5) if scale is None else float(scale)

    q_f32 = q_3d_mx.astype(mx.float32)
    k_f32 = k_3d_mx.astype(mx.float32)
    v_f32 = v_3d_mx.astype(mx.float32)
    if use_qk_l2norm_in_kernel:
        q_f32 = q_f32 * mx.rsqrt(mx.sum(q_f32 * q_f32, axis=-1, keepdims=True) + 1e-6)
        k_f32 = k_f32 * mx.rsqrt(mx.sum(k_f32 * k_f32, axis=-1, keepdims=True) + 1e-6)

    q_scaled_mx = q_f32 * eff_scale
    if heads_per_group > 1:
        q_scaled_mx = mx.repeat(q_scaled_mx, heads_per_group, axis=1)
        k_f32 = mx.repeat(k_f32, heads_per_group, axis=1)

    decay_mx = mx.exp(mx.clip(g_2d_mx.astype(mx.float32), -88.0, 0.0))
    s_decayed_mx = decay_mx[:, :, None, None] * state.astype(mx.float32)
    pred_v_mx = mx.sum(s_decayed_mx * k_f32[:, :, :, None], axis=-2)
    delta_v_mx = v_f32 - pred_v_mx
    s_new_mx = (
        s_decayed_mx
        + (beta_2d_mx.astype(mx.float32)[:, :, None] * k_f32)[:, :, :, None]
        * delta_v_mx[:, :, None, :]
    )
    out_3d_mx = mx.sum(s_new_mx * q_scaled_mx[:, :, :, None], axis=-2).astype(mx_dtype)
    return (mx.expand_dims(out_3d_mx, axis=1) if squeeze_seq else out_3d_mx), s_new_mx.astype(
        state.dtype
    )


def ref_gated_deltanet_block_step(
    qkv: Any,
    a: Any,
    b: Any,
    conv_state: Any,
    state: Any,
    conv_weight: Any,
    conv_bias: Any | None = None,
    gate: Any | None = None,
    *,
    A: Any | None = None,
    dt_bias: Any | None = None,
    beta_sigmoid: bool = True,
    beta_scale: float = 1.0,
    conv_activation: ActivationMode = "silu",
    scale: float | None = None,
    use_qk_l2norm_in_kernel: bool = True,
    rmsnorm: bool = True,
    norm_weight: Any | None = None,
    norm_eps: float = 1e-5,
) -> tuple[Any, Any, Any]:
    """Reference Gated DeltaNet block decode step: conv update, delta rule and gated RMSNorm.

    ``qkv`` is ``[q | k | v]`` of shape ``(B, 2 * H_k * K + H_v * V)`` before the short
    convolution. Returns ``(out, next_conv_state, next_state)`` with ``out`` of shape
    ``(B, H_v * V)``. Intermediates stay in fp32, as they do in the fused kernel.
    """
    fw = _detect_framework(qkv)
    batch = int(qkv.shape[0])
    h_v, k_dim, v_dim = (int(d) for d in state.shape[1:])
    val_dim = h_v * v_dim
    key_dim = (int(qkv.shape[-1]) - val_dim) // 2
    h_k = key_dim // k_dim

    if fw == "torch":
        import torch
        import torch.nn.functional as F

        def f32(t: Any) -> Any:
            return t.to(torch.float32)

        def cast(t: Any, like: Any) -> Any:
            return t.to(like.dtype)

        def silu(t: Any) -> Any:
            return t * torch.sigmoid(t)

        def sigmoid(t: Any) -> Any:
            return torch.sigmoid(t)

        def softplus(t: Any) -> Any:
            return F.softplus(t)

    else:
        import mlx.core as mx

        def f32(t: Any) -> Any:
            return t.astype(mx.float32)

        def cast(t: Any, like: Any) -> Any:
            return t.astype(like.dtype)

        def silu(t: Any) -> Any:
            return _mlx_silu(t)

        def sigmoid(t: Any) -> Any:
            return mx.sigmoid(t)

        def softplus(t: Any) -> Any:
            return mx.logaddexp(t, mx.zeros_like(t))

    # State bits roll forward in the I/O dtype; the convolved values stay in fp32.
    _, next_conv = ref_causal_conv1d_update(
        qkv, conv_state, conv_weight, conv_bias, activation=conv_activation
    )
    qkv_c, _ = ref_causal_conv1d_update(
        f32(qkv),
        f32(conv_state),
        f32(conv_weight),
        f32(conv_bias) if conv_bias is not None else None,
        activation=conv_activation,
    )
    g = f32(a)
    if A is not None:
        raw = g + f32(dt_bias) if dt_bias is not None else g
        g = f32(A) * softplus(raw)
    beta = f32(b)
    if beta_sigmoid:
        beta = sigmoid(beta)
    beta = beta * beta_scale

    out, next_state = ref_gated_deltanet_step(
        qkv_c[:, :key_dim].reshape(batch, h_k, k_dim),
        qkv_c[:, key_dim : 2 * key_dim].reshape(batch, h_k, k_dim),
        qkv_c[:, 2 * key_dim :].reshape(batch, h_v, v_dim),
        g,
        beta,
        f32(state),
        scale=scale,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
    )
    out = out.reshape(batch, val_dim)
    gate_f32 = f32(gate) if gate is not None else None
    if rmsnorm:
        w = None
        if norm_weight is not None:
            w = f32(norm_weight)
            if int(w.shape[0]) == v_dim and h_v > 1:
                w = w.repeat(h_v) if fw == "torch" else mx.tile(w, h_v)
        out = ref_rmsnorm_gated(
            out, gate_f32, w, eps=norm_eps, group_size=v_dim, norm_before_gate=True
        )
    elif gate_f32 is not None:
        out = out * silu(gate_f32)
    return cast(out, qkv), next_conv, cast(next_state, state)


def ref_kimi_delta_attention(
    q: Any,
    k: Any,
    v: Any,
    g: Any,
    beta: Any,
    *,
    scale: float | None = None,
    initial_state: Any | None = None,
    return_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
) -> Any:
    """Reference Kimi Delta Attention: the fp32 recurrence, one token at a time."""
    fw = _detect_framework(q)
    batch, seq_len, heads, k_dim = (int(d) for d in q.shape)
    v_dim = int(v.shape[3])
    exp: Any
    stack: Any
    state: Any
    if fw == "torch":
        import torch

        def f32(t: Any) -> Any:
            return t.to(torch.float32)

        exp, stack = torch.exp, torch.stack
        state = q.new_zeros((batch, heads, k_dim, v_dim), dtype=torch.float32)
    else:
        import mlx.core as mx

        def f32(t: Any) -> Any:
            return t.astype(mx.float32)

        exp, stack = mx.exp, mx.stack
        state = mx.zeros((batch, heads, k_dim, v_dim), dtype=mx.float32)
    if initial_state is not None:
        state = f32(initial_state)
    qf, kf, vf, gf, bf = (f32(t) for t in (q, k, v, g, beta))
    if use_qk_l2norm_in_kernel:
        qf = qf * ((qf * qf).sum(-1)[..., None] + 1e-6) ** -0.5
        kf = kf * ((kf * kf).sum(-1)[..., None] + 1e-6) ** -0.5
    qf = qf * (k_dim**-0.5 if scale is None else scale)

    outs = []
    for t in range(seq_len):
        state = state * exp(gf[:, t])[..., None]
        kt = kf[:, t][..., None]
        delta = (vf[:, t] - (state * kt).sum(-2)) * bf[:, t][..., None]
        state = state + kt * delta[:, :, None]
        outs.append((state * qf[:, t][..., None]).sum(-2))
    out: Any = stack(outs, 1) if outs else f32(v)
    out = out.to(v.dtype) if fw == "torch" else out.astype(v.dtype)
    return (out, state) if return_final_state else out


def ref_kimi_delta_attention_block_step(
    qkv: Any,
    f: Any,
    b: Any,
    conv_state: Any,
    state: Any,
    conv_weight: Any,
    conv_bias: Any | None = None,
    gate: Any | None = None,
    *,
    decay_rate: Any | None = None,
    dt_bias: Any | None = None,
    decay_lower_bound: float | None = None,
    beta_sigmoid: bool = True,
    conv_activation: ActivationMode = "silu",
    scale: float | None = None,
    use_qk_l2norm_in_kernel: bool = True,
    norm_weight: Any | None = None,
    norm_eps: float = 1e-5,
) -> tuple[Any, Any, Any]:
    """Reference Kimi Delta Attention block decode step; see the op for the arguments."""
    fw = _detect_framework(qkv)
    batch, heads, k_dim, v_dim = (int(d) for d in state.shape)
    key_dim = heads * k_dim
    sigmoid: Any
    softplus: Any
    if fw == "torch":
        import torch

        def f32(t: Any) -> Any:
            return t.to(torch.float32)

        sigmoid, softplus = torch.sigmoid, torch.nn.functional.softplus
    else:
        import mlx.core as mx

        def f32(t: Any) -> Any:
            return t.astype(mx.float32)

        def mx_softplus(t: Any) -> Any:
            return mx.logaddexp(t, mx.zeros_like(t))

        sigmoid, softplus = mx.sigmoid, mx_softplus

    # State bits roll forward in the I/O dtype; the convolved values stay in fp32.
    _, next_conv = ref_causal_conv1d_update(
        qkv, conv_state, conv_weight, conv_bias, activation=conv_activation
    )
    qkv_c, _ = ref_causal_conv1d_update(
        f32(qkv),
        f32(conv_state),
        f32(conv_weight),
        f32(conv_bias) if conv_bias is not None else None,
        activation=conv_activation,
    )
    g = f32(f)
    if decay_rate is not None:
        if dt_bias is not None:
            g = g + f32(dt_bias)
        rate = f32(decay_rate)[:, None]
        g = g.reshape(batch, heads, k_dim)
        if decay_lower_bound is None:
            g = -rate * softplus(g)
        else:
            g = decay_lower_bound * sigmoid(rate * g)
    beta = sigmoid(f32(b)) if beta_sigmoid else f32(b)
    out, next_state = ref_kimi_delta_attention(
        qkv_c[:, :key_dim].reshape(batch, 1, heads, k_dim),
        qkv_c[:, key_dim : 2 * key_dim].reshape(batch, 1, heads, k_dim),
        qkv_c[:, 2 * key_dim :].reshape(batch, 1, heads, v_dim),
        g.reshape(batch, 1, heads, k_dim),
        beta[:, None],
        scale=scale,
        initial_state=state,
        return_final_state=True,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
    )
    out = out * ((out * out).mean(-1)[..., None] + norm_eps) ** -0.5
    if norm_weight is not None:
        out = out * f32(norm_weight)
    out = out.reshape(batch, heads * v_dim)
    if gate is not None:
        out = out * sigmoid(f32(gate))
    out = out.to(qkv.dtype) if fw == "torch" else out.astype(qkv.dtype)
    return out, next_conv, next_state


def ref_gated_deltanet(
    q: Any,
    k: Any,
    v: Any,
    g: Any,
    beta: Any,
    *,
    scale: float | None = None,
    initial_state: Any | None = None,
    return_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    chunk_size: int = 64,
    cu_seqlens: Any | None = None,
    checkpoint_policy: CheckpointPolicy | None = None,
) -> Any:
    """Reference Chunked Gated DeltaNet with fp32 WY Householder solve."""
    if q is None:
        raise UnsupportedConfigurationError(
            "gated_deltanet requires valid tensor arguments.",
            op="gated_deltanet",
            reason="none_input",
        )
    fw = _detect_framework(q)
    if chunk_size < 64 or chunk_size % 64 != 0:
        raise UnsupportedConfigurationError(
            f"chunk_size must be a positive multiple of 64, got {chunk_size}.",
            op="gated_deltanet",
            framework=fw,
            reason="invalid_chunk_size",
        )

    if cu_seqlens is None:
        if fw == "torch":
            return _torch_gated_deltanet_dense(
                q,
                k,
                v,
                g,
                beta,
                scale=scale,
                initial_state=initial_state,
                return_final_state=return_final_state,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                checkpoint_policy=checkpoint_policy,
            )
        return _mlx_gated_deltanet_dense(
            q,
            k,
            v,
            g,
            beta,
            scale=scale,
            initial_state=initial_state,
            return_final_state=return_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            checkpoint_policy=checkpoint_policy,
        )

    bsz, seq_len, _hk, k_dim = (int(d) for d in q.shape)
    h_v, v_dim = int(v.shape[2]), int(v.shape[3])
    if bsz != 1:
        raise InvalidInputLayoutError("cu_seqlens requires batch size == 1.")

    if fw == "torch":
        import torch

        cu_list = [int(val) for val in cu_seqlens.detach().cpu().tolist()]
        num_seqs = len(cu_list) - 1
        valid_cu = (
            len(cu_list) >= 1
            and cu_list[0] == 0
            and cu_list[-1] <= seq_len
            and all(cu_list[i + 1] >= cu_list[i] for i in range(num_seqs))
        )
        if not valid_cu:
            out_z = torch.zeros_like(v)
            if return_final_state:
                fin_z = torch.zeros(
                    (max(num_seqs, 0), h_v, k_dim, v_dim),
                    dtype=v.dtype,
                    device=v.device,
                )
                return out_z, fin_z
            return out_z

        outs: list[Any] = []
        fins: list[Any] = []
        for s in range(num_seqs):
            st, en = cu_list[s], cu_list[s + 1]
            init_s = initial_state[s : s + 1] if initial_state is not None else None
            res_s = _torch_gated_deltanet_dense(
                q[:, st:en],
                k[:, st:en],
                v[:, st:en],
                g[:, st:en],
                beta[:, st:en],
                scale=scale,
                initial_state=init_s,
                return_final_state=return_final_state,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                checkpoint_policy=checkpoint_policy,
            )
            if return_final_state:
                outs.append(res_s[0])
                fins.append(res_s[1])
            else:
                outs.append(res_s)
        if cu_list[-1] < seq_len:
            outs.append(
                torch.zeros(
                    (1, seq_len - cu_list[-1], h_v, v_dim),
                    dtype=v.dtype,
                    device=v.device,
                )
            )
        out_cat = torch.cat(outs, dim=1) if outs else torch.zeros_like(v)
        if return_final_state:
            fin_cat = (
                torch.cat(fins, dim=0)
                if fins
                else torch.zeros((0, h_v, k_dim, v_dim), dtype=v.dtype, device=v.device)
            )
            return out_cat, fin_cat
        return out_cat

    import mlx.core as mx

    cu_list = [int(val) for val in cu_seqlens.tolist()]
    num_seqs = len(cu_list) - 1
    valid_cu = (
        len(cu_list) >= 1
        and cu_list[0] == 0
        and cu_list[-1] <= seq_len
        and all(cu_list[i + 1] >= cu_list[i] for i in range(num_seqs))
    )
    if not valid_cu:
        out_z_mx = mx.zeros_like(v)
        if return_final_state:
            fin_z_mx = mx.zeros((max(num_seqs, 0), h_v, k_dim, v_dim), dtype=v.dtype)
            return out_z_mx, fin_z_mx
        return out_z_mx

    outs_mx: list[Any] = []
    fins_mx: list[Any] = []
    for s in range(num_seqs):
        st, en = cu_list[s], cu_list[s + 1]
        init_s = initial_state[s : s + 1] if initial_state is not None else None
        res_s = _mlx_gated_deltanet_dense(
            q[:, st:en],
            k[:, st:en],
            v[:, st:en],
            g[:, st:en],
            beta[:, st:en],
            scale=scale,
            initial_state=init_s,
            return_final_state=return_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            checkpoint_policy=checkpoint_policy,
        )
        if return_final_state:
            outs_mx.append(res_s[0])
            fins_mx.append(res_s[1])
        else:
            outs_mx.append(res_s)
    if cu_list[-1] < seq_len:
        outs_mx.append(mx.zeros((1, seq_len - cu_list[-1], h_v, v_dim), dtype=v.dtype))
    out_cat_mx = mx.concatenate(outs_mx, axis=1) if outs_mx else mx.zeros_like(v)
    if return_final_state:
        fin_cat_mx = (
            mx.concatenate(fins_mx, axis=0)
            if fins_mx
            else mx.zeros((0, h_v, k_dim, v_dim), dtype=v.dtype)
        )
        return out_cat_mx, fin_cat_mx
    return out_cat_mx


def _dequant_uint4_asym_g64_gemv(
    u_in: Any,
    qweight: Any,
    w_scales: Any,
    w_zeros: Any,
    out_rows: int,
) -> Any:
    fw = _detect_framework(u_in)
    d_in = int(u_in.shape[1])
    groups_in = d_in // 64
    if fw == "torch":
        import torch

        qw_u8 = qweight.contiguous().view(torch.uint8)[:out_rows]
        q0 = (qw_u8 & 0x0F).to(torch.float32)
        q1 = ((qw_u8 >> 4) & 0x0F).to(torch.float32)
        q_vals = torch.stack([q0, q1], dim=-1).reshape(out_rows, groups_in, 64)
        sc = w_scales[:out_rows].to(torch.float32).unsqueeze(-1)
        zp = w_zeros[:out_rows].to(torch.float32).unsqueeze(-1)
        w_f32 = (q_vals * sc + zp).reshape(out_rows, d_in)
        return torch.matmul(u_in.to(torch.float32), w_f32.t())

    import mlx.core as mx

    qw_mx = mx.contiguous(qweight).view(mx.uint8)[:out_rows]
    q0_mx = (qw_mx & 0x0F).astype(mx.float32)
    q1_mx = ((qw_mx >> 4) & 0x0F).astype(mx.float32)
    qv_mx = mx.stack([q0_mx, q1_mx], axis=-1).reshape(out_rows, groups_in, 64)
    sc_mx = mx.expand_dims(w_scales[:out_rows].astype(mx.float32), -1)
    zp_mx = mx.expand_dims(w_zeros[:out_rows].astype(mx.float32), -1)
    w_mx = (qv_mx * sc_mx + zp_mx).reshape(out_rows, d_in)
    return mx.matmul(u_in.astype(mx.float32), mx.swapaxes(w_mx, -1, -2))


def ref_mamba2_block_step(
    zxbcdt: Any,
    conv_state: Any,
    ssm_state: Any,
    conv_weight: Any,
    conv_bias: Any | None,
    A: Any,
    D: Any | None = None,
    *,
    dt_bias: Any | None = None,
    dt_softplus: bool = True,
    dt_limit: tuple[float, float] = (0.0, math.inf),
    conv_activation: ActivationMode = "silu",
    rmsnorm: bool = True,
    norm_weight: Any | None = None,
    norm_eps: float = 1e-5,
    norm_group_size: int | None = None,
    norm_before_gate: bool = False,
) -> tuple[Any, Any, Any]:
    """Reference Mamba-2 block decode step: conv update, SSD step, SiLU(z) gate and RMSNorm.

    ``zxbcdt`` is the ``in_proj`` output ``[z | x | B | C | dt]`` of shape
    ``(B, 2 * Dm + 2 * G * N + H)``. Returns ``(y, next_conv_state, next_ssm_state)``.
    Intermediates stay in fp32, as they do in the fused kernel.
    """
    fw = _detect_framework(zxbcdt)
    batch = int(zxbcdt.shape[0])
    nheads, head_dim, d_state = (int(d) for d in ssm_state.shape[1:])
    d_inner = nheads * head_dim
    bc_width = (int(zxbcdt.shape[-1]) - 2 * d_inner - nheads) // 2
    ngroups = bc_width // d_state
    conv_ch = d_inner + 2 * bc_width

    if fw == "torch":
        import torch

        def f32(t: Any) -> Any:
            return t.to(torch.float32)

        def cast(t: Any, like: Any) -> Any:
            return t.to(like.dtype)

        def silu(t: Any) -> Any:
            return t * torch.sigmoid(t)

    else:
        import mlx.core as mx

        def f32(t: Any) -> Any:
            return t.astype(mx.float32)

        def cast(t: Any, like: Any) -> Any:
            return t.astype(like.dtype)

        def silu(t: Any) -> Any:
            return _mlx_silu(t)

    z = f32(zxbcdt[:, :d_inner])
    xbc = zxbcdt[:, d_inner : d_inner + conv_ch]
    dt = f32(zxbcdt[:, d_inner + conv_ch :])
    # State bits roll forward in the I/O dtype; the convolved values stay in fp32.
    _, next_conv = ref_causal_conv1d_update(
        xbc, conv_state, conv_weight, conv_bias, activation=conv_activation
    )
    xbc_c, _ = ref_causal_conv1d_update(
        f32(xbc),
        f32(conv_state),
        f32(conv_weight),
        f32(conv_bias) if conv_bias is not None else None,
        activation=conv_activation,
    )
    x = xbc_c[:, :d_inner].reshape(batch, nheads, head_dim)
    b_mat = xbc_c[:, d_inner : d_inner + bc_width].reshape(batch, ngroups, d_state)
    c_mat = xbc_c[:, d_inner + bc_width :].reshape(batch, ngroups, d_state)
    y, next_state = ref_mamba2_step(
        x,
        dt,
        A,
        b_mat,
        c_mat,
        f32(ssm_state),
        D,
        dt_bias=dt_bias,
        dt_softplus=dt_softplus,
        dt_limit=dt_limit,
    )
    y = y.reshape(batch, d_inner)
    if rmsnorm:
        y = ref_rmsnorm_gated(
            y,
            z,
            norm_weight,
            eps=norm_eps,
            group_size=norm_group_size,
            norm_before_gate=norm_before_gate,
        )
    else:
        y = y * silu(z)
    return cast(y, zxbcdt), next_conv, cast(next_state, ssm_state)


def ref_mamba2_quant_step(
    u_in: Any,
    qweight: Any,
    w_scales: Any,
    w_zeros: Any,
    A: Any,
    state: Any,
    *,
    dt: Any | None = None,
    B: Any | None = None,
    C: Any | None = None,
    D: Any | None = None,
    z: Any | None = None,
    dt_bias: Any | None = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = (0.0, math.inf),
    ngroups: int = 8,
) -> tuple[Any, Any]:
    """Reference fp32 group-64 uint4_asym_g64 GEMV + Mamba-2 L=1 step."""
    fw = _detect_framework(u_in)
    orig_dtype = u_in.dtype
    bsz, nheads, head_dim, d_state = (int(d) for d in state.shape)
    hp = nheads * head_dim

    if dt is None and B is None and C is None:
        gn = ngroups * d_state
        total_rows = hp + 2 * gn + nheads
        proj = _dequant_uint4_asym_g64_gemv(u_in, qweight, w_scales, w_zeros, total_rows)
        x_f32 = proj[:, :hp].reshape(bsz, nheads, head_dim)
        b_f32 = proj[:, hp : hp + gn].reshape(bsz, ngroups, d_state)
        c_f32 = proj[:, hp + gn : hp + 2 * gn].reshape(bsz, ngroups, d_state)
        dt_f32 = proj[:, hp + 2 * gn : total_rows]
    else:
        assert dt is not None and B is not None and C is not None
        proj = _dequant_uint4_asym_g64_gemv(u_in, qweight, w_scales, w_zeros, hp)
        x_f32 = proj.reshape(bsz, nheads, head_dim)
        if fw == "torch":
            import torch

            dt_f32 = dt.to(torch.float32)
            b_f32 = B.to(torch.float32)
            c_f32 = C.to(torch.float32)
        else:
            import mlx.core as mx

            dt_f32 = dt.astype(mx.float32)
            b_f32 = B.astype(mx.float32)
            c_f32 = C.astype(mx.float32)

    if fw == "torch":
        import torch

        out_f32, ns_f32 = ref_mamba2_step(
            x_f32,
            dt_f32,
            A.to(torch.float32),
            b_f32,
            c_f32,
            state.to(torch.float32),
            D.to(torch.float32) if D is not None else None,
            z.to(torch.float32) if z is not None else None,
            dt_bias=dt_bias.to(torch.float32) if dt_bias is not None else None,
            dt_softplus=dt_softplus,
            dt_limit=dt_limit,
        )
        return out_f32.to(orig_dtype), ns_f32.to(orig_dtype)

    import mlx.core as mx

    out_m, ns_m = ref_mamba2_step(
        x_f32,
        dt_f32,
        A.astype(mx.float32),
        b_f32,
        c_f32,
        state.astype(mx.float32),
        D.astype(mx.float32) if D is not None else None,
        z.astype(mx.float32) if z is not None else None,
        dt_bias=dt_bias.astype(mx.float32) if dt_bias is not None else None,
        dt_softplus=dt_softplus,
        dt_limit=dt_limit,
    )
    return out_m.astype(orig_dtype), ns_m.astype(orig_dtype)


def ref_gated_deltanet_quant_step(
    u_in: Any,
    qweight: Any,
    w_scales: Any,
    w_zeros: Any,
    q: Any,
    k: Any,
    g: Any,
    beta: Any,
    state: Any,
    *,
    scale: float | None = None,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[Any, Any]:
    """Reference fp32 group-64 uint4_asym_g64 GEMV (u_in -> v) + Gated DeltaNet L=1 step."""
    fw = _detect_framework(u_in)
    orig_dtype = u_in.dtype
    bsz, h_v, _k_dim, v_dim = (int(d) for d in state.shape)
    proj = _dequant_uint4_asym_g64_gemv(u_in, qweight, w_scales, w_zeros, h_v * v_dim)
    v_f32 = proj.reshape(bsz, h_v, v_dim)

    if fw == "torch":
        import torch

        out_f32, ns_f32 = ref_gated_deltanet_step(
            q.to(torch.float32),
            k.to(torch.float32),
            v_f32,
            g.to(torch.float32),
            beta.to(torch.float32),
            state.to(torch.float32),
            scale=scale,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )
        return out_f32.to(orig_dtype), ns_f32.to(orig_dtype)

    import mlx.core as mx

    out_m, ns_m = ref_gated_deltanet_step(
        q.astype(mx.float32),
        k.astype(mx.float32),
        v_f32,
        g.astype(mx.float32),
        beta.astype(mx.float32),
        state.astype(mx.float32),
        scale=scale,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
    )
    return out_m.astype(orig_dtype), ns_m.astype(orig_dtype)


__all__ = [
    "ActivationMode",
    "ref_causal_conv1d",
    "ref_causal_conv1d_update",
    "ref_gated_deltanet",
    "ref_gated_deltanet_block_step",
    "ref_gated_deltanet_quant_step",
    "ref_gated_deltanet_step",
    "ref_kimi_delta_attention",
    "ref_kimi_delta_attention_block_step",
    "ref_mamba2_block_step",
    "ref_mamba2_quant_step",
    "ref_mamba2_ssd",
    "ref_mamba2_step",
    "ref_rmsnorm_gated",
    "ref_rwkv6",
]


# =============================================================================
# RWKV-7 generalized delta rule
# =============================================================================


def _rwkv7_dense(
    fw: Literal["torch", "mlx"],
    r: Any,
    w: Any,
    k: Any,
    v: Any,
    a: Any,
    b: Any,
    state: Any,
    scale: float,
) -> tuple[Any, Any]:
    """Step the fp32 recurrence over (B, T, H, *) inputs; returns (y fp32, final fp32)."""
    seq_len = int(r.shape[1])
    if fw == "torch":
        import torch

        f32 = torch.float32
        decay = torch.exp(torch.clamp(w.to(f32), min=-88.0, max=0.0))
        rs, ks, vs = r.to(f32) * scale, k.to(f32), v.to(f32)
        as_, bs = a.to(f32), b.to(f32)
        ys = []
        for t in range(seq_len):
            sa = torch.einsum("bhk,bhkv->bhv", as_[:, t], state)
            state = (
                decay[:, t, :, :, None] * state
                + bs[:, t, :, :, None] * sa[:, :, None, :]
                + ks[:, t, :, :, None] * vs[:, t, :, None, :]
            )
            ys.append(torch.einsum("bhk,bhkv->bhv", rs[:, t], state))
        y = torch.stack(ys, dim=1) if ys else torch.zeros(v.shape, dtype=f32, device=v.device)
        return y, state

    import mlx.core as mx

    decay_mx = mx.exp(mx.clip(w.astype(mx.float32), -88.0, 0.0))
    rs_mx = r.astype(mx.float32) * scale
    ks_mx, vs_mx = k.astype(mx.float32), v.astype(mx.float32)
    as_mx, bs_mx = a.astype(mx.float32), b.astype(mx.float32)
    ys_mx = []
    for t in range(seq_len):
        sa_mx = mx.sum(as_mx[:, t, :, :, None] * state, axis=-2)
        state = (
            decay_mx[:, t, :, :, None] * state
            + bs_mx[:, t, :, :, None] * sa_mx[:, :, None, :]
            + ks_mx[:, t, :, :, None] * vs_mx[:, t, :, None, :]
        )
        ys_mx.append(mx.sum(rs_mx[:, t, :, :, None] * state, axis=-2))
    y_mx = mx.stack(ys_mx, axis=1) if ys_mx else mx.zeros(v.shape, dtype=mx.float32)
    return y_mx, state


def ref_rwkv7(
    r: Any,
    w: Any,
    k: Any,
    v: Any,
    a: Any,
    b: Any,
    *,
    scale: float = 1.0,
    initial_state: Any | None = None,
    return_final_state: bool = False,
    cu_seqlens: Any | None = None,
) -> Any:
    """Reference RWKV-7 recurrence in fp32 (sequential over time; differentiable).

    ``S_t = diag(exp(w_t)) S_{t-1} + b_t (a_t^T S_{t-1}) + k_t v_t^T`` and
    ``y_t = scale * r_t^T S_t``; the final state is fp32 ``(B or N, H, K, V)``.
    """
    fw = _detect_framework(r)
    batch, seq_len, heads, k_dim = (int(d) for d in r.shape)
    v_dim = int(v.shape[-1])

    if fw == "torch":
        import torch

        def _zeros_state(n: int) -> Any:
            return torch.zeros((n, heads, k_dim, v_dim), dtype=torch.float32, device=r.device)

        def _init(sl: slice) -> Any:
            assert initial_state is not None
            return initial_state[sl].to(torch.float32)

        def _cat(xs: list[Any], axis: int) -> Any:
            return torch.cat(xs, dim=axis)

        def _cast(x: Any) -> Any:
            return x.to(v.dtype)

        cu_list = (
            [int(c) for c in cu_seqlens.detach().cpu().tolist()] if cu_seqlens is not None else []
        )
    else:
        import mlx.core as mx

        def _zeros_state(n: int) -> Any:
            return mx.zeros((n, heads, k_dim, v_dim), dtype=mx.float32)

        def _init(sl: slice) -> Any:
            assert initial_state is not None
            return initial_state[sl].astype(mx.float32)

        def _cat(xs: list[Any], axis: int) -> Any:
            return mx.concatenate(xs, axis=axis)

        def _cast(x: Any) -> Any:
            return x.astype(v.dtype)

        cu_list = [int(c) for c in cu_seqlens.tolist()] if cu_seqlens is not None else []

    if cu_seqlens is None:
        s0 = _init(slice(0, batch)) if initial_state is not None else _zeros_state(batch)
        y, fin = _rwkv7_dense(fw, r, w, k, v, a, b, s0, scale)
        y_out = _cast(y)
        return (y_out, fin) if return_final_state else y_out

    ys: list[Any] = []
    fins: list[Any] = []
    for s in range(len(cu_list) - 1):
        st, en = cu_list[s], cu_list[s + 1]
        s0 = _init(slice(s, s + 1)) if initial_state is not None else _zeros_state(1)
        y_s, fin_s = _rwkv7_dense(
            fw,
            r[:, st:en],
            w[:, st:en],
            k[:, st:en],
            v[:, st:en],
            a[:, st:en],
            b[:, st:en],
            s0,
            scale,
        )
        ys.append(y_s)
        fins.append(fin_s)
    tail = seq_len - (cu_list[-1] if cu_list else 0)
    if tail > 0:
        ys.append(_cast(v[:, seq_len - tail :]) * 0)
    y_cat = _cat([_cast(t) for t in ys], 1) if ys else _cast(v) * 0
    if not return_final_state:
        return y_cat
    fin_cat = _cat(fins, 0) if fins else _zeros_state(0)
    return y_cat, fin_cat


# ``w = RWKV7_W_SCALE * sigmoid(w_lora(x))``: the log decay stays in ``(-exp(-0.5), 0)``.
RWKV7_W_SCALE = -0.6065306597126334


def ref_rwkv7_block_step(
    r: Any,
    w: Any,
    k: Any,
    v: Any,
    a: Any,
    state: Any,
    k_k: Any,
    k_a: Any,
    r_k: Any,
    gate: Any | None = None,
    *,
    v_first: Any | None = None,
    v_gate: Any | None = None,
    w_scale: float = RWKV7_W_SCALE,
    groupnorm: bool = True,
    norm_weight: Any | None = None,
    norm_bias: Any | None = None,
    norm_eps: float = 1e-5,
) -> tuple[Any, Any]:
    """Reference RWKV-7 time-mixing decode step between the projections and ``o_proj``.

    ``r, w, k, a`` are ``(B, H * K)`` and ``v, gate, v_first, v_gate`` ``(B, H * V)``; ``w``
    and ``a`` are the LoRA outputs before their sigmoids. Returns ``(out, next_state)`` with
    ``out`` of shape ``(B, H * V)`` and the fp32 state ``(B, H, K, V)``. Intermediates stay
    in fp32, as they do in the fused kernel.
    """
    fw = _detect_framework(r)
    batch = int(r.shape[0])
    heads, k_dim, v_dim = (int(d) for d in state.shape[1:])

    if fw == "torch":
        import torch

        def f32(t: Any) -> Any:
            return t.to(torch.float32)

        def sigmoid(t: Any) -> Any:
            return torch.sigmoid(t)

        def rsum(t: Any) -> Any:
            return t.sum(dim=-1, keepdim=True)

        def sqrt(t: Any) -> Any:
            return torch.sqrt(t)

        def floor(t: Any, lo: float) -> Any:
            return t.clamp(min=lo)

    else:
        import mlx.core as mx

        def f32(t: Any) -> Any:
            return t.astype(mx.float32)

        def sigmoid(t: Any) -> Any:
            return mx.sigmoid(t)

        def rsum(t: Any) -> Any:
            return t.sum(axis=-1, keepdims=True)

        def sqrt(t: Any) -> Any:
            return mx.sqrt(t)

        def floor(t: Any, lo: float) -> Any:
            return mx.maximum(t, lo)

    def heads_k(t: Any) -> Any:
        return f32(t).reshape(batch, heads, k_dim)

    def heads_v(t: Any) -> Any:
        return f32(t).reshape(batch, heads, v_dim)

    r32, k32 = heads_k(r), heads_k(k)
    w32 = w_scale * sigmoid(heads_k(w))
    a32 = sigmoid(heads_k(a))
    v32 = heads_v(v)
    if v_first is not None and v_gate is not None:
        v32 = v32 + (heads_v(v_first) - v32) * sigmoid(heads_v(v_gate))
    kk = k32 * f32(k_k).reshape(1, heads, k_dim)
    kk = kk / floor(sqrt(rsum(kk * kk)), 1e-12)
    k32 = k32 * (1.0 + (a32 - 1.0) * f32(k_a).reshape(1, heads, k_dim))

    y, next_state = _rwkv7_dense(
        fw,
        r32[:, None],
        w32[:, None],
        k32[:, None],
        v32[:, None],
        -kk[:, None],
        (kk * a32)[:, None],
        f32(state),
        1.0,
    )
    y = y[:, 0]
    if groupnorm:
        mean = rsum(y) / v_dim
        dev = y - mean
        y = dev / sqrt(rsum(dev * dev) / v_dim + norm_eps)
        if norm_weight is not None:
            y = y * f32(norm_weight).reshape(1, heads, v_dim)
        if norm_bias is not None:
            y = y + f32(norm_bias).reshape(1, heads, v_dim)
    out = y + rsum(r32 * k32 * f32(r_k).reshape(1, heads, k_dim)) * v32
    if gate is not None:
        out = out * heads_v(gate)
    out = out.reshape(batch, heads * v_dim)
    return (out.to(r.dtype) if fw == "torch" else out.astype(r.dtype)), next_state


def _selective_scan_prep(
    fw: Literal["torch", "mlx"],
    x: Any,
    dt: Any,
    A: Any,
    B: Any,
    C: Any,
    dt_bias: Any | None,
    dt_softplus: bool,
) -> tuple[Any, Any, Any, Any, Any]:
    """fp32 (x, delta, A, B, C) with B, C expanded to (Bt, T, Dm, N)."""
    d_inner = int(x.shape[-1])
    groups = int(B.shape[-2])
    rep = d_inner // groups
    if fw == "torch":
        import torch
        import torch.nn.functional as F

        f32 = torch.float32
        delta = dt.to(f32) + (dt_bias.to(f32) if dt_bias is not None else 0.0)
        if dt_softplus:
            delta = F.softplus(delta)
        Bx = B.to(f32).repeat_interleave(rep, dim=-2)
        Cx = C.to(f32).repeat_interleave(rep, dim=-2)
        return x.to(f32), delta, A.to(f32), Bx, Cx

    import mlx.core as mx

    f32m = mx.float32
    delta_mx = dt.astype(f32m) + (dt_bias.astype(f32m) if dt_bias is not None else 0.0)
    if dt_softplus:
        delta_mx = _mlx_softplus(delta_mx)
    Bm = mx.repeat(B.astype(f32m), rep, axis=-2)
    Cm = mx.repeat(C.astype(f32m), rep, axis=-2)
    return x.astype(f32m), delta_mx, A.astype(f32m), Bm, Cm


def ref_selective_scan(
    x: Any,
    dt: Any,
    A: Any,
    B: Any,
    C: Any,
    D: Any | None = None,
    z: Any | None = None,
    *,
    dt_bias: Any | None = None,
    dt_softplus: bool = False,
    initial_state: Any | None = None,
    return_final_state: bool = False,
) -> Any:
    """Reference Mamba-1 selective scan in fp32 (sequential over time; differentiable).

    ``x, dt, z``: ``(Bt, T, Dm)``; ``A``: ``(Dm, N)``; ``B, C``: ``(Bt, T, G, N)`` or
    ``(Bt, T, N)``; ``h_t = exp(delta_t A) h_{t-1} + delta_t B_t x_t``,
    ``y_t = C_t . h_t + D x_t`` (times ``silu(z_t)``).  The final state is fp32
    ``(Bt, Dm, N)``.
    """
    fw = _detect_framework(x)
    if int(B.ndim) == 3:
        B = B[:, :, None, :]
        C = C[:, :, None, :]
    xs, delta, Af, Bx, Cx = _selective_scan_prep(fw, x, dt, A, B, C, dt_bias, dt_softplus)
    batch, seq_len, d_inner = (int(v) for v in x.shape)
    d_state = int(A.shape[-1])
    if fw == "torch":
        import torch
        import torch.nn.functional as F

        f32 = torch.float32
        h = (
            initial_state.to(f32)
            if initial_state is not None
            else torch.zeros((batch, d_inner, d_state), dtype=f32, device=x.device)
        )
        ys = []
        for t in range(seq_len):
            dlt = delta[:, t, :, None]
            decay = torch.exp(torch.clamp(dlt * Af, min=-88.0, max=0.0))
            h = decay * h + dlt * Bx[:, t] * xs[:, t, :, None]
            ys.append((h * Cx[:, t]).sum(-1))
        y = torch.stack(ys, dim=1) if ys else torch.zeros_like(xs)
        if D is not None:
            y = y + D.to(f32) * xs
        if z is not None:
            y = y * F.silu(z.to(f32))
        y = y.to(x.dtype)
        return (y, h) if return_final_state else y

    import mlx.core as mx

    f32m = mx.float32
    hm = (
        initial_state.astype(f32m)
        if initial_state is not None
        else mx.zeros((batch, d_inner, d_state), dtype=f32m)
    )
    ys_mx = []
    for t in range(seq_len):
        dlt_m = delta[:, t, :, None]
        decay_m = mx.exp(mx.clip(dlt_m * Af, -88.0, 0.0))
        hm = decay_m * hm + dlt_m * Bx[:, t] * xs[:, t, :, None]
        ys_mx.append(mx.sum(hm * Cx[:, t], axis=-1))
    y_mx = mx.stack(ys_mx, axis=1) if ys_mx else mx.zeros_like(xs)
    if D is not None:
        y_mx = y_mx + D.astype(f32m) * xs
    if z is not None:
        y_mx = y_mx * _mlx_silu(z.astype(f32m))
    y_mx = y_mx.astype(x.dtype)
    return (y_mx, hm) if return_final_state else y_mx


def ref_selective_scan_step(
    x: Any,
    dt: Any,
    A: Any,
    B: Any,
    C: Any,
    state: Any,
    D: Any | None = None,
    z: Any | None = None,
    *,
    dt_bias: Any | None = None,
    dt_softplus: bool = False,
) -> tuple[Any, Any]:
    """Reference single decode step: ``x, dt, z`` ``(Bt, Dm)``; ``B, C`` ``(Bt, G, N)``
    or ``(Bt, N)``; returns ``(y, new_state fp32)``."""
    if int(B.ndim) == 2:
        B = B[:, None, :]
        C = C[:, None, :]
    y, new_state = ref_selective_scan(
        x[:, None],
        dt[:, None],
        A,
        B[:, None],
        C[:, None],
        D,
        z[:, None] if z is not None else None,
        dt_bias=dt_bias,
        dt_softplus=dt_softplus,
        initial_state=state,
        return_final_state=True,
    )
    return y[:, 0], new_state


def ref_mamba1_block_step(
    xz: Any,
    conv_state: Any,
    ssm_state: Any,
    conv_weight: Any,
    conv_bias: Any | None,
    x_proj_weight: Any,
    dt_proj_weight: Any,
    A_log: Any,
    D: Any | None = None,
    *,
    dt_bias: Any | None = None,
    conv_activation: ActivationMode = "silu",
    param_norm_eps: float | None = None,
    param_norm_weight: Any | None = None,
) -> tuple[Any, Any, Any]:
    """Reference Mamba-1 block decode step; see the op for the arguments."""
    fw = _detect_framework(xz)
    batch, d_inner, d_state = (int(d) for d in ssm_state.shape)
    exp: Any
    if fw == "torch":
        import torch

        def f32(t: Any) -> Any:
            return t.to(torch.float32)

        exp = torch.exp
    else:
        import mlx.core as mx

        def f32(t: Any) -> Any:
            return t.astype(mx.float32)

        exp = mx.exp

    # State bits roll forward in the I/O dtype; everything else stays in fp32.
    x, z = xz[:, :d_inner], xz[:, d_inner:]
    _, next_conv = ref_causal_conv1d_update(
        x, conv_state, conv_weight, conv_bias, activation=conv_activation
    )
    x, _ = ref_causal_conv1d_update(
        f32(x),
        f32(conv_state),
        f32(conv_weight),
        f32(conv_bias) if conv_bias is not None else None,
        activation=conv_activation,
    )
    groups, width = int(x_proj_weight.shape[0]), int(x_proj_weight.shape[1])
    rank = width - 2 * d_state
    # Products and sums instead of matmuls, which MLX rounds to TF32 on M5.
    # (B, G, 1, Dg) * (G, P, Dg) -> (B, G, P)
    params = (x.reshape(batch, groups, 1, -1) * f32(x_proj_weight)).sum(-1)
    parts = [
        params[..., :rank],
        params[..., rank : rank + d_state],
        params[..., rank + d_state :],
    ]
    if param_norm_eps is not None:
        parts = [p * ((p * p).mean(-1)[..., None] + param_norm_eps) ** -0.5 for p in parts]
        if param_norm_weight is not None:
            w = f32(param_norm_weight)
            cuts = (0, rank, rank + d_state, width)
            parts = [p * w[a:b] for p, a, b in zip(parts, cuts[:-1], cuts[1:], strict=True)]
    dt_w = f32(dt_proj_weight).reshape(groups, -1, rank)
    dt = (dt_w * parts[0][:, :, None]).sum(-1).reshape(batch, d_inner)
    y, next_state = ref_selective_scan_step(
        x,
        dt,
        -exp(f32(A_log)),
        parts[1],
        parts[2],
        ssm_state,
        f32(D) if D is not None else None,
        f32(z),
        dt_bias=f32(dt_bias) if dt_bias is not None else None,
        dt_softplus=True,
    )
    y = y.to(xz.dtype) if fw == "torch" else y.astype(xz.dtype)
    return y, next_conv, next_state


def _rwkv6_dense(
    fw: Literal["torch", "mlx"],
    r: Any,
    w: Any,
    k: Any,
    v: Any,
    u: Any,
    state: Any,
    scale: float,
) -> tuple[Any, Any]:
    """Step the fp32 RWKV-6 recurrence over (B, T, H, *) inputs; returns (y fp32, final fp32)."""
    seq_len = int(r.shape[1])
    if fw == "torch":
        import torch

        f32 = torch.float32
        decay = torch.exp(w.to(f32))
        rs, ks, vs, us = r.to(f32) * scale, k.to(f32), v.to(f32), u.to(f32)
        ys = []
        for t in range(seq_len):
            kv = ks[:, t, :, :, None] * vs[:, t, :, None, :]
            ys.append(torch.einsum("bhk,bhkv->bhv", rs[:, t], state + us[None, :, :, None] * kv))
            state = decay[:, t, :, :, None] * state + kv
        y = torch.stack(ys, dim=1) if ys else torch.zeros(v.shape, dtype=f32, device=v.device)
        return y, state

    import mlx.core as mx

    decay_mx = mx.exp(w.astype(mx.float32))
    rs_mx = r.astype(mx.float32) * scale
    ks_mx, vs_mx, us_mx = k.astype(mx.float32), v.astype(mx.float32), u.astype(mx.float32)
    ys_mx = []
    for t in range(seq_len):
        kv_mx = ks_mx[:, t, :, :, None] * vs_mx[:, t, :, None, :]
        ys_mx.append(
            mx.sum(rs_mx[:, t, :, :, None] * (state + us_mx[None, :, :, None] * kv_mx), axis=-2)
        )
        state = decay_mx[:, t, :, :, None] * state + kv_mx
    y_mx = mx.stack(ys_mx, axis=1) if ys_mx else mx.zeros(v.shape, dtype=mx.float32)
    return y_mx, state


def ref_rwkv6(
    r: Any,
    w: Any,
    k: Any,
    v: Any,
    u: Any,
    *,
    scale: float | None = None,
    initial_state: Any | None = None,
    return_final_state: bool = False,
    cu_seqlens: Any | None = None,
) -> Any:
    """Reference RWKV-6 recurrence in fp32 (sequential over time; differentiable).

    ``y_t = scale * r_t^T (S_{t-1} + diag(u) k_t v_t^T)`` and
    ``S_t = diag(exp(w_t)) S_{t-1} + k_t v_t^T``; ``u`` is ``(H, K)``, ``scale``
    defaults to ``K ** -0.5`` and the final state is fp32 ``(B or N, H, K, V)``.
    """
    fw = _detect_framework(r)
    batch, seq_len, heads, k_dim = (int(d) for d in r.shape)
    v_dim = int(v.shape[-1])
    sc = float(k_dim**-0.5 if scale is None else scale)

    if fw == "torch":
        import torch

        def _zeros_state(n: int) -> Any:
            return torch.zeros((n, heads, k_dim, v_dim), dtype=torch.float32, device=r.device)

        def _init(sl: slice) -> Any:
            assert initial_state is not None
            return initial_state[sl].to(torch.float32)

        def _cat(xs: list[Any], axis: int) -> Any:
            return torch.cat(xs, dim=axis)

        def _cast(x: Any) -> Any:
            return x.to(v.dtype)

        cu_list = (
            [int(c) for c in cu_seqlens.detach().cpu().tolist()] if cu_seqlens is not None else []
        )
    else:
        import mlx.core as mx

        def _zeros_state(n: int) -> Any:
            return mx.zeros((n, heads, k_dim, v_dim), dtype=mx.float32)

        def _init(sl: slice) -> Any:
            assert initial_state is not None
            return initial_state[sl].astype(mx.float32)

        def _cat(xs: list[Any], axis: int) -> Any:
            return mx.concatenate(xs, axis=axis)

        def _cast(x: Any) -> Any:
            return x.astype(v.dtype)

        cu_list = [int(c) for c in cu_seqlens.tolist()] if cu_seqlens is not None else []

    if cu_seqlens is None:
        s0 = _init(slice(0, batch)) if initial_state is not None else _zeros_state(batch)
        y, fin = _rwkv6_dense(fw, r, w, k, v, u, s0, sc)
        y_out = _cast(y)
        return (y_out, fin) if return_final_state else y_out

    ys: list[Any] = []
    fins: list[Any] = []
    for s in range(len(cu_list) - 1):
        st, en = cu_list[s], cu_list[s + 1]
        s0 = _init(slice(s, s + 1)) if initial_state is not None else _zeros_state(1)
        y_s, fin_s = _rwkv6_dense(fw, r[:, st:en], w[:, st:en], k[:, st:en], v[:, st:en], u, s0, sc)
        ys.append(y_s)
        fins.append(fin_s)
    tail = seq_len - (cu_list[-1] if cu_list else 0)
    if tail > 0:
        ys.append(_cast(v[:, seq_len - tail :]) * 0)
    y_cat = _cat([_cast(t) for t in ys], 1) if ys else _cast(v) * 0
    if not return_final_state:
        return y_cat
    fin_cat = _cat(fins, 0) if fins else _zeros_state(0)
    return y_cat, fin_cat


def ref_rwkv4(
    time_decay: Any,
    time_first: Any,
    k: Any,
    v: Any,
    *,
    initial_state: Any | None = None,
    return_final_state: bool = False,
) -> Any:
    """Reference RWKV-4 WKV in fp32 (sequential over time; differentiable).

    ``k, v``: ``(Bt, T, C)``; ``time_decay, time_first``: ``(C,)`` with decay
    ``w = -exp(time_decay)``.  The state is ``(Bt, 3, C)`` fp32 rows ``(num, den, max)``
    as in Hugging Face ``transformers``; the output has the dtype of ``k``.
    """
    fw = _detect_framework(k)
    batch, seq_len, channels = (int(s) for s in k.shape)
    if fw == "torch":
        import torch

        f32 = torch.float32
        w = -torch.exp(time_decay.to(f32))
        u = time_first.to(f32)
        if initial_state is not None:
            st = initial_state.to(f32)
            aa, bb, pp = st[:, 0], st[:, 1], st[:, 2]
        else:
            aa = torch.zeros((batch, channels), dtype=f32, device=k.device)
            bb = torch.zeros_like(aa)
            pp = torch.full_like(aa, -1e38)
        ys = []
        for t in range(seq_len):
            kk = k[:, t].to(f32)
            vv = v[:, t].to(f32)
            ww = u + kk
            p = torch.maximum(pp, ww)
            e1, e2 = torch.exp(pp - p), torch.exp(ww - p)
            ys.append((e1 * aa + e2 * vv) / (e1 * bb + e2))
            ww = w + pp
            p = torch.maximum(ww, kk)
            e1, e2 = torch.exp(ww - p), torch.exp(kk - p)
            aa, bb, pp = e1 * aa + e2 * vv, e1 * bb + e2, p
        y = (torch.stack(ys, 1) if ys else torch.zeros_like(k, dtype=f32)).to(k.dtype)
        return (y, torch.stack([aa, bb, pp], 1)) if return_final_state else y

    import mlx.core as mx

    f32m = mx.float32
    wm = -mx.exp(time_decay.astype(f32m))
    um = time_first.astype(f32m)
    if initial_state is not None:
        stm = initial_state.astype(f32m)
        am, bm, pm = stm[:, 0], stm[:, 1], stm[:, 2]
    else:
        am = mx.zeros((batch, channels), dtype=f32m)
        bm = mx.zeros_like(am)
        pm = mx.full((batch, channels), -1e38, dtype=f32m)
    ys_m = []
    for t in range(seq_len):
        kk_m = k[:, t].astype(f32m)
        vv_m = v[:, t].astype(f32m)
        ww_m = um + kk_m
        p_m = mx.maximum(pm, ww_m)
        e1_m, e2_m = mx.exp(pm - p_m), mx.exp(ww_m - p_m)
        ys_m.append((e1_m * am + e2_m * vv_m) / (e1_m * bm + e2_m))
        ww_m = wm + pm
        p_m = mx.maximum(ww_m, kk_m)
        e1_m, e2_m = mx.exp(ww_m - p_m), mx.exp(kk_m - p_m)
        am, bm, pm = e1_m * am + e2_m * vv_m, e1_m * bm + e2_m, p_m
    y_m = (mx.stack(ys_m, axis=1) if ys_m else mx.zeros(k.shape, dtype=f32m)).astype(k.dtype)
    return (y_m, mx.stack([am, bm, pm], axis=1)) if return_final_state else y_m


def ref_mlstm(
    q: Any,
    k: Any,
    v: Any,
    igate: Any,
    fgate: Any,
    *,
    eps: float = 1e-6,
    initial_state: tuple[Any, Any, Any] | None = None,
    return_final_state: bool = False,
) -> Any:
    """Reference xLSTM mLSTM in fp32 (sequential over time; differentiable).

    ``q, k``: ``(B, T, H, K)``; ``v``: ``(B, T, H, V)``; ``igate, fgate``: ``(B, T, H)``
    gate pre-activations.  The state is ``(C (B, H, K, V), n (B, H, K), m (B, H))`` in
    the stabilized form (true values times ``e^{-m}``); the output has the dtype of ``v``.
    """
    fw = _detect_framework(q)
    batch, seq_len, heads, k_dim = (int(s) for s in q.shape)
    v_dim = int(v.shape[-1])
    scale = k_dim**-0.5
    if fw == "torch":
        import torch
        import torch.nn.functional as F

        f32 = torch.float32
        if initial_state is not None:
            c, n, m = (t.to(f32) for t in initial_state)
        else:
            c = torch.zeros((batch, heads, k_dim, v_dim), dtype=f32, device=q.device)
            n = torch.zeros((batch, heads, k_dim), dtype=f32, device=q.device)
            m = torch.zeros((batch, heads), dtype=f32, device=q.device)
        lf_all = F.logsigmoid(fgate.to(f32))
        hs = []
        for t in range(seq_len):
            lf = lf_all[:, t] + m
            ig_raw = igate[:, t].to(f32)
            m = torch.maximum(lf, ig_raw)
            fg, ig = torch.exp(lf - m), torch.exp(ig_raw - m)
            kt = k[:, t].to(f32)
            c = fg[..., None, None] * c + ig[..., None, None] * (
                kt[..., :, None] * v[:, t].to(f32)[..., None, :]
            )
            n = fg[..., None] * n + ig[..., None] * kt
            qs = q[:, t].to(f32) * scale
            num = (qs[..., None] * c).sum(-2)
            den = torch.maximum((qs * n).sum(-1).abs(), torch.exp(-m)) + eps
            hs.append(num / den[..., None])
        h = (
            torch.stack(hs, 1)
            if hs
            else torch.zeros((batch, 0, heads, v_dim), dtype=f32, device=q.device)
        ).to(v.dtype)
        return (h, (c, n, m)) if return_final_state else h

    import mlx.core as mx

    f32m = mx.float32
    if initial_state is not None:
        cm, nm, mm = (t.astype(f32m) for t in initial_state)
    else:
        cm = mx.zeros((batch, heads, k_dim, v_dim), dtype=f32m)
        nm = mx.zeros((batch, heads, k_dim), dtype=f32m)
        mm = mx.zeros((batch, heads), dtype=f32m)
    lf_all_m = -_mlx_softplus(-fgate.astype(f32m))
    hs_m = []
    for t in range(seq_len):
        lf_m = lf_all_m[:, t] + mm
        ig_raw_m = igate[:, t].astype(f32m)
        mm = mx.maximum(lf_m, ig_raw_m)
        fg_m, ig_m = mx.exp(lf_m - mm), mx.exp(ig_raw_m - mm)
        kt_m = k[:, t].astype(f32m)
        cm = fg_m[..., None, None] * cm + ig_m[..., None, None] * (
            kt_m[..., :, None] * v[:, t].astype(f32m)[..., None, :]
        )
        nm = fg_m[..., None] * nm + ig_m[..., None] * kt_m
        qs_m = q[:, t].astype(f32m) * scale
        num_m = (qs_m[..., None] * cm).sum(axis=-2)
        den_m = mx.maximum(mx.abs((qs_m * nm).sum(axis=-1)), mx.exp(-mm)) + eps
        hs_m.append(num_m / den_m[..., None])
    h_m = (
        mx.stack(hs_m, axis=1) if hs_m else mx.zeros((batch, 0, heads, v_dim), dtype=f32m)
    ).astype(v.dtype)
    return (h_m, (cm, nm, mm)) if return_final_state else h_m


def ref_slstm(
    x: Any,
    r: Any,
    bias: Any | None = None,
    *,
    initial_state: Any | None = None,
    return_final_state: bool = False,
) -> Any:
    """Reference xLSTM sLSTM in fp32 (sequential over time; differentiable).

    ``x``: ``(B, T, 4, H, D)`` gate pre-activations in the order ``(i, f, z, o)``;
    ``r``: ``(4, H, D, D)`` recurrent weights ``[gate, head, out, in]``; ``bias``:
    ``(4, H, D)``.  The state is ``(B, 4, H, D)`` fp32 rows ``(y, c, n, m)``; the output
    is ``(B, T, H, D)`` in the dtype of ``x``.  The stabilizer ``m`` is a constant for
    differentiation (``y`` does not depend on it).
    """
    fw = _detect_framework(x)
    batch, seq_len, _gates, heads, head_dim = (int(s) for s in x.shape)
    if fw == "torch":
        import torch
        import torch.nn.functional as F

        f32 = torch.float32
        r32 = r.to(f32)
        if initial_state is not None:
            st = initial_state.to(f32)
            y, c, n, m = st[:, 0], st[:, 1], st[:, 2], st[:, 3]
        else:
            y = torch.zeros((batch, heads, head_dim), dtype=f32, device=x.device)
            c, n, m = torch.zeros_like(y), torch.zeros_like(y), torch.zeros_like(y)
        ys = []
        for t in range(seq_len):
            raw = x[:, t].to(f32) + (r32 @ y[:, None, :, :, None])[..., 0]
            if bias is not None:
                raw = raw + bias.to(f32)
            lf = m + F.logsigmoid(raw[:, 1])
            m = torch.where(n == 0, raw[:, 0], torch.maximum(raw[:, 0], lf)).detach()
            ig, fg = torch.exp(raw[:, 0] - m), torch.exp(lf - m)
            c = fg * c + ig * torch.tanh(raw[:, 2])
            n = fg * n + ig
            y = torch.sigmoid(raw[:, 3]) * c / n
            ys.append(y)
        out = (
            torch.stack(ys, 1)
            if ys
            else torch.zeros((batch, 0, heads, head_dim), dtype=f32, device=x.device)
        ).to(x.dtype)
        return (out, torch.stack([y, c, n, m], 1)) if return_final_state else out

    import mlx.core as mx

    from metal_ssm._mlx_precision import mlx_matmul, use_exact_fp32_matmul

    exact_fp32 = use_exact_fp32_matmul(x.dtype)
    f32m = mx.float32
    r32m = r.astype(f32m)
    if initial_state is not None:
        stm = initial_state.astype(f32m)
        ym, cm, nm, mm = stm[:, 0], stm[:, 1], stm[:, 2], stm[:, 3]
    else:
        ym = mx.zeros((batch, heads, head_dim), dtype=f32m)
        cm, nm, mm = mx.zeros_like(ym), mx.zeros_like(ym), mx.zeros_like(ym)
    ys_m = []
    for t in range(seq_len):
        mixed = mlx_matmul(r32m, ym[:, None, :, :, None], exact_fp32=exact_fp32)
        raw_m = x[:, t].astype(f32m) + mixed[..., 0]
        if bias is not None:
            raw_m = raw_m + bias.astype(f32m)
        lf_m = mm - _mlx_softplus(-raw_m[:, 1])
        mm = mx.stop_gradient(mx.where(nm == 0, raw_m[:, 0], mx.maximum(raw_m[:, 0], lf_m)))
        ig_m, fg_m = mx.exp(raw_m[:, 0] - mm), mx.exp(lf_m - mm)
        cm = fg_m * cm + ig_m * mx.tanh(raw_m[:, 2])
        nm = fg_m * nm + ig_m
        ym = mx.sigmoid(raw_m[:, 3]) * cm / nm
        ys_m.append(ym)
    out_m = (
        mx.stack(ys_m, axis=1) if ys_m else mx.zeros((batch, 0, heads, head_dim), dtype=f32m)
    ).astype(x.dtype)
    return (out_m, mx.stack([ym, cm, nm, mm], axis=1)) if return_final_state else out_m
