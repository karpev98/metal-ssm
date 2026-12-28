"""RWKV-7 (Goose) for Hugging Face ``transformers``, ported from ``fla.models.rwkv7``.

A pure-PyTorch port of the flash-linear-attention (``fla``) RWKV-7 model, whose Triton
kernels don't run on macOS. Class names, config fields and parameter names follow ``fla``,
so the ``fla-hub/rwkv7-*`` checkpoints load unchanged: their ``modeling_rwkv7.py`` imports
``fla.models.rwkv7``, which ``metal_ssm.install_import_shims()`` maps to this module.

The recurrence runs on ``metal_ssm.ops.rwkv7`` for ``mps`` tensors and on the fp32
reference recurrence elsewhere. ``fla``'s fused Triton helpers (token shift, the
``x_*`` mixing, the ``k`` update, the output correction and gate) are written out
in PyTorch; the hybrid-attention option (``config.attn``) is not supported.

Single-token calls that need no gradients (cached decoding, ``generate``) run the time
mixing between the projections and ``o_proj`` as one ``metal_ssm.ops.rwkv7_block_step``
kernel on ``mps``.
"""

from __future__ import annotations

import importlib
import math
import warnings
from collections.abc import Callable
from typing import Any, cast

import torch
import torch.nn.functional as F
import transformers
from torch import nn
from transformers import GenerationMixin, PretrainedConfig, PreTrainedModel
from transformers.cache_utils import Cache as _HFCache
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast

from metal_ssm.config import is_op_disabled

try:
    from transformers.modeling_layers import GradientCheckpointingLayer as _BlockBase
except ImportError:  # pragma: no cover - transformers < 4.52
    _BlockBase = nn.Module  # type: ignore[misc,assignment]

# ``transformers`` 5 maps each tied weight to its source, 4 only lists them.
_TIED_WEIGHTS: Any = (
    {"lm_head.weight": "model.embeddings.weight"}
    if int(transformers.__version__.split(".")[0]) >= 5
    else ["lm_head.weight"]
)

__all__ = [
    "Cache",
    "LoRA",
    "RWKV7Attention",
    "RWKV7Block",
    "RWKV7Config",
    "RWKV7FeedForward",
    "RWKV7ForCausalLM",
    "RWKV7Model",
    "RWKV7PreTrainedModel",
    "token_shift",
]

# ``w = -exp(-0.5) * sigmoid(.)`` is RWKV-7's log decay ``-exp(-softplus(-x) - 0.5)``.
_W_SCALE = -0.6065306597126334


def _init_enabled() -> bool:
    """``transformers`` clears this flag while it builds a model to load weights into."""
    mu = importlib.import_module("transformers.modeling_utils")
    return bool(getattr(mu, "_init_weights", True))


class RWKV7Config(PretrainedConfig):
    """``fla.models.rwkv7.RWKV7Config``: same fields and defaults."""

    model_type = "rwkv7"
    keys_to_ignore_at_inference = ["past_key_values"]  # noqa: RUF012

    def __init__(
        self,
        attn_mode: str = "chunk",
        hidden_size: int = 2048,
        hidden_ratio: float | None = 4,
        intermediate_size: int | None = None,
        num_hidden_layers: int = 24,
        head_dim: int | None = 64,
        num_heads: int | None = None,
        decay_low_rank_dim: int = 64,
        gate_low_rank_dim: int = 128,
        a_low_rank_dim: int = 64,
        v_low_rank_dim: int = 16,
        hidden_act: str = "sqrelu",
        max_position_embeddings: int = 2048,
        norm_first: bool = True,
        norm_bias: bool = True,
        norm_eps: float = 1e-5,
        attn: dict[str, Any] | None = None,
        use_cache: bool = True,
        pad_token_id: int | None = None,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        tie_word_embeddings: bool = False,
        initializer_range: float = 0.02,
        fuse_norm: bool = True,
        fuse_cross_entropy: bool = True,
        fuse_linear_cross_entropy: bool = False,
        use_l2warp: bool = True,
        vocab_size: int = 32000,
        value_dim: int | list[int] | None = None,
        **kwargs: Any,
    ) -> None:
        self.attn_mode = attn_mode
        self.hidden_size = hidden_size
        self.hidden_ratio = hidden_ratio
        self.intermediate_size = intermediate_size
        self.norm_first = norm_first
        self.num_hidden_layers = num_hidden_layers

        if head_dim is None and num_heads is not None:
            head_dim = int(hidden_size // num_heads)
        elif head_dim is not None and num_heads is None:
            num_heads = int(hidden_size // head_dim)

        if value_dim is None:
            value_dim = [hidden_size] * num_hidden_layers
        elif isinstance(value_dim, int):
            if value_dim < hidden_size or value_dim % hidden_size:
                raise ValueError("value_dim must be a multiple of hidden_size")
            value_dim = [value_dim] * num_hidden_layers
        else:
            if len(value_dim) != num_hidden_layers:
                raise ValueError("value_dim must have one entry per layer")
            if any(v < hidden_size or v % hidden_size for v in value_dim):
                raise ValueError("value_dim must be a multiple of hidden_size")

        self.head_dim = head_dim
        self.num_heads = num_heads
        self.value_dim = value_dim

        self.decay_low_rank_dim = decay_low_rank_dim
        self.gate_low_rank_dim = gate_low_rank_dim
        self.a_low_rank_dim = a_low_rank_dim
        self.v_low_rank_dim = v_low_rank_dim
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.norm_bias = norm_bias
        self.norm_eps = norm_eps
        self.attn = attn
        self.use_cache = use_cache
        self.initializer_range = initializer_range
        self.fuse_norm = fuse_norm
        self.fuse_cross_entropy = fuse_cross_entropy
        self.fuse_linear_cross_entropy = fuse_linear_cross_entropy
        self.use_l2warp = use_l2warp
        self.vocab_size = vocab_size

        if fuse_cross_entropy and fuse_linear_cross_entropy:
            raise ValueError(
                "`fuse_cross_entropy` and `fuse_linear_cross_entropy` cannot both be True."
            )

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )


class Cache(_HFCache):
    """Per-layer recurrent state, as ``fla``'s cache: ``cache[i]`` is a dict with
    ``recurrent_state`` (fp32 ``(B, H, K, V)``), ``conv_state`` (``(B, D)``, the last
    attention input) and ``ffn_state`` (``(B, D)``, the last channel-mix input).
    """

    is_compileable = False
    # ``transformers`` 5 may run ``generate`` one token ahead and then crop a cache it returns.
    is_croppable = False

    def __init__(self, seen_tokens: int = 0) -> None:
        super().__init__(layers=[])
        self.states: list[dict[str, Any]] = []
        self._seen_tokens = seen_tokens

    def __getitem__(self, layer_idx: int) -> dict[str, Any]:  # type: ignore[override]
        if layer_idx >= len(self.states):
            raise KeyError(f"Cache only has {len(self.states)} layers, got index {layer_idx}")
        return self.states[layer_idx]

    def __iter__(self) -> Any:
        yield from self.states

    def __len__(self) -> int:
        return len(self.states)

    def update(  # type: ignore[override]
        self,
        recurrent_state: torch.Tensor | None = None,
        attn_state: Any = None,
        conv_state: torch.Tensor | None = None,
        ffn_state: torch.Tensor | None = None,
        layer_idx: int = 0,
        offset: int | None = 1,
        cache_kwargs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if attn_state is not None:
            raise NotImplementedError("RWKV-7 layers keep no attention state.")
        if layer_idx == 0:
            self._seen_tokens += 1 if offset is None else offset
        while len(self.states) <= layer_idx:
            self.states.append(
                {"recurrent_state": None, "attn_state": None, "conv_state": None, "ffn_state": None}
            )
        state = self.states[layer_idx]
        for key, val in (
            ("recurrent_state", recurrent_state),
            ("conv_state", conv_state),
            ("ffn_state", ffn_state),
        ):
            if val is not None:
                state[key] = val
        return state

    def get_seq_length(self, layer_idx: int | None = 0, cache_position: Any = None) -> int:
        return self._seen_tokens if self.states else 0

    def get_max_cache_shape(self, layer_idx: int = 0) -> int:
        return -1

    def get_mask_sizes(self, cache_position: torch.Tensor, layer_idx: int = 0) -> tuple[int, int]:
        return self._seen_tokens + int(cache_position.shape[0]), 0

    def _map(self, fn: Any) -> None:
        self.states = [
            {k: (fn(v) if isinstance(v, torch.Tensor) else v) for k, v in s.items()}
            for s in self.states
        ]

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        self._map(lambda t: t.index_select(0, beam_idx.to(t.device)))

    def batch_repeat_interleave(self, repeats: int) -> None:
        self._map(lambda t: t.repeat_interleave(repeats, dim=0))

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        self.reorder_cache(indices)  # type: ignore[arg-type]

    def crop(self, max_length: int) -> None:
        if max_length < 0:
            max_length = max(0, self._seen_tokens + max_length)
        if max_length < self._seen_tokens:
            raise NotImplementedError("A recurrent cache cannot be rolled back.")

    def reset(self) -> None:
        self.states.clear()
        self._seen_tokens = 0

    def to_legacy_cache(self) -> tuple[dict[str, Any], ...]:
        return tuple(self.states)

    @classmethod
    def from_legacy_cache(cls, past_key_values: Any = None, seen_tokens: int = 0) -> Cache:
        if isinstance(past_key_values, cls):
            return past_key_values
        cache = cls(seen_tokens=seen_tokens)
        if isinstance(past_key_values, (list, tuple)):
            cache.states.extend(dict(s) for s in past_key_values)
        return cache


def token_shift(
    x: torch.Tensor,
    cu_seqlens: torch.Tensor | None = None,
    cache: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``fla.modules.token_shift.token_shift(..., output_cache=True)``.

    Returns ``delta = x[t-1] - x[t]`` (``x[-1]`` is ``cache``, or zero) and the last
    token of each sequence, ``(N, D)``, to pass as the next call's ``cache``.
    """
    batch, _, dim = x.shape
    if cu_seqlens is None:
        prev = (
            x.new_zeros(batch, 1, dim) if cache is None else cache.to(x.dtype).view(batch, 1, dim)
        )
        shifted = prev if x.shape[1] == 1 else torch.cat([prev, x[:, :-1]], dim=1)
        return shifted - x, x[:, -1]
    if batch != 1:
        raise ValueError("token_shift with cu_seqlens requires batch == 1")
    cu = cu_seqlens.to(device=x.device, dtype=torch.long)
    starts, ends = cu[:-1], cu[1:]
    n = int(starts.shape[0])
    first = x.new_zeros(n, dim) if cache is None else cache.to(x.dtype).view(n, dim)
    nonempty = ends > starts
    shifted = torch.cat([x.new_zeros(1, 1, dim), x[:, :-1]], dim=1)
    s_idx = starts[nonempty]
    shifted = shifted.index_put((torch.zeros_like(s_idx), s_idx), first[nonempty])
    last = torch.where(nonempty[:, None], x[0, (ends - 1).clamp(min=0)], first)
    return shifted - x, last


def _wkv(
    r: torch.Tensor,
    w: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    cu_seqlens: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """``fla.ops.rwkv7.chunk_rwkv7(..., scale=1.0)`` on ``metal_ssm`` (Metal on ``mps``)."""
    if r.device.type == "mps":
        fn = importlib.import_module("metal_ssm.ops").rwkv7
    else:
        fn = importlib.import_module("metal_ssm.reference").ref_rwkv7
    res = fn(
        r,
        w,
        k,
        v,
        a,
        b,
        scale=1.0,
        initial_state=initial_state,
        return_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
    )
    if output_final_state:
        return res[0], res[1]
    return res, None


def _fused_step(
    k_dim: int, v_dim: int, *tensors: torch.Tensor | None
) -> Callable[..., tuple[torch.Tensor, torch.Tensor]] | None:
    """``metal_ssm.ops.rwkv7_block_step`` when its kernel can replace the separate ops.

    ``None`` keeps the separate path: outside ``mps``, when a gradient is needed (the
    step is decode only), for head sizes the kernel does not handle and when the op is
    disabled, so that the recurrence still runs on ``ops.rwkv7``.
    """
    if tensors[0] is None or tensors[0].device.type != "mps":
        return None
    if torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in tensors):
        return None
    ops = importlib.import_module("metal_ssm.ops")
    if (
        k_dim not in ops._RWKV7_HEAD_DIMS
        or v_dim > ops._RWKV7_BLOCK_STEP_MAX_V
        or is_op_disabled("rwkv7_block_step")
    ):
        return None
    step: Callable[..., tuple[torch.Tensor, torch.Tensor]] = ops.rwkv7_block_step
    return step


class _L2Wrap(torch.autograd.Function):
    """``fla.modules.l2warp``: identity on the loss; adds ``1e-4 * max_logit / (B*T)``
    to the gradient of each position's largest logit, against bf16 over-confidence."""

    @staticmethod
    def forward(ctx: Any, loss: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        maxx, ids = torch.max(logits, dim=-1, keepdim=True)
        ctx.logits_shape = logits.shape
        factor = 1e-4 / (logits.shape[0] * logits.shape[1])
        ctx.save_for_backward(maxx * factor, ids)
        return loss

    @staticmethod
    def backward(ctx: Any, dloss: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        maxx, ids = ctx.saved_tensors
        dlogits = torch.zeros(ctx.logits_shape, device=dloss.device, dtype=maxx.dtype)
        dlogits.scatter_(-1, ids, (maxx * dloss).to(maxx.dtype))
        return dloss, dlogits


def l2_warp(loss: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    out: torch.Tensor = _L2Wrap.apply(loss, logits)
    return out


class LoRA(nn.Module):
    """``fla.layers.rwkv6.LoRA``: ``Linear -> activation -> Linear`` (parameters ``lora.0``,
    ``lora.2``)."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        low_rank_dim: int,
        bias: bool | None = True,
        activation: str | None = "tanh",
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.low_rank_dim = low_rank_dim
        self.bias = bias
        act: nn.Module
        if activation is None:
            act = nn.Identity()
        elif activation == "sigmoid":
            act = nn.Sigmoid()
        elif activation == "tanh":
            act = nn.Tanh()
        elif activation == "relu":
            act = nn.ReLU()
        else:
            raise ValueError(f"Not supported activation `{activation}`.")
        self.activation = act
        self.lora = nn.Sequential(
            nn.Linear(input_dim, low_rank_dim, bias=False),
            act,
            nn.Linear(low_rank_dim, output_dim, bias=bool(bias)),
        )
        if _init_enabled():
            self._initialize_weights(self)

    def __repr__(self) -> str:
        s = f"{self.__class__.__name__}(input_dim={self.input_dim}, "
        s += f"low_rank_dim={self.low_rank_dim}, output_dim={self.output_dim}"
        if not self.bias:
            s += f", bias={self.bias}"
        return s + ")"

    def _linear(self, i: int) -> nn.Linear:
        return cast(nn.Linear, self.lora[i])

    @torch.no_grad()
    def _initialize_weights(self, module: nn.Module) -> None:
        if getattr(module, "_is_hf_initialized", False):
            return
        nn.init.zeros_(self._linear(0).weight)
        up = self._linear(2)
        w2 = up.weight
        gain = math.sqrt(w2.shape[1] / w2.shape[0]) if w2.shape[1] > w2.shape[0] else 1
        w32 = w2.float()
        nn.init.orthogonal_(w32, gain=gain * 0.1)
        w2.copy_(w32.to(w2.dtype))
        if up.bias is not None:
            nn.init.zeros_(up.bias)
        setattr(module, "_is_hf_initialized", True)  # noqa: B010

    @torch.no_grad()
    def set_bias_value(self, value: Any) -> None:
        bias = self._linear(2).bias
        if self.bias and bias is not None:
            if isinstance(value, torch.Tensor):
                bias.copy_(value.to(bias.dtype))
            else:
                nn.init.constant_(bias, value)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.lora(x)
        return out


def _mark_rwkv_modules(root: nn.Module) -> None:
    for module in root.modules():
        setattr(module, "_in_rwkv_module", True)  # noqa: B010


class RWKV7Attention(nn.Module):
    """``fla.layers.rwkv7.RWKV7Attention`` (time mixing)."""

    def __init__(
        self,
        mode: str = "chunk",
        hidden_size: int = 1024,
        head_dim: int | None = 64,
        num_heads: int | None = None,
        decay_low_rank_dim: int | None = None,
        gate_low_rank_dim: int | None = None,
        a_low_rank_dim: int | None = None,
        v_low_rank_dim: int | None = None,
        elementwise_affine: bool | None = True,
        norm_eps: float = 1e-5,
        layer_idx: int | None = None,
        fuse_norm: bool = False,
        value_dim: int | None = None,
        num_hidden_layers: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        if mode not in ("chunk", "fused_recurrent"):
            raise ValueError(f"Not supported mode `{mode}`.")
        self.mode = mode
        self.hidden_size = hidden_size
        self.key_dim = hidden_size
        self.value_dim = value_dim if value_dim is not None else hidden_size
        if head_dim is not None:
            if hidden_size % head_dim:
                raise ValueError(f"hidden_size {hidden_size} is not divisible by {head_dim}")
            self.head_dim = head_dim
            self.num_heads = hidden_size // head_dim
        elif num_heads is not None:
            if hidden_size % num_heads:
                raise ValueError(f"hidden_size {hidden_size} is not divisible by {num_heads}")
            self.head_dim = hidden_size // num_heads
            self.num_heads = num_heads
        else:
            raise ValueError("Either `head_dim` or `num_heads` must be specified.")
        if self.value_dim % self.num_heads:
            raise ValueError("`value_dim` must be divisible by `num_heads`")
        self.head_v_dim = self.value_dim // self.num_heads

        factor = self.head_dim / 64
        root = hidden_size**0.5
        if decay_low_rank_dim is None:
            decay_low_rank_dim = max(32, int(round(2.5 * root * factor / 32) * 32))
        if gate_low_rank_dim is None:
            gate_low_rank_dim = max(32, int(round(5 * root / 32) * 32))
        if a_low_rank_dim is None:
            a_low_rank_dim = max(32, int(round(2.5 * root * factor / 32) * 32))
        if v_low_rank_dim is None:
            v_low_rank_dim = max(32, int(round(1.7 * root * factor / 32) * 32))
        self.decay_low_rank_dim = decay_low_rank_dim
        self.gate_low_rank_dim = gate_low_rank_dim
        self.a_low_rank_dim = a_low_rank_dim
        self.v_low_rank_dim = v_low_rank_dim

        self.layer_idx = layer_idx
        self.num_hidden_layers = num_hidden_layers
        self.fuse_norm = fuse_norm

        self.x_r = nn.Parameter(torch.zeros(1, 1, hidden_size))
        self.x_w = nn.Parameter(torch.zeros(1, 1, hidden_size))
        self.x_k = nn.Parameter(torch.zeros(1, 1, hidden_size))
        self.x_v = nn.Parameter(torch.zeros(1, 1, hidden_size))
        self.x_a = nn.Parameter(torch.zeros(1, 1, hidden_size))
        self.x_g = nn.Parameter(torch.zeros(1, 1, hidden_size))

        self.k_k = nn.Parameter(torch.zeros(self.key_dim))
        self.k_a = nn.Parameter(torch.zeros(self.key_dim))
        self.r_k = nn.Parameter(torch.zeros(self.num_heads, self.head_dim))

        self.r_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, self.value_dim, bias=False)
        self.o_proj = nn.Linear(self.value_dim, hidden_size, bias=False)

        self.w_lora = LoRA(hidden_size, self.key_dim, decay_low_rank_dim, activation="tanh")
        if self.layer_idx != 0:
            self.v_lora = LoRA(hidden_size, self.value_dim, v_low_rank_dim, activation=None)
        self.a_lora = LoRA(hidden_size, self.key_dim, a_low_rank_dim, activation=None)
        self.g_lora = LoRA(
            hidden_size, self.value_dim, gate_low_rank_dim, activation="sigmoid", bias=False
        )
        # ``fla.modules.GroupNorm`` (fuse_norm) and ``nn.GroupNorm`` compute the same thing.
        self.g_norm = nn.GroupNorm(
            num_groups=self.num_heads,
            num_channels=self.value_dim,
            eps=self.head_dim * norm_eps,
            affine=bool(elementwise_affine),
        )

        if _init_enabled():
            self._initialize_weights(self)
        _mark_rwkv_modules(self)

    @torch.no_grad()
    def _initialize_weights(self, module: nn.Module) -> None:
        """The RWKV-7 reference initialization, as ``fla`` applies it."""
        if getattr(module, "_is_hf_initialized", False):
            return
        if self.layer_idx is not None:
            n_layers = self.num_hidden_layers or 1
            ratio_0_to_1 = self.layer_idx / max(n_layers - 1, 1)
            ratio_1_to_almost0 = 1.0 - self.layer_idx / n_layers
            d = self.hidden_size
            dev = self.x_r.device
            n = torch.arange(d, device=dev, dtype=torch.float32)
            ddd = (n / d).view(1, 1, d)
            linear = n / (d - 1) - 0.5
            half = (self.head_dim - 1) / 2
            zigzag = ((n % self.head_dim) - half) / half
            zigzag = zigzag * zigzag.abs()
            www = -6 + 6 * (n / (d - 1)) ** (1 + 1 * ratio_0_to_1**0.3)

            for name, p in (
                ("x_r", 0.2), ("x_w", 0.9), ("x_k", 0.7), ("x_v", 0.7), ("x_a", 0.9), ("x_g", 0.2),
            ):  # fmt: skip
                param = getattr(self, name)
                param.copy_(1.0 - torch.pow(ddd, p * ratio_1_to_almost0))

            nn.init.constant_(self.k_a, 1.02)
            nn.init.constant_(self.r_k, -0.04)
            self.k_k.copy_(0.71 - linear * 0.1)
            self.w_lora.set_bias_value(www + 0.5 + zigzag * 2.5)
            self.a_lora.set_bias_value(-0.19 + zigzag * 0.3 + linear * 0.4)
            if self.layer_idx != 0:
                if self.value_dim == self.hidden_size:
                    v_linear = linear
                else:
                    nv = torch.arange(self.value_dim, device=dev, dtype=torch.float32)
                    v_linear = nv / max(self.value_dim - 1, 1) - 0.5
                self.v_lora.set_bias_value(0.73 - v_linear * 0.4)

            if self.g_norm.weight is not None:
                self.g_norm.weight.fill_(((self.layer_idx + 1) / n_layers) ** 0.7)
            self._orthogonal_init(self.r_proj.weight)
            self._orthogonal_init(self.k_proj.weight, gain=0.1)
            self._orthogonal_init(self.v_proj.weight)
            self.o_proj.weight.zero_()
        setattr(module, "_is_hf_initialized", True)  # noqa: B010

    @staticmethod
    def _orthogonal_init(weight: torch.Tensor, gain: float = 1.0) -> None:
        w32 = weight.float()
        nn.init.orthogonal_(w32, gain=gain)
        weight.copy_(w32)

    def _load_from_state_dict(
        self, state_dict: dict[str, Any], prefix: str, *args: Any, **kwargs: Any
    ) -> None:
        # Version-1 ``fla`` checkpoints stack the six mixing vectors as ``x_x``.
        x_x = state_dict.pop(prefix + "x_x", None)
        if x_x is not None:
            for i, name in enumerate(("x_r", "x_w", "x_k", "x_v", "x_a", "x_g")):
                state_dict[prefix + name] = x_x[i].view(1, 1, -1)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Cache | None = None,
        use_cache: bool | None = False,
        output_attentions: bool | None = False,
        v_first: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, None, Cache | None, torch.Tensor]:
        batch_size, seq_len, _ = hidden_states.shape
        am = None
        if attention_mask is not None:
            if attention_mask.dim() != 2:
                raise ValueError(
                    "Expected attention_mask as a 0-1 matrix of shape [batch_size, seq_len]."
                )
            am = attention_mask.narrow(1, attention_mask.size(1) - seq_len, seq_len).unsqueeze(-1)
            hidden_states = hidden_states.mul(am)

        last_state = None
        if past_key_values is not None and len(past_key_values) > (self.layer_idx or 0):
            last_state = past_key_values[self.layer_idx or 0]
        conv_cache = last_state["conv_state"] if last_state is not None else None
        recurrent_state = last_state["recurrent_state"] if last_state is not None else None

        delta, conv_state = token_shift(hidden_states, cu_seqlens, conv_cache)
        xr = torch.addcmul(hidden_states, delta, self.x_r)
        xw = torch.addcmul(hidden_states, delta, self.x_w)
        xk = torch.addcmul(hidden_states, delta, self.x_k)
        xv = torch.addcmul(hidden_states, delta, self.x_v)
        xa = torch.addcmul(hidden_states, delta, self.x_a)
        xg = torch.addcmul(hidden_states, delta, self.x_g)

        r = self.r_proj(xr)
        w = self.w_lora(xw)
        k = self.k_proj(xk)
        v = self.v_proj(xv)
        a = self.a_lora(xa)
        g = self.g_lora(xg)
        first = self.layer_idx == 0 or v_first is None
        v_gate = None if first else self.v_lora(xv)

        step = None
        if seq_len == 1 and cu_seqlens is None:
            step = _fused_step(
                self.head_dim, self.head_v_dim,
                r, w, k, v, a, g, v_gate, v_first, recurrent_state,
                self.k_k, self.k_a, self.r_k, self.g_norm.weight, self.g_norm.bias,
            )  # fmt: skip
        if step is not None:
            if recurrent_state is None:
                recurrent_state = r.new_zeros(
                    (batch_size, self.num_heads, self.head_dim, self.head_v_dim),
                    dtype=torch.float32,
                )
            # Masking both inputs of the value mix masks its result, as ``v * am`` below.
            v_in = v if am is None else v * am
            vf_in = None
            if not first:
                assert v_first is not None
                vf_in = (v_first if am is None else v_first * am).view(batch_size, -1)
            o, recurrent_state = step(
                r.view(batch_size, -1),
                w.view(batch_size, -1),
                k.view(batch_size, -1),
                v_in.view(batch_size, -1),
                a.view(batch_size, -1),
                recurrent_state,
                self.k_k,
                self.k_a,
                self.r_k,
                g.view(batch_size, -1),
                v_first=vf_in,
                v_gate=None if v_gate is None else v_gate.view(batch_size, -1),
                norm_weight=self.g_norm.weight,
                norm_bias=self.g_norm.bias,
                norm_eps=self.g_norm.eps,
            )
            if past_key_values is not None:
                past_key_values.update(
                    recurrent_state=recurrent_state if use_cache else None,
                    conv_state=conv_state,
                    layer_idx=self.layer_idx or 0,
                    offset=seq_len,
                )
            o = self.o_proj(o.view(batch_size, 1, -1))
            return o, None, past_key_values, v if first else cast(torch.Tensor, v_first)

        w = _W_SCALE * w.sigmoid()
        if v_gate is None:
            v_first = v
        else:
            assert v_first is not None
            v = torch.lerp(v, v_first, v_gate.sigmoid())
        a = a.sigmoid()

        def _heads(t: torch.Tensor, d: int) -> torch.Tensor:
            return t.view(batch_size, seq_len, -1, d)

        kk = F.normalize(_heads(k * self.k_k, self.head_dim), dim=-1, p=2.0)
        k = k.addcmul(k * (a - 1), self.k_a)
        if am is not None:
            v = v * am

        r, w, k, a = (_heads(t, self.head_dim) for t in (r, w, k, a))
        v = _heads(v, self.head_v_dim)

        o, recurrent_state = _wkv(
            r, w, k, v, -kk, kk * a,
            initial_state=recurrent_state,
            output_final_state=bool(use_cache),
            cu_seqlens=cu_seqlens,
        )  # fmt: skip

        if past_key_values is not None:
            past_key_values.update(
                recurrent_state=recurrent_state,
                conv_state=conv_state,
                layer_idx=self.layer_idx or 0,
                offset=seq_len,
            )

        o = self.g_norm(o.reshape(batch_size * seq_len, -1)).view(batch_size, seq_len, -1)
        # ``fla``'s ``gate_output_correction``: ``(o + ((r * k * r_k).sum(-1) * v)) * g``
        corr = ((r * k * self.r_k).sum(-1, keepdim=True) * v).view(batch_size, seq_len, -1)
        o = self.o_proj((o + corr) * g)
        return o, None, past_key_values, v_first


_ACTIVATIONS: dict[str, Any] = {
    "sqrelu": lambda x: F.relu(x).square(),
    "relu": F.relu,
    "gelu": F.gelu,
    "silu": F.silu,
    "swish": F.silu,
    "tanh": torch.tanh,
    "sigmoid": torch.sigmoid,
}


class RWKV7FeedForward(nn.Module):
    """``fla.models.rwkv7.modeling_rwkv7.RWKV7FeedForward`` (channel mixing)."""

    def __init__(
        self,
        hidden_size: int,
        hidden_ratio: float | None = None,
        intermediate_size: int | None = None,
        hidden_act: str = "sqrelu",
        layer_idx: int | None = None,
        num_hidden_layers: int | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        if hidden_ratio is None:
            hidden_ratio = 4
        if intermediate_size is None:
            intermediate_size = int(hidden_size * hidden_ratio)
            intermediate_size = 32 * ((intermediate_size + 32 - 1) // 32)
        self.hidden_ratio = hidden_ratio
        self.intermediate_size = intermediate_size

        self.x_k = nn.Parameter(torch.zeros(hidden_size))
        self.key = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.value = nn.Linear(intermediate_size, hidden_size, bias=False)
        if hidden_act not in _ACTIVATIONS:
            raise ValueError(f"Not supported activation `{hidden_act}`.")
        self.act_fn = _ACTIVATIONS[hidden_act]

        self.layer_idx = layer_idx
        self.num_hidden_layers = num_hidden_layers
        if _init_enabled():
            self._initialize_weights(self)
        _mark_rwkv_modules(self)

    @torch.no_grad()
    def _initialize_weights(self, module: nn.Module) -> None:
        if self.layer_idx is not None and self.num_hidden_layers:
            ratio_1_to_almost0 = 1.0 - self.layer_idx / self.num_hidden_layers
            ddd = torch.arange(self.hidden_size, dtype=torch.float32) / self.hidden_size
            self.x_k.copy_(1.0 - torch.pow(ddd, ratio_1_to_almost0**4))
        w32 = self.key.weight.float()
        nn.init.orthogonal_(w32)
        self.key.weight.copy_(w32)
        self.value.weight.zero_()

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        state: Cache | None = None,
        cu_seqlens: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, Cache | None]:
        if attention_mask is not None:
            x = x.mul(attention_mask[:, -x.shape[-2] :, None])
        layer = self.layer_idx or 0
        cache = None
        if state is not None and len(state) > layer:
            cache = state[layer]["ffn_state"]
        delta, ffn_state = token_shift(x, cu_seqlens, cache)
        if state is not None:
            state.update(ffn_state=ffn_state, layer_idx=layer, offset=0)
        out: torch.Tensor = self.value(self.act_fn(self.key(x.addcmul(delta, self.x_k))))
        return out, state


class RWKV7Block(_BlockBase):
    def __init__(self, config: RWKV7Config, layer_idx: int) -> None:
        super().__init__()
        if config.attn is not None:
            raise NotImplementedError(
                "metal_ssm's RWKV-7 port does not support hybrid attention layers (config.attn)."
            )
        self.config = config
        self.layer_idx = layer_idx

        def _ln() -> nn.LayerNorm:
            return nn.LayerNorm(config.hidden_size, bias=config.norm_bias, eps=config.norm_eps)

        if config.norm_first and layer_idx == 0:
            self.pre_norm = _ln()
        self.attn_norm = _ln()
        self.attn = RWKV7Attention(
            mode=config.attn_mode,
            hidden_size=config.hidden_size,
            head_dim=config.head_dim,
            num_heads=config.num_heads,
            decay_low_rank_dim=config.decay_low_rank_dim,
            gate_low_rank_dim=config.gate_low_rank_dim,
            a_low_rank_dim=config.a_low_rank_dim,
            v_low_rank_dim=config.v_low_rank_dim,
            norm_eps=config.norm_eps,
            fuse_norm=config.fuse_norm,
            layer_idx=layer_idx,
            value_dim=config.value_dim[layer_idx],
            num_hidden_layers=config.num_hidden_layers,
        )
        self.ffn_norm = _ln()
        self.ffn = RWKV7FeedForward(
            hidden_size=config.hidden_size,
            hidden_ratio=config.hidden_ratio,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            layer_idx=layer_idx,
            num_hidden_layers=config.num_hidden_layers,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Cache | None = None,
        use_cache: bool | None = False,
        output_attentions: bool | None = False,
        v_first: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, None, Cache | None, torch.Tensor]:
        residual = self.pre_norm(hidden_states) if hasattr(self, "pre_norm") else hidden_states
        hidden_states = self.attn_norm(residual)
        hidden_states, attentions, past_key_values, v_first = self.attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_attentions=output_attentions,
            v_first=v_first,
            cu_seqlens=cu_seqlens,
            **kwargs,
        )
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.ffn_norm(hidden_states)
        hidden_states, past_key_values = self.ffn(
            hidden_states, attention_mask, past_key_values, cu_seqlens, **kwargs
        )
        hidden_states = residual + hidden_states
        return hidden_states, attentions, past_key_values, v_first


class RWKV7PreTrainedModel(PreTrainedModel):  # type: ignore[no-untyped-call]
    config_class = RWKV7Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["RWKV7Block"]  # noqa: RUF012
    _supports_cache_class = True
    _skip_keys_device_placement = ["past_key_values"]  # type: ignore[assignment]  # noqa: RUF012
    _is_stateful = True

    @torch.no_grad()
    def _init_weights(
        self,
        module: nn.Module,
        rescale_prenorm_residual: bool = True,
        num_residuals_per_layer: int = 2,
    ) -> None:
        if isinstance(module, nn.Embedding):
            if not getattr(module.weight, "_is_hf_initialized", False):
                nn.init.uniform_(module.weight, a=-1e-4, b=1e-4)
        elif isinstance(module, nn.Linear) and module is getattr(self, "lm_head", None):
            if not getattr(module.weight, "_is_hf_initialized", False):
                cfg = self.config
                scale = 0.5
                if cfg.vocab_size > cfg.hidden_size:
                    scale = 0.5 * math.sqrt(cfg.vocab_size / cfg.hidden_size)
                w32 = module.weight.float()
                nn.init.orthogonal_(w32, gain=scale)
                module.weight.copy_(w32)
        elif isinstance(module, (nn.Linear, nn.Conv1d)) and not getattr(
            module, "_in_rwkv_module", False
        ):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif hasattr(module, "reset_parameters") and not getattr(module, "_in_rwkv_module", False):
            module.reset_parameters()  # type: ignore[operator]

        o_proj = getattr(module, "o_proj", None)
        if rescale_prenorm_residual and isinstance(o_proj, nn.Linear):
            p = o_proj.weight
            nn.init.kaiming_uniform_(p, a=math.sqrt(5))
            p /= math.sqrt(num_residuals_per_layer * self.config.num_hidden_layers)


class RWKV7Model(RWKV7PreTrainedModel):  # type: ignore[no-untyped-call]
    def __init__(self, config: RWKV7Config) -> None:
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embeddings = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [RWKV7Block(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = nn.LayerNorm(config.hidden_size, bias=config.norm_bias, eps=config.norm_eps)
        self.gradient_checkpointing = False
        self.post_init()  # type: ignore[no-untyped-call]

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embeddings

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.embeddings = cast(nn.Embedding, value)

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        past_key_values: Cache | None = None,
        use_cache: bool | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        cu_seqlens: torch.LongTensor | None = None,
        **kwargs: Any,
    ) -> tuple[Any, ...] | BaseModelOutputWithPast:
        if output_attentions:
            warnings.warn(
                "`RWKV7Model` does not `output_attentions` now, setting it to `False`.",
                stacklevel=2,
            )
        output_hidden_states = (
            output_hidden_states
            if output_hidden_states is not None
            else self.config.output_hidden_states
        )
        if use_cache is None:
            use_cache = self.config.use_cache if not self.training else False
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        hidden_states = self.embeddings(input_ids) if inputs_embeds is None else inputs_embeds

        cache = kwargs.pop("cache", None)  # its name in ``transformers`` 5
        if cache is not None:
            past_key_values = cache
        if use_cache and not isinstance(past_key_values, Cache):
            past_key_values = Cache.from_legacy_cache(past_key_values)

        all_hidden_states: tuple[torch.Tensor, ...] | None = () if output_hidden_states else None
        v_first = torch.zeros_like(hidden_states)
        for layer in self.layers:
            if all_hidden_states is not None:
                all_hidden_states += (hidden_states,)
            hidden_states, _, past_key_values, v_first = layer(
                hidden_states,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                use_cache=use_cache,
                v_first=v_first,
                cu_seqlens=cu_seqlens,
                **kwargs,
            )
        hidden_states = self.norm(hidden_states)
        if all_hidden_states is not None:
            all_hidden_states += (hidden_states,)

        if not return_dict:
            return tuple(
                i for i in (hidden_states, past_key_values, all_hidden_states) if i is not None
            )
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
            hidden_states=cast(Any, all_hidden_states),
            attentions=None,
        )


class RWKV7ForCausalLM(RWKV7PreTrainedModel, GenerationMixin):  # type: ignore[no-untyped-call,misc]
    _tied_weights_keys: Any = _TIED_WEIGHTS

    def __init__(self, config: RWKV7Config) -> None:
        super().__init__(config)
        self.model: RWKV7Model = RWKV7Model(config)
        self.vocab_size = config.vocab_size
        self.lm_head: nn.Linear = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.criterion: nn.Module | None = None
        self.post_init()  # type: ignore[no-untyped-call]

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.embeddings

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.model.embeddings = cast(nn.Embedding, value)

    def get_output_embeddings(self) -> nn.Linear:
        return self.lm_head

    def set_output_embeddings(self, new_embeddings: nn.Module) -> None:
        self.lm_head = cast(nn.Linear, new_embeddings)

    def get_decoder(self) -> RWKV7Model:
        return self.model

    def set_decoder(self, decoder: RWKV7Model) -> None:
        self.model = decoder

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        past_key_values: Cache | None = None,
        labels: torch.LongTensor | None = None,
        shift_labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        logits_to_keep: int | torch.Tensor | None = 0,
        num_items_in_batch: int | torch.Tensor | None = None,
        **kwargs: Any,
    ) -> tuple[Any, ...] | CausalLMOutputWithPast:
        # The name ``generate`` of ``transformers`` 5 gives ``past_key_values``.
        cache = kwargs.pop("cache", None)
        if cache is not None:
            past_key_values = cache
        kwargs.pop("cache_position", None)
        kwargs.pop("position_ids", None)
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            **kwargs,
        )
        hidden_states = outputs[0]
        loss, logits = self._compute_logits_and_loss(
            hidden_states, labels, logits_to_keep, shift_labels, num_items_in_batch
        )
        if not return_dict:
            output = (logits, *outputs[1:])
            return (loss, *output) if loss is not None else output
        return CausalLMOutputWithPast(
            loss=cast(Any, loss),
            logits=cast(Any, logits),
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=None,
        )

    def _compute_logits_and_loss(
        self,
        hidden_states: torch.Tensor,
        labels: torch.Tensor | None,
        logits_to_keep: int | torch.Tensor | None,
        shift_labels: torch.Tensor | None,
        num_items_in_batch: int | torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        """``fla``'s ``FLAForCausalLM`` loss; its fused cross-entropy kernels compute the
        plain (unfused) cross-entropy below."""
        has_labels = labels is not None or shift_labels is not None
        if has_labels or logits_to_keep is None:
            selected = hidden_states
        elif isinstance(logits_to_keep, int):
            selected = hidden_states[:, -logits_to_keep:]
        else:
            selected = hidden_states[:, logits_to_keep]
        logits: torch.Tensor = self.lm_head(selected)
        if not has_labels:
            return None, logits

        reduction = "mean" if num_items_in_batch is None else "sum"
        criterion = self.criterion or nn.CrossEntropyLoss(reduction=reduction)
        if num_items_in_batch is not None and self.criterion is not None:
            criterion = nn.CrossEntropyLoss(
                reduction="sum", ignore_index=getattr(criterion, "ignore_index", -100)
            )
        ignore = int(getattr(criterion, "ignore_index", -100))
        if shift_labels is None:
            assert labels is not None
            labels = labels.to(hidden_states.device)
            shift_labels = torch.cat((labels[..., 1:], torch.full_like(labels[:, :1], ignore)), 1)
        else:
            shift_labels = shift_labels.to(hidden_states.device)
        loss: torch.Tensor = criterion(
            logits.reshape(shift_labels.numel(), -1), shift_labels.reshape(-1)
        )
        if getattr(self.config, "use_l2warp", False):
            loss = l2_warp(loss, logits)
        if num_items_in_batch is not None:
            if isinstance(num_items_in_batch, torch.Tensor):
                num_items_in_batch = num_items_in_batch.to(loss.device)
            loss = loss / num_items_in_batch
        return loss, logits


def _register_auto_classes() -> None:
    from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

    try:
        AutoConfig.register(RWKV7Config.model_type, RWKV7Config, exist_ok=True)
        AutoModel.register(RWKV7Config, RWKV7Model, exist_ok=True)
        AutoModelForCausalLM.register(RWKV7Config, RWKV7ForCausalLM, exist_ok=True)
    except (TypeError, ValueError):  # pragma: no cover - another rwkv7 registered first
        pass


_register_auto_classes()
