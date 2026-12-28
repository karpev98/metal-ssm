"""Trainable Keras layers built on the Metal kernels.

The recurrent layers share one state convention: ``layer(x, initial_state=state,
return_state=True)`` returns ``(output, new_state)`` and continues a sequence (with
gradients), and ``layer.step(x_t, state)`` is the fused one-token decode (no gradients).
Weight layouts follow Hugging Face ``transformers``, except that Keras ``Dense`` kernels are
the transpose of PyTorch's and convolution kernels are ``(channels, width)``.

Layers with a ``cu_seqlens`` argument take a packed batch: ``N`` sequences one after the other
in a single row, ``(1, L, D)``, with their boundaries ``[0, ..., L]`` of shape ``(N + 1,)``.
States then have one entry per sequence, ``N`` in place of ``B``.
"""

from __future__ import annotations

import math
from typing import Any

import keras
import numpy as np

from metal_ssm import ops as _ops
from metal_ssm.reference.pure_ops import RWKV7_W_SCALE

__all__ = [
    "MLSTM",
    "RWKV7",
    "SLSTM",
    "CausalConv1D",
    "GatedDeltaNet",
    "GatedRMSNorm",
    "KimiDeltaAttention",
    "Mamba",
    "Mamba2",
]

_register = keras.saving.register_keras_serializable(package="metal_ssm")


def _conv_initializer(width: int) -> Any:
    # PyTorch's Conv1d default for a depthwise convolution.
    bound = width**-0.5
    return keras.initializers.RandomUniform(-bound, bound)


def _log_uniform_initializer(low: float, high: float) -> Any:
    """Log of a uniform sample: the ``A_log`` parameterization of ``A = -exp(A_log)``."""
    base = keras.initializers.RandomUniform(low, high)

    def init(shape: Any, dtype: Any = None) -> Any:
        return keras.ops.log(base(shape, dtype=dtype))

    return init


def _dt_bias_initializer(dt_min: float, dt_max: float, dt_floor: float) -> Any:
    """Inverse softplus of a log-uniform time step in ``[dt_min, dt_max]``."""
    base = keras.initializers.RandomUniform(math.log(dt_min), math.log(dt_max))

    def init(shape: Any, dtype: Any = None) -> Any:
        dt = keras.ops.maximum(keras.ops.exp(base(shape, dtype=dtype)), dt_floor)
        return dt + keras.ops.log(-keras.ops.expm1(-dt))

    return init


def _check_positive(**values: int) -> None:
    for name, value in values.items():
        if int(value) < 1:
            raise ValueError(f"{name} must be >= 1, got {value}.")


def _check_conv_width(value: int, low: int) -> None:
    if not low <= int(value) <= 4:
        raise ValueError(f"The convolution width must be in {low}..4, got {value}.")


def _check_dt(dt_min: float, dt_max: float, dt_init_floor: float) -> None:
    if not 0.0 < dt_min <= dt_max or dt_init_floor <= 0.0:
        raise ValueError(
            f"Expected 0 < dt_min <= dt_max and dt_init_floor > 0, got {dt_min}, {dt_max} "
            f"and {dt_init_floor}."
        )


class _MetalLayer(keras.layers.Layer):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.supports_masking = True

    def _io(self, x: Any) -> Any:
        """``x`` in the compute dtype: the kernels need one dtype for all their inputs."""
        return keras.ops.cast(x, self.compute_dtype)

    @staticmethod
    def _fp32(x: Any) -> Any:
        return keras.ops.cast(x, "float32")

    @staticmethod
    def _zero_masked(x: Any, mask: Any) -> Any:
        if mask is None:
            return x
        return x * keras.ops.cast(keras.ops.expand_dims(mask, -1), x.dtype)

    def _dense(self, units: int, use_bias: bool, name: str, **kwargs: Any) -> Any:
        return keras.layers.Dense(
            units, use_bias=use_bias, name=name, dtype=self.dtype_policy, **kwargs
        )


@_register
class GatedRMSNorm(_MetalLayer):
    """RMSNorm over groups of the last axis, with an optional ``SiLU(gate)`` factor.

    ``layer(x)`` normalizes; ``layer(x, gate)`` also multiplies by ``SiLU(gate)``, after the
    normalization with ``norm_before_gate=True`` and before it otherwise.
    """

    def __init__(
        self,
        epsilon: float = 1e-5,
        group_size: int | None = None,
        norm_before_gate: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.epsilon = float(epsilon)
        self.group_size = group_size
        self.norm_before_gate = bool(norm_before_gate)

    def build(self, input_shape: Any) -> None:
        self.scale = self.add_weight(name="scale", shape=(input_shape[-1],), initializer="ones")
        self.built = True

    def call(self, inputs: Any, gate: Any = None) -> Any:
        return _ops.rmsnorm_gated(
            self._io(inputs),
            None if gate is None else self._io(gate),
            self._io(self.scale),
            eps=self.epsilon,
            group_size=self.group_size,
            norm_before_gate=self.norm_before_gate,
        )

    def compute_output_shape(self, input_shape: Any) -> Any:
        return input_shape

    def get_config(self) -> dict[str, Any]:
        return {
            **super().get_config(),
            "epsilon": self.epsilon,
            "group_size": self.group_size,
            "norm_before_gate": self.norm_before_gate,
        }


class _RecurrentLayer(_MetalLayer):
    """Shared call contract of the layers that map ``(B, L, D)`` to ``(B, L, D)``.

    Keras passes an implicit mask as ``mask``, or as ``inputs_mask`` when ``initial_state`` is
    given too, so ``call`` takes both. Masked positions are fed to the layer as zeros.
    """

    def compute_output_shape(self, input_shape: Any) -> Any:
        return input_shape

    def compute_output_spec(self, *args: Any, **kwargs: Any) -> Any:
        # Trace the call: compute_output_shape alone does not describe return_state=True.
        return keras.Operation.compute_output_spec(self, *args, **kwargs)

    def get_initial_state(self, batch_size: int) -> Any:
        """All-zero state for ``batch_size`` sequences. The layer must be built."""
        raise NotImplementedError

    def _step_input(self, x: Any) -> tuple[Any, bool]:
        if not self.built:
            raise ValueError(
                f"{type(self).__name__}.step() needs a built layer: call it on a sequence or "
                "call build() first."
            )
        x = self._io(x)
        if len(x.shape) == 3 and x.shape[1] == 1:
            return x[:, 0], True
        if len(x.shape) != 2:
            raise ValueError(f"step() expects x of shape (B, D) or (B, 1, D), got {x.shape}.")
        return x, False

    def _add_conv(self, channels: int, width: int, use_bias: bool) -> None:
        self.conv_kernel = self.add_weight(
            name="conv_kernel", shape=(channels, width), initializer=_conv_initializer(width)
        )
        self.conv_bias = (
            self.add_weight(name="conv_bias", shape=(channels,), initializer="zeros")
            if use_bias
            else None
        )

    def _conv_weights(self) -> tuple[Any, Any]:
        bias = None if self.conv_bias is None else self._io(self.conv_bias)
        return self._io(self.conv_kernel), bias

    def _conv(self, x: Any, state: Any, cu_seqlens: Any = None) -> tuple[Any, Any]:
        kernel, bias = self._conv_weights()
        y, new_state = _ops.causal_conv1d(
            x,
            kernel,
            bias,
            activation="silu",
            initial_state=None if state is None else self._io(state),
            return_final_state=True,
            cu_seqlens=cu_seqlens,
        )
        return y, new_state

    def _add_fp32(self, name: str, shape: Any, initializer: Any) -> Any:
        # Kept out of autocasting: the kernels take these parameters in fp32.
        return self.add_weight(name=name, shape=shape, initializer=initializer, autocast=False)

    def _A(self) -> Any:
        return -keras.ops.exp(self._fp32(self.A_log))


@_register
class CausalConv1D(_RecurrentLayer):
    """Depthwise causal convolution over ``(B, L, C)``, width 1 to 4, with optional SiLU.

    The state is the last ``kernel_size - 1`` inputs, ``(B, C, kernel_size - 1)``.
    """

    def __init__(
        self,
        kernel_size: int = 4,
        activation: str | None = "silu",
        use_bias: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        _check_conv_width(kernel_size, 1)
        if activation not in (None, "none", "silu", "swish"):
            raise ValueError(f"activation must be None, 'silu' or 'swish', got {activation!r}.")
        self.kernel_size = int(kernel_size)
        self.activation: Any = activation
        self.use_bias = bool(use_bias)

    def build(self, input_shape: Any) -> None:
        self.channels = int(input_shape[-1])
        self._add_conv(self.channels, self.kernel_size, self.use_bias)
        self.built = True

    def call(
        self,
        inputs: Any,
        initial_state: Any = None,
        return_state: bool = False,
        mask: Any = None,
        inputs_mask: Any = None,
        cu_seqlens: Any = None,
    ) -> Any:
        mask = inputs_mask if mask is None else mask
        kernel, bias = self._conv_weights()
        return _ops.causal_conv1d(
            self._zero_masked(self._io(inputs), mask),
            kernel,
            bias,
            activation=self.activation or "none",
            initial_state=None if initial_state is None else self._io(initial_state),
            return_final_state=return_state,
            cu_seqlens=cu_seqlens,
        )

    def get_initial_state(self, batch_size: int) -> Any:
        return keras.ops.zeros(
            (batch_size, self.channels, self.kernel_size - 1), dtype=self.compute_dtype
        )

    def step(self, x: Any, state: Any) -> tuple[Any, Any]:
        """One token: ``x`` ``(B, C)`` or ``(B, 1, C)``. Returns ``(output, new_state)``."""
        x, keep_axis = self._step_input(x)
        kernel, bias = self._conv_weights()
        y, state = _ops.causal_conv1d_update(
            x, self._io(state), kernel, bias, activation=self.activation or "none"
        )
        return (y[:, None] if keep_axis else y), state

    def get_config(self) -> dict[str, Any]:
        return {
            **super().get_config(),
            "kernel_size": self.kernel_size,
            "activation": self.activation,
            "use_bias": self.use_bias,
        }


@_register
class Mamba(_RecurrentLayer):
    """Mamba-1 mixer: ``(B, L, D)`` to ``(B, L, D)``, without the residual and pre-norm.

    The state is ``(conv_state, ssm_state)`` of shapes ``(B, d_inner, d_conv - 1)`` and
    ``(B, d_inner, d_state)``. The Metal kernels cover ``d_state <= 16``.
    """

    def __init__(
        self,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dt_rank: int | None = None,
        dt_min: float = 1e-3,
        dt_max: float = 0.1,
        dt_init_floor: float = 1e-4,
        use_bias: bool = False,
        use_conv_bias: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        _check_positive(d_state=d_state, expand=expand)
        if dt_rank is not None:
            _check_positive(dt_rank=dt_rank)
        _check_conv_width(d_conv, 2)
        _check_dt(dt_min, dt_max, dt_init_floor)
        self.d_state = int(d_state)
        self.d_conv = int(d_conv)
        self.expand = int(expand)
        self.dt_rank = dt_rank
        self.dt_min = float(dt_min)
        self.dt_max = float(dt_max)
        self.dt_init_floor = float(dt_init_floor)
        self.use_bias = bool(use_bias)
        self.use_conv_bias = bool(use_conv_bias)

    def build(self, input_shape: Any) -> None:
        d_model = int(input_shape[-1])
        self.d_inner = d_inner = self.expand * d_model
        self._rank = rank = self.dt_rank or math.ceil(d_model / 16)
        self.in_proj = self._dense(2 * d_inner, self.use_bias, "in_proj")
        self.in_proj.build((None, None, d_model))
        self._add_conv(d_inner, self.d_conv, self.use_conv_bias)
        self.x_proj = self._dense(rank + 2 * self.d_state, False, "x_proj")
        self.x_proj.build((None, None, d_inner))
        bound = rank**-0.5
        self.dt_proj = self._dense(
            d_inner,
            False,
            "dt_proj",
            kernel_initializer=keras.initializers.RandomUniform(-bound, bound),
        )
        self.dt_proj.build((None, None, rank))
        self.dt_bias = self._add_fp32(
            "dt_bias",
            (d_inner,),
            _dt_bias_initializer(self.dt_min, self.dt_max, self.dt_init_floor),
        )

        def a_log(shape: Any, dtype: Any = None) -> Any:
            row = keras.ops.log(keras.ops.arange(1, shape[1] + 1, dtype="float32"))
            return keras.ops.cast(keras.ops.broadcast_to(row, shape), dtype)

        self.A_log = self._add_fp32("A_log", (d_inner, self.d_state), a_log)
        self.D = self._add_fp32("D", (d_inner,), "ones")
        self.out_proj = self._dense(d_model, self.use_bias, "out_proj")
        self.out_proj.build((None, None, d_inner))
        self.built = True

    def _ssm_inputs(self, x: Any) -> tuple[Any, Any, Any]:
        dt, b, c = keras.ops.split(self.x_proj(x), [self._rank, self._rank + self.d_state], axis=-1)
        return self.dt_proj(dt), b, c

    def call(
        self,
        inputs: Any,
        initial_state: Any = None,
        return_state: bool = False,
        mask: Any = None,
        inputs_mask: Any = None,
    ) -> Any:
        mask = inputs_mask if mask is None else mask
        conv_state, ssm_state = (None, None) if initial_state is None else initial_state
        x, z = keras.ops.split(self.in_proj(self._zero_masked(self._io(inputs), mask)), 2, axis=-1)
        x, conv_state = self._conv(x, conv_state)
        dt, b, c = self._ssm_inputs(x)
        y, ssm_state = _ops.selective_scan(
            x,
            dt,
            self._A(),
            b,
            c,
            self._fp32(self.D),
            z,
            dt_bias=self._fp32(self.dt_bias),
            dt_softplus=True,
            initial_state=ssm_state,
            return_final_state=True,
        )
        out = self.out_proj(y)
        return (out, (conv_state, ssm_state)) if return_state else out

    def get_initial_state(self, batch_size: int) -> tuple[Any, Any]:
        return (
            keras.ops.zeros((batch_size, self.d_inner, self.d_conv - 1), dtype=self.compute_dtype),
            keras.ops.zeros((batch_size, self.d_inner, self.d_state), dtype="float32"),
        )

    def step(self, x: Any, state: Any) -> tuple[Any, tuple[Any, Any]]:
        """One token: ``x`` ``(B, D)`` or ``(B, 1, D)``. Returns ``(output, new_state)``."""
        x, keep_axis = self._step_input(x)
        kernel, bias = self._conv_weights()
        y, conv_state, ssm_state = _ops.mamba1_block_step(
            self.in_proj(x),
            self._io(state[0]),
            state[1],
            kernel,
            bias,
            keras.ops.transpose(self._io(self.x_proj.kernel)),
            keras.ops.transpose(self._io(self.dt_proj.kernel)),
            self._fp32(self.A_log),
            self._fp32(self.D),
            dt_bias=self._fp32(self.dt_bias),
        )
        out = self.out_proj(y)
        return (out[:, None] if keep_axis else out), (conv_state, ssm_state)

    def get_config(self) -> dict[str, Any]:
        return {
            **super().get_config(),
            "d_state": self.d_state,
            "d_conv": self.d_conv,
            "expand": self.expand,
            "dt_rank": self.dt_rank,
            "dt_min": self.dt_min,
            "dt_max": self.dt_max,
            "dt_init_floor": self.dt_init_floor,
            "use_bias": self.use_bias,
            "use_conv_bias": self.use_conv_bias,
        }


@_register
class Mamba2(_RecurrentLayer):
    """Mamba-2 mixer: ``(B, L, D)`` to ``(B, L, D)``, without the residual and pre-norm.

    ``expand * D`` must be a multiple of ``head_dim``, and the head count a multiple of
    ``n_groups``. With ``d_inner = expand * D`` and ``H = d_inner // head_dim``, the state is
    ``(conv_state, ssm_state)`` of shapes ``(B, d_inner + 2 * n_groups * d_state,
    d_conv - 1)`` and ``(B, H, head_dim, d_state)``.

    ``norm_groups`` splits the final RMSNorm into groups. The original Mamba-2 and
    ``transformers`` 5 use ``n_groups`` of them, ``transformers`` 4 always one.
    """

    def __init__(
        self,
        d_state: int = 128,
        d_conv: int = 4,
        expand: int = 2,
        head_dim: int = 64,
        n_groups: int = 1,
        dt_min: float = 1e-3,
        dt_max: float = 0.1,
        dt_init_floor: float = 1e-4,
        epsilon: float = 1e-5,
        use_bias: bool = False,
        use_conv_bias: bool = True,
        chunk_size: int = 64,
        norm_groups: int = 1,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        _check_positive(d_state=d_state, expand=expand, head_dim=head_dim, n_groups=n_groups)
        _check_positive(norm_groups=norm_groups)
        _check_conv_width(d_conv, 2)
        _check_dt(dt_min, dt_max, dt_init_floor)
        self.d_state = int(d_state)
        self.d_conv = int(d_conv)
        self.expand = int(expand)
        self.head_dim = int(head_dim)
        self.n_groups = int(n_groups)
        self.dt_min = float(dt_min)
        self.dt_max = float(dt_max)
        self.dt_init_floor = float(dt_init_floor)
        self.epsilon = float(epsilon)
        self.use_bias = bool(use_bias)
        self.use_conv_bias = bool(use_conv_bias)
        self.chunk_size = int(chunk_size)
        self.norm_groups = int(norm_groups)

    def build(self, input_shape: Any) -> None:
        d_model = int(input_shape[-1])
        self.d_inner = d_inner = self.expand * d_model
        if d_inner % self.head_dim or (d_inner // self.head_dim) % self.n_groups:
            raise ValueError(
                f"Mamba2 needs expand * D ({d_inner}) divisible by head_dim ({self.head_dim}) "
                f"and the head count divisible by n_groups ({self.n_groups})."
            )
        if d_inner % self.norm_groups:
            raise ValueError(
                f"Mamba2 needs expand * D ({d_inner}) divisible by norm_groups "
                f"({self.norm_groups})."
            )
        self.n_heads = heads = d_inner // self.head_dim
        self.conv_channels = channels = d_inner + 2 * self.n_groups * self.d_state
        self.in_proj = self._dense(d_inner + channels + heads, self.use_bias, "in_proj")
        self.in_proj.build((None, None, d_model))
        self._add_conv(channels, self.d_conv, self.use_conv_bias)
        self.dt_bias = self._add_fp32(
            "dt_bias", (heads,), _dt_bias_initializer(self.dt_min, self.dt_max, self.dt_init_floor)
        )
        self.A_log = self._add_fp32("A_log", (heads,), _log_uniform_initializer(1.0, 16.0))
        self.D = self._add_fp32("D", (heads,), "ones")
        self.norm_scale = self.add_weight(name="norm_scale", shape=(d_inner,), initializer="ones")
        self.out_proj = self._dense(d_model, self.use_bias, "out_proj")
        self.out_proj.build((None, None, d_inner))
        self.built = True

    def call(
        self,
        inputs: Any,
        initial_state: Any = None,
        return_state: bool = False,
        mask: Any = None,
        inputs_mask: Any = None,
        cu_seqlens: Any = None,
    ) -> Any:
        mask = inputs_mask if mask is None else mask
        conv_state, ssm_state = (None, None) if initial_state is None else initial_state
        d_inner, bc = self.d_inner, self.n_groups * self.d_state
        z, xbc, dt = keras.ops.split(
            self.in_proj(self._zero_masked(self._io(inputs), mask)),
            [d_inner, d_inner + self.conv_channels],
            axis=-1,
        )
        xbc, conv_state = self._conv(xbc, conv_state, cu_seqlens)
        x, b, c = keras.ops.split(self._zero_masked(xbc, mask), [d_inner, d_inner + bc], axis=-1)
        lead = tuple(x.shape[:2])
        y, ssm_state = _ops.mamba2_ssd(
            keras.ops.reshape(x, (*lead, self.n_heads, self.head_dim)),
            dt,
            self._A(),
            keras.ops.reshape(b, (*lead, self.n_groups, self.d_state)),
            keras.ops.reshape(c, (*lead, self.n_groups, self.d_state)),
            self._fp32(self.D),
            dt_bias=self._fp32(self.dt_bias),
            dt_softplus=True,
            initial_state=None if ssm_state is None else self._io(ssm_state),
            return_final_state=True,
            chunk_size=self.chunk_size,
            cu_seqlens=cu_seqlens,
        )
        y = _ops.rmsnorm_gated(
            keras.ops.reshape(y, (*lead, d_inner)),
            z,
            self._io(self.norm_scale),
            eps=self.epsilon,
            group_size=d_inner // self.norm_groups,
            norm_before_gate=False,
        )
        out = self.out_proj(y)
        return (out, (conv_state, ssm_state)) if return_state else out

    def get_initial_state(self, batch_size: int) -> tuple[Any, Any]:
        dtype = self.compute_dtype
        return (
            keras.ops.zeros((batch_size, self.conv_channels, self.d_conv - 1), dtype=dtype),
            keras.ops.zeros((batch_size, self.n_heads, self.head_dim, self.d_state), dtype=dtype),
        )

    def step(self, x: Any, state: Any) -> tuple[Any, tuple[Any, Any]]:
        """One token: ``x`` ``(B, D)`` or ``(B, 1, D)``. Returns ``(output, new_state)``."""
        x, keep_axis = self._step_input(x)
        kernel, bias = self._conv_weights()
        y, conv_state, ssm_state = _ops.mamba2_block_step(
            self.in_proj(x),
            self._io(state[0]),
            self._io(state[1]),
            kernel,
            bias,
            self._A(),
            self._fp32(self.D),
            dt_bias=self._fp32(self.dt_bias),
            norm_weight=self._io(self.norm_scale),
            norm_eps=self.epsilon,
            norm_group_size=self.d_inner // self.norm_groups,
        )
        out = self.out_proj(y)
        return (out[:, None] if keep_axis else out), (conv_state, ssm_state)

    def get_config(self) -> dict[str, Any]:
        return {
            **super().get_config(),
            "d_state": self.d_state,
            "d_conv": self.d_conv,
            "expand": self.expand,
            "head_dim": self.head_dim,
            "n_groups": self.n_groups,
            "dt_min": self.dt_min,
            "dt_max": self.dt_max,
            "dt_init_floor": self.dt_init_floor,
            "epsilon": self.epsilon,
            "use_bias": self.use_bias,
            "use_conv_bias": self.use_conv_bias,
            "chunk_size": self.chunk_size,
            "norm_groups": self.norm_groups,
        }


@_register
class GatedDeltaNet(_RecurrentLayer):
    """Gated DeltaNet mixer in the Qwen3-Next layout: ``(B, L, D)`` to ``(B, L, D)``.

    ``num_value_heads`` must be a multiple of ``num_key_heads`` (the same number by default).
    The state is ``(conv_state, state)`` of shapes ``(B, C, d_conv - 1)``, with
    ``C = 2 * num_key_heads * key_dim + num_value_heads * value_dim``, and
    ``(B, num_value_heads, key_dim, value_dim)``.
    """

    def __init__(
        self,
        num_key_heads: int,
        key_dim: int,
        value_dim: int | None = None,
        num_value_heads: int | None = None,
        d_conv: int = 4,
        epsilon: float = 1e-6,
        chunk_size: int = 64,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.num_key_heads = int(num_key_heads)
        self.key_dim = int(key_dim)
        self.value_dim = self.key_dim if value_dim is None else int(value_dim)
        self.num_value_heads = (
            self.num_key_heads if num_value_heads is None else int(num_value_heads)
        )
        _check_positive(
            num_key_heads=self.num_key_heads,
            key_dim=self.key_dim,
            value_dim=self.value_dim,
            num_value_heads=self.num_value_heads,
        )
        _check_conv_width(d_conv, 2)
        if self.num_value_heads % self.num_key_heads:
            raise ValueError(
                f"num_value_heads ({self.num_value_heads}) must be a multiple of num_key_heads "
                f"({self.num_key_heads})."
            )
        self.d_conv = int(d_conv)
        self.epsilon = float(epsilon)
        self.chunk_size = int(chunk_size)

    def build(self, input_shape: Any) -> None:
        d_model = int(input_shape[-1])
        heads = self.num_value_heads
        self.k_size = self.num_key_heads * self.key_dim
        self.v_size = heads * self.value_dim
        self.conv_channels = 2 * self.k_size + self.v_size
        self.in_proj_qkvz = self._dense(self.conv_channels + self.v_size, False, "in_proj_qkvz")
        self.in_proj_qkvz.build((None, None, d_model))
        self.in_proj_ba = self._dense(2 * heads, False, "in_proj_ba")
        self.in_proj_ba.build((None, None, d_model))
        self._add_conv(self.conv_channels, self.d_conv, False)
        self.dt_bias = self._add_fp32("dt_bias", (heads,), "ones")
        self.A_log = self._add_fp32("A_log", (heads,), _log_uniform_initializer(1e-3, 16.0))
        self.norm_scale = self.add_weight(
            name="norm_scale", shape=(self.value_dim,), initializer="ones"
        )
        self.out_proj = self._dense(d_model, False, "out_proj")
        self.out_proj.build((None, None, self.v_size))
        self.built = True

    def _project(self, x: Any) -> tuple[Any, Any, Any, Any]:
        """``([q | k | v], z, a, b)``. The projections interleave their parts per key head."""
        lead, h_k = tuple(x.shape[:-1]), self.num_key_heads
        k_dim, v_group = self.key_dim, self.v_size // h_k
        parts = keras.ops.split(
            keras.ops.reshape(self.in_proj_qkvz(x), (*lead, h_k, 2 * (k_dim + v_group))),
            [k_dim, 2 * k_dim, 2 * k_dim + v_group],
            axis=-1,
        )
        q, k, v, z = (keras.ops.reshape(p, (*lead, -1)) for p in parts)
        ba = keras.ops.reshape(self.in_proj_ba(x), (*lead, h_k, -1))
        b, a = (keras.ops.reshape(p, (*lead, -1)) for p in keras.ops.split(ba, 2, axis=-1))
        return keras.ops.concatenate([q, k, v], axis=-1), z, a, b

    def call(
        self,
        inputs: Any,
        initial_state: Any = None,
        return_state: bool = False,
        mask: Any = None,
        inputs_mask: Any = None,
        cu_seqlens: Any = None,
    ) -> Any:
        mask = inputs_mask if mask is None else mask
        conv_state, state = (None, None) if initial_state is None else initial_state
        qkv, z, a, b = self._project(self._zero_masked(self._io(inputs), mask))
        qkv, conv_state = self._conv(qkv, conv_state, cu_seqlens)
        lead = tuple(qkv.shape[:2])
        q, k, v = keras.ops.split(qkv, [self.k_size, 2 * self.k_size], axis=-1)
        g = self._A() * keras.ops.softplus(self._fp32(a) + self._fp32(self.dt_bias))
        y, state = _ops.gated_deltanet(
            keras.ops.reshape(q, (*lead, self.num_key_heads, self.key_dim)),
            keras.ops.reshape(k, (*lead, self.num_key_heads, self.key_dim)),
            keras.ops.reshape(v, (*lead, self.num_value_heads, self.value_dim)),
            g,
            keras.ops.sigmoid(b),
            initial_state=None if state is None else self._io(state),
            return_final_state=True,
            use_qk_l2norm_in_kernel=True,
            chunk_size=self.chunk_size,
            cu_seqlens=cu_seqlens,
        )
        y = _ops.rmsnorm_gated(
            y,
            keras.ops.reshape(z, tuple(y.shape)),
            self._io(self.norm_scale),
            eps=self.epsilon,
        )
        out = self.out_proj(keras.ops.reshape(y, (*lead, self.v_size)))
        return (out, (conv_state, state)) if return_state else out

    def get_initial_state(self, batch_size: int) -> tuple[Any, Any]:
        dtype = self.compute_dtype
        return (
            keras.ops.zeros((batch_size, self.conv_channels, self.d_conv - 1), dtype=dtype),
            keras.ops.zeros(
                (batch_size, self.num_value_heads, self.key_dim, self.value_dim), dtype=dtype
            ),
        )

    def step(self, x: Any, state: Any) -> tuple[Any, tuple[Any, Any]]:
        """One token: ``x`` ``(B, D)`` or ``(B, 1, D)``. Returns ``(output, new_state)``."""
        x, keep_axis = self._step_input(x)
        qkv, z, a, b = self._project(x)
        kernel, _ = self._conv_weights()
        y, conv_state, new_state = _ops.gated_deltanet_block_step(
            qkv,
            a,
            b,
            self._io(state[0]),
            self._io(state[1]),
            kernel,
            None,
            z,
            A=self._A(),
            dt_bias=self._fp32(self.dt_bias),
            norm_weight=self._io(self.norm_scale),
            norm_eps=self.epsilon,
        )
        out = self.out_proj(y)
        return (out[:, None] if keep_axis else out), (conv_state, new_state)

    def get_config(self) -> dict[str, Any]:
        return {
            **super().get_config(),
            "num_key_heads": self.num_key_heads,
            "key_dim": self.key_dim,
            "value_dim": self.value_dim,
            "num_value_heads": self.num_value_heads,
            "d_conv": self.d_conv,
            "epsilon": self.epsilon,
            "chunk_size": self.chunk_size,
        }


def _head_layer_norm(x: Any, scale: Any, bias: Any, epsilon: float) -> Any:
    """LayerNorm of every head of ``(..., H, V)``, flattened to fp32 ``(..., H * V)``."""
    x = _MetalLayer._fp32(x)
    x = x - keras.ops.mean(x, axis=-1, keepdims=True)
    x = x * keras.ops.rsqrt(keras.ops.mean(keras.ops.square(x), axis=-1, keepdims=True) + epsilon)
    x = keras.ops.reshape(x, (*x.shape[:-2], x.shape[-2] * x.shape[-1]))
    x = x * _MetalLayer._fp32(scale)
    return x if bias is None else x + _MetalLayer._fp32(bias)


@_register
class KimiDeltaAttention(_RecurrentLayer):
    """Kimi Delta Attention mixer, the Kimi Linear layout: ``(B, L, D)`` to ``(B, L, D)``.

    Gated DeltaNet with one decay per key channel. The log decay is ``-exp(A_log) *
    softplus(x)``, or ``decay_lower_bound * sigmoid(exp(A_log) * x)`` when a (negative) bound
    is given, as in GLM-5-Next. The state is ``(conv_state, state)`` of shapes
    ``(B, 3 * num_heads * head_dim, d_conv - 1)`` and ``(B, num_heads, head_dim, head_dim)``.
    """

    def __init__(
        self,
        num_heads: int,
        head_dim: int,
        d_conv: int = 4,
        epsilon: float = 1e-6,
        decay_lower_bound: float | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        _check_positive(num_heads=num_heads, head_dim=head_dim)
        _check_conv_width(d_conv, 2)
        if decay_lower_bound is not None and not decay_lower_bound < 0.0:
            raise ValueError(f"decay_lower_bound must be negative, got {decay_lower_bound}.")
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.d_conv = int(d_conv)
        self.epsilon = float(epsilon)
        self.decay_lower_bound = None if decay_lower_bound is None else float(decay_lower_bound)

    def build(self, input_shape: Any) -> None:
        d_model = int(input_shape[-1])
        self.qkv_dim = dim = self.num_heads * self.head_dim
        self.conv_channels = 3 * dim
        for name, units, width in (
            ("q_proj", dim, d_model),
            ("k_proj", dim, d_model),
            ("v_proj", dim, d_model),
            ("f_a_proj", self.head_dim, d_model),
            ("f_b_proj", dim, self.head_dim),
            ("b_proj", self.num_heads, d_model),
            ("g_a_proj", self.head_dim, d_model),
            ("g_b_proj", dim, self.head_dim),
            ("o_proj", d_model, dim),
        ):
            dense = self._dense(units, False, name)
            dense.build((None, None, width))
            setattr(self, name, dense)
        self._add_conv(self.conv_channels, self.d_conv, False)
        self.dt_bias = self._add_fp32("dt_bias", (dim,), _dt_bias_initializer(1e-3, 0.1, 1e-4))
        self.A_log = self._add_fp32(
            "A_log",
            (self.num_heads,),
            "zeros" if self.decay_lower_bound is not None else _log_uniform_initializer(1.0, 16.0),
        )
        self.norm_scale = self.add_weight(
            name="norm_scale", shape=(self.head_dim,), initializer="ones"
        )
        self.built = True

    def _project(self, x: Any) -> tuple[Any, Any, Any, Any]:
        """``([q | k | v], decay input, beta input, output gate)``."""
        qkv = keras.ops.concatenate([self.q_proj(x), self.k_proj(x), self.v_proj(x)], axis=-1)
        gate = self.g_b_proj(self.g_a_proj(x))
        return qkv, self.f_b_proj(self.f_a_proj(x)), self.b_proj(x), gate

    def call(
        self,
        inputs: Any,
        initial_state: Any = None,
        return_state: bool = False,
        mask: Any = None,
        inputs_mask: Any = None,
    ) -> Any:
        mask = inputs_mask if mask is None else mask
        conv_state, state = (None, None) if initial_state is None else initial_state
        qkv, f, b, gate = self._project(self._zero_masked(self._io(inputs), mask))
        qkv, conv_state = self._conv(qkv, conv_state)
        lead = tuple(qkv.shape[:2])
        heads = (*lead, self.num_heads, self.head_dim)
        q, k, v = (keras.ops.reshape(p, heads) for p in keras.ops.split(qkv, 3, axis=-1))
        f = keras.ops.reshape(self._fp32(f) + self._fp32(self.dt_bias), heads)
        rate = keras.ops.exp(self._fp32(self.A_log))[:, None]
        if self.decay_lower_bound is None:
            g = -rate * keras.ops.softplus(f)
        else:
            g = self.decay_lower_bound * keras.ops.sigmoid(rate * f)
        y, state = _ops.kimi_delta_attention(
            q,
            k,
            v,
            g,
            keras.ops.sigmoid(b),
            initial_state=state,
            return_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
        y = _ops.rmsnorm_gated(y, None, self._io(self.norm_scale), eps=self.epsilon)
        out = self.o_proj(keras.ops.reshape(y, (*lead, self.qkv_dim)) * keras.ops.sigmoid(gate))
        return (out, (conv_state, state)) if return_state else out

    def get_initial_state(self, batch_size: int) -> tuple[Any, Any]:
        return (
            keras.ops.zeros(
                (batch_size, self.conv_channels, self.d_conv - 1), dtype=self.compute_dtype
            ),
            keras.ops.zeros(
                (batch_size, self.num_heads, self.head_dim, self.head_dim), dtype="float32"
            ),
        )

    def step(self, x: Any, state: Any) -> tuple[Any, tuple[Any, Any]]:
        """One token: ``x`` ``(B, D)`` or ``(B, 1, D)``. Returns ``(output, new_state)``."""
        x, keep_axis = self._step_input(x)
        qkv, f, b, gate = self._project(x)
        y, conv_state, new_state = _ops.kimi_delta_attention_block_step(
            qkv,
            f,
            b,
            self._io(state[0]),
            self._fp32(state[1]),
            self._conv_weights()[0],
            None,
            gate,
            decay_rate=keras.ops.exp(self._fp32(self.A_log)),
            dt_bias=self._fp32(self.dt_bias),
            decay_lower_bound=self.decay_lower_bound,
            norm_weight=self._io(self.norm_scale),
            norm_eps=self.epsilon,
        )
        out = self.o_proj(y)
        return (out[:, None] if keep_axis else out), (conv_state, new_state)

    def get_config(self) -> dict[str, Any]:
        return {
            **super().get_config(),
            "num_heads": self.num_heads,
            "head_dim": self.head_dim,
            "d_conv": self.d_conv,
            "epsilon": self.epsilon,
            "decay_lower_bound": self.decay_lower_bound,
        }


def _token_shift(x: Any, last: Any, cu_seqlens: Any) -> tuple[Any, Any]:
    """The previous token at every position, and the last token of every sequence."""
    ops = keras.ops
    if cu_seqlens is None:
        first = ops.zeros_like(x[:, :1]) if last is None else last[:, None]
        return ops.concatenate([first, x[:, :-1]], axis=1), x[:, -1]
    starts, ends = cu_seqlens[:-1], cu_seqlens[1:]
    if last is None:
        last = ops.zeros((starts.shape[0], x.shape[-1]), dtype=x.dtype)
    pos = ops.arange(x.shape[1], dtype="int32")[:, None]
    ends, starts = ops.cast(ends, "int32"), ops.cast(starts, "int32")
    seq = ops.sum(ops.cast(pos >= ends, "int32"), axis=1)  # empty sequences are skipped
    is_start = ops.any(ops.logical_and(pos == starts, ends > starts), axis=1)
    prev = ops.concatenate([ops.zeros_like(x[0, :1]), x[0, :-1]], axis=0)
    seq = ops.minimum(seq, starts.shape[0] - 1)
    prev = ops.where(is_start[:, None], ops.take(last, seq, axis=0), prev)
    final = ops.take(x[0], ops.maximum(ends - 1, 0), axis=0)
    return prev[None], ops.where((ends > starts)[:, None], final, last)


@_register
class RWKV7(_RecurrentLayer):
    """RWKV-7 time mixing, the ``fla`` layout: ``(B, L, D)`` to ``(B, L, D)``.

    Every layer after the first mixes in the first layer's value projection. Give the layers
    their ``layer_index``, take the value from layer 0 with ``return_value=True`` and pass it
    to the others as ``v_first``; ``step`` takes the same two arguments. With them the value
    comes last: ``(output, value)`` or ``(output, state, value)``.

    ``head_dim`` must divide ``D``; the Metal kernels cover 32, 64 and 128. The state is
    ``(last_token, state)`` of shapes ``(B, D)`` and ``(B, H, head_dim, head_dim)``.
    """

    def __init__(
        self,
        head_dim: int = 64,
        layer_index: int = 0,
        num_layers: int = 1,
        decay_rank: int | None = None,
        gate_rank: int | None = None,
        a_rank: int | None = None,
        v_rank: int | None = None,
        epsilon: float = 1e-5,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        _check_positive(head_dim=head_dim, num_layers=num_layers)
        if not 0 <= int(layer_index) < int(num_layers):
            raise ValueError(
                f"layer_index must be in 0..num_layers - 1, got {layer_index} of {num_layers}."
            )
        ranks = {
            "decay_rank": decay_rank,
            "gate_rank": gate_rank,
            "a_rank": a_rank,
            "v_rank": v_rank,
        }
        _check_positive(**{k: v for k, v in ranks.items() if v is not None})
        self.head_dim = int(head_dim)
        self.layer_index = int(layer_index)
        self.num_layers = int(num_layers)
        self.decay_rank = decay_rank
        self.gate_rank = gate_rank
        self.a_rank = a_rank
        self.v_rank = v_rank
        self.epsilon = float(epsilon)

    def _add_lora(
        self, name: str, d_model: int, rank: int, use_bias: bool, bias: Any = "zeros"
    ) -> None:
        gain = 0.1 * max(1.0, rank / d_model) ** 0.5
        down = self._dense(rank, False, f"{name}_down", kernel_initializer="zeros")
        down.build((None, None, d_model))
        up = self._dense(
            d_model,
            use_bias,
            f"{name}_up",
            kernel_initializer=keras.initializers.Orthogonal(gain),
            bias_initializer=bias,
        )
        up.build((None, None, rank))
        setattr(self, f"{name}_down", down)
        setattr(self, f"{name}_up", up)

    def build(self, input_shape: Any) -> None:
        d = int(input_shape[-1])
        if d % self.head_dim or d < 2:
            raise ValueError(f"RWKV7 needs D ({d}) divisible by head_dim ({self.head_dim}).")
        self.d_model, self.n_heads = d, d // self.head_dim

        # The initialization of the RWKV-7 reference model.
        depth = self.layer_index / max(self.num_layers - 1, 1)
        rest = 1.0 - self.layer_index / self.num_layers
        n = np.arange(d, dtype=np.float32)
        linear = n / (d - 1) - 0.5
        half = max((self.head_dim - 1) / 2, 0.5)
        zigzag = (n % self.head_dim - half) / half
        zigzag = zigzag * np.abs(zigzag)
        decay = -6 + 6 * (n / (d - 1)) ** (1 + depth**0.3)

        def constant(value: Any) -> Any:
            def init(shape: Any, dtype: Any = None) -> Any:
                return keras.ops.convert_to_tensor(np.broadcast_to(value, shape), dtype=dtype)

            return init

        for name, power in (("r", 0.2), ("w", 0.9), ("k", 0.7), ("v", 0.7), ("a", 0.9), ("g", 0.2)):
            value = constant(1.0 - (n / d) ** (power * rest))
            setattr(
                self, f"x_{name}", self.add_weight(name=f"x_{name}", shape=(d,), initializer=value)
            )
        self.k_k = self._add_fp32("k_k", (d,), constant(0.71 - linear * 0.1))
        self.k_a = self._add_fp32("k_a", (d,), constant(1.02))
        self.r_k = self._add_fp32("r_k", (self.n_heads, self.head_dim), constant(-0.04))

        for name, init in (
            ("r_proj", keras.initializers.Orthogonal(1.0)),
            ("k_proj", keras.initializers.Orthogonal(0.1)),
            ("v_proj", keras.initializers.Orthogonal(1.0)),
            ("o_proj", "zeros"),
        ):
            dense = self._dense(d, False, name, kernel_initializer=init)
            dense.build((None, None, d))
            setattr(self, name, dense)

        def rank(given: int | None, factor: float) -> int:
            return given or max(32, int(round(factor * d**0.5 / 32) * 32))

        head = self.head_dim / 64
        self._add_lora(
            "w_lora",
            d,
            rank(self.decay_rank, 2.5 * head),
            True,
            constant(decay + 0.5 + zigzag * 2.5),
        )
        self._add_lora(
            "a_lora",
            d,
            rank(self.a_rank, 2.5 * head),
            True,
            constant(-0.19 + zigzag * 0.3 + linear * 0.4),
        )
        self._add_lora("g_lora", d, rank(self.gate_rank, 5.0), False)
        if self.layer_index:
            self._add_lora(
                "v_lora", d, rank(self.v_rank, 1.7 * head), True, constant(0.73 - linear * 0.4)
            )
        self.norm_scale = self._add_fp32(
            "norm_scale", (d,), constant(((self.layer_index + 1) / self.num_layers) ** 0.7)
        )
        self.norm_bias = self._add_fp32("norm_bias", (d,), "zeros")
        self.built = True

    def _project(self, x: Any, prev: Any, v_first: Any) -> tuple[Any, ...]:
        """``(r, w, k, v, a, gate, v_gate)``, all before the sigmoids of the kernel."""
        if self.layer_index and v_first is None:
            raise ValueError(
                f"RWKV7 layer {self.layer_index} needs v_first, the value that layer 0 returns "
                "with return_value=True."
            )
        delta = prev - x
        xr, xw, xk, xv, xa, xg = (
            x + delta * self._io(m)
            for m in (self.x_r, self.x_w, self.x_k, self.x_v, self.x_a, self.x_g)
        )
        return (
            self.r_proj(xr),
            self.w_lora_up(keras.ops.tanh(self.w_lora_down(xw))),
            self.k_proj(xk),
            self.v_proj(xv),
            self.a_lora_up(self.a_lora_down(xa)),
            self.g_lora_up(keras.ops.sigmoid(self.g_lora_down(xg))),
            self.v_lora_up(self.v_lora_down(xv)) if self.layer_index else None,
        )

    def call(
        self,
        inputs: Any,
        v_first: Any = None,
        initial_state: Any = None,
        return_state: bool = False,
        return_value: bool = False,
        mask: Any = None,
        inputs_mask: Any = None,
        cu_seqlens: Any = None,
    ) -> Any:
        ops = keras.ops
        mask = inputs_mask if mask is None else mask
        last, state = (None, None) if initial_state is None else initial_state
        x = self._zero_masked(self._io(inputs), mask)
        prev, last = _token_shift(x, None if last is None else self._io(last), cu_seqlens)
        r, w, k, v, a, gate, v_gate = self._project(x, prev, v_first)
        if v_gate is None:
            v_first = v
        else:
            v_first = self._io(v_first)
            v = v + (v_first - v) * ops.sigmoid(v_gate)
        v = self._zero_masked(v, mask)

        heads = (*x.shape[:2], self.n_heads, self.head_dim)
        a = ops.sigmoid(self._fp32(a))
        kk = ops.reshape(self._fp32(k) * self._fp32(self.k_k), heads)
        norm = ops.sqrt(ops.maximum(ops.sum(ops.square(kk), axis=-1, keepdims=True), 1e-24))
        kk = kk / norm
        k = self._io(self._fp32(k) * (1.0 + (a - 1.0) * self._fp32(self.k_a)))
        r, k, v = (ops.reshape(t, heads) for t in (r, k, v))
        y, state = _ops.rwkv7(
            r,
            ops.reshape(self._io(RWKV7_W_SCALE * ops.sigmoid(self._fp32(w))), heads),
            k,
            v,
            self._io(-kk),
            self._io(kk * ops.reshape(a, heads)),
            initial_state=state,
            return_final_state=True,
            cu_seqlens=cu_seqlens,
        )
        y = _head_layer_norm(y, self.norm_scale, self.norm_bias, self.head_dim * self.epsilon)
        corr = ops.sum(
            self._fp32(r) * self._fp32(k) * self._fp32(self.r_k), axis=-1, keepdims=True
        ) * self._fp32(v)
        out = self.o_proj(self._io(y + ops.reshape(corr, tuple(x.shape))) * gate)
        extra = ((last, state),) if return_state else ()
        extra += (v_first,) if return_value else ()
        return (out, *extra) if extra else out

    def get_initial_state(self, batch_size: int) -> tuple[Any, Any]:
        return (
            keras.ops.zeros((batch_size, self.d_model), dtype=self.compute_dtype),
            keras.ops.zeros(
                (batch_size, self.n_heads, self.head_dim, self.head_dim), dtype="float32"
            ),
        )

    def step(
        self, x: Any, state: Any, v_first: Any = None, return_value: bool = False
    ) -> tuple[Any, ...]:
        """One token: ``x`` ``(B, D)`` or ``(B, 1, D)``. Returns ``(output, new_state)``, and
        the value projection for the next layers with ``return_value=True``."""
        x, keep_axis = self._step_input(x)
        if v_first is not None:
            v_first = keras.ops.reshape(self._io(v_first), tuple(x.shape))
        if self.head_dim not in (32, 64, 128):  # the fused kernel has these head sizes only
            y, new_state, value = self(
                x[:, None],
                v_first=None if v_first is None else v_first[:, None],
                initial_state=state,
                return_state=True,
                return_value=True,
            )
            out, value = y[:, 0], value[:, 0]
        else:
            r, w, k, v, a, gate, v_gate = self._project(x, self._io(state[0]), v_first)
            value = v if v_gate is None else v_first
            y, memory = _ops.rwkv7_block_step(
                r,
                w,
                k,
                v,
                a,
                self._fp32(state[1]),
                self._fp32(self.k_k),
                self._fp32(self.k_a),
                self._fp32(self.r_k),
                gate,
                v_first=None if v_gate is None else v_first,
                v_gate=v_gate,
                norm_weight=self._fp32(self.norm_scale),
                norm_bias=self._fp32(self.norm_bias),
                norm_eps=self.head_dim * self.epsilon,
            )
            out, new_state = self.o_proj(y), (x, memory)
        if keep_axis:
            out, value = out[:, None], value[:, None]
        return (out, new_state, value) if return_value else (out, new_state)

    def get_config(self) -> dict[str, Any]:
        return {
            **super().get_config(),
            "head_dim": self.head_dim,
            "layer_index": self.layer_index,
            "num_layers": self.num_layers,
            "decay_rank": self.decay_rank,
            "gate_rank": self.gate_rank,
            "a_rank": self.a_rank,
            "v_rank": self.v_rank,
            "epsilon": self.epsilon,
        }


@_register
class MLSTM(_RecurrentLayer):
    """xLSTM mLSTM mixer, the xLSTM-7B layout: ``(B, L, D)`` to ``(B, L, D)``.

    ``num_heads`` must divide ``qk_dim_factor * D`` and ``v_dim_factor * D``. With ``K`` and
    ``V`` these sizes per head, the state is ``(C, n, m)`` of shapes ``(B, num_heads, K, V)``,
    ``(B, num_heads, K)`` and ``(B, num_heads)``.
    """

    def __init__(
        self,
        num_heads: int = 8,
        qk_dim_factor: float = 0.5,
        v_dim_factor: float = 1.0,
        gate_soft_cap: float = 15.0,
        epsilon: float = 1e-6,
        use_bias: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        _check_positive(num_heads=num_heads)
        if not gate_soft_cap > 0.0:
            raise ValueError(f"gate_soft_cap must be positive, got {gate_soft_cap}.")
        self.num_heads = int(num_heads)
        self.qk_dim_factor = float(qk_dim_factor)
        self.v_dim_factor = float(v_dim_factor)
        self.gate_soft_cap = float(gate_soft_cap)
        self.epsilon = float(epsilon)
        self.use_bias = bool(use_bias)

    def build(self, input_shape: Any) -> None:
        d_model, heads = int(input_shape[-1]), self.num_heads
        self.qk_dim = int(d_model * self.qk_dim_factor)
        self.v_dim = int(d_model * self.v_dim_factor)
        if min(self.qk_dim, self.v_dim) < 1 or self.qk_dim % heads or self.v_dim % heads:
            raise ValueError(
                f"MLSTM needs the query size ({self.qk_dim}) and the value size ({self.v_dim}) "
                f"divisible by num_heads ({heads})."
            )

        def forget_bias(shape: Any, dtype: Any = None) -> Any:
            return keras.ops.cast(keras.ops.linspace(3.0, 6.0, shape[0]), dtype)

        gate: dict[str, Any] = {"kernel_initializer": "zeros"}
        for name, units, use_bias, kwargs in (
            ("q", self.qk_dim, self.use_bias, {}),
            ("k", self.qk_dim, self.use_bias, {}),
            ("v", self.v_dim, self.use_bias, {}),
            ("ogate_preact", self.v_dim, self.use_bias, gate),
            (
                "igate_preact",
                heads,
                True,
                {**gate, "bias_initializer": keras.initializers.Constant(-10.0)},
            ),
            ("fgate_preact", heads, True, {**gate, "bias_initializer": forget_bias}),
        ):
            dense = self._dense(units, use_bias, name, **kwargs)
            dense.build((None, None, d_model))
            setattr(self, name, dense)
        self.norm_scale = self.add_weight(
            name="norm_scale", shape=(self.v_dim,), initializer="ones"
        )
        self.norm_bias = (
            self.add_weight(name="norm_bias", shape=(self.v_dim,), initializer="zeros")
            if self.use_bias
            else None
        )
        self.out_proj = self._dense(d_model, self.use_bias, "out_proj")
        self.out_proj.build((None, None, self.v_dim))
        self.built = True

    def _soft_cap(self, x: Any) -> Any:
        return self.gate_soft_cap * keras.ops.tanh(self._fp32(x) / self.gate_soft_cap)

    def call(
        self,
        inputs: Any,
        initial_state: Any = None,
        return_state: bool = False,
        mask: Any = None,
        inputs_mask: Any = None,
    ) -> Any:
        mask = inputs_mask if mask is None else mask
        x = self._zero_masked(self._io(inputs), mask)
        heads = (*x.shape[:2], self.num_heads, -1)
        y, state = _ops.mlstm(
            keras.ops.reshape(self.q(x), heads),
            keras.ops.reshape(self.k(x), heads),
            keras.ops.reshape(self.v(x), heads),
            self._soft_cap(self.igate_preact(x)),
            self._soft_cap(self.fgate_preact(x)),
            initial_state=None if initial_state is None else tuple(initial_state),
            return_final_state=True,
        )
        y = self._io(_head_layer_norm(y, self.norm_scale, self.norm_bias, self.epsilon))
        out = self.out_proj(keras.ops.sigmoid(self.ogate_preact(x)) * y)
        return (out, tuple(state)) if return_state else out

    def get_initial_state(self, batch_size: int) -> tuple[Any, Any, Any]:
        h = self.num_heads
        k_dim, v_dim = self.qk_dim // h, self.v_dim // h
        return (
            keras.ops.zeros((batch_size, h, k_dim, v_dim), dtype="float32"),
            keras.ops.zeros((batch_size, h, k_dim), dtype="float32"),
            keras.ops.zeros((batch_size, h), dtype="float32"),
        )

    def step(self, x: Any, state: Any) -> tuple[Any, Any]:
        """One token: ``x`` ``(B, D)`` or ``(B, 1, D)``. Returns ``(output, new_state)``."""
        x, keep_axis = self._step_input(x)
        out, state = self(x[:, None], initial_state=state, return_state=True)
        return (out if keep_axis else out[:, 0]), state

    def get_config(self) -> dict[str, Any]:
        return {
            **super().get_config(),
            "num_heads": self.num_heads,
            "qk_dim_factor": self.qk_dim_factor,
            "v_dim_factor": self.v_dim_factor,
            "gate_soft_cap": self.gate_soft_cap,
            "epsilon": self.epsilon,
            "use_bias": self.use_bias,
        }


@_register
class SLSTM(_RecurrentLayer):
    """xLSTM sLSTM mixer, the layout of the ``xlstm`` package: ``(B, L, D)`` to ``(B, L, D)``.

    A causal convolution feeds the input and forget gates, the cell mixes its memory within
    each head, and a per-head normalization ends the layer; there is no output projection.
    The state is ``(conv_state, state)`` of shapes ``(B, D, d_conv - 1)`` and
    ``(B, 4, num_heads, D / num_heads)``. No gradient flows into the second part.
    ``layer_index`` and ``num_layers`` only set the initial forget-gate biases.
    """

    def __init__(
        self,
        num_heads: int = 4,
        d_conv: int = 4,
        layer_index: int = 0,
        num_layers: int = 1,
        epsilon: float = 1e-5,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        _check_positive(num_heads=num_heads, num_layers=num_layers)
        _check_conv_width(d_conv, 2)
        if not 0 <= int(layer_index) < int(num_layers):
            raise ValueError(
                f"layer_index must be in 0..num_layers - 1, got {layer_index} of {num_layers}."
            )
        self.num_heads = int(num_heads)
        self.d_conv = int(d_conv)
        self.layer_index = int(layer_index)
        self.num_layers = int(num_layers)
        self.epsilon = float(epsilon)

    def build(self, input_shape: Any) -> None:
        self.d_model = d = int(input_shape[-1])
        heads = self.num_heads
        if d % heads:
            raise ValueError(f"SLSTM needs D ({d}) divisible by num_heads ({heads}).")
        self.head_dim = dim = d // heads
        power = 0.3 + 1.3 * self.layer_index / max(self.num_layers - 1, 1)

        def gate_bias(shape: Any, dtype: Any = None) -> Any:
            value = np.zeros(shape, np.float32)
            value[1] = 5.0 - 12.0 * (np.arange(dim) / max(dim - 1, 1)) ** power
            return keras.ops.convert_to_tensor(value, dtype=dtype)

        self._add_conv(d, self.d_conv, True)
        # [gate, head, out, in], with the gates in the order input, forget, cell, output.
        self.gate_kernel = self.add_weight(
            name="gate_kernel",
            shape=(4, heads, dim, dim),
            initializer=keras.initializers.RandomNormal(stddev=math.sqrt(2 / (5 * d))),
        )
        self.recurrent_kernel = self._add_fp32("recurrent_kernel", (4, heads, dim, dim), "zeros")
        self.gate_bias = self._add_fp32("gate_bias", (4, heads, dim), gate_bias)
        self.norm_scale = self.add_weight(name="norm_scale", shape=(d,), initializer="ones")
        self.built = True

    def call(
        self,
        inputs: Any,
        initial_state: Any = None,
        return_state: bool = False,
        mask: Any = None,
        inputs_mask: Any = None,
    ) -> Any:
        mask = inputs_mask if mask is None else mask
        conv_state, state = (None, None) if initial_state is None else initial_state
        x = self._zero_masked(self._io(inputs), mask)
        x_conv, conv_state = self._conv(x, conv_state)
        # (B, L, gate, H, D, 1): the first two gates read the convolution.
        heads = (*x.shape[:2], 1, self.num_heads, self.head_dim, 1)
        x, x_conv = keras.ops.reshape(x, heads), keras.ops.reshape(x_conv, heads)
        gates = keras.ops.matmul(
            self._io(self.gate_kernel), keras.ops.concatenate([x_conv, x_conv, x, x], axis=2)
        )
        y, state = _ops.slstm(
            keras.ops.squeeze(gates, axis=-1),
            self._fp32(self.recurrent_kernel),
            self._fp32(self.gate_bias),
            initial_state=state,
            return_final_state=True,
        )
        out = self._io(_head_layer_norm(y, self.norm_scale, None, self.epsilon))
        return (out, (conv_state, state)) if return_state else out

    def get_initial_state(self, batch_size: int) -> tuple[Any, Any]:
        return (
            keras.ops.zeros((batch_size, self.d_model, self.d_conv - 1), dtype=self.compute_dtype),
            keras.ops.zeros((batch_size, 4, self.num_heads, self.head_dim), dtype="float32"),
        )

    def step(self, x: Any, state: Any) -> tuple[Any, Any]:
        """One token: ``x`` ``(B, D)`` or ``(B, 1, D)``. Returns ``(output, new_state)``."""
        x, keep_axis = self._step_input(x)
        out, state = self(x[:, None], initial_state=state, return_state=True)
        return (out if keep_axis else out[:, 0]), state

    def get_config(self) -> dict[str, Any]:
        return {
            **super().get_config(),
            "num_heads": self.num_heads,
            "d_conv": self.d_conv,
            "layer_index": self.layer_index,
            "num_layers": self.num_layers,
            "epsilon": self.epsilon,
        }
