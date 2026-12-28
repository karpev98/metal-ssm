"""Trainable Keras layers built on the Metal kernels.

The recurrent layers share one state convention: ``layer(x, initial_state=state,
return_state=True)`` returns ``(output, new_state)`` and continues a sequence (with
gradients), and ``layer.step(x_t, state)`` is the fused one-token decode (no gradients).
Weight layouts follow Hugging Face ``transformers``, except that Keras ``Dense`` kernels are
the transpose of PyTorch's and convolution kernels are ``(channels, width)``.
"""

from __future__ import annotations

import math
from typing import Any

import keras

from metal_ssm import ops as _ops

__all__ = ["CausalConv1D", "GatedDeltaNet", "GatedRMSNorm", "Mamba", "Mamba2"]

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

    def _conv(self, x: Any, state: Any) -> tuple[Any, Any]:
        kernel, bias = self._conv_weights()
        y, new_state = _ops.causal_conv1d(
            x,
            kernel,
            bias,
            activation="silu",
            initial_state=None if state is None else self._io(state),
            return_final_state=True,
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
        conv_state, ssm_state = state
        x, z = keras.ops.split(self.in_proj(x), 2, axis=-1)
        kernel, bias = self._conv_weights()
        x, conv_state = _ops.causal_conv1d_update(
            x, self._io(conv_state), kernel, bias, activation="silu"
        )
        dt, b, c = self._ssm_inputs(x)
        y, ssm_state = _ops.selective_scan_step(
            x,
            dt,
            self._A(),
            b,
            c,
            ssm_state,
            self._fp32(self.D),
            z,
            dt_bias=self._fp32(self.dt_bias),
            dt_softplus=True,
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
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        _check_positive(d_state=d_state, expand=expand, head_dim=head_dim, n_groups=n_groups)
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

    def build(self, input_shape: Any) -> None:
        d_model = int(input_shape[-1])
        self.d_inner = d_inner = self.expand * d_model
        if d_inner % self.head_dim or (d_inner // self.head_dim) % self.n_groups:
            raise ValueError(
                f"Mamba2 needs expand * D ({d_inner}) divisible by head_dim ({self.head_dim}) "
                f"and the head count divisible by n_groups ({self.n_groups})."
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
    ) -> Any:
        mask = inputs_mask if mask is None else mask
        conv_state, ssm_state = (None, None) if initial_state is None else initial_state
        d_inner, bc = self.d_inner, self.n_groups * self.d_state
        z, xbc, dt = keras.ops.split(
            self.in_proj(self._zero_masked(self._io(inputs), mask)),
            [d_inner, d_inner + self.conv_channels],
            axis=-1,
        )
        xbc, conv_state = self._conv(xbc, conv_state)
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
        )
        y = _ops.rmsnorm_gated(
            keras.ops.reshape(y, (*lead, d_inner)),
            z,
            self._io(self.norm_scale),
            eps=self.epsilon,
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
    ) -> Any:
        mask = inputs_mask if mask is None else mask
        conv_state, state = (None, None) if initial_state is None else initial_state
        qkv, z, a, b = self._project(self._zero_masked(self._io(inputs), mask))
        qkv, conv_state = self._conv(qkv, conv_state)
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
