"""``metal_ssm.ops`` as differentiable JAX functions (host callbacks into MLX)."""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import jax
import jax.numpy as jnp
import mlx.core as mx
import numpy as np

from metal_ssm import ops as _ops
from metal_ssm.config import RuntimeConfig, get_config, override_config
from metal_ssm.exceptions import UnsupportedConfigurationError

__all__ = [name for name in _ops.__all__ if name != "ActivationMode"]

# Fused decode steps: the Metal kernels have no backward pass.
_NO_GRADIENT = frozenset(name for name in __all__ if name.endswith(("_block_step", "_quant_step")))

# JAX runs callbacks on threads of its own, and an MLX array belongs to the thread that
# created it, so all MLX work happens on this one.
_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="metal-ssm-jax")


# Untyped in JAX.
_spec: Any = jax.ShapeDtypeStruct


def _to_mlx(x: Any) -> Any:
    a = np.asarray(x)
    if a.dtype == jnp.bfloat16:  # numpy has no bfloat16 of its own: pass the bits
        return mx.array(a.view(np.uint16)).view(mx.bfloat16)
    return mx.array(a)


def _to_numpy(x: Any) -> Any:
    if x.dtype == mx.bfloat16:
        return np.array(x.view(mx.uint16)).view(jnp.bfloat16)
    return np.array(x)


def _is_array(x: Any) -> bool:
    return isinstance(x, (jax.Array, np.ndarray))


def _is_float(x: Any) -> bool:
    return bool(jnp.issubdtype(x.dtype, jnp.floating))


class _Call:
    """One operator with its non-array arguments and runtime configuration fixed."""

    def __init__(self, op_name: str, treedef: Any, leaves: Sequence[Any]) -> None:
        self.op_name = op_name
        self.treedef = treedef
        self.static = [None if _is_array(x) else x for x in leaves]
        self.slots = [i for i, x in enumerate(leaves) if _is_array(x)]
        # override_config is thread-local: carry the caller's settings to the worker.
        self.config: RuntimeConfig = get_config()

    def _apply(self, arrays: Sequence[Any]) -> tuple[Any, ...]:
        leaves = list(self.static)
        for i, a in zip(self.slots, arrays, strict=True):
            leaves[i] = a
        args, kwargs = jax.tree_util.tree_unflatten(self.treedef, leaves)
        out = getattr(_ops, self.op_name)(*args, **kwargs)
        self.is_tuple = isinstance(out, tuple)
        return out if isinstance(out, tuple) else (out,)

    def _on_worker(self, fn: Callable[[], Any], **overrides: Any) -> Any:
        fields = {f.name: getattr(self.config, f.name) for f in dataclasses.fields(self.config)}

        def run() -> Any:
            with override_config(**{**fields, **overrides}):
                return fn()

        return _worker.submit(run).result()

    def output_specs(self, arrays: Sequence[Any]) -> tuple[Any, ...]:
        """Output shapes and dtypes, from an MLX graph that is built but not evaluated."""

        def trace() -> tuple[Any, ...]:
            zeros = [_to_mlx(np.zeros((), a.dtype)) for a in arrays]
            out = self._apply(
                [mx.broadcast_to(z, a.shape) for z, a in zip(zeros, arrays, strict=True)]
            )
            return tuple(
                _spec(o.shape, jnp.dtype(str(o.dtype).removeprefix("mlx.core."))) for o in out
            )

        specs: tuple[Any, ...] = self._on_worker(trace, check_faults=False)
        return specs

    def forward(self, *arrays: Any) -> tuple[Any, ...]:
        def run() -> tuple[Any, ...]:
            out = self._apply([_to_mlx(a) for a in arrays])
            mx.eval(*out)
            return tuple(_to_numpy(o) for o in out)

        result: tuple[Any, ...] = self._on_worker(run)
        return result

    def backward(
        self, arrays: Sequence[Any], cotangents: Sequence[Any], wrt: Sequence[int]
    ) -> tuple[Any, ...]:
        def run() -> tuple[Any, ...]:
            inputs = [_to_mlx(a) for a in arrays]

            def fn(*diff: Any) -> tuple[Any, ...]:
                full = list(inputs)
                for i, a in zip(wrt, diff, strict=True):
                    full[i] = a
                return self._apply(full)

            _, grads = mx.vjp(fn, [inputs[i] for i in wrt], [_to_mlx(c) for c in cotangents])
            mx.eval(*grads)
            return tuple(_to_numpy(g) for g in grads)

        result: tuple[Any, ...] = self._on_worker(run)
        return result


def _run(call: _Call, arrays: tuple[Any, ...]) -> Any:
    specs = call.output_specs(arrays)
    wrt = [i for i, a in enumerate(arrays) if _is_float(a)]

    def primal(*xs: Any) -> Any:
        return jax.pure_callback(call.forward, specs, *xs, vmap_method="sequential")

    def fwd(*xs: Any) -> Any:
        if call.op_name in _NO_GRADIENT:
            raise NotImplementedError(
                f"{call.op_name} is a decode step without a backward pass; train with the "
                "sequence operators, or wrap its inputs in jax.lax.stop_gradient."
            )
        return primal(*xs), xs

    def bwd(xs: Any, cotangents: Any) -> Any:
        grads = jax.pure_callback(
            functools.partial(call.backward, wrt=wrt),
            tuple(_spec(xs[i].shape, xs[i].dtype) for i in wrt),
            xs,
            cotangents,
            vmap_method="sequential",
        )
        out: list[Any] = [None] * len(xs)  # None: no gradient for integer inputs
        for i, g in zip(wrt, grads, strict=True):
            out[i] = g
        return tuple(out)

    fn = jax.custom_vjp(primal)
    fn.defvjp(fwd, bwd)
    out = fn(*arrays)
    return tuple(out) if call.is_tuple else out[0]


def _wrap(op_name: str) -> Callable[..., Any]:
    fn = getattr(_ops, op_name)

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        leaves, treedef = jax.tree_util.tree_flatten((args, kwargs))
        arrays = tuple(jnp.asarray(x) for x in leaves if _is_array(x))
        if any(x.dtype == jnp.float64 for x in arrays):
            raise UnsupportedConfigurationError(
                f"{op_name}: float64 is not supported on the GPU; cast the inputs to float32.",
                op=op_name,
                dtype="float64",
                reason="unsupported_dtype",
            )
        return _run(_Call(op_name, treedef, leaves), arrays)

    return wrapper


for _name in __all__:
    globals()[_name] = _wrap(_name)
