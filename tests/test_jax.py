"""Experimental JAX bridge: agreement with the MLX operators and JAX transformations."""

from __future__ import annotations

import importlib.util
from typing import Any

import numpy as np
import pytest
from conftest import has_mlx

if importlib.util.find_spec("jax") is None:
    pytest.skip("JAX is not installed", allow_module_level=True)
if not has_mlx():
    pytest.skip("needs MLX with a Metal GPU", allow_module_level=True)

import jax
import jax.numpy as jnp
import mlx.core as mx

import metal_ssm
from metal_ssm import ops as mlx_ops
from metal_ssm.exceptions import MetalSSMError
from metal_ssm.jax import ops


def _x(*shape: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(shape).astype(np.float32)


def _ssd_inputs(L: int = 70) -> list[np.ndarray]:
    H, P, N = 2, 32, 32
    return [
        _x(2, L, H, P),
        np.abs(_x(2, L, H, seed=1)) * 0.1,
        -np.abs(_x(H, seed=2)) - 0.5,
        _x(2, L, 1, N, seed=3),
        _x(2, L, 1, N, seed=4),
        _x(H, seed=5),
    ]


def _scan_inputs(L: int = 20) -> list[np.ndarray]:
    D, N = 8, 4
    return [
        _x(2, L, D),
        np.abs(_x(2, L, D, seed=1)) * 0.1,
        -np.abs(_x(D, N, seed=2)) - 0.5,
        _x(2, L, N, seed=3),
        _x(2, L, N, seed=4),
        _x(D, seed=5),
    ]


def _gdn_inputs(L: int = 70) -> list[np.ndarray]:
    H, K = 2, 16
    q, k = _x(2, L, H, K), _x(2, L, H, K, seed=1)
    return [
        q / np.linalg.norm(q, axis=-1, keepdims=True),
        k / np.linalg.norm(k, axis=-1, keepdims=True),
        _x(2, L, H, K, seed=2),
        -np.abs(_x(2, L, H, seed=3)) * 0.1,
        1 / (1 + np.exp(_x(2, L, H, seed=4))),
    ]


CASES: dict[str, Any] = {
    "causal_conv1d": lambda: [_x(2, 20, 8), _x(8, 4, seed=1), _x(8, seed=2)],
    "rmsnorm_gated": lambda: [_x(2, 20, 8), _x(2, 20, 8, seed=1), 1 + 0.1 * _x(8, seed=2)],
    "mamba2_ssd": _ssd_inputs,
    "selective_scan": _scan_inputs,
    "gated_deltanet": _gdn_inputs,
}


@pytest.mark.parametrize("jit", [False, True])
@pytest.mark.parametrize("name", CASES)
def test_values_and_gradients_match_mlx(name: str, jit: bool) -> None:
    args = CASES[name]()
    cot = _x(*args[0].shape, seed=9)

    def loss(*a: Any) -> Any:
        return (getattr(ops, name)(*a) * cot).sum()

    def mlx_loss(*a: Any) -> Any:
        return (getattr(mlx_ops, name)(*a) * mx.array(cot)).sum()

    wrt = tuple(range(len(args)))
    grad = jax.value_and_grad(loss, wrt)
    value, grads = (jax.jit(grad) if jit else grad)(*args)
    want, want_grads = mx.value_and_grad(mlx_loss, wrt)(*(mx.array(a) for a in args))
    np.testing.assert_allclose(value, want.item(), rtol=1e-5, atol=1e-4)
    for g, w in zip(grads, want_grads, strict=True):
        assert np.abs(np.array(w)).max() > 0
        np.testing.assert_allclose(g, np.array(w), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16])
def test_half_precision(dtype: Any) -> None:
    x, w = jnp.asarray(_x(2, 20, 8), dtype), jnp.asarray(_x(8, 4, seed=1), dtype)
    y = ops.causal_conv1d(x, w)
    assert y.dtype == dtype
    want = mlx_ops.causal_conv1d(
        *(mx.array(np.asarray(a, np.float32)).astype(getattr(mx, dtype.__name__)) for a in (x, w))
    )
    np.testing.assert_array_equal(np.asarray(y, np.float32), np.array(want.astype(mx.float32)))
    g = jax.grad(lambda x: ops.causal_conv1d(x, w).astype(jnp.float32).sum())(x)
    assert g.dtype == dtype and bool(jnp.isfinite(g).all())


def test_vmap_matches_a_batched_call() -> None:
    x, w = _x(3, 2, 20, 8), _x(8, 4, seed=1)
    got = jax.jit(jax.vmap(ops.causal_conv1d, in_axes=(0, None)))(x, w)
    want = ops.causal_conv1d(x.reshape(6, 20, 8), w).reshape(x.shape)
    np.testing.assert_allclose(got, want, atol=1e-6)
    grad = jax.vmap(jax.grad(lambda x: (ops.causal_conv1d(x, w) ** 2).sum()))(x)
    want_grad = jax.grad(lambda x: (ops.causal_conv1d(x, w) ** 2).sum())(x.reshape(6, 20, 8))
    np.testing.assert_allclose(grad, want_grad.reshape(x.shape), atol=1e-5)


def test_decode_steps_in_lax_scan_match_the_sequence() -> None:
    x, dt, A, B, C, D = _ssd_inputs(L=12)
    want, want_state = ops.mamba2_ssd(x, dt, A, B, C, D, return_final_state=True)

    @jax.jit
    def decode(x: Any, dt: Any, B: Any, C: Any) -> Any:
        def body(state: Any, t: Any) -> Any:
            y, state = ops.mamba2_step(t[0], t[1], A, t[2], t[3], state, D)
            return state, y

        steps = tuple(jnp.moveaxis(a, 1, 0) for a in (x, dt, B, C))
        state, y = jax.lax.scan(body, jnp.zeros(want_state.shape, want_state.dtype), steps)
        return jnp.moveaxis(y, 0, 1), state

    y, state = decode(x, dt, B, C)
    np.testing.assert_allclose(y, want, atol=1e-4)
    np.testing.assert_allclose(state, want_state, atol=1e-4)


def test_packed_sequences_with_integer_input() -> None:
    x, w = _x(1, 20, 8), _x(8, 4, seed=1)
    seqlens = jnp.array([0, 7, 20], jnp.int32)

    @jax.jit
    def f(x: Any, cu: Any) -> Any:
        return ops.causal_conv1d(x, w, cu_seqlens=cu)

    want = jnp.concatenate([ops.causal_conv1d(x[:, :7], w), ops.causal_conv1d(x[:, 7:], w)], 1)
    np.testing.assert_allclose(f(x, seqlens), want, atol=1e-6)
    g = jax.grad(lambda x: f(x, seqlens).sum())(jnp.asarray(x))
    assert g.shape == x.shape and bool((g != 0).any())

    args = _ssd_inputs()
    args = [a[:1] if a.ndim > 1 else a for a in args]
    cu = jnp.array([0, 30, 70], jnp.int32)
    got, got_state = jax.jit(lambda *a: ops.mamba2_ssd(*a, cu_seqlens=cu, return_final_state=True))(
        *args
    )
    y, state = mlx_ops.mamba2_ssd(
        *(mx.array(a) for a in args), cu_seqlens=mx.array([0, 30, 70]), return_final_state=True
    )
    np.testing.assert_allclose(got, np.array(y), atol=1e-6)
    np.testing.assert_allclose(got_state, np.array(state), atol=1e-6)


def test_large_arrays_do_not_deadlock() -> None:
    x, w = _x(4, 8192, 256), _x(256, 4, seed=1)
    got = jax.jit(lambda x, w: ops.causal_conv1d(x * 2, w) + 1)(x, w)
    want = np.array(mlx_ops.causal_conv1d(mx.array(x * 2), mx.array(w))) + 1
    np.testing.assert_allclose(got, want, atol=1e-5)


def test_the_callers_configuration_reaches_the_kernels(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = []
    real = mlx_ops.causal_conv1d

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.append(metal_ssm.get_config().disabled_ops)
        return real(*args, **kwargs)

    monkeypatch.setattr(mlx_ops, "causal_conv1d", spy)
    with metal_ssm.override_config(disabled_ops="causal_conv1d"):
        jax.block_until_ready(ops.causal_conv1d(_x(1, 8, 4), _x(4, 4)))
    assert seen and set(seen) == {frozenset({"causal_conv1d"})}


def test_errors() -> None:
    with pytest.raises(MetalSSMError):  # raised while tracing, with the operator's message
        jax.jit(ops.causal_conv1d)(_x(2, 8, 4), _x(5, 4))
    with pytest.raises(MetalSSMError):
        ops.causal_conv1d(jnp.ones((2, 8, 4), jnp.int32), _x(4, 4))
    jax.config.update("jax_enable_x64", True)
    try:
        with pytest.raises(MetalSSMError, match="float64"):
            ops.causal_conv1d(jnp.ones((2, 8, 4), jnp.float64), _x(4, 4))
    finally:
        jax.config.update("jax_enable_x64", False)


def test_block_steps_decode_but_refuse_gradients() -> None:
    H, P, N, W = 2, 32, 32, 4
    C = H * P + 2 * N
    args = [_x(2, C + H * P + H), _x(2, C, W - 1), _x(2, H, P, N), _x(C, W), _x(C)]
    args += [-np.abs(_x(H)) - 0.5]
    got = jax.jit(lambda *a: ops.mamba2_block_step(*a, rmsnorm=False))(*args)
    want = mlx_ops.mamba2_block_step(*(mx.array(a) for a in args), rmsnorm=False)
    for g, w in zip(got, want, strict=True):
        np.testing.assert_allclose(g, np.array(w), atol=1e-5)

    def loss(x: Any) -> Any:
        return ops.mamba2_block_step(x, *args[1:], rmsnorm=False)[0].sum()

    with pytest.raises(NotImplementedError, match="decode step"):
        jax.grad(loss)(args[0])
    grad = jax.grad(lambda x: loss(jax.lax.stop_gradient(x)) + x.sum())(args[0])
    np.testing.assert_array_equal(grad, 1)
