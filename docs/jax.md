# JAX (experimental)

Part of the [metal-ssm](https://github.com/karpev98/metal-ssm) documentation: [Hugging Face models](huggingface.md) · [Operators](operators.md) · [Performance](performance.md) · [How it works](how-it-works.md) · [Keras](keras.md) · [JAX](jax.md)

`metal_ssm.jax` may change or be removed in any release.

```bash
pip install "metal-ssm[jax]"
```

```python
import jax
from metal_ssm.jax import ops

@jax.jit
def loss(x, w):
    return ops.causal_conv1d(x, w, activation="silu").sum()

grads = jax.grad(loss, argnums=(0, 1))(x, w)
```

Every function of [`metal_ssm.ops`](operators.md) is available, with the same arguments. They work under `jit`, `grad`, `vmap` and `lax.scan`, in fp32, bf16 and fp16.

## How it works

JAX has no official GPU support on Macs. Each operator is therefore a `jax.pure_callback` that hands its arrays to the MLX backend, and the rest of the program runs on JAX's own device, the CPU on a Mac. This has consequences:

- Each call copies its inputs and outputs. On an M1 Pro with a batch of 4, 16 heads of 64 and `d_state` 128 in fp32, against the same call from MLX:

  | `mamba2_ssd` | MLX | JAX |
  | :--- | ---: | ---: |
  | forward, 1024 tokens | 5.9 ms | 9.8 ms |
  | forward and backward, 1024 tokens | 27.9 ms | 32.8 ms |
  | `mamba2_step`, one token | 0.32 ms | 1.07 ms |

- Dense layers and everything else outside these operators run on the CPU. For speed, use MLX or Keras.
- The backward pass runs the forward again.
- `vmap` makes one call per mapped element; prefer the operators' own batch dimension.
- Reverse mode only: no `jvp`, `jacfwd` or second derivatives. The `*_block_step` and `*_quant_step` operators have no gradient and raise if asked for one.
- float64 inputs are rejected.

The community plugin [jax-metallib](https://github.com/erfanzar/jax-metallib) runs JAX on the Mac GPU and documents a way to call custom Metal kernels under `jit`. `metal_ssm.jax` does not use it and has not been tested with it.
