# Keras 3

Part of the [metal-ssm](https://github.com/karpev98/metal-ssm) documentation: [Hugging Face models](huggingface.md) · [Operators](operators.md) · [Performance](performance.md) · [How it works](how-it-works.md) · [Keras](keras.md) · [JAX](jax.md)

`metal_ssm.keras` provides Keras layers on the Metal kernels, for the [Keras MLX backend](https://github.com/keras-team/keras-mlx). Other Keras backends are not supported.

```bash
pip install "metal-ssm[keras]"   # Keras 3.16 or newer, keras-mlx and MLX
export KERAS_BACKEND=mlx         # must be set before Keras is first imported
```

Importing `metal_ssm.keras` with another backend active raises an `ImportError`.

## Layers

| Layer | Computes | State for `B` sequences |
| :--- | :--- | :--- |
| `Mamba` | Mamba-1 mixer, `d_state <= 16` on Metal | `(B, d_inner, d_conv - 1)`, `(B, d_inner, d_state)` |
| `Mamba2` | Mamba-2 mixer | `(B, d_inner + 2 * n_groups * d_state, d_conv - 1)`, `(B, H, head_dim, d_state)` |
| `GatedDeltaNet` | Gated DeltaNet mixer, Qwen3-Next layout | `(B, 2 * num_key_heads * key_dim + num_value_heads * value_dim, d_conv - 1)`, `(B, num_value_heads, key_dim, value_dim)` |
| `CausalConv1D` | depthwise causal convolution, width 1 to 4, optional SiLU | `(B, C, kernel_size - 1)` |
| `GatedRMSNorm` | group RMSNorm, optionally times `SiLU(gate)` | — |

The mixers map `(B, L, D)` to `(B, L, D)` and leave the pre-norm and residual to you. Their convolution width is 2 to 4.

```python
import keras
from metal_ssm.keras import Mamba2

inputs = keras.Input((None,), dtype="int32")
h = keras.layers.Embedding(1000, 256)(inputs)
h = h + Mamba2()(keras.layers.LayerNormalization()(h))
model = keras.Model(inputs, keras.layers.Dense(1000)(h))
model.compile("adam", keras.losses.SparseCategoricalCrossentropy(from_logits=True))
```

`fit`, `mixed_bfloat16` / `mixed_float16` policies and `.keras` saving work as for built-in layers. `A_log`, `D` and `dt_bias` stay in fp32 under any policy.

## State and decoding

```python
y, state = layer(x, return_state=True)                         # prefill
y, state = layer(x2, initial_state=state, return_state=True)   # continue; differentiable
y_t, state = layer.step(x_t, state)                            # one token, (B, D) or (B, 1, D)
```

`step` runs the fused decode kernels for `Mamba2` and `GatedDeltaNet`. It is for inference: don't train through it. `layer.get_initial_state(batch_size)` gives a zero state once the layer is built.

## Masks

Masked positions enter the layer as zeros, like in the `transformers` mixers. With right padding the outputs at the valid positions are not affected. The recurrence still runs over the padding, so a returned state is the state after the last position, not after the last valid token. Use left padding if you decode from it; for `Mamba` the convolution bias still feeds the state during that padding, as it does in `transformers`.

## Weights

Weight layouts follow the `transformers` mixers, with two differences: `Dense` kernels are the transpose of `nn.Linear` weights, and convolution kernels are `(channels, width)` instead of `(channels, 1, width)`. The tests copy weights from the `transformers` Mamba, Mamba-2 and Qwen3-Next mixers and compare outputs and gradients. There is no checkpoint converter.

## Operators

`metal_ssm.keras.ops` has every function of [`metal_ssm.ops`](operators.md). They also accept Keras variables, NumPy arrays and the symbolic tensors of functional models.
