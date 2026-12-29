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
| `KimiDeltaAttention` | Kimi Delta Attention mixer, Kimi Linear layout; with `decay_lower_bound`, GLM-5-Next | `(B, 3 * num_heads * head_dim, d_conv - 1)`, `(B, num_heads, head_dim, head_dim)` |
| `RWKV7` | RWKV-7 time mixing, `fla` layout, `head_dim` 32, 64 or 128 on Metal | `(B, D)`, `(B, H, head_dim, head_dim)` |
| `MLSTM` | xLSTM mLSTM mixer, xLSTM-7B layout | `(B, num_heads, K, V)`, `(B, num_heads, K)`, `(B, num_heads)` |
| `SLSTM` | xLSTM sLSTM mixer, `xlstm` package layout | `(B, D, d_conv - 1)`, `(B, 4, num_heads, D / num_heads)` |
| `CausalConv1D` | depthwise causal convolution, width 1 to 4, optional SiLU | `(B, C, kernel_size - 1)` |
| `GatedRMSNorm` | group RMSNorm, optionally times `SiLU(gate)` | — |

The mixers map `(B, L, D)` to `(B, L, D)` and leave the pre-norm and residual to you. Their convolution width is 2 to 4. They are mixers only: the RWKV-7 channel mixing and the xLSTM feed-forward block are ordinary dense layers that you add yourself.

RWKV-7 layers after the first also read the value projection of the first one:

```python
layers = [RWKV7(64, layer_index=i, num_layers=4) for i in range(4)]
y, v_first = layers[0](h, return_value=True)
y = layers[1](h, v_first=v_first)
```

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

`step` runs the fused decode kernels for `Mamba`, `Mamba2`, `GatedDeltaNet`, `KimiDeltaAttention` and `RWKV7`; `MLSTM` and `SLSTM` run their sequence kernels on one token. For `RWKV7` it takes `v_first` and `return_value` too. It is for inference: don't train through it. `layer.get_initial_state(batch_size)` gives a zero state once the layer is built.

No gradient flows into the second part of the `SLSTM` state.

## Packed batches

`Mamba2`, `GatedDeltaNet`, `RWKV7` and `CausalConv1D` can take several sequences of different lengths without padding, one after the other in a single row:

```python
# sequences of 9, 1 and 30 tokens: x is (1, 40, D)
y, state = layer(x, cu_seqlens=mx.array([0, 9, 10, 40]), return_state=True)
```

The state has one entry per sequence. The kernels of the other layers have no packed form.

## Masks

Masked positions enter the layer as zeros, like in the `transformers` mixers. With right padding the outputs at the valid positions are not affected. The recurrence still runs over the padding, so a returned state is the state after the last position, not after the last valid token. Use left padding if you decode from it; for `Mamba` the convolution bias still feeds the state during that padding, as it does in `transformers`.

## Weights

`load_hf_weights` copies one mixer of a PyTorch model into a layer:

```python
from metal_ssm.keras import Mamba, load_hf_weights

layer = load_hf_weights(Mamba(), "path/to/mamba-130m-hf", prefix="backbone.layers.0.mixer")
```

The weights can be a local model directory, a `.safetensors` file or a state dict. Create the layer with the sizes from the model's configuration, including the epsilon of its norm. A missing, unused or wrongly shaped weight raises an error, and the layer is left unchanged. The function does not download anything and does not build a whole model: embeddings, norms and feed-forward blocks are yours to copy.

It knows the names of the `transformers` Mamba, Mamba-2, Qwen3-Next, Kimi Linear, GLM-5-Next and xLSTM (`weight_mode="single"`) mixers, and of the `fla` RWKV-7 layer. Quantized checkpoints are not supported, and there is no loader for `SLSTM`. For a Mamba-2 model with `n_groups` above 1, `transformers` 5 normalizes in `n_groups` groups and version 4 in one: set `norm_groups` to match.

`Dense` kernels are the transpose of `nn.Linear` weights, and convolution kernels are `(channels, width)` instead of `(channels, 1, width)`. The tests compare outputs and gradients with the PyTorch mixers.

On M5, MLX runs fp32 matrix products in TF32 by default, which is accurate to about 1e-3. This includes the `Dense` projections of these layers. Set `MLX_ENABLE_TF32=0` for full fp32.

## Operators

`metal_ssm.keras.ops` has every function of [`metal_ssm.ops`](operators.md). They also accept Keras variables, NumPy arrays and the symbolic tensors of functional models.
