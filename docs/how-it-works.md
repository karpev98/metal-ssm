# How it works

Part of the [metal-ssm](https://github.com/karpev98/metal-ssm) documentation: [Hugging Face models](huggingface.md) · [Operators](operators.md) · [Performance](performance.md) · [How it works](how-it-works.md)

## Hardware tiers

`metal_ssm.get_device_info()` probes `Metal.framework` and selects one of three tiers:

| Tier | Chips | Matrix path |
| :--- | :--- | :--- |
| `TIER_M1` | M1 (`apple7`, Metal 3) | `simdgroup_matrix<half/float, 8, 8>`; bf16 converted to fp32 in registers, fp32 bounce tiles |
| `TIER_M2_M4` | M2–M4 (`apple8`–`apple9`, Metal 3.1+) | Native `simdgroup_matrix<bfloat/half, 8, 8>` with fp32 accumulators |
| `TIER_M5` | M5 (`apple10`, Metal 4) | `mpp::tensor_ops::matmul2d` cooperative tensors; falls back to `TIER_M2_M4` on Metal 3.x toolchains |

All kernels stay within the 32 KB threadgroup memory limit and accumulate recurrent state in fp32.

## Chunk-parallel paths

- **Gated DeltaNet (MLX, `head_k_dim` and `head_v_dim` in {64, 128}):** both directions run chunk-parallel on Metal 4 tensor ops (`gated_deltanet_tc.metal`). The forward builds per-chunk WY inverses and state-transition matrices, then a scan writes outputs and checkpoints (lossless or `int8_sym_g64`). The backward builds per-chunk co-state matrices, runs a reverse co-state scan, then a gradient kernel. Packed batches use the same kernels: each sequence fills whole 64-token chunks with neutral zero padding and the scans restart at sequence boundaries, with no host sync; int8 checkpoints keep each sequence's initial and final states exact.
- **Mamba-2 (MLX, dense):** always chunk-parallel: native matmuls (TF32 on M5) plus elementwise state and co-state scan kernels. On M5 the backward runs on tensor ops (`mamba2_ssd_tc.metal`). On M5, packed batches (`cu_seqlens`, not `seq_idx`) with `head_dim`, `d_state` in {64, 128} and native IO dtypes take the same path, with `dt = 0` padding and scans that restart per sequence.
- **Mamba-2 (PyTorch, M5, no gradient):** three kernels on tensor ops (`mamba2_ssd_fwd_tc.metal`). The first forms `C Bᵀ` for every 64-token chunk; the second turns it into the chunk's 64×64 map from inputs to outputs and the chunk's decay factors, summing the log decay token by token; the third walks the chunks for a tile of 8 to 32 head channels with its slice of the fp32 state in threadgroup memory, and applies `D` and `silu(z)`. Nothing of size T × `d_state` × `head_dim` is formed and no checkpoints are written. It serves dense batches with `d_state` in multiples of 16 and `head_dim` in multiples of the tile width (32 up to 96 states, 16 up to 352, 8 above), and lossless checkpoint policies. fp32 inputs get full fp32 products at the default `METAL_SSM_FP32_MATMUL_PRECISION=highest` (1e-6 from the reference); bf16 and fp16 inputs and `high` use TF32. Calls that need a gradient, packed batches and M1–M4 use the fused-tile kernels (`head_dim`, `d_state` in {64, 128}) or the matmul route with an inter-chunk scan kernel.
- **Mamba-1:** the state is diagonal, so each channel is an independent affine recurrence. One simdgroup handles one channel over 128-token chunks (4 tokens per lane) and keeps its `N` fp32 state entries in registers. A simdgroup affine scan carries them across lanes, with `B` and `C` staged in threadgroup memory. The forward saves the state at every chunk boundary. The backward walks the chunks in reverse: it replays each chunk's states from its checkpoint, then runs a reverse affine scan for the adjoint. Per-group `dB` and `dC` are summed across a threadgroup's channels before atomic adds.
- **RWKV-7:** the forward is a token-recurrent kernel that keeps the fp32 state in registers (eight lanes per state column) and saves every 64th state as an fp32 checkpoint (T/64 × H × K × V × 4 bytes: 0.27 GB at 32K tokens with 32 heads of 64×64, 0.54 GB with 16 heads of 128×128). On M5 with K, V in {64, 128}, MLX and PyTorch use a chunk-parallel backward and the forward skips those checkpoints. Per 64-token chunk, a fused tensor-op kernel (`rwkv7_tc.metal`) builds the chunk's state transition in closed form. The Gated DeltaNet scans then carry state and co-state across chunks, and a second fused kernel computes the chunk's gradients. Both kernels read the caller's token layout through a chunk table, so padded and packed batches need no copies. If a chunk's summed log decay is below −80 (beyond fp32 range for the closed form, far below typical RWKV-7 decay), the recurrent backward runs instead. The recurrent backward replays 64-step segments from the checkpoints (on M5, 4 simdgroups of 4 state columns per threadgroup; elsewhere 8 of 8). PyTorch writes checkpoints only when autograd needs them; MLX cannot tell a traced call from inference, so it always does when the recurrent backward is in use. With bf16, PyTorch's chunked path needs native bfloat (M5).

Results of the chunk-parallel paths match the recurrent kernels to fp32 rounding.
