from __future__ import annotations

from pathlib import Path
from unittest import mock

import pytest

import metal_ssm
from metal_ssm.cache import HybridSSMStateCache, PrefixStateCache
from metal_ssm.cache.prefix_cache import (
    decode_state_array,
    encode_state_array,
    loads_safetensors,
    make_prompt_cache,
    philox4x32_10_uniform,
)
from metal_ssm.exceptions import NumericalFaultError, UnsupportedConfigurationError


def _cosine_sim_flat(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


# =============================================================================
# 1. Pure-Python / Safetensors Codec, PrefixStateCache, LRU & HybridSSMStateCache
# =============================================================================


class TestPrefixStateCacheAndCodec:
    def test_philox_and_stochastic_int8_determinism(self) -> None:
        r1 = philox4x32_10_uniform(seed=1234, subsequence=7, offset=99)
        r2 = philox4x32_10_uniform(seed=1234, subsequence=7, offset=99)
        r3 = philox4x32_10_uniform(seed=1234, subsequence=7, offset=100)
        assert r1 == r2
        assert r1 != r3
        assert all(0.0 < u < 1.0 for u in r1)

        vals = [[(i - 64) * 0.03125 for i in range(128)]]
        enc_a = encode_state_array(vals, quant_mode="int8_sym_g64", stochastic=True, seed=42)
        enc_b = encode_state_array(vals, quant_mode="int8_sym_g64", stochastic=True, seed=42)
        assert enc_a.qdata.data == enc_b.qdata.data
        assert enc_a.scales is not None and enc_b.scales is not None
        assert enc_a.scales.data == enc_b.scales.data

        dec_a = decode_state_array(enc_a, target_framework="python", target_dtype="fp32")
        cos = _cosine_sim_flat(vals[0], dec_a[0])
        assert cos >= 0.999

    @pytest.mark.parametrize("quant_mode", ["none", "int8_sym_g64", "uint4_asym_g64"])
    def test_safetensors_roundtrip_schema_and_cross_tier_fallback(
        self,
        quant_mode: str,
        tmp_path: Path,
    ) -> None:
        conv0 = [[[0.1 * ((c + k) % 11 - 5) for k in range(3)] for c in range(16)]]
        ssm0 = [[[[0.05 * ((p * 7 + n) % 19 - 9) for n in range(64)] for p in range(8)]]]
        conv1 = [[[-0.12 * ((c + k) % 9 - 4) for k in range(3)] for c in range(16)]]
        ssm1 = [[[[0.04 * ((p * 5 + n) % 17 - 8) for n in range(64)] for p in range(8)]]]

        cache_src = PrefixStateCache(quant_mode=quant_mode)  # type: ignore[arg-type]
        nbytes = cache_src.put(
            "turn_1",
            [
                {"conv": conv0, "ssm": ssm0},
                {"conv": conv1, "ssm": ssm1},
            ],
        )
        assert nbytes > 0
        assert "turn_1" in cache_src
        assert len(cache_src) == 1

        st_file = tmp_path / f"prefix_{quant_mode}.safetensors"
        blob = cache_src.save_safetensors("turn_1", st_file)
        assert st_file.is_file() and len(blob) > 64

        raw_tensors, metadata = loads_safetensors(blob)
        assert metadata["schema_version"] == "1"
        assert metadata["quant_mode"] == quant_mode
        assert metadata["group_size"] == "64"
        assert "orig_dtype" in metadata and "orig_shape" in metadata
        assert "layer.0.conv.qdata" in raw_tensors
        assert "layer.0.ssm.qdata" in raw_tensors
        if quant_mode in ("int8_sym_g64", "uint4_asym_g64"):
            assert "layer.0.ssm.scales" in raw_tensors
        if quant_mode == "uint4_asym_g64":
            assert "layer.0.ssm.zero_points" in raw_tensors

        # Reload on simulated TIER_M1 with quantization disabled (bf16 fallback load)
        with metal_ssm.override_config(force_tier="TIER_M1", disable_state_quant=True):
            cache_dst = PrefixStateCache(quant_mode="none")
            loaded_meta = cache_dst.load_safetensors("turn_1_reloaded", st_file)
            assert loaded_meta["schema_version"] == "1"
            restored = cache_dst.get(
                "turn_1_reloaded",
                target_framework="python",
                target_dtype="bf16",
            )

        assert len(restored) == 2
        orig_flat = [v for row in ssm0[0][0] for v in row]
        rest_flat = [v for row in restored[0]["ssm"][0][0] for v in row]
        min_cos = 0.99 if quant_mode == "uint4_asym_g64" else 0.999
        assert _cosine_sim_flat(orig_flat, rest_flat) >= min_cos

    def test_max_bytes_lru_eviction_and_memory_ledger(self) -> None:
        metal_ssm.reset_memory_stats()
        probe = PrefixStateCache(quant_mode="int8_sym_g64")
        sample_state = [{"conv": [[0.1] * 3 for _ in range(16)], "ssm": [[0.2] * 64]}]
        entry_size = probe.put("probe", sample_state)
        probe.clear()

        # Cap cache at 2 entries worth of bytes
        cache = PrefixStateCache(max_bytes=entry_size * 2, quant_mode="int8_sym_g64")
        cache.put("k1", sample_state)
        cache.put("k2", sample_state)
        assert len(cache) == 2

        # Touch k1 so k2 becomes least-recently-used
        _ = cache.get("k1", target_framework="python")
        cache.put("k3", sample_state)

        assert "k1" in cache and "k3" in cache and "k2" not in cache
        assert cache.current_bytes <= entry_size * 2
        stats = metal_ssm.get_memory_stats()
        assert stats["eviction_count"] >= 1
        assert stats["prefix_cache_bytes"] == cache.current_bytes

        with pytest.raises(UnsupportedConfigurationError):
            tiny = PrefixStateCache(max_bytes=4, quant_mode="none")
            tiny.put("too_big", sample_state)

    def test_hybrid_ssm_state_cache_mlx_lm_protocol(self) -> None:
        hc = HybridSSMStateCache()
        assert hc.empty() is True
        assert hc.is_trimmable() is False
        assert hc.trim(10) == 0
        assert hc.offset == 0

        hc.state = [[[1.0, 2.0]], [[3.0, 4.0]]]
        hc.offset = 128
        assert hc.empty() is False
        assert hc.conv_state == [[1.0, 2.0]]
        assert hc.ssm_state == [[3.0, 4.0]]

        cache = PrefixStateCache(quant_mode="int8_sym_g64")
        cache.put("prompt_a", [hc])
        reloaded = cache.get("prompt_a", target_framework="python")
        assert len(reloaded) == 1 and isinstance(reloaded[0], HybridSSMStateCache)
        assert reloaded[0].is_trimmable() is False

        hc.reset()
        assert hc.empty() is True and hc.offset == 0

        class DummyModel:
            layers: tuple[object, ...] = (object(), object(), object())

        prompt_caches = make_prompt_cache(DummyModel())
        assert len(prompt_caches) == 3
        assert all(isinstance(c, HybridSSMStateCache) for c in prompt_caches)

        class NestedModel:
            class Inner:
                layers: tuple[object, ...] = (object(), object())

            model = Inner()

        class ConfigOnlyModel:
            num_hidden_layers = 4

        assert len(make_prompt_cache(NestedModel())) == 2
        assert len(make_prompt_cache(ConfigOnlyModel())) == 4

    def test_prefix_cache_numpy_layouts_streams_and_error_branches(self) -> None:
        import io

        import numpy as np

        from metal_ssm.exceptions import InvalidInputLayoutError

        # Exercise numpy fp16/fp32, tuple_list, single_dict, BytesIO save/load, delete
        c_np = np.linspace(-0.5, 0.5, 48, dtype=np.float16).reshape(1, 16, 3)
        s_np = np.linspace(-1.0, 1.0, 128, dtype=np.float32).reshape(1, 2, 64)

        cache_none = PrefixStateCache(quant_mode="none")
        cache_none.put("tuple_k", [(c_np, s_np)])
        got_tuple = cache_none.get("tuple_k", target_framework="numpy", target_dtype="fp16")
        assert isinstance(got_tuple, list) and got_tuple[0][0].shape == (1, 16, 3)

        cache_none.put("dict_k", {"conv": c_np, "ssm": s_np})
        got_dict = cache_none.get("dict_k", target_framework="numpy", target_dtype="fp32")
        assert isinstance(got_dict, dict) and got_dict["ssm"].shape == (1, 2, 64)

        buf = io.BytesIO()
        raw_bytes = cache_none.save_safetensors("dict_k", buf)
        assert len(raw_bytes) > 0
        buf.seek(0)
        cache_io = PrefixStateCache(quant_mode="int8_sym_g64")
        cache_io.load_safetensors("from_stream", buf)
        assert "from_stream" in cache_io
        assert cache_io.delete("from_stream") is True
        assert cache_io.delete("missing") is False

        with pytest.raises(KeyError):
            cache_io.get("missing")
        with pytest.raises(KeyError):
            cache_io.save_safetensors("missing")
        with pytest.raises(UnsupportedConfigurationError):
            PrefixStateCache(max_bytes=-1)
        with pytest.raises(UnsupportedConfigurationError):
            PrefixStateCache(quant_mode="bad")  # type: ignore[arg-type]
        with pytest.raises(InvalidInputLayoutError):
            loads_safetensors(b"short")

    @pytest.mark.requires_torch_mps
    def test_prefix_cache_torch_and_mlx_tensor_roundtrips(self) -> None:
        import torch

        conv_t = torch.randn((1, 16, 3), device="mps", dtype=torch.bfloat16) * 0.3
        ssm_t = torch.randn((1, 2, 8, 64), device="mps", dtype=torch.bfloat16) * 0.3
        cache = PrefixStateCache(quant_mode="none")
        cache.put("t_bf16", [{"conv_state": conv_t, "ssm_state": ssm_t}])
        blob = cache.save_safetensors("t_bf16")

        cache2 = PrefixStateCache(quant_mode="uint4_asym_g64")
        cache2.load_safetensors("t_bf16_loaded", blob)
        out_torch = cache2.get("t_bf16_loaded", target_framework="torch", target_dtype="fp16")
        assert out_torch[0]["conv"].dtype == torch.float16
        assert out_torch[0]["conv"].device.type == "mps"

        from conftest import has_mlx

        if has_mlx():
            import mlx.core as mx

            out_mlx = cache2.get("t_bf16_loaded", target_framework="mlx", target_dtype="bf16")
            mx.eval(out_mlx[0]["conv"], out_mlx[0]["ssm"])
            assert out_mlx[0]["conv"].dtype == mx.bfloat16

            cache_mx = PrefixStateCache(quant_mode="int8_sym_g64")
            cache_mx.put("from_mlx", [{"conv": out_mlx[0]["conv"], "ssm": out_mlx[0]["ssm"]}])
            back_t = cache_mx.get("from_mlx", target_framework="torch", target_dtype="bf16")
            assert back_t[0]["ssm"].shape == (1, 2, 8, 64)


# =============================================================================
# 2. Packed Variable-Length cu_seqlens & seq_idx Parity + Zero CPU Sync Checks
# =============================================================================


class TestVarlenPackingAndBoundsSafety:
    @pytest.mark.requires_torch_mps
    def test_torch_cu_seqlens_packed_matches_unbatched_with_zero_cpu_sync(
        self, hardware_tier_override: str
    ) -> None:
        import numpy as np
        import torch

        rng = np.random.default_rng(4100)
        bounds = [0, 1, 63, 64, 65, 300]
        total_tokens = bounds[-1]
        num_seqs = len(bounds) - 1
        c = 16

        x_np = (rng.standard_normal((1, total_tokens, c)) * 0.4).astype(np.float32)
        w_np = (rng.standard_normal((c, 4)) * 0.25).astype(np.float32)
        b_np = (rng.standard_normal((c,)) * 0.1).astype(np.float32)
        init_np = (rng.standard_normal((num_seqs, c, 3)) * 0.3).astype(np.float32)

        x_t = torch.tensor(x_np, device="mps", dtype=torch.float32)
        w_t = torch.tensor(w_np, device="mps", dtype=torch.float32)
        b_t = torch.tensor(b_np, device="mps", dtype=torch.float32)
        init_t = torch.tensor(init_np, device="mps", dtype=torch.float32)
        cu_t = torch.tensor(bounds, device="mps", dtype=torch.int32)

        # Verify host code does NOT call .item() or .cpu() during packed dispatch
        orig_item = torch.Tensor.item
        orig_cpu = torch.Tensor.cpu
        sync_calls: list[str] = []

        def _guard_item(self_t: torch.Tensor) -> object:
            if self_t.data_ptr() == cu_t.data_ptr():
                sync_calls.append("item")
            return orig_item(self_t)

        def _guard_cpu(self_t: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
            if self_t.data_ptr() == cu_t.data_ptr():
                sync_calls.append("cpu")
            return orig_cpu(self_t, *args, **kwargs)

        with (
            metal_ssm.override_config(check_faults=False),
            mock.patch.object(torch.Tensor, "item", _guard_item),
            mock.patch.object(torch.Tensor, "cpu", _guard_cpu),
        ):
            packed_out, packed_fstate = metal_ssm.ops.causal_conv1d(
                x_t,
                w_t,
                b_t,
                activation="silu",
                initial_state=init_t,
                return_final_state=True,
                cu_seqlens=cu_t,
            )
        assert sync_calls == [], f"Detected host CPU sync on cu_seqlens: {sync_calls}"

        # Compare against independent unbatched per-sequence execution
        expected_pieces = []
        expected_states = []
        for s in range(num_seqs):
            start, end = bounds[s], bounds[s + 1]
            sub_y, sub_st = metal_ssm.ops.causal_conv1d(
                x_t[:, start:end, :].contiguous(),
                w_t,
                b_t,
                activation="silu",
                initial_state=init_t[s : s + 1],
                return_final_state=True,
            )
            expected_pieces.append(sub_y)
            expected_states.append(sub_st)

        expected_out = torch.cat(expected_pieces, dim=1)
        expected_fstate = torch.cat(expected_states, dim=0)
        np.testing.assert_allclose(
            packed_out.cpu().numpy(), expected_out.cpu().numpy(), atol=1e-4, rtol=1e-3
        )
        np.testing.assert_allclose(
            packed_fstate.cpu().numpy(), expected_fstate.cpu().numpy(), atol=1e-4, rtol=1e-3
        )

        # Also test packed Mamba-2 SSD and Gated DeltaNet across [0, 1, 63, 64, 65, 300]
        x_ssd = torch.randn((1, total_tokens, 4, 64), device="mps", dtype=torch.float32) * 0.3
        dt_ssd = torch.full((1, total_tokens, 4), -1.0, device="mps", dtype=torch.float32)
        a_ssd = torch.full((4,), -0.5, device="mps", dtype=torch.float32)
        b_ssd = torch.randn((1, total_tokens, 2, 64), device="mps", dtype=torch.float32) * 0.2
        c_ssd = torch.randn((1, total_tokens, 2, 64), device="mps", dtype=torch.float32) * 0.2

        ssd_packed, ssd_fstate = metal_ssm.ops.mamba2_ssd(
            x_ssd,
            dt_ssd,
            a_ssd,
            b_ssd,
            c_ssd,
            dt_softplus=True,
            return_final_state=True,
            cu_seqlens=cu_t,
        )
        ssd_pieces = []
        ssd_states = []
        for s in range(num_seqs):
            st, en = bounds[s], bounds[s + 1]
            yi, si = metal_ssm.ops.mamba2_ssd(
                x_ssd[:, st:en].contiguous(),
                dt_ssd[:, st:en].contiguous(),
                a_ssd,
                b_ssd[:, st:en].contiguous(),
                c_ssd[:, st:en].contiguous(),
                dt_softplus=True,
                return_final_state=True,
            )
            ssd_pieces.append(yi)
            ssd_states.append(si)
        np.testing.assert_allclose(
            ssd_packed.cpu().numpy(),
            torch.cat(ssd_pieces, dim=1).cpu().numpy(),
            atol=1e-4,
            rtol=1e-3,
        )
        np.testing.assert_allclose(
            ssd_fstate.cpu().numpy(),
            torch.cat(ssd_states, dim=0).cpu().numpy(),
            atol=1e-4,
            rtol=1e-3,
        )

        q_dn = torch.randn((1, total_tokens, 2, 64), device="mps", dtype=torch.float32) * 0.3
        k_dn = torch.randn((1, total_tokens, 2, 64), device="mps", dtype=torch.float32) * 0.3
        v_dn = torch.randn((1, total_tokens, 4, 64), device="mps", dtype=torch.float32) * 0.3
        g_dn = -torch.rand((1, total_tokens, 4), device="mps", dtype=torch.float32) * 0.3
        beta_dn = torch.rand((1, total_tokens, 4), device="mps", dtype=torch.float32) * 0.8

        dn_packed, dn_fstate = metal_ssm.ops.gated_deltanet(
            q_dn,
            k_dn,
            v_dn,
            g_dn,
            beta_dn,
            use_qk_l2norm_in_kernel=True,
            return_final_state=True,
            cu_seqlens=cu_t,
        )
        dn_pieces = []
        dn_states = []
        for s in range(num_seqs):
            st, en = bounds[s], bounds[s + 1]
            yi, si = metal_ssm.ops.gated_deltanet(
                q_dn[:, st:en].contiguous(),
                k_dn[:, st:en].contiguous(),
                v_dn[:, st:en].contiguous(),
                g_dn[:, st:en].contiguous(),
                beta_dn[:, st:en].contiguous(),
                use_qk_l2norm_in_kernel=True,
                return_final_state=True,
            )
            dn_pieces.append(yi)
            dn_states.append(si)
        np.testing.assert_allclose(
            dn_packed.cpu().numpy(),
            torch.cat(dn_pieces, dim=1).cpu().numpy(),
            atol=1e-4,
            rtol=1e-3,
        )
        np.testing.assert_allclose(
            dn_fstate.cpu().numpy(),
            torch.cat(dn_states, dim=0).cpu().numpy(),
            atol=1e-4,
            rtol=1e-3,
        )

    @pytest.mark.requires_torch_mps
    def test_torch_2d_seq_idx_and_invalid_cu_seqlens_clamping_and_fault_check(self) -> None:
        import numpy as np
        import torch

        # 2D seq_idx test: batch=2, seq_len=128 with mid-row document boundary at t=50
        x = torch.randn((2, 128, 16), device="mps", dtype=torch.float32) * 0.4
        w = torch.randn((16, 4), device="mps", dtype=torch.float32) * 0.25
        seq_idx = torch.zeros((2, 128), device="mps", dtype=torch.int32)
        seq_idx[:, 50:] = 1

        y_seq_idx = metal_ssm.ops.causal_conv1d(x, w, activation="silu", seq_idx=seq_idx)
        y_part0 = metal_ssm.ops.causal_conv1d(x[:, :50].contiguous(), w, activation="silu")
        y_part1 = metal_ssm.ops.causal_conv1d(x[:, 50:].contiguous(), w, activation="silu")
        np.testing.assert_allclose(
            y_seq_idx.cpu().numpy(),
            torch.cat([y_part0, y_part1], dim=1).cpu().numpy(),
            atol=1e-4,
            rtol=1e-3,
        )

        # Invalid non-monotonic cu_seqlens: GPU clamping vs check_faults NumericalFaultError
        x_pack = torch.ones((1, 64, 16), device="mps", dtype=torch.float32)
        bad_cu = torch.tensor([0, 40, 20, 64], device="mps", dtype=torch.int32)

        with metal_ssm.override_config(check_faults=False):
            safe_out = metal_ssm.ops.causal_conv1d(x_pack, w, cu_seqlens=bad_cu)
            assert torch.isfinite(safe_out).all()
            # Clamped invalid span [40:20] / affected invalid tokens must be zeroed safely
            assert float(safe_out[:, 20:40, :].abs().max().item()) == 0.0

        with (
            metal_ssm.override_config(check_faults=True),
            pytest.raises(NumericalFaultError),
        ):
            metal_ssm.ops.causal_conv1d(x_pack, w, cu_seqlens=bad_cu)

    @pytest.mark.requires_mlx
    def test_mlx_cu_seqlens_packed_and_invalid_clamping(self) -> None:
        import mlx.core as mx
        import numpy as np

        bounds = [0, 1, 63, 64, 65, 300]
        total_tokens = bounds[-1]
        x = mx.random.normal((1, total_tokens, 16)).astype(mx.float32) * 0.4
        w = mx.random.normal((16, 4)).astype(mx.float32) * 0.25
        cu = mx.array(bounds, dtype=mx.int32)

        packed = metal_ssm.ops.causal_conv1d(x, w, activation="silu", cu_seqlens=cu)
        pieces = [
            metal_ssm.ops.causal_conv1d(x[:, bounds[i] : bounds[i + 1], :], w, activation="silu")
            for i in range(len(bounds) - 1)
        ]
        expected = mx.concatenate(pieces, axis=1)
        mx.eval(packed, expected)
        np.testing.assert_allclose(np.array(packed), np.array(expected), atol=1e-4, rtol=1e-3)

        bad_cu = mx.array([0, 40, 20, 64], dtype=mx.int32)
        x_small = mx.ones((1, 64, 16), dtype=mx.float32)
        with metal_ssm.override_config(check_faults=False):
            safe_out = metal_ssm.ops.causal_conv1d(x_small, w, cu_seqlens=bad_cu)
            mx.eval(safe_out)
            assert bool(mx.all(mx.isfinite(safe_out)).item())

        with (
            metal_ssm.override_config(check_faults=True),
            pytest.raises(NumericalFaultError),
        ):
            y_bad = metal_ssm.ops.causal_conv1d(x_small, w, cu_seqlens=bad_cu)
            mx.eval(y_bad)

    @pytest.mark.requires_torch_mps
    def test_int8_stochastic_checkpointing_at_32k_sequence_length(self) -> None:
        import numpy as np
        import torch

        seq_len = 32768
        rng = np.random.default_rng(4200)
        x_np = (rng.standard_normal((1, seq_len, 2, 64)) * 0.3).astype(np.float32)
        dt_np = rng.uniform(-2.0, -0.6, size=(1, seq_len, 2)).astype(np.float32)
        a_np = np.array([-0.4, -0.8], dtype=np.float32)
        b_np = (rng.standard_normal((1, seq_len, 1, 64)) * 0.2).astype(np.float32)
        c_np = (rng.standard_normal((1, seq_len, 1, 64)) * 0.2).astype(np.float32)
        dout_np = (rng.standard_normal((1, seq_len, 2, 64)) * 0.02).astype(np.float32)

        def _run_policy(qmode: str) -> tuple[np.ndarray, np.ndarray]:
            x = torch.tensor(x_np, device="mps", dtype=torch.bfloat16, requires_grad=True)
            dt = torch.tensor(dt_np, device="mps", dtype=torch.bfloat16, requires_grad=True)
            a = torch.tensor(a_np, device="mps", dtype=torch.bfloat16, requires_grad=True)
            b = torch.tensor(b_np, device="mps", dtype=torch.bfloat16, requires_grad=True)
            c = torch.tensor(c_np, device="mps", dtype=torch.bfloat16, requires_grad=True)
            dout = torch.tensor(dout_np, device="mps", dtype=torch.bfloat16)

            pol = metal_ssm.CheckpointPolicy(
                quant_mode=qmode,  # type: ignore[arg-type]
                anchor_every_n_chunks=8,
                seed=77,
            )
            y = metal_ssm.ops.mamba2_ssd(x, dt, a, b, c, dt_softplus=True, checkpoint_policy=pol)
            (y.float() * dout.float()).sum().backward()
            assert x.grad is not None
            return (
                y.detach().float().cpu().numpy(),
                x.grad.detach().float().cpu().numpy(),
            )

        out_none, dx_none = _run_policy("none")
        out_int8_a, dx_int8_a = _run_policy("int8_sym_g64")
        out_int8_b, dx_int8_b = _run_policy("int8_sym_g64")

        assert np.all(np.isfinite(out_none))
        assert np.all(np.isfinite(out_int8_a)) and np.all(np.isfinite(dx_int8_a))
        # Bit-identical determinism across repeated runs with same seed
        assert np.array_equal(out_int8_a, out_int8_b)
        assert np.array_equal(dx_int8_a, dx_int8_b)

        # Cosine similarity >= 0.995 against lossless checkpoints at L = 32,768
        dx_a_f = dx_int8_a.astype(np.float64).ravel()
        dx_n_f = dx_none.astype(np.float64).ravel()
        cos_dx = float(np.dot(dx_a_f, dx_n_f) / (np.linalg.norm(dx_a_f) * np.linalg.norm(dx_n_f)))
        assert cos_dx >= 0.995, f"Expected int8 checkpoint gradient cos_sim >= 0.995, got {cos_dx}"

    @pytest.mark.requires_mlx
    def test_mlx_varlen_mamba2_and_deltanet_fwd_bwd_and_faults(self) -> None:
        import mlx.core as mx
        import numpy as np

        rng = np.random.default_rng(4300)
        seq_len = 100
        cu_mx = mx.array([0, 35, 90], dtype=mx.int32)
        seq_idx_np = np.full((2, seq_len), -1, dtype=np.int32)
        seq_idx_np[0, :40] = 0
        seq_idx_np[0, 40:95] = 1
        seq_idx_np[1, 5:70] = 2
        seq_idx_mx = mx.array(seq_idx_np)

        # 1) MLX mamba2_ssd varlen cu_seqlens fwd + bwd parity (including padded tail 90..100)
        x_m = mx.array((rng.standard_normal((1, seq_len, 4, 64)) * 0.2).astype(np.float32))
        dt_m = mx.array(rng.uniform(-2.0, -0.5, size=(1, seq_len, 4)).astype(np.float32))
        a_m = mx.array(np.array([-0.5, -0.8, -1.1, -0.6], dtype=np.float32))
        b_m = mx.array((rng.standard_normal((1, seq_len, 2, 64)) * 0.2).astype(np.float32))
        c_m = mx.array((rng.standard_normal((1, seq_len, 2, 64)) * 0.2).astype(np.float32))
        h0_m = mx.array((rng.standard_normal((2, 4, 64, 64)) * 0.1).astype(np.float32))

        def m2_loss_kern(xi: mx.array, dti: mx.array, h0i: mx.array) -> mx.array:
            yo, sf = metal_ssm.ops.mamba2_ssd(
                xi,
                dti,
                a_m,
                b_m,
                c_m,
                dt_softplus=True,
                initial_state=h0i,
                return_final_state=True,
                cu_seqlens=cu_mx,
            )
            return mx.sum(yo) + 0.1 * mx.sum(sf)

        def m2_loss_ref(xi: mx.array, dti: mx.array, h0i: mx.array) -> mx.array:
            with metal_ssm.override_config(disabled_ops=frozenset({"all"})):
                yo, sf = metal_ssm.ops.mamba2_ssd(
                    xi,
                    dti,
                    a_m,
                    b_m,
                    c_m,
                    dt_softplus=True,
                    initial_state=h0i,
                    return_final_state=True,
                    cu_seqlens=cu_mx,
                )
            return mx.sum(yo) + 0.1 * mx.sum(sf)

        v_k, g_k = mx.value_and_grad(m2_loss_kern, argnums=(0, 1, 2))(x_m, dt_m, h0_m)
        v_r, g_r = mx.value_and_grad(m2_loss_ref, argnums=(0, 1, 2))(x_m, dt_m, h0_m)
        mx.eval(v_k, v_r, *g_k, *g_r)
        np.testing.assert_allclose(float(v_k.item()), float(v_r.item()), atol=1e-3, rtol=1e-3)
        for gk_i, gr_i in zip(g_k, g_r, strict=True):
            np.testing.assert_allclose(np.array(gk_i), np.array(gr_i), atol=2e-3, rtol=2e-3)

        # 2) MLX mamba2_ssd 2D seq_idx with and without initial_state
        x2_m = mx.concatenate([x_m, x_m * 0.7], axis=0)
        dt2_m = mx.concatenate([dt_m, dt_m], axis=0)
        b2_m = mx.concatenate([b_m, b_m], axis=0)
        c2_m = mx.concatenate([c_m, c_m], axis=0)
        h0_3 = mx.zeros((3, 4, 64, 64), dtype=mx.float32)

        y_si_k, st_si_k = metal_ssm.ops.mamba2_ssd(
            x2_m,
            dt2_m,
            a_m,
            b2_m,
            c2_m,
            dt_softplus=True,
            initial_state=h0_3,
            return_final_state=True,
            seq_idx=seq_idx_mx,
        )
        y_si0_k, st_si0_k = metal_ssm.ops.mamba2_ssd(
            x2_m,
            dt2_m,
            a_m,
            b2_m,
            c2_m,
            dt_softplus=True,
            return_final_state=True,
            seq_idx=seq_idx_mx,
        )
        with metal_ssm.override_config(disabled_ops=frozenset({"all"})):
            y_si_r, st_si_r = metal_ssm.ops.mamba2_ssd(
                x2_m,
                dt2_m,
                a_m,
                b2_m,
                c2_m,
                dt_softplus=True,
                initial_state=h0_3,
                return_final_state=True,
                seq_idx=seq_idx_mx,
            )
            y_si0_r, st_si0_r = metal_ssm.ops.mamba2_ssd(
                x2_m,
                dt2_m,
                a_m,
                b2_m,
                c2_m,
                dt_softplus=True,
                return_final_state=True,
                seq_idx=seq_idx_mx,
            )
        mx.eval(y_si_k, st_si_k, y_si_r, st_si_r, y_si0_k, st_si0_k, y_si0_r, st_si0_r)
        np.testing.assert_allclose(np.array(y_si_k), np.array(y_si_r), atol=1e-3, rtol=1e-3)
        np.testing.assert_allclose(np.array(st_si_k), np.array(st_si_r), atol=1e-3, rtol=1e-3)
        np.testing.assert_allclose(np.array(y_si0_k), np.array(y_si0_r), atol=1e-3, rtol=1e-3)
        np.testing.assert_allclose(np.array(st_si0_k), np.array(st_si0_r), atol=1e-3, rtol=1e-3)

        # 3) MLX gated_deltanet varlen cu_seqlens fwd + bwd parity
        q_d = mx.array((rng.standard_normal((1, seq_len, 2, 64)) * 0.2).astype(np.float32))
        k_d = mx.array((rng.standard_normal((1, seq_len, 2, 64)) * 0.2).astype(np.float32))
        v_d = mx.array((rng.standard_normal((1, seq_len, 4, 64)) * 0.2).astype(np.float32))
        g_d = mx.array(rng.uniform(-0.4, -0.05, size=(1, seq_len, 4)).astype(np.float32))
        beta_d = mx.array(rng.uniform(0.1, 0.8, size=(1, seq_len, 4)).astype(np.float32))
        s0_d = mx.array((rng.standard_normal((2, 4, 64, 64)) * 0.05).astype(np.float32))

        def dn_loss_kern(qi: mx.array, vi: mx.array, s0i: mx.array) -> mx.array:
            yo, sf = metal_ssm.ops.gated_deltanet(
                qi,
                k_d,
                vi,
                g_d,
                beta_d,
                initial_state=s0i,
                return_final_state=True,
                cu_seqlens=cu_mx,
            )
            return mx.sum(yo) + 0.1 * mx.sum(sf)

        def dn_loss_ref(qi: mx.array, vi: mx.array, s0i: mx.array) -> mx.array:
            with metal_ssm.override_config(disabled_ops=frozenset({"all"})):
                yo, sf = metal_ssm.ops.gated_deltanet(
                    qi,
                    k_d,
                    vi,
                    g_d,
                    beta_d,
                    initial_state=s0i,
                    return_final_state=True,
                    cu_seqlens=cu_mx,
                )
            return mx.sum(yo) + 0.1 * mx.sum(sf)

        dv_k, dg_k = mx.value_and_grad(dn_loss_kern, argnums=(0, 1, 2))(q_d, v_d, s0_d)
        dv_r, dg_r = mx.value_and_grad(dn_loss_ref, argnums=(0, 1, 2))(q_d, v_d, s0_d)
        mx.eval(dv_k, dv_r, *dg_k, *dg_r)
        np.testing.assert_allclose(float(dv_k.item()), float(dv_r.item()), atol=2e-3, rtol=2e-3)
        for gk_i, gr_i in zip(dg_k, dg_r, strict=True):
            np.testing.assert_allclose(np.array(gk_i), np.array(gr_i), atol=5e-3, rtol=5e-3)

        # 4) Invalid cu_seqlens clamping in reference & check_faults=True error paths
        bad_cu = mx.array([0, 60, 20], dtype=mx.int32)
        with metal_ssm.override_config(disabled_ops=frozenset({"all"}), check_faults=False):
            ym_bad, sm_bad = metal_ssm.ops.mamba2_ssd(
                x_m, dt_m, a_m, b_m, c_m, return_final_state=True, cu_seqlens=bad_cu
            )
            yd_bad, sd_bad = metal_ssm.ops.gated_deltanet(
                q_d, k_d, v_d, g_d, beta_d, return_final_state=True, cu_seqlens=bad_cu
            )
            mx.eval(ym_bad, sm_bad, yd_bad, sd_bad)
            assert float(mx.max(mx.abs(ym_bad)).item()) == 0.0
            assert float(mx.max(mx.abs(yd_bad)).item()) == 0.0

        with (
            metal_ssm.override_config(check_faults=True),
            pytest.raises(NumericalFaultError),
        ):
            _ = metal_ssm.ops.mamba2_ssd(x_m, dt_m, a_m, b_m, c_m, cu_seqlens=bad_cu)

        with (
            metal_ssm.override_config(check_faults=True),
            pytest.raises(NumericalFaultError),
        ):
            _ = metal_ssm.ops.mamba2_ssd(
                x_m, dt_m, a_m, b_m, c_m, cu_seqlens=mx.array([1], dtype=mx.int32)
            )

        x_nan_mx = mx.full((1, 64, 4, 64), float("nan"), dtype=mx.float32)
        with (
            metal_ssm.override_config(check_faults=True),
            pytest.raises(NumericalFaultError),
        ):
            _ = metal_ssm.ops.mamba2_ssd(x_nan_mx, dt_m[:, :64], a_m, b_m[:, :64], c_m[:, :64])

    @pytest.mark.requires_torch_mps
    @pytest.mark.requires_mlx
    def test_empty_sequence_and_empty_batch_across_ops(self) -> None:
        import mlx.core as mx
        import torch

        for disable_all in (False, True):
            disabled = frozenset({"all"}) if disable_all else frozenset()
            with metal_ssm.override_config(disabled_ops=disabled, check_faults=True):
                # PyTorch seq_len == 0 & batch == 0
                x_t0 = torch.empty((2, 0, 8), device="mps", dtype=torch.float32)
                w_t4 = torch.ones((8, 4), device="mps", dtype=torch.float32)
                w_t1 = torch.ones((8, 1), device="mps", dtype=torch.float32)
                y_c0, s_c0 = metal_ssm.ops.causal_conv1d(x_t0, w_t4, return_final_state=True)
                y_c1, s_c1 = metal_ssm.ops.causal_conv1d(x_t0, w_t1, return_final_state=True)
                assert y_c0.shape == (2, 0, 8) and s_c0.shape == (2, 8, 3)
                assert y_c1.shape == (2, 0, 8) and s_c1.shape == (2, 8, 0)

                x_b0 = torch.empty((0, 8), device="mps", dtype=torch.float32)
                st_b0 = torch.empty((0, 8, 3), device="mps", dtype=torch.float32)
                yo_st, ns_st = metal_ssm.ops.causal_conv1d_update(x_b0, st_b0, w_t4)
                assert yo_st.shape == (0, 8) and ns_st.shape == (0, 8, 3)

                yn_0 = metal_ssm.ops.rmsnorm_gated(x_t0)
                assert yn_0.shape == (2, 0, 8)

                xm0 = torch.empty((2, 0, 4, 64), device="mps", dtype=torch.float32)
                dtm0 = torch.empty((2, 0, 4), device="mps", dtype=torch.float32)
                am = -torch.ones((4,), device="mps", dtype=torch.float32)
                bm0 = torch.empty((2, 0, 2, 64), device="mps", dtype=torch.float32)
                cm0 = torch.empty((2, 0, 2, 64), device="mps", dtype=torch.float32)
                ym0, sm0 = metal_ssm.ops.mamba2_ssd(
                    xm0, dtm0, am, bm0, cm0, return_final_state=True
                )
                assert ym0.shape == (2, 0, 4, 64) and sm0.shape == (2, 4, 64, 64)

                ym_s0, sm_s0 = metal_ssm.ops.mamba2_step(
                    torch.empty((0, 4, 64), device="mps", dtype=torch.float32),
                    torch.empty((0, 4), device="mps", dtype=torch.float32),
                    am,
                    torch.empty((0, 2, 64), device="mps", dtype=torch.float32),
                    torch.empty((0, 2, 64), device="mps", dtype=torch.float32),
                    torch.empty((0, 4, 64, 64), device="mps", dtype=torch.float32),
                )
                assert ym_s0.shape == (0, 4, 64) and sm_s0.shape == (0, 4, 64, 64)

                qd0 = torch.empty((2, 0, 2, 64), device="mps", dtype=torch.float32)
                vd0 = torch.empty((2, 0, 4, 64), device="mps", dtype=torch.float32)
                gd0 = torch.empty((2, 0, 4), device="mps", dtype=torch.float32)
                yd0, sd0 = metal_ssm.ops.gated_deltanet(
                    qd0, qd0, vd0, gd0, gd0, return_final_state=True
                )
                assert yd0.shape == (2, 0, 4, 64) and sd0.shape == (2, 4, 64, 64)

                yd_s0, sd_s0 = metal_ssm.ops.gated_deltanet_step(
                    torch.empty((0, 2, 64), device="mps", dtype=torch.float32),
                    torch.empty((0, 2, 64), device="mps", dtype=torch.float32),
                    torch.empty((0, 4, 64), device="mps", dtype=torch.float32),
                    torch.empty((0, 4), device="mps", dtype=torch.float32),
                    torch.empty((0, 4), device="mps", dtype=torch.float32),
                    torch.empty((0, 4, 64, 64), device="mps", dtype=torch.float32),
                )
                assert yd_s0.shape == (0, 4, 64) and sd_s0.shape == (0, 4, 64, 64)

                # MLX seq_len == 0 & batch == 0
                mx_t0 = mx.zeros((2, 0, 8), dtype=mx.float32)
                mx_w4 = mx.ones((8, 4), dtype=mx.float32)
                mx_w1 = mx.ones((8, 1), dtype=mx.float32)
                my_c0, ms_c0 = metal_ssm.ops.causal_conv1d(mx_t0, mx_w4, return_final_state=True)
                my_c1, ms_c1 = metal_ssm.ops.causal_conv1d(mx_t0, mx_w1, return_final_state=True)
                assert my_c0.shape == (2, 0, 8) and ms_c0.shape == (2, 8, 3)
                assert my_c1.shape == (2, 0, 8) and ms_c1.shape == (2, 8, 0)

                myo_st, mns_st = metal_ssm.ops.causal_conv1d_update(
                    mx.zeros((0, 8), dtype=mx.float32),
                    mx.zeros((0, 8, 3), dtype=mx.float32),
                    mx_w4,
                )
                assert myo_st.shape == (0, 8) and mns_st.shape == (0, 8, 3)
                assert metal_ssm.ops.rmsnorm_gated(mx_t0).shape == (2, 0, 8)

                mx_m0 = mx.zeros((1, 0, 4, 64), dtype=mx.float32)
                mx_dt0 = mx.zeros((1, 0, 4), dtype=mx.float32)
                mx_a = -mx.ones((4,), dtype=mx.float32)
                mx_b0 = mx.zeros((1, 0, 2, 64), dtype=mx.float32)
                mym0, msm0 = metal_ssm.ops.mamba2_ssd(
                    mx_m0,
                    mx_dt0,
                    mx_a,
                    mx_b0,
                    mx_b0,
                    return_final_state=True,
                    cu_seqlens=mx.array([0], dtype=mx.int32),
                )
                assert mym0.shape == (1, 0, 4, 64) and msm0.shape == (0, 4, 64, 64)

                mym_s0, msm_s0 = metal_ssm.ops.mamba2_step(
                    mx.zeros((0, 4, 64), dtype=mx.float32),
                    mx.zeros((0, 4), dtype=mx.float32),
                    mx_a,
                    mx.zeros((0, 2, 64), dtype=mx.float32),
                    mx.zeros((0, 2, 64), dtype=mx.float32),
                    mx.zeros((0, 4, 64, 64), dtype=mx.float32),
                )
                assert mym_s0.shape == (0, 4, 64) and msm_s0.shape == (0, 4, 64, 64)

                mqd0 = mx.zeros((1, 0, 2, 64), dtype=mx.float32)
                mvd0 = mx.zeros((1, 0, 4, 64), dtype=mx.float32)
                mgd0 = mx.zeros((1, 0, 4), dtype=mx.float32)
                myd0, msd0 = metal_ssm.ops.gated_deltanet(
                    mqd0,
                    mqd0,
                    mvd0,
                    mgd0,
                    mgd0,
                    return_final_state=True,
                    cu_seqlens=mx.array([0], dtype=mx.int32),
                )
                assert myd0.shape == (1, 0, 4, 64) and msd0.shape == (0, 4, 64, 64)

                myd_s0, msd_s0 = metal_ssm.ops.gated_deltanet_step(
                    mx.zeros((0, 2, 64), dtype=mx.float32),
                    mx.zeros((0, 2, 64), dtype=mx.float32),
                    mx.zeros((0, 4, 64), dtype=mx.float32),
                    mx.zeros((0, 4), dtype=mx.float32),
                    mx.zeros((0, 4), dtype=mx.float32),
                    mx.zeros((0, 4, 64, 64), dtype=mx.float32),
                )
                assert myd_s0.shape == (0, 4, 64) and msd_s0.shape == (0, 4, 64, 64)

    def test_safetensors_corruption_and_prefix_cache_edge_layouts(self) -> None:
        import struct

        from metal_ssm.cache.prefix_cache import RawSafeTensor, dumps_safetensors
        from metal_ssm.exceptions import InvalidInputLayoutError

        with pytest.raises(UnsupportedConfigurationError):
            dumps_safetensors({"x": RawSafeTensor(dtype="C128", shape=(1,), data=b"0" * 16)})
        with pytest.raises(InvalidInputLayoutError):
            dumps_safetensors({"x": RawSafeTensor(dtype="F32", shape=(2,), data=b"0" * 4)})
        with pytest.raises(InvalidInputLayoutError):
            loads_safetensors(b"short")
        with pytest.raises(InvalidInputLayoutError):
            loads_safetensors(struct.pack("<Q", 999) + b"{}")
        with pytest.raises(InvalidInputLayoutError):
            loads_safetensors(struct.pack("<Q", 8) + b"[1, 2]  ")
        bad_hdr = b'{"x":{"dtype":"F32","shape":[2],"data_offsets":[0,16]}} '
        with pytest.raises(InvalidInputLayoutError):
            loads_safetensors(struct.pack("<Q", len(bad_hdr)) + bad_hdr + b"0" * 4)

        cache = PrefixStateCache(quant_mode="int8_sym_g64")
        assert cache.evict_lru() is None
        cache.clear()
        with metal_ssm.override_config(disable_state_quant=True):
            cache.put("empty", [])
            assert cache.get("empty") == []
            h_single = HybridSSMStateCache(conv_state=[[1.0, 2.0]], ssm_state=[[[0.5]]])
            cache.put("h1", h_single)
            cache.put("h1", [{"conv": [[1.0, 2.0]], "ssm": None, "extra": [3.0]}])
            got = cache.get("h1")
            assert isinstance(got, list) and "extra" in got[0]

        with pytest.raises(InvalidInputLayoutError):
            cache.put("ragged", [{"conv": [[1.0, 2.0], [3.0]], "ssm": [[1.0]]}])
        with pytest.raises(InvalidInputLayoutError):
            cache.put("bad_type", "not_layers")

    @pytest.mark.requires_torch_mps
    @pytest.mark.requires_mlx
    def test_empty_cu_seqlens_unused_seq_idx_and_int64_overflow_clamping(self) -> None:
        from typing import Any

        import mlx.core as mx
        import numpy as np
        import torch

        from metal_ssm.reference import (
            ref_causal_conv1d,
            ref_gated_deltanet,
            ref_mamba2_ssd,
        )

        def _torch_np(t: Any) -> np.ndarray[Any, Any]:
            return np.asarray(t.detach().to(torch.float32).cpu().numpy())

        def _mx_np(a: Any) -> np.ndarray[Any, Any]:
            mx.eval(a)
            return np.asarray(a.astype(mx.float32))

        # 1) Valid packed cu_seqlens containing an empty 0-token sequence [0, 10, 10, 70]
        seq_len = 80
        cu_t = torch.tensor([0, 10, 10, 70], device="mps", dtype=torch.int32)
        cu_m = mx.array([0, 10, 10, 70], dtype=mx.int32)

        xc_t = torch.randn((1, seq_len, 16), device="mps", dtype=torch.float32) * 0.2
        wc_t = torch.randn((16, 4), device="mps", dtype=torch.float32) * 0.2
        initc_t = torch.randn((3, 16, 3), device="mps", dtype=torch.float32) * 0.2
        dfinc_t = torch.randn((3, 16, 3), device="mps", dtype=torch.float32) * 0.2

        ir_t = initc_t.clone().requires_grad_(True)
        ig_t = initc_t.clone().requires_grad_(True)
        yr_c, fr_c = ref_causal_conv1d(
            xc_t, wc_t, initial_state=ir_t, cu_seqlens=cu_t, return_final_state=True
        )
        yg_c, fg_c = metal_ssm.ops.causal_conv1d(
            xc_t, wc_t, initial_state=ig_t, cu_seqlens=cu_t, return_final_state=True
        )
        (yr_c.sum() + (fr_c * dfinc_t).sum()).backward()
        (yg_c.sum() + (fg_c * dfinc_t).sum()).backward()
        np.testing.assert_allclose(_torch_np(fg_c), _torch_np(fr_c), atol=1e-5, rtol=1e-5)
        assert ir_t.grad is not None and ig_t.grad is not None
        np.testing.assert_allclose(_torch_np(ig_t.grad), _torch_np(ir_t.grad), atol=1e-5, rtol=1e-5)

        xc_m, wc_m, initc_m, dfinc_m = [
            mx.array(_torch_np(t)) for t in (xc_t, wc_t, initc_t, dfinc_t)
        ]
        _, frm_c = ref_causal_conv1d(
            xc_m, wc_m, initial_state=initc_m, cu_seqlens=cu_m, return_final_state=True
        )
        _, fgm_c = metal_ssm.ops.causal_conv1d(
            xc_m, wc_m, initial_state=initc_m, cu_seqlens=cu_m, return_final_state=True
        )
        grm_c = mx.grad(
            lambda s: mx.sum(
                ref_causal_conv1d(
                    xc_m, wc_m, initial_state=s, cu_seqlens=cu_m, return_final_state=True
                )[1]
                * dfinc_m
            )
        )(initc_m)
        ggm_c = mx.grad(
            lambda s: mx.sum(
                metal_ssm.ops.causal_conv1d(
                    xc_m, wc_m, initial_state=s, cu_seqlens=cu_m, return_final_state=True
                )[1]
                * dfinc_m
            )
        )(initc_m)
        mx.eval(frm_c, fgm_c, grm_c, ggm_c)
        np.testing.assert_allclose(_mx_np(fgm_c), _mx_np(frm_c), atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(_mx_np(ggm_c), _mx_np(grm_c), atol=1e-5, rtol=1e-5)

        # Mamba2 & DeltaNet empty cu_seqlens fwd+bwd state pass-through (Torch & MLX)
        xm_t = torch.randn((1, seq_len, 4, 16), device="mps", dtype=torch.float32) * 0.2
        dtm_t = torch.randn((1, seq_len, 4), device="mps", dtype=torch.float32) * 0.1 - 2.0
        am_t = -torch.exp(torch.randn((4,), device="mps", dtype=torch.float32) * 0.2)
        bm_t = torch.randn((1, seq_len, 2, 16), device="mps", dtype=torch.float32) * 0.2
        cm_t = torch.randn((1, seq_len, 2, 16), device="mps", dtype=torch.float32) * 0.2
        h0_t = torch.randn((3, 4, 16, 16), device="mps", dtype=torch.float32) * 0.2
        dhf_t = torch.randn((3, 4, 16, 16), device="mps", dtype=torch.float32) * 0.2
        h0r = h0_t.clone().requires_grad_(True)
        h0g = h0_t.clone().requires_grad_(True)
        _, hfr_t = ref_mamba2_ssd(
            xm_t,
            dtm_t,
            am_t,
            bm_t,
            cm_t,
            initial_state=h0r,
            cu_seqlens=cu_t,
            return_final_state=True,
        )
        _, hfg_t = metal_ssm.ops.mamba2_ssd(
            xm_t,
            dtm_t,
            am_t,
            bm_t,
            cm_t,
            initial_state=h0g,
            cu_seqlens=cu_t,
            return_final_state=True,
        )
        (hfr_t * dhf_t).sum().backward()
        (hfg_t * dhf_t).sum().backward()
        np.testing.assert_allclose(_torch_np(hfg_t), _torch_np(hfr_t), atol=1e-4, rtol=1e-4)
        assert h0r.grad is not None and h0g.grad is not None
        np.testing.assert_allclose(_torch_np(h0g.grad), _torch_np(h0r.grad), atol=1e-4, rtol=1e-4)

        xm_m, dtm_m, am_m, bm_m, cm_m, h0_m, dhf_m = [
            mx.array(_torch_np(t)) for t in (xm_t, dtm_t, am_t, bm_t, cm_t, h0_t, dhf_t)
        ]
        _, hfr_m = ref_mamba2_ssd(
            xm_m,
            dtm_m,
            am_m,
            bm_m,
            cm_m,
            initial_state=h0_m,
            cu_seqlens=cu_m,
            return_final_state=True,
        )
        _, hfg_m = metal_ssm.ops.mamba2_ssd(
            xm_m,
            dtm_m,
            am_m,
            bm_m,
            cm_m,
            initial_state=h0_m,
            cu_seqlens=cu_m,
            return_final_state=True,
        )
        gm2_r = mx.grad(
            lambda h: mx.sum(
                ref_mamba2_ssd(
                    xm_m,
                    dtm_m,
                    am_m,
                    bm_m,
                    cm_m,
                    initial_state=h,
                    cu_seqlens=cu_m,
                    return_final_state=True,
                )[1]
                * dhf_m
            )
        )(h0_m)
        gm2_g = mx.grad(
            lambda h: mx.sum(
                metal_ssm.ops.mamba2_ssd(
                    xm_m,
                    dtm_m,
                    am_m,
                    bm_m,
                    cm_m,
                    initial_state=h,
                    cu_seqlens=cu_m,
                    return_final_state=True,
                )[1]
                * dhf_m
            )
        )(h0_m)
        mx.eval(hfr_m, hfg_m, gm2_r, gm2_g)
        np.testing.assert_allclose(_mx_np(hfg_m), _mx_np(hfr_m), atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(_mx_np(gm2_g), _mx_np(gm2_r), atol=1e-4, rtol=1e-4)

        qd_t = torch.randn((1, seq_len, 2, 16), device="mps", dtype=torch.float32) * 0.2
        kd_t = torch.randn((1, seq_len, 2, 16), device="mps", dtype=torch.float32) * 0.2
        vd_t = torch.randn((1, seq_len, 4, 16), device="mps", dtype=torch.float32) * 0.2
        gd_t = -torch.randn((1, seq_len, 4), device="mps", dtype=torch.float32).abs() * 0.1
        bd_t = torch.sigmoid(torch.randn((1, seq_len, 4), device="mps", dtype=torch.float32))
        s0r = h0_t.clone().requires_grad_(True)
        s0g = h0_t.clone().requires_grad_(True)
        _, sfr_t = ref_gated_deltanet(
            qd_t,
            kd_t,
            vd_t,
            gd_t,
            bd_t,
            initial_state=s0r,
            cu_seqlens=cu_t,
            return_final_state=True,
        )
        _, sfg_t = metal_ssm.ops.gated_deltanet(
            qd_t,
            kd_t,
            vd_t,
            gd_t,
            bd_t,
            initial_state=s0g,
            cu_seqlens=cu_t,
            return_final_state=True,
        )
        (sfr_t * dhf_t).sum().backward()
        (sfg_t * dhf_t).sum().backward()
        np.testing.assert_allclose(_torch_np(sfg_t), _torch_np(sfr_t), atol=1e-4, rtol=1e-4)
        assert s0r.grad is not None and s0g.grad is not None
        np.testing.assert_allclose(_torch_np(s0g.grad), _torch_np(s0r.grad), atol=1e-4, rtol=1e-4)

        # 2) Unused seq_idx slots + 64-bit seq_idx > 2^32 clamping + invalid cu_seqlens + MLX int64 cu_seqlens
        seq_t64 = torch.tensor([[0, 0, (1 << 33) + 1, 2, 2]], device="mps", dtype=torch.int64)
        seq_m64 = mx.array([[0, 0, (1 << 33) + 1, 2, 2]], dtype=mx.int64)
        init4_t = torch.randn((4, 16, 3), device="mps", dtype=torch.float32)
        dfin4_t = torch.randn((4, 16, 3), device="mps", dtype=torch.float32)
        i4r = init4_t.clone().requires_grad_(True)
        i4g = init4_t.clone().requires_grad_(True)
        ys_r, fs_r = ref_causal_conv1d(
            xc_t[:, :5], wc_t, initial_state=i4r, seq_idx=seq_t64, return_final_state=True
        )
        ys_g, fs_g = metal_ssm.ops.causal_conv1d(
            xc_t[:, :5], wc_t, initial_state=i4g, seq_idx=seq_t64, return_final_state=True
        )
        (ys_r.sum() + (fs_r * dfin4_t).sum()).backward()
        (ys_g.sum() + (fs_g * dfin4_t).sum()).backward()
        np.testing.assert_allclose(_torch_np(ys_g), _torch_np(ys_r), atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(_torch_np(fs_g), _torch_np(fs_r), atol=1e-5, rtol=1e-5)
        assert i4r.grad is not None and i4g.grad is not None
        np.testing.assert_allclose(_torch_np(i4g.grad), _torch_np(i4r.grad), atol=1e-5, rtol=1e-5)

        init4_m = mx.array(_torch_np(init4_t))
        ys_mr, fs_mr = ref_causal_conv1d(
            xc_m[:, :5], wc_m, initial_state=init4_m, seq_idx=seq_m64, return_final_state=True
        )
        ys_mg, fs_mg = metal_ssm.ops.causal_conv1d(
            xc_m[:, :5], wc_m, initial_state=init4_m, seq_idx=seq_m64, return_final_state=True
        )
        mx.eval(ys_mr, fs_mr, ys_mg, fs_mg)
        np.testing.assert_allclose(_mx_np(ys_mg), _mx_np(ys_mr), atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(_mx_np(fs_mg), _mx_np(fs_mr), atol=1e-5, rtol=1e-5)

        with metal_ssm.override_config(check_faults=False):
            cu_bad_t = torch.tensor([0, 60, 20], device="mps", dtype=torch.int32)
            _, fbad_g = metal_ssm.ops.causal_conv1d(
                xc_t, wc_t, initial_state=initc_t[:2], cu_seqlens=cu_bad_t, return_final_state=True
            )
            assert float(fbad_g.abs().max().item()) == 0.0

            cu_oob_m64 = mx.array([0, (1 << 32) + 32], dtype=mx.int64)
            y_oob_m = metal_ssm.ops.mamba2_ssd(
                xm_m[:, :64], dtm_m[:, :64], am_m, bm_m[:, :64], cm_m[:, :64], cu_seqlens=cu_oob_m64
            )
            mx.eval(y_oob_m)
            assert float(mx.max(mx.abs(y_oob_m)).item()) == 0.0
