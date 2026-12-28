from __future__ import annotations

import importlib
import importlib.util
import inspect
import sys
import types
import warnings
from pathlib import Path

import pytest

import metal_ssm
from metal_ssm.cache.prefix_cache import (
    RawSafeTensor,
    dumps_safetensors,
    loads_safetensors,
)
from metal_ssm.exceptions import UnsupportedConfigurationError
from metal_ssm.shims import (
    causal_conv1d as shim_conv1d,
)
from metal_ssm.shims import (
    fla as shim_fla,
)
from metal_ssm.shims import (
    install_import_shims,
    patch_hf_models,
    uninstall_import_shims,
    unpatch_hf_models,
)
from metal_ssm.shims import (
    mamba_ssm as shim_mamba,
)


class TestShimSignaturesAndModuleInstallation:
    def test_upstream_function_signatures_match_contracts(self) -> None:
        sig_conv_fn = list(inspect.signature(shim_conv1d.causal_conv1d_fn).parameters)
        assert sig_conv_fn == [
            "x",
            "weight",
            "bias",
            "seq_idx",
            "initial_states",
            "return_final_states",
            "final_states_out",
            "activation",
        ]

        sig_conv_upd = list(inspect.signature(shim_conv1d.causal_conv1d_update).parameters)
        assert sig_conv_upd == [
            "x",
            "conv_state",
            "weight",
            "bias",
            "activation",
            "cache_seqlens",
            "conv_state_indices",
        ]

        sig_ssd = list(inspect.signature(shim_mamba.mamba_chunk_scan_combined).parameters)
        assert sig_ssd[:10] == [
            "x",
            "dt",
            "A",
            "B",
            "C",
            "chunk_size",
            "D",
            "z",
            "dt_bias",
            "initial_states",
        ]
        assert "seq_idx" in sig_ssd and "cu_seqlens" in sig_ssd
        assert "return_final_states" in sig_ssd

        sig_split = list(inspect.signature(shim_mamba.mamba_split_conv1d_scan_combined).parameters)
        assert sig_split[:7] == [
            "zxbcdt",
            "conv1d_weight",
            "conv1d_bias",
            "dt_bias",
            "A",
            "D",
            "chunk_size",
        ]
        assert "rmsnorm_weight" in sig_split and "outproj_weight" in sig_split

        sig_ssu = list(inspect.signature(shim_mamba.selective_state_update).parameters)
        assert sig_ssu == [
            "state",
            "x",
            "dt",
            "A",
            "B",
            "C",
            "D",
            "z",
            "dt_bias",
            "dt_softplus",
            "state_batch_indices",
        ]

        sig_fla_chunk = list(inspect.signature(shim_fla.chunk_gated_delta_rule).parameters)
        assert sig_fla_chunk == [
            "q",
            "k",
            "v",
            "g",
            "beta",
            "scale",
            "initial_state",
            "output_final_state",
            "use_qk_l2norm_in_kernel",
            "cu_seqlens",
            "chunk_size",
            "head_first",
        ]

        sig_fla_rec = list(inspect.signature(shim_fla.fused_recurrent_gated_delta_rule).parameters)
        assert sig_fla_rec == [
            "q",
            "k",
            "v",
            "g",
            "beta",
            "scale",
            "initial_state",
            "output_final_state",
            "use_qk_l2norm_in_kernel",
            "cu_seqlens",
            "head_first",
        ]

    def test_mamba1_selective_scan_rejects_constant_bc(self) -> None:
        import torch

        u = torch.ones((1, 4, 8))
        a = -torch.ones((4, 2))
        with pytest.raises(UnsupportedConfigurationError) as exc_info:
            shim_mamba.selective_scan_fn(u, u, a, a, a)
        assert exc_info.value.op == "selective_scan_fn"

    def test_install_and_uninstall_import_shims(self) -> None:
        try:
            installed = install_import_shims(overwrite=True)
            assert "causal_conv1d" in installed
            assert "mamba_ssm" in installed
            assert "fla" in installed

            cc = importlib.import_module("causal_conv1d")
            ssd = importlib.import_module("mamba_ssm.ops.triton.ssd_combined")
            gdr = importlib.import_module("fla.ops.gated_delta_rule")
            assert cc.causal_conv1d_fn is shim_conv1d.causal_conv1d_fn
            assert ssd.mamba_chunk_scan_combined is shim_mamba.mamba_chunk_scan_combined
            assert gdr.chunk_gated_delta_rule is shim_fla.chunk_gated_delta_rule
        finally:
            uninstall_import_shims()

    def test_old_patch_names_warn_and_still_work(self) -> None:
        from metal_ssm.shims import transformers_patch

        with pytest.warns(FutureWarning, match="patch_hf_models"):
            ctx = metal_ssm.patch_transformers()
        try:
            assert isinstance(ctx, transformers_patch.TransformersPatchContext)
            assert ctx in transformers_patch._ACTIVE_PATCHES
            with pytest.warns(FutureWarning, match="unpatch_hf_models"):
                metal_ssm.unpatch_transformers()
            assert ctx not in transformers_patch._ACTIVE_PATCHES
        finally:
            unpatch_hf_models()
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            with metal_ssm.patch_hf_models():
                pass
            metal_ssm.unpatch_hf_models()

    def test_patch_hf_models_reversible_context_on_synthetic_module(self) -> None:
        mod_name = "transformers.models.mamba2.modeling_mamba2"
        had_transformers = "transformers" in sys.modules
        had_models = "transformers.models" in sys.modules
        had_mamba2 = "transformers.models.mamba2" in sys.modules
        orig_mod = sys.modules.get(mod_name)

        fake_mod = types.ModuleType(mod_name)
        fake_mod.__dict__["is_fast_path_available"] = False
        fake_mod.__dict__["causal_conv1d_fn"] = None

        class FakeMamba2Mixer:
            def cuda_kernels_forward(self, hidden_states: object) -> str:
                _ = hidden_states
                return "mps_fast_path"

            def forward(self, hidden_states: object) -> str:
                _ = hidden_states
                return "slow_fallback_path"

        fake_mod.__dict__["Mamba2Mixer"] = FakeMamba2Mixer
        if not had_transformers:
            t_pkg = types.ModuleType("transformers")
            t_pkg.__path__ = []
            sys.modules["transformers"] = t_pkg
        if not had_models:
            m_pkg = types.ModuleType("transformers.models")
            m_pkg.__path__ = []
            sys.modules["transformers.models"] = m_pkg
        if not had_mamba2:
            m2_pkg = types.ModuleType("transformers.models.mamba2")
            m2_pkg.__path__ = []
            sys.modules["transformers.models.mamba2"] = m2_pkg
        sys.modules[mod_name] = fake_mod

        class FakeMPSTensor:
            class _Dev:
                type = "mps"

            device = _Dev()

        try:
            mixer = FakeMamba2Mixer()
            assert mixer.forward(FakeMPSTensor()) == "slow_fallback_path"

            with patch_hf_models() as ctx:
                assert ctx.active is True
                assert fake_mod.__dict__["is_fast_path_available"] is True
                assert fake_mod.__dict__["causal_conv1d_fn"] is shim_conv1d.causal_conv1d_fn
                assert mixer.forward(FakeMPSTensor()) == "mps_fast_path"

            assert ctx.active is False
            assert fake_mod.__dict__["is_fast_path_available"] is False
            assert mixer.forward(FakeMPSTensor()) == "slow_fallback_path"
        finally:
            unpatch_hf_models()
            uninstall_import_shims()
            if orig_mod is not None:
                sys.modules[mod_name] = orig_mod
            else:
                sys.modules.pop(mod_name, None)
            if not had_mamba2:
                sys.modules.pop("transformers.models.mamba2", None)
            if not had_models:
                sys.modules.pop("transformers.models", None)
            if not had_transformers:
                sys.modules.pop("transformers", None)


class TestFunctionalShimsAndEndToEndTraining:
    @pytest.mark.requires_torch_mps
    def test_torch_shims_channel_first_conv_inplace_decode_and_fla_head_first(self) -> None:
        import numpy as np
        import torch

        # 1. causal_conv1d_fn channel-first (B, D, L) + causal_conv1d_update in-place
        x_bdl = torch.randn((2, 16, 32), device="mps", dtype=torch.float32) * 0.4
        w = torch.randn((16, 4), device="mps", dtype=torch.float32) * 0.25
        b = torch.randn((16,), device="mps", dtype=torch.float32) * 0.1
        f_out = torch.empty((2, 16, 3), device="mps", dtype=torch.float32)

        y_bdl = shim_conv1d.causal_conv1d_fn(
            x_bdl, w, bias=b, final_states_out=f_out, activation="silu"
        )
        assert y_bdl.shape == (2, 16, 32)

        conv_state = torch.zeros((2, 16, 3), device="mps", dtype=torch.float32)
        for t in range(32):
            y_step = shim_conv1d.causal_conv1d_update(
                x_bdl[:, :, t], conv_state, w, bias=b, activation="silu"
            )
            if t == 31:
                np.testing.assert_allclose(
                    y_step.cpu().numpy(), y_bdl[:, :, -1].cpu().numpy(), atol=1e-4, rtol=1e-3
                )
        np.testing.assert_allclose(
            conv_state.cpu().numpy(), f_out.cpu().numpy(), atol=1e-4, rtol=1e-3
        )

        # 2. fla chunk_gated_delta_rule head_first=True DeprecationWarning & parity
        q_bthd = torch.randn((1, 64, 2, 64), device="mps", dtype=torch.float32) * 0.3
        k_bthd = torch.randn((1, 64, 2, 64), device="mps", dtype=torch.float32) * 0.3
        v_bthd = torch.randn((1, 64, 4, 64), device="mps", dtype=torch.float32) * 0.3
        g_bth = -torch.rand((1, 64, 4), device="mps", dtype=torch.float32) * 0.3
        beta_bth = torch.rand((1, 64, 4), device="mps", dtype=torch.float32) * 0.8

        out_hl, st_hl = shim_fla.chunk_gated_delta_rule(
            q_bthd, k_bthd, v_bthd, g_bth, beta_bth, output_final_state=True, head_first=False
        )
        with pytest.warns(DeprecationWarning):
            out_hf, st_hf = shim_fla.chunk_gated_delta_rule(
                q_bthd.transpose(1, 2),
                k_bthd.transpose(1, 2),
                v_bthd.transpose(1, 2),
                g_bth.transpose(1, 2),
                beta_bth.transpose(1, 2),
                output_final_state=True,
                head_first=True,
            )
        assert st_hl is not None and st_hf is not None
        np.testing.assert_allclose(
            out_hf.transpose(1, 2).cpu().numpy(), out_hl.cpu().numpy(), atol=1e-4, rtol=1e-3
        )

    @pytest.mark.requires_torch_mps
    def test_torch_5step_bf16_finetune_safetensors_reload_into_unpatched_reference(
        self, tmp_path: Path
    ) -> None:
        import torch
        from torch import nn

        class CompactHybridBlock(nn.Module):
            """Hybrid Mamba-2 SSD + Gated DeltaNet block exercising shim & ops layers."""

            def __init__(self, d_model: int = 128) -> None:
                super().__init__()
                self.nheads = 2
                self.headdim = 64
                self.d_state = 64
                # Mamba-2 branch
                self.in_proj = nn.Linear(d_model, 2 * 128 + 2 * 64 + 2, bias=False)
                self.conv_weight = nn.Parameter(torch.randn(128 + 128, 4) * 0.1)
                self.conv_bias = nn.Parameter(torch.zeros(128 + 128))
                self.dt_bias = nn.Parameter(torch.zeros(2))
                self.A = nn.Parameter(torch.full((2,), -0.5))
                self.D = nn.Parameter(torch.ones(2))
                self.norm = shim_mamba.RMSNormGated(128, group_size=64)
                self.out_proj = nn.Linear(128, d_model, bias=False)
                # Gated DeltaNet branch
                self.q_proj = nn.Linear(d_model, 128, bias=False)
                self.k_proj = nn.Linear(d_model, 128, bias=False)
                self.v_proj = nn.Linear(d_model, 128, bias=False)
                self.g_proj = nn.Linear(d_model, 2, bias=False)
                self.beta_proj = nn.Linear(d_model, 2, bias=False)
                self.dn_out = nn.Linear(128, d_model, bias=False)

            def forward(self, u: torch.Tensor) -> torch.Tensor:
                b, s, _ = u.shape
                zxbcdt = self.in_proj(u)
                y_ssd = shim_mamba.mamba_split_conv1d_scan_combined(
                    zxbcdt,
                    self.conv_weight,
                    self.conv_bias,
                    self.dt_bias,
                    -self.A.abs(),
                    self.D,
                    chunk_size=64,
                    rmsnorm_weight=self.norm.weight,
                    outproj_weight=self.out_proj.weight,
                    headdim=self.headdim,
                    ngroups=1,
                )
                h = u + y_ssd
                q = self.q_proj(h).reshape(b, s, 2, 64)
                k = self.k_proj(h).reshape(b, s, 2, 64)
                v = self.v_proj(h).reshape(b, s, 2, 64)
                g = -torch.nn.functional.softplus(self.g_proj(h))
                beta = torch.sigmoid(self.beta_proj(h))
                y_dn, _ = shim_fla.chunk_gated_delta_rule(
                    q, k, v, g, beta, use_qk_l2norm_in_kernel=True
                )
                return h + self.dn_out(y_dn.reshape(b, s, 128))

        torch.manual_seed(2026)
        model = CompactHybridBlock(d_model=128).to(device="mps", dtype=torch.bfloat16)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        inputs = torch.randn((2, 64, 128), device="mps", dtype=torch.bfloat16) * 0.3
        targets = torch.randn((2, 64, 128), device="mps", dtype=torch.bfloat16) * 0.3

        with patch_hf_models():
            losses: list[float] = []
            for _ in range(5):
                opt.zero_grad()
                logits = model(inputs)
                loss = ((logits.float() - targets.float()) ** 2).mean()
                loss.backward()
                opt.step()
                losses.append(float(loss.item()))

            assert all(torch.isfinite(torch.tensor(losses))), f"Non-finite losses: {losses}"
            assert losses[-1] < losses[0], f"Expected training loss to decrease: {losses}"

            with torch.no_grad():
                patched_logits = model(inputs).detach().float().cpu()

        # Save state_dict via safetensors (upstream safetensors.torch if installed, else wire)
        ckpt_path = tmp_path / "hybrid_finetuned.safetensors"
        if importlib.util.find_spec("safetensors") is not None:
            from safetensors.torch import load_file, save_file

            cpu_sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
            save_file(cpu_sd, str(ckpt_path))
            loaded_sd = load_file(str(ckpt_path))
        else:
            raw_map: dict[str, RawSafeTensor] = {}
            for k, v in model.state_dict().items():
                vf = v.detach().to(device="cpu", dtype=torch.float32).contiguous()
                raw_map[k] = RawSafeTensor(
                    dtype="F32",
                    shape=tuple(int(d) for d in vf.shape),
                    data=vf.numpy().tobytes(),
                )
            ckpt_path.write_bytes(dumps_safetensors(raw_map))
            parsed_tensors, _ = loads_safetensors(ckpt_path.read_bytes())
            import numpy as np

            loaded_sd = {
                k: torch.from_numpy(
                    np.frombuffer(t.data, dtype=np.float32).reshape(t.shape).copy()
                ).to(torch.bfloat16)
                for k, t in parsed_tensors.items()
            }

        assert set(loaded_sd.keys()) == set(model.state_dict().keys())

        # Reload into fresh unpatched model under METAL_SSM_DISABLE_OPS=all
        ref_model = CompactHybridBlock(d_model=128).to(device="mps", dtype=torch.bfloat16)
        ref_model.load_state_dict(
            {k: v.to(device="mps", dtype=torch.bfloat16) for k, v in loaded_sd.items()}
        )
        with (
            metal_ssm.override_config(disabled_ops=frozenset({"all"})),
            torch.no_grad(),
        ):
            ref_logits = ref_model(inputs).detach().float().cpu()

        max_abs_err = float((patched_logits - ref_logits).abs().max().item())
        assert max_abs_err <= 1e-2, (
            f"Reloadedbf16 logits diverged from unpatched reference: max_abs_err={max_abs_err}"
        )

        # Also test fp32 checkpoint reload strict max_abs_err <= 1e-3 gate
        model_f32 = ref_model.to(dtype=torch.float32)
        inputs_f32 = inputs.to(dtype=torch.float32)
        with torch.no_grad():
            logits_kern_f32 = model_f32(inputs_f32).cpu()
            with metal_ssm.override_config(disabled_ops=frozenset({"all"})):
                logits_ref_f32 = model_f32(inputs_f32).cpu()
        assert float((logits_kern_f32 - logits_ref_f32).abs().max().item()) <= 1e-3

    @pytest.mark.requires_torch_mps
    def test_huggingface_transformers_mamba2_patch_when_installed(self) -> None:
        if importlib.util.find_spec("transformers") is None:
            pytest.skip("transformers package is not installed")

        import torch
        from transformers import Mamba2Config, Mamba2Model

        cfg = Mamba2Config(
            vocab_size=128,
            hidden_size=128,
            state_size=64,
            num_hidden_layers=2,
            num_heads=4,
            head_dim=64,
            expand=2,
            n_groups=1,
            chunk_size=64,
        )
        with patch_hf_models():
            model = Mamba2Model(cfg).to(device="mps", dtype=torch.bfloat16)
            input_ids = torch.randint(0, 128, (1, 64), device="mps")
            out = model(input_ids=input_ids)
            loss = out.last_hidden_state.float().pow(2).mean()
            loss.backward()
            assert torch.isfinite(loss)

    @pytest.mark.requires_mlx
    def test_mlx_compiled_5step_finetune_and_reference_reload(self, tmp_path: Path) -> None:
        import mlx.core as mx
        import numpy as np

        rng = np.random.default_rng(5100)
        params: dict[str, mx.array] = {
            "w_conv": mx.array((rng.standard_normal((64, 4)) * 0.2).astype(np.float32)),
            "dt_bias": mx.zeros((1,), dtype=mx.float32),
            "A": mx.array([-0.5], dtype=mx.float32),
            "w_norm": mx.ones((64,), dtype=mx.float32),
        }
        x_in = mx.array((rng.standard_normal((1, 64, 64)) * 0.3).astype(np.float32))
        b_in = mx.array((rng.standard_normal((1, 64, 1, 64)) * 0.2).astype(np.float32))
        c_in = mx.array((rng.standard_normal((1, 64, 1, 64)) * 0.2).astype(np.float32))
        dt_in = mx.full((1, 64, 1), -1.0, dtype=mx.float32)
        target = mx.array((rng.standard_normal((1, 64, 64)) * 0.2).astype(np.float32))

        def forward_model(p: dict[str, mx.array]) -> mx.array:
            h_conv = metal_ssm.ops.causal_conv1d(x_in, p["w_conv"], activation="silu")
            h_4d = mx.reshape(h_conv, (1, 64, 1, 64))
            y_4d = metal_ssm.ops.mamba2_ssd(
                h_4d,
                dt_in,
                -mx.abs(p["A"]),
                b_in,
                c_in,
                dt_bias=p["dt_bias"],
                dt_softplus=True,
                chunk_size=64,
            )
            y_3d = mx.reshape(y_4d, (1, 64, 64))
            return metal_ssm.ops.rmsnorm_gated(y_3d, weight=p["w_norm"])

        def loss_fn(p: dict[str, mx.array]) -> mx.array:
            pred = forward_model(p)
            return mx.mean((pred - target) ** 2)

        step_grad = mx.compile(mx.value_and_grad(loss_fn))
        losses: list[float] = []
        lr = 5e-2
        for _ in range(5):
            loss_val, grads = step_grad(params)
            params = {k: params[k] - lr * grads[k] for k in params}
            mx.eval(loss_val, *params.values())
            losses.append(float(loss_val.item()))

        assert all(np.isfinite(losses))
        assert losses[-1] < losses[0], f"Expected MLX loss to decrease: {losses}"

        # Serialize via safetensors wire format and reload into DISABLE_OPS=all reference
        st_path = tmp_path / "mlx_hybrid.safetensors"
        raw_tensors = {
            k: RawSafeTensor(
                dtype="F32",
                shape=tuple(int(d) for d in v.shape),
                data=np.array(v, dtype=np.float32).tobytes(),
            )
            for k, v in params.items()
        }
        st_path.write_bytes(dumps_safetensors(raw_tensors))
        loaded_raw, _ = loads_safetensors(st_path.read_bytes())
        reloaded_params = {
            k: mx.array(np.frombuffer(t.data, dtype=np.float32).reshape(t.shape))
            for k, t in loaded_raw.items()
        }

        logits_kern = forward_model(reloaded_params)
        with metal_ssm.override_config(disabled_ops=frozenset({"all"})):
            logits_ref = forward_model(reloaded_params)
        mx.eval(logits_kern, logits_ref)

        max_err = float(np.max(np.abs(np.array(logits_kern) - np.array(logits_ref))))
        assert max_err <= 1e-3, f"MLX checkpoint reload max_abs_err {max_err} > 1e-3"

    def test_patch_hf_models_qwen3_next_deltanet_synthetic_routing(self) -> None:
        mod_name = "transformers.models.qwen3_next.modeling_qwen3_next"
        had_tf = "transformers" in sys.modules
        had_models = "transformers.models" in sys.modules
        had_q3 = "transformers.models.qwen3_next" in sys.modules
        orig_mod = sys.modules.get(mod_name)

        fake_mod = types.ModuleType(mod_name)

        class FakeQwen3NextGatedDeltaNet:
            chunk_gated_delta_rule = None
            fused_recurrent_gated_delta_rule = None

            def forward(self, hidden_states: object = None) -> tuple[object, object]:
                return (self.chunk_gated_delta_rule, self.fused_recurrent_gated_delta_rule)

        fake_mod.__dict__["Qwen3NextGatedDeltaNet"] = FakeQwen3NextGatedDeltaNet
        if not had_tf:
            p = types.ModuleType("transformers")
            p.__path__ = []
            sys.modules["transformers"] = p
        if not had_models:
            pm = types.ModuleType("transformers.models")
            pm.__path__ = []
            sys.modules["transformers.models"] = pm
        if not had_q3:
            pq = types.ModuleType("transformers.models.qwen3_next")
            pq.__path__ = []
            sys.modules["transformers.models.qwen3_next"] = pq
        sys.modules[mod_name] = fake_mod

        class FakeMPS:
            class _D:
                type = "mps"

            device = _D()

        class FakeCPU:
            class _D:
                type = "cpu"

            device = _D()

        try:
            layer = FakeQwen3NextGatedDeltaNet()
            with patch_hf_models():
                # MPS tensor routes to shim_fla functions (including keyword hidden_states=...)
                c_fn, r_fn = layer.forward(hidden_states=FakeMPS())
                assert c_fn is shim_fla.chunk_gated_delta_rule
                assert r_fn is shim_fla.fused_recurrent_gated_delta_rule
                # CPU tensor leaves None untouched
                c_cpu, r_cpu = layer.forward(FakeCPU())
                assert c_cpu is None and r_cpu is None
        finally:
            unpatch_hf_models()
            uninstall_import_shims()
            if orig_mod is not None:
                sys.modules[mod_name] = orig_mod
            else:
                sys.modules.pop(mod_name, None)
            if not had_q3:
                sys.modules.pop("transformers.models.qwen3_next", None)
            if not had_models:
                sys.modules.pop("transformers.models", None)
            if not had_tf:
                sys.modules.pop("transformers", None)

    @pytest.mark.requires_torch_mps
    def test_torch_all_shim_entry_points_and_options(self) -> None:
        import torch

        # 1. causal_conv1d_fn return_final_states + swish/None + 3D & circular causal_conv1d_update
        x_bdl = torch.randn((2, 8, 16), device="mps", dtype=torch.float32) * 0.3
        w = torch.randn((8, 4), device="mps", dtype=torch.float32) * 0.2
        b = torch.zeros((8,), device="mps", dtype=torch.float32)

        y_swish, st_conv = shim_conv1d.causal_conv1d_fn(
            x_bdl, w, bias=b, return_final_states=True, activation="swish"
        )
        y_none = shim_conv1d.causal_conv1d_fn(x_bdl, w, activation=None)
        assert y_swish.shape == (2, 8, 16) and st_conv.shape == (2, 8, 3)
        assert y_none.shape == (2, 8, 16)

        # 3D multi-step update + state_len == K (4 > 3) + conv_state_indices + circular cache_seqlens
        conv_state_k4 = torch.zeros((3, 8, 4), device="mps", dtype=torch.float32)
        idx = torch.tensor([0, 2], device="mps", dtype=torch.int64)
        y_multi = shim_conv1d.causal_conv1d_update(
            x_bdl[:, :, :2],
            conv_state_k4,
            w,
            bias=b,
            activation=True,
            conv_state_indices=idx,
        )
        assert y_multi.shape == (2, 8, 2)

        circ_state = torch.zeros((2, 8, 4), device="mps", dtype=torch.float32)
        cache_seqlens = torch.tensor([1, 2], device="mps", dtype=torch.int32)
        y_circ = shim_conv1d.causal_conv1d_update(
            x_bdl[:, :, 0],
            circ_state,
            w,
            activation=False,
            cache_seqlens=cache_seqlens,
        )
        assert y_circ.shape == (2, 8)

        # 2. mamba_chunk_scan_combined (return_final_states + return_varlen_states)
        x_m = torch.randn((2, 64, 2, 64), device="mps", dtype=torch.float32) * 0.3
        dt_m = torch.full((2, 64, 2), -1.0, device="mps", dtype=torch.float32)
        a_m = torch.full((2,), -0.5, device="mps", dtype=torch.float32)
        b_m = torch.randn((2, 64, 1, 64), device="mps", dtype=torch.float32) * 0.2
        c_m = torch.randn((2, 64, 1, 64), device="mps", dtype=torch.float32) * 0.2
        d_2d = torch.ones((2, 64), device="mps", dtype=torch.float32) * 0.1

        out_m, fs_m, vs_m = shim_mamba.mamba_chunk_scan_combined(
            x_m,
            dt_m,
            a_m,
            b_m,
            c_m,
            chunk_size=64,
            D=d_2d,
            dt_softplus=True,
            return_final_states=True,
            return_varlen_states=True,
        )
        assert out_m.shape == (2, 64, 2, 64) and fs_m.shape == vs_m.shape == (2, 2, 64, 64)

        # 3. mamba_split_conv1d_scan_combined with 2D D (headdim inferred) & rmsnorm_weight=None
        zxbcdt = torch.randn((2, 64, 2 * 128 + 2 * 64 + 2), device="mps", dtype=torch.float32) * 0.2
        cw_3d = torch.randn((256, 1, 4), device="mps", dtype=torch.float32) * 0.1
        cb = torch.zeros((256,), device="mps", dtype=torch.float32)
        dtb = torch.zeros((2,), device="mps", dtype=torch.float32)
        y_split, st_split = shim_mamba.mamba_split_conv1d_scan_combined(
            zxbcdt,
            cw_3d,
            cb,
            dtb,
            a_m,
            d_2d,
            chunk_size=64,
            return_final_states=True,
            rmsnorm_weight=None,
            headdim=None,
            ngroups=1,
        )
        assert y_split.shape == (2, 64, 128) and st_split.shape == (2, 2, 64, 64)

        # 4. selective_state_update with expanded Mamba2Mixer shapes & state_batch_indices
        ssm_pool = torch.zeros((4, 2, 64, 64), device="mps", dtype=torch.float32)
        batch_idx = torch.tensor([1, 3], device="mps", dtype=torch.int64)
        y_ssu = shim_mamba.selective_state_update(
            ssm_pool,
            x_m[:, 0],
            dt_m[:, 0].unsqueeze(-1).expand(2, 2, 64),
            a_m[:, None, None].expand(2, 64, 64),
            b_m[:, 0, 0],
            c_m[:, 0, 0],
            D=d_2d,
            dt_bias=dtb[:, None].expand(2, 64),
            dt_softplus=True,
            state_batch_indices=batch_idx,
        )
        assert y_ssu.shape == (2, 2, 64)

        # 5. RMSNormGated forward
        rn_mod = shim_mamba.RMSNormGated(128, group_size=64, device="mps", dtype=torch.float32)
        y_rn = rn_mod(torch.ones((2, 8, 128), device="mps"), torch.ones((2, 8, 128), device="mps"))
        assert y_rn.shape == (2, 8, 128)

        # 6. fla fused_recurrent_gated_delta_rule (L=1 step fast-path + L>1 + beta=None + head_first)
        q1 = torch.randn((1, 1, 2, 64), device="mps", dtype=torch.float32) * 0.3
        k1 = torch.randn((1, 1, 2, 64), device="mps", dtype=torch.float32) * 0.3
        v1 = torch.randn((1, 1, 4, 64), device="mps", dtype=torch.float32) * 0.3
        g1 = -torch.rand((1, 1, 4), device="mps", dtype=torch.float32) * 0.2
        s0 = torch.zeros((1, 4, 64, 64), device="mps", dtype=torch.float32)

        o_rec1, s_rec1 = shim_fla.fused_recurrent_gated_delta_rule(
            q1, k1, v1, g1, beta=None, initial_state=s0, output_final_state=True
        )
        assert o_rec1.shape == (1, 1, 4, 64) and s_rec1 is not None

        with pytest.warns(DeprecationWarning):
            o_rec_hf, _ = shim_fla.fused_recurrent_gated_delta_rule(
                torch.randn((1, 2, 16, 64), device="mps"),
                torch.randn((1, 2, 16, 64), device="mps"),
                torch.randn((1, 4, 16, 64), device="mps"),
                -torch.rand((1, 4, 16), device="mps") * 0.2,
                beta=None,
                output_final_state=False,
                head_first=True,
            )
        assert o_rec_hf.shape == (1, 4, 16, 64)

    @pytest.mark.requires_mlx
    def test_mlx_fla_shims_head_first_and_recurrent(self) -> None:
        import mlx.core as mx

        q = mx.ones((1, 2, 1, 64), dtype=mx.float32) * 0.2
        k = mx.ones((1, 2, 1, 64), dtype=mx.float32) * 0.2
        v = mx.ones((1, 4, 1, 64), dtype=mx.float32) * 0.2
        g = mx.full((1, 4, 1), -0.1, dtype=mx.float32)
        s0 = mx.zeros((1, 4, 64, 64), dtype=mx.float32)

        with pytest.warns(DeprecationWarning):
            out_step, st_step = shim_fla.fused_recurrent_gated_delta_rule(
                q, k, v, g, beta=None, initial_state=s0, output_final_state=True, head_first=True
            )
        mx.eval(out_step, st_step)
        assert out_step.shape == (1, 4, 1, 64) and st_step.shape == (1, 4, 64, 64)
