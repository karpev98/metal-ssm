"""``metal_ssm.models.rwkv7``: the PyTorch port of ``fla``'s RWKV-7 model (small random configs).

The forward is checked against an independent per-token implementation of the official
RWKV-7 (x070) recurrence; decoding, packed sequences, padding, gradients and ``generate``
against the model itself; loading through the ``fla-hub`` remote code against the shims.
"""

from __future__ import annotations

import collections
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

import metal_ssm
from metal_ssm.config import override_config
from metal_ssm.shims import install_import_shims, uninstall_import_shims, unpatch_hf_models

pytestmark = pytest.mark.requires_torch_mps

transformers = pytest.importorskip("transformers")
torch = pytest.importorskip("torch")
F = torch.nn.functional

from metal_ssm.models.rwkv7 import RWKV7Config, RWKV7ForCausalLM

_VOCAB = 512


def _config(**kw: Any) -> Any:
    base: dict[str, Any] = {
        "hidden_size": 256,
        "num_hidden_layers": 3,
        "head_dim": 64,
        "vocab_size": _VOCAB,
        "decay_low_rank_dim": 32,
        "gate_low_rank_dim": 64,
        "a_low_rank_dim": 32,
        "v_low_rank_dim": 16,
        "intermediate_size": 512,
        "fuse_norm": False,
        "bos_token_id": 0,
        "eos_token_id": 0,
    }
    base.update(kw)
    return RWKV7Config(**base)


def _model(seed: int = 0, **kw: Any) -> Any:
    """A model with every parameter perturbed (the RWKV-7 init zeroes several of them)."""
    torch.manual_seed(seed)
    model = RWKV7ForCausalLM(_config(**kw))
    with torch.no_grad():
        for name, p in model.named_parameters():
            scale = 0.5 if name.endswith(("x_r", "x_w", "x_k", "x_v", "x_a", "x_g")) else 0.1
            p.add_(torch.randn_like(p) * scale)
    return model


@pytest.fixture(autouse=True)
def _restore() -> Iterator[None]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield
    unpatch_hf_models()
    uninstall_import_shims()


def _ops() -> set[str]:
    counts: collections.Counter[str] = collections.Counter()
    for key, n in metal_ssm.get_dispatch_telemetry().items():
        counts[key[0]] += n
    return set(counts)


def _rel(a: Any, b: Any) -> float:
    a, b = a.detach().cpu().double(), b.detach().cpu().double()
    return float((a - b).abs().max() / b.abs().max())


# --------------------------------------------------------------------------------------
# Independent per-token reference, following the official RWKV-7 recurrent formulation
# (BlinkDL RWKV-LM ``RWKV_x070``): state (H, V, K), decay ``exp(-exp(w))`` with
# ``w = -softplus(-w_lora) - 0.5``, float64 on the CPU.
# --------------------------------------------------------------------------------------


def _lora(sd: dict[str, Any], pre: str, x: Any, act: Any = None) -> Any:
    h = x @ sd[pre + "lora.0.weight"].T
    if act is not None:
        h = act(h)
    h = h @ sd[pre + "lora.2.weight"].T
    bias = sd.get(pre + "lora.2.bias")
    return h if bias is None else h + bias


def _official_forward(model: Any, ids: Any) -> Any:
    cfg = model.config
    sd = {k: v.detach().cpu().double() for k, v in model.state_dict().items()}
    n_layer, dim = cfg.num_hidden_layers, cfg.hidden_size
    hd = cfg.head_dim
    nh = dim // hd
    eps = cfg.norm_eps

    def ln(x: Any, pre: str) -> Any:
        return F.layer_norm(x, (dim,), sd[pre + ".weight"], sd[pre + ".bias"], eps)

    batch, seq_len = ids.shape
    logits = torch.zeros(batch, seq_len, cfg.vocab_size, dtype=torch.float64)
    for bi in range(batch):
        att_prev = [torch.zeros(dim, dtype=torch.float64) for _ in range(n_layer)]
        ffn_prev = [torch.zeros(dim, dtype=torch.float64) for _ in range(n_layer)]
        state = [torch.zeros(nh, hd, hd, dtype=torch.float64) for _ in range(n_layer)]
        for t in range(seq_len):
            x = sd["model.embeddings.weight"][ids[bi, t]]
            v_first = None
            for i in range(n_layer):
                p = f"model.layers.{i}."
                if i == 0:
                    x = ln(x, p + "pre_norm")
                # time mixing
                xa_in = ln(x, p + "attn_norm")
                xx = att_prev[i] - xa_in
                att_prev[i] = xa_in
                mix = {n: xa_in + xx * sd[p + f"attn.x_{n}"].view(-1) for n in "rwkvag"}
                r = sd[p + "attn.r_proj.weight"] @ mix["r"]
                w = -F.softplus(-_lora(sd, p + "attn.w_lora.", mix["w"], torch.tanh)) - 0.5
                k = sd[p + "attn.k_proj.weight"] @ mix["k"]
                v = sd[p + "attn.v_proj.weight"] @ mix["v"]
                if i == 0:
                    v_first = v
                else:
                    assert v_first is not None
                    gate = torch.sigmoid(_lora(sd, p + "attn.v_lora.", mix["v"]))
                    v = v + (v_first - v) * gate
                a = torch.sigmoid(_lora(sd, p + "attn.a_lora.", mix["a"]))
                g = _lora(sd, p + "attn.g_lora.", mix["g"], torch.sigmoid)
                kk = k * sd[p + "attn.k_k"]
                kk = F.normalize(kk.view(nh, hd), dim=-1, p=2.0).view(dim)
                k = k * (1 + (a - 1) * sd[p + "attn.k_a"])
                decay = torch.exp(-torch.exp(w))

                s = state[i]
                vk = v.view(nh, hd, 1) @ k.view(nh, 1, hd)
                ab = (-kk).view(nh, hd, 1) @ (kk * a).view(nh, 1, hd)
                s = s * decay.view(nh, 1, hd) + s @ ab + vk
                state[i] = s
                out = (s @ r.view(nh, hd, 1)).view(nh, hd)
                out = F.group_norm(
                    out.view(1, dim), nh, sd[p + "attn.g_norm.weight"],
                    sd[p + "attn.g_norm.bias"], eps * hd,
                ).view(dim)  # fmt: skip
                rk = (r.view(nh, hd) * k.view(nh, hd) * sd[p + "attn.r_k"]).sum(-1, keepdim=True)
                out = out + (rk * v.view(nh, hd)).view(dim)
                x = x + sd[p + "attn.o_proj.weight"] @ (out * g)
                # channel mixing
                xf = ln(x, p + "ffn_norm")
                kf = xf + (ffn_prev[i] - xf) * sd[p + "ffn.x_k"]
                ffn_prev[i] = xf
                kf = torch.relu(sd[p + "ffn.key.weight"] @ kf) ** 2
                x = x + sd[p + "ffn.value.weight"] @ kf
            logits[bi, t] = sd["lm_head.weight"] @ ln(x, "model.norm")
    return logits


@pytest.mark.parametrize("device", ["mps", "cpu"])
def test_forward_matches_official_recurrence(device: str) -> None:
    model = _model().to(device).eval()
    ids = torch.randint(0, _VOCAB, (2, 24))
    with override_config(profile_dispatch=True), torch.no_grad():
        metal_ssm.reset_dispatch_telemetry()
        got = model(ids.to(device)).logits
        if device == "mps":
            assert "rwkv7" in _ops(), metal_ssm.get_dispatch_telemetry()
    want = _official_forward(model, ids)
    assert _rel(got.cpu(), want) < 1e-4


def test_decode_matches_prefill() -> None:
    model = _model().to("mps").eval()
    ids = torch.randint(0, _VOCAB, (2, 90), device="mps")
    with torch.no_grad():
        full = model(ids).logits
        # prefill in two chunks, then four single-token steps
        out = model(ids[:, :50], use_cache=True)
        logits = [out.logits]
        out = model(ids[:, 50:86], past_key_values=out.past_key_values, use_cache=True)
        logits.append(out.logits)
        cache = out.past_key_values
        for t in range(86, 90):
            out = model(ids[:, t : t + 1], past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            logits.append(out.logits)
    assert cache.get_seq_length() == 90
    state = cache[1]
    assert state["recurrent_state"].shape == (2, 4, 64, 64)
    assert state["recurrent_state"].dtype == torch.float32
    assert state["conv_state"].shape == state["ffn_state"].shape == (2, 256)
    assert _rel(torch.cat(logits, 1), full) < 1e-4


def _decode(model: Any, ids: Any, mask: Any, prefill: int) -> tuple[Any, Any, set[str]]:
    """Prefill, then single-token steps; the logits, cache and ops of the steps."""
    with override_config(profile_dispatch=True), torch.no_grad():
        out = model(ids[:, :prefill], attention_mask=mask[:, :prefill], use_cache=True)
        cache = out.past_key_values
        metal_ssm.reset_dispatch_telemetry()
        logits = []
        for t in range(prefill, ids.shape[1]):
            out = model(
                ids[:, t : t + 1],
                attention_mask=mask[:, : t + 1],
                past_key_values=cache,
                use_cache=True,
            )
            cache = out.past_key_values
            logits.append(out.logits.float())
        return torch.cat(logits, 1), cache, _ops()


@pytest.mark.parametrize("dtype", ["fp32", "bf16"])
def test_single_token_steps_run_the_fused_block_step(dtype: str) -> None:
    """Cached decoding runs ``rwkv7_block_step`` and matches the separate ops, with masked
    tokens in the steps and in the prefill."""
    model = _model().to("mps").eval()
    ids = torch.randint(0, _VOCAB, (3, 40), device="mps")
    mask = torch.ones_like(ids)
    mask[1, 35:37] = 0
    mask[2, :5] = 0
    with override_config(disabled_ops=("rwkv7_block_step",)):
        want, want_cache, ops_separate = _decode(model, ids, mask, 34)
    assert "rwkv7" in ops_separate and "rwkv7_block_step" not in ops_separate

    if dtype == "bf16":
        model = model.to(torch.bfloat16)
    got, cache, ops_fused = _decode(model, ids, mask, 34)
    assert ops_fused == {"rwkv7_block_step"}, metal_ssm.get_dispatch_telemetry()
    tol = 1e-4 if dtype == "fp32" else 5e-2
    assert _rel(got, want) < tol
    for layer in range(len(cache)):
        state = cache[layer]["recurrent_state"]
        assert state.dtype == torch.float32
        assert _rel(state, want_cache[layer]["recurrent_state"]) < tol
        assert _rel(cache[layer]["conv_state"], want_cache[layer]["conv_state"]) < tol


def test_single_token_first_call_runs_the_fused_block_step() -> None:
    """Without a cache the step starts from a zero state."""
    model = _model().to("mps").eval()
    ids = torch.randint(0, _VOCAB, (2, 1), device="mps")
    with override_config(profile_dispatch=True), torch.no_grad():
        metal_ssm.reset_dispatch_telemetry()
        got = model(ids).logits
        assert _ops() == {"rwkv7_block_step"}
        cached = model(ids, use_cache=True)
    with override_config(disabled_ops=("rwkv7_block_step",)), torch.no_grad():
        want = model(ids, use_cache=True)
    assert _rel(got, want.logits) < 1e-4
    assert _rel(cached.logits, want.logits) < 1e-4
    for layer in range(3):
        assert (
            _rel(
                cached.past_key_values[layer]["recurrent_state"],
                want.past_key_values[layer]["recurrent_state"],
            )
            < 1e-4
        )


def test_single_token_steps_keep_the_separate_ops_when_needed() -> None:
    """Gradients, the CPU and head sizes without a kernel don't take the fused step."""
    model = _model().to("mps").train()
    ids = torch.randint(0, _VOCAB, (1, 17), device="mps")
    first = model(ids[:, :16], use_cache=True)
    with override_config(profile_dispatch=True):
        metal_ssm.reset_dispatch_telemetry()
        out = model(ids[:, 16:], past_key_values=first.past_key_values, use_cache=True)
        assert _ops() == {"rwkv7"}
    out.logits.float().square().mean().backward()
    emb = model.model.embeddings.weight.grad
    assert emb is not None and float(emb[ids[0, :16]].abs().sum()) > 0

    # frozen parameters need no graph, with or without ``no_grad``
    model.zero_grad()
    model.requires_grad_(False)
    with override_config(profile_dispatch=True):
        metal_ssm.reset_dispatch_telemetry()
        frozen = model(ids[:, 16:], past_key_values=None, use_cache=True)
        assert _ops() == {"rwkv7_block_step"}
    assert not frozen.logits.requires_grad

    small = _model(hidden_size=64, head_dim=16).to("mps").eval()
    with override_config(profile_dispatch=True), torch.no_grad():
        full = small(ids).logits
        metal_ssm.reset_dispatch_telemetry()
        out = small(ids[:, :16], use_cache=True)
        step = small(ids[:, 16:], past_key_values=out.past_key_values, use_cache=True)
        assert "rwkv7_block_step" not in _ops()
    assert _rel(step.logits, full[:, 16:]) < 1e-4

    cpu = _model().eval()
    with override_config(profile_dispatch=True), torch.no_grad():
        metal_ssm.reset_dispatch_telemetry()
        cpu(ids[:, :1].cpu())
        assert "rwkv7_block_step" not in _ops()


def test_packed_sequences_match_separate() -> None:
    model = _model().to("mps").eval()
    lens = [17, 40, 1, 30]
    seqs = [torch.randint(0, _VOCAB, (1, n), device="mps") for n in lens]
    cu = torch.tensor([0, *torch.tensor(lens).cumsum(0).tolist()], device="mps")
    with torch.no_grad():
        packed = model(torch.cat(seqs, 1), cu_seqlens=cu).logits
        separate = torch.cat([model(s).logits for s in seqs], 1)
    assert _rel(packed, separate) < 1e-4


def test_left_padding_is_exact() -> None:
    model = _model().to("mps").eval()
    ids = torch.randint(1, _VOCAB, (1, 30), device="mps")
    padded = torch.cat([torch.zeros(1, 7, dtype=ids.dtype, device="mps"), ids], 1)
    batch = torch.cat([padded, torch.randint(1, _VOCAB, (1, 37), device="mps")])
    mask = torch.ones_like(batch)
    mask[0, :7] = 0
    gen = {"max_new_tokens": 6, "do_sample": False, "pad_token_id": 0}
    with torch.no_grad():
        alone = model(ids).logits
        both = model(batch, attention_mask=mask).logits
        g_alone = model.generate(ids, **gen)
        g_both = model.generate(batch, attention_mask=mask, **gen)
    assert _rel(both[0, 7:], alone[0]) < 1e-4
    assert torch.equal(g_both[0, 7:], g_alone[0])


def test_generate_matches_greedy_loop_and_cpu() -> None:
    model = _model().to("mps").eval()
    ids = torch.randint(0, _VOCAB, (2, 20), device="mps")
    with override_config(profile_dispatch=True), torch.no_grad():
        metal_ssm.reset_dispatch_telemetry()
        out = model.generate(
            ids,
            max_new_tokens=8,
            do_sample=False,
            pad_token_id=0,
            return_dict_in_generate=True,
            output_logits=True,
        )
        assert "rwkv7" in _ops()
        seq = ids
        for _ in range(8):  # no cache: full forward per step
            nxt = model(seq).logits[:, -1].argmax(-1, keepdim=True)
            seq = torch.cat([seq, nxt], 1)
        on_cpu = model.to("cpu").generate(ids.cpu(), max_new_tokens=8, do_sample=False)
    assert torch.equal(out.sequences, seq)
    assert torch.equal(out.sequences.cpu(), on_cpu)
    assert len(out.logits) == 8


def test_cache_argument_of_transformers_5() -> None:
    """``cache`` is ``past_key_values`` under its new name, not an ignored argument."""
    model = _model().to("mps").eval()
    ids = torch.randint(0, _VOCAB, (2, 20), device="mps")
    with torch.no_grad():
        for m, field in ((model, "logits"), (model.model, "last_hidden_state")):
            got = []
            for name in ("past_key_values", "cache"):
                state = m(ids[:, :-1], use_cache=True).past_key_values
                got.append(m(ids[:, -1:], use_cache=True, **{name: state})[field])
            assert torch.equal(got[0], got[1])


def test_training_gradients_match_reference_ops() -> None:
    model = _model().to("mps").train()
    ids = torch.randint(0, _VOCAB, (2, 96), device="mps")
    grads = []
    for disabled in ((), ("rwkv7",)):  # Metal, then the fp32 reference recurrence
        model.zero_grad()
        with override_config(disabled_ops=disabled):
            loss = model(ids, labels=ids).loss
            loss.backward()
        grads.append({n: p.grad.clone() for n, p in model.named_parameters()})
    metal, ref = grads
    assert all(g is not None for g in ref.values())
    for n, g in ref.items():
        scale = float(g.abs().max())
        assert scale > 0, n
        assert float((metal[n] - g).abs().max()) <= 1e-4 * scale, n
    # the CPU model (reference recurrence) agrees too
    cpu = _model().train()
    cpu(ids.cpu(), labels=ids.cpu()).loss.backward()
    for n, p in cpu.named_parameters():
        scale = float(ref[n].abs().max())
        assert float((p.grad - ref[n].cpu()).abs().max()) <= 1e-4 * scale, n


def test_gradients_through_cached_state() -> None:
    """A second chunk's loss reaches the first chunk's parameters through the state."""
    model = _model().to("mps").train()
    ids = torch.randint(0, _VOCAB, (1, 64), device="mps")
    first = model(ids[:, :32], use_cache=True)
    second = model(ids[:, 32:], past_key_values=first.past_key_values, use_cache=True)
    second.logits.float().square().mean().backward()
    emb = model.model.embeddings.weight.grad
    assert emb is not None and float(emb[ids[0, :32]].abs().sum()) > 0


def test_loss_matches_cross_entropy() -> None:
    model = _model(use_l2warp=False).to("mps").eval()
    ids = torch.randint(0, _VOCAB, (2, 33), device="mps")
    labels = ids.clone()
    labels[0, 5] = -100
    with torch.no_grad():
        out = model(ids, labels=labels)
    want = F.cross_entropy(
        out.logits[:, :-1].reshape(-1, _VOCAB), labels[:, 1:].reshape(-1), ignore_index=-100
    )
    assert abs(float(out.loss) - float(want)) < 1e-5


def test_parameter_names_match_fla_hub_checkpoint() -> None:
    """Names and shapes of ``fla-hub/rwkv7-0.1B-g1`` (from its safetensors header)."""
    cfg = _config(
        hidden_size=768, num_hidden_layers=2, num_heads=32, head_dim=64, vocab_size=65536,
        decay_low_rank_dim=64, gate_low_rank_dim=128, a_low_rank_dim=64, v_low_rank_dim=32,
        intermediate_size=3072,
    )  # fmt: skip
    with torch.device("meta"):
        model = RWKV7ForCausalLM(cfg)
    got = {n: tuple(p.shape) for n, p in model.state_dict().items()}
    d, lay = 768, "model.layers.{}."
    want = {"lm_head.weight": (65536, d), "model.embeddings.weight": (65536, d)}
    want |= {"model.norm.weight": (d,), "model.norm.bias": (d,)}
    for i in range(2):
        p = lay.format(i)
        want |= {p + f"attn.x_{c}": (1, 1, d) for c in "rwkvag"}
        want |= {p + n: (d,) for n in ("attn.k_a", "attn.k_k")}
        want |= {p + f"attn.{c}_proj.weight": (d, d) for c in "rkvo"}
        want[p + "attn.r_k"] = (12, 64)
        for lora, rank in (("w", 64), ("a", 64), ("g", 128)) + ((("v", 32),) if i else ()):
            want[p + f"attn.{lora}_lora.lora.0.weight"] = (rank, d)
            want[p + f"attn.{lora}_lora.lora.2.weight"] = (d, rank)
            if lora != "g":
                want[p + f"attn.{lora}_lora.lora.2.bias"] = (d,)
        norms = ["attn.g_norm", "attn_norm", "ffn_norm"] + (["pre_norm"] if i == 0 else [])
        for norm in norms:
            want[p + norm + ".weight"] = want[p + norm + ".bias"] = (d,)
        want |= {p + "ffn.key.weight": (3072, d), p + "ffn.value.weight": (d, 3072)}
        want[p + "ffn.x_k"] = (d,)
    assert got == want


# The 157-byte ``modeling_rwkv7.py`` of the ``fla-hub/rwkv7-*`` repos.
_FLA_HUB_MODELING = (
    "from fla.models.rwkv7 import RWKV7ForCausalLM, RWKV7Model, RWKV7Config\n"
    "RWKV7ForCausalLM = RWKV7ForCausalLM\n"
    "RWKV7Model = RWKV7Model\n"
    "RWKV7Config = RWKV7Config\n"
)
_AUTO_MAP = {
    "AutoConfig": "modeling_rwkv7.RWKV7Config",
    "AutoModel": "modeling_rwkv7.RWKV7Model",
    "AutoModelForCausalLM": "modeling_rwkv7.RWKV7ForCausalLM",
}


def test_save_and_load_through_remote_code(tmp_path: Path) -> None:
    """A checkpoint laid out like the ``fla-hub`` repos round-trips via the ``fla`` shim."""
    model = _model().eval()
    model.config.auto_map = _AUTO_MAP
    model.save_pretrained(tmp_path)
    (tmp_path / "modeling_rwkv7.py").write_text(_FLA_HUB_MODELING)
    ids = torch.randint(0, _VOCAB, (2, 40))
    with torch.no_grad():
        want = model(ids).logits

    install_import_shims()
    loaded = transformers.AutoModelForCausalLM.from_pretrained(tmp_path, trust_remote_code=True)
    assert type(loaded) is RWKV7ForCausalLM
    loaded = loaded.to("mps").eval()
    with torch.no_grad():
        got = loaded(ids.to("mps")).logits
        gen = loaded.generate(ids.to("mps"), max_new_tokens=3, do_sample=False, pad_token_id=0)
    assert _rel(got.cpu(), want) < 1e-4
    assert gen.shape == (2, 43)


@pytest.mark.parametrize("tied", [False, True])
def test_save_and_load_keeps_tied_weights(tmp_path: Path, tied: bool) -> None:
    model = _model(tie_word_embeddings=tied).eval()
    assert (model.lm_head.weight is model.model.embeddings.weight) == tied
    model.save_pretrained(tmp_path)
    loaded = RWKV7ForCausalLM.from_pretrained(tmp_path).eval()
    assert (loaded.lm_head.weight is loaded.model.embeddings.weight) == tied
    ids = torch.randint(0, _VOCAB, (2, 12))
    with torch.no_grad():
        assert torch.equal(loaded(ids).logits, model(ids).logits)


def test_patch_hf_models_provides_fla_models() -> None:
    with metal_ssm.patch_hf_models():
        from fla.models.rwkv7 import RWKV7Config as ShimConfig
        from fla.models.rwkv7 import RWKV7ForCausalLM as ShimLM

    assert ShimConfig is RWKV7Config and ShimLM is RWKV7ForCausalLM


_FLA_HUB = ("fla-hub/rwkv7-0.1B-g1", "7450ee04eb9c66baa7161b7a5c0fe09e5b2817d8")


def test_fla_hub_remote_code() -> None:
    """The real ``fla-hub`` modeling file and config (no weights), shrunk to two layers."""
    hub = pytest.importorskip("huggingface_hub")
    repo, revision = _FLA_HUB
    try:
        path = hub.snapshot_download(
            repo, revision=revision, allow_patterns=["modeling_rwkv7.py", "config.json"]
        )
    except Exception as exc:  # noqa: BLE001 - offline, rate-limited, ...
        pytest.skip(f"cannot fetch {repo}: {exc}")
    assert Path(path, "modeling_rwkv7.py").read_text() == _FLA_HUB_MODELING

    ids = torch.randint(0, _VOCAB, (2, 70), device="mps")
    with metal_ssm.patch_hf_models(), override_config(profile_dispatch=True):
        cfg = transformers.AutoConfig.from_pretrained(path, trust_remote_code=True)
        assert type(cfg) is RWKV7Config and cfg.head_dim == 64
        cfg.update({"num_hidden_layers": 2, "vocab_size": _VOCAB, "value_dim": [768, 768]})
        torch.manual_seed(0)
        model = transformers.AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
        assert type(model) is RWKV7ForCausalLM
        model = model.to("mps").eval()
        metal_ssm.reset_dispatch_telemetry()
        with torch.no_grad():
            logits = model(ids).logits
            gen = model.generate(ids, max_new_tokens=3, do_sample=False, pad_token_id=0)
        assert "rwkv7" in _ops()
    assert bool(torch.isfinite(logits).all())
    assert gen.shape == (2, 73)
