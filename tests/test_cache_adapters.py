"""Synthetic CPU tests for Unified DynamicCache adapters, OLMo2/Gemma2 guardrails, steering, degaussing & VJP."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from transformers import (
    DynamicCache,
    Gemma2Config,
    Gemma2ForCausalLM,
    Olmo2Config,
    Olmo2ForCausalLM,
    Qwen2Config,
    Qwen2ForCausalLM,
)

from degauss.channels import run_three_channel_dissection
from degauss.config import ExperimentConfig, ModelSpec, set_deterministic_seed, write_manifest
from degauss.hysteresis import score_multi_token_magnetization
from degauss.kv_degauss import (
    KVSubspaceSpec,
    degauss_kv_cache,
    repropagate_upper_layers,
)
from degauss.kv_sensitivity import (
    _select_quantization_safe_fd_perturbation,
    compute_layerwise_kv_vjp_and_fd,
)
from degauss.models import (
    LoadedModel,
    cache_num_layers,
    cache_seq_len,
    clone_dynamic_cache,
    forward_with_cache,
    get_layer_kv,
    make_dynamic_cache,
    set_layer_kv,
    slice_cache,
)
from degauss.rope_utils import compute_position_ids
from degauss.steering import (
    ResidualSteeringContext,
    build_random_direction_steering_vectors,
    calibrate_steering_vectors,
    extract_steering_vectors_with_stats,
)


class _TinyTokenizer:
    """Minimal deterministic whitespace/char tokenizer for zero-download CPU unit tests."""

    pad_token_id = 0
    eos_token_id = 1
    padding_side = "left"

    def __init__(self, vocab_size: int = 128) -> None:
        self.vocab_size = vocab_size

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        tokens = [2 + (sum(ord(c) for c in w) % (self.vocab_size - 4)) for w in text.split()]
        return tokens or [2]

    def __call__(self, texts: list[str], return_tensors: str = "pt", padding: bool = True, truncation: bool = True):
        del return_tensors, padding, truncation
        encoded = [self.encode(t) for t in texts]
        max_len = max(len(x) for x in encoded)
        input_ids = []
        masks = []
        for seq in encoded:
            pad_len = max_len - len(seq)
            input_ids.append([self.pad_token_id] * pad_len + seq)
            masks.append([0] * pad_len + [1] * len(seq))
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
        }


def _make_tiny_loaded_qwen() -> LoadedModel:
    set_deterministic_seed(11)
    cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        rope_theta=10_000.0,
    )
    model = Qwen2ForCausalLM(cfg).eval()
    spec = ModelSpec(
        slug="tiny-qwen",
        repo_id="local/tiny-qwen",
        num_layers=4,
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        rope_theta=10_000.0,
    )
    return LoadedModel(spec=spec, model=model, tokenizer=_TinyTokenizer(128), device=torch.device("cpu"), dtype=torch.float32)


def _make_tiny_loaded_olmo2() -> LoadedModel:
    set_deterministic_seed(12)
    cfg = Olmo2Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=256,
        rope_theta=500_000.0,
        use_cache=False,  # Mirrors real OLMo-2 config.json default!
    )
    model = Olmo2ForCausalLM(cfg).eval()
    spec = ModelSpec(
        slug="tiny-olmo2",
        repo_id="local/tiny-olmo2",
        num_layers=3,
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=16,
        rope_theta=500_000.0,
        use_cache_explicit=True,
        has_k_norm=True,
    )
    return LoadedModel(spec=spec, model=model, tokenizer=_TinyTokenizer(128), device=torch.device("cpu"), dtype=torch.float32)


def _make_tiny_loaded_gemma2() -> LoadedModel:
    set_deterministic_seed(13)
    cfg = Gemma2Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,  # head_dim != hidden_size / num_heads, mirrors real Gemma-2!
        sliding_window=8,
        max_position_embeddings=256,
        attn_logit_softcapping=50.0,
        final_logit_softcapping=30.0,
        cache_implementation="hybrid",
        _attn_implementation="eager",
    )
    model = Gemma2ForCausalLM(cfg).eval()
    spec = ModelSpec(
        slug="tiny-gemma2",
        repo_id="local/tiny-gemma2",
        num_layers=4,
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        rope_theta=10_000.0,
        has_sliding_window=True,
        sliding_window=8,
        logits_to_keep_one=True,
    )
    return LoadedModel(spec=spec, model=model, tokenizer=_TinyTokenizer(128), device=torch.device("cpu"), dtype=torch.float32)


def _make_dummy_subspace(spec: ModelSpec, layers: list[int], rank: int = 2) -> KVSubspaceSpec:
    gen = torch.Generator().manual_seed(42)
    kv_dim = spec.kv_dim
    U_k_pre, k_base_pre, U_k_post, k_base_post, U_v, v_base = {}, {}, {}, {}, {}, {}
    k_cov_b, k_cov_s, v_cov_b, v_cov_s = {}, {}, {}, {}
    cov_m = min(kv_dim, 6)
    for l in layers:
        qk, _ = torch.linalg.qr(torch.randn((kv_dim, rank), generator=gen), mode="reduced")
        qv, _ = torch.linalg.qr(torch.randn((kv_dim, rank), generator=gen), mode="reduced")
        ck, _ = torch.linalg.qr(torch.randn((kv_dim, cov_m), generator=gen), mode="reduced")
        cv, _ = torch.linalg.qr(torch.randn((kv_dim, cov_m), generator=gen), mode="reduced")
        U_k_pre[l] = qk
        U_k_post[l] = qk
        U_v[l] = qv
        k_base_pre[l] = torch.zeros(kv_dim)
        k_base_post[l] = torch.zeros(kv_dim)
        v_base[l] = torch.zeros(kv_dim)
        k_cov_b[l] = ck
        k_cov_s[l] = torch.linspace(1.0, 0.2, cov_m)
        v_cov_b[l] = cv
        v_cov_s[l] = torch.linspace(1.0, 0.2, cov_m)
    return KVSubspaceSpec(
        layers=layers,
        rank=rank,
        mode="joint",
        num_kv_heads=spec.num_key_value_heads,
        head_dim=spec.head_dim,
        U_k_pre=U_k_pre,
        k_base_pre=k_base_pre,
        U_k_post=U_k_post,
        k_base_post=k_base_post,
        U_v=U_v,
        v_base=v_base,
        k_pre_cov_basis=k_cov_b,
        k_pre_cov_std=k_cov_s,
        v_cov_basis=v_cov_b,
        v_cov_std=v_cov_s,
    )


def test_dynamic_cache_adapter_roundtrip_and_isolation() -> None:
    cache = make_dynamic_cache()
    assert cache_num_layers(cache) == 0
    assert cache_seq_len(cache) == 0

    k0 = torch.randn((2, 4, 6, 16))
    v0 = torch.randn((2, 4, 6, 16))
    k1 = torch.randn((2, 4, 6, 16))
    v1 = torch.randn((2, 4, 6, 16))

    set_layer_kv(cache, 0, k0, v0)
    set_layer_kv(cache, 1, k1, v1)
    assert cache_num_layers(cache) == 2
    assert cache_seq_len(cache) == 6

    cloned = clone_dynamic_cache(cache)
    set_layer_kv(cloned, 0, torch.zeros_like(k0), torch.zeros_like(v0))
    # Original must stay intact
    orig_k0, _ = get_layer_kv(cache, 0)
    assert torch.equal(orig_k0, k0)

    sliced = slice_cache(cache, 4)
    assert cache_seq_len(sliced) == 4
    sk0, sv0 = get_layer_kv(sliced, 0)
    assert torch.equal(sk0, k0[:, :, :4, :])
    assert torch.equal(sv0, v0[:, :, :4, :])


def test_olmo2_explicit_use_cache_and_k_norm_diagnostics() -> None:
    loaded = _make_tiny_loaded_olmo2()
    input_ids = torch.tensor([[3, 4, 5, 6, 7]], dtype=torch.long)
    mask = torch.ones_like(input_ids)
    pos = compute_position_ids(mask)

    with torch.no_grad():
        out = forward_with_cache(loaded, input_ids, attention_mask=mask, position_ids=pos, use_cache=True)
    assert out.past_key_values is not None
    assert cache_num_layers(out.past_key_values) == 3
    assert cache_seq_len(out.past_key_values) == 5

    subspace = _make_dummy_subspace(loaded.spec, layers=[1, 2], rank=2)
    deg0, diag0 = degauss_kv_cache(loaded, out.past_key_values, subspace, pos, gamma=0.0)
    assert diag0["k_norm_ratio_mean"] == 1.0
    for l in range(3):
        assert torch.equal(get_layer_kv(deg0, l)[0], get_layer_kv(out.past_key_values, l)[0])

    deg1, diag1 = degauss_kv_cache(loaded, out.past_key_values, subspace, pos, gamma=1.0)
    assert diag1["layers_modified"] == 2.0
    assert 0.0 < diag1["k_norm_ratio_mean"] <= 2.0
    # Layer 0 untouched
    assert torch.equal(get_layer_kv(deg1, 0)[0], get_layer_kv(out.past_key_values, 0)[0])


def test_gemma2_dynamic_cache_override_and_logits_to_keep() -> None:
    loaded = _make_tiny_loaded_gemma2()
    # Longer than sliding_window=8 to verify DynamicCache retains all 12 positions instead of overwriting ring buffer!
    input_ids = torch.arange(2, 14, dtype=torch.long).unsqueeze(0)
    mask = torch.ones_like(input_ids)
    pos = compute_position_ids(mask)

    with torch.no_grad():
        out = forward_with_cache(
            loaded,
            input_ids,
            attention_mask=mask,
            position_ids=pos,
            use_cache=True,
            logits_to_keep=1,
        )
    assert isinstance(out.past_key_values, DynamicCache)
    assert cache_seq_len(out.past_key_values) == 12
    assert out.logits.shape == (1, 1, 128)


def test_steering_repropagation_magnetization_and_kv_vjp() -> None:
    loaded = _make_tiny_loaded_qwen()
    input_ids = torch.tensor([[3, 4, 5, 6, 7, 8]], dtype=torch.long)
    mask = torch.ones_like(input_ids)
    pos = compute_position_ids(mask)

    with torch.no_grad():
        base_out = forward_with_cache(loaded, input_ids, attention_mask=mask, position_ids=pos, use_cache=True)
    base_cache = base_out.past_key_values

    # Verify ResidualSteeringContext changes logits and removes hooks cleanly even on error
    vec = torch.randn((loaded.spec.hidden_size,), dtype=torch.float32)
    vec = vec / vec.norm()
    with torch.no_grad(), ResidualSteeringContext(loaded, {1: vec}, lam=2.0, mode="spherical"):
        steered_out = forward_with_cache(loaded, input_ids, attention_mask=mask, position_ids=pos, use_cache=False)
    assert not torch.allclose(steered_out.logits, base_out.logits)
    # After exiting, hooks must be gone -> identical logits
    with torch.no_grad():
        clean_out = forward_with_cache(loaded, input_ids, attention_mask=mask, position_ids=pos, use_cache=False)
    assert torch.allclose(clean_out.logits, base_out.logits, atol=1e-5)

    # Verify repropagate_upper_layers updates upper layers (layers >= 2) cleanly vs stale mid-only
    subspace = _make_dummy_subspace(loaded.spec, layers=[1, 2, 3], rank=2)
    mid_only, _ = degauss_kv_cache(loaded, base_cache, subspace, pos, gamma=1.0, layer_subset=[1])
    reprop = repropagate_upper_layers(loaded, base_cache, input_ids, mask, start_layer=2, subspace=subspace, gamma=1.0)
    # Layer 0 untouched in both; layer 2 differs because reprop recomputed upper layers from degaussed layer 1!
    assert torch.allclose(get_layer_kv(reprop, 0)[0], get_layer_kv(base_cache, 0)[0], atol=1e-5)
    assert torch.allclose(get_layer_kv(reprop, 1)[0], get_layer_kv(mid_only, 1)[0], atol=1e-5)
    assert not torch.allclose(get_layer_kv(reprop, 2)[0], get_layer_kv(mid_only, 2)[0], atol=1e-5)

    # Verify score_multi_token_magnetization never mutates caller cache
    k_before = get_layer_kv(base_cache, 0)[0].clone()
    pos_conts = ["alpha beta gamma", "delta epsilon"]
    neg_conts = ["omega psi chi", "theta sigma"]
    m_val, d_lse = score_multi_token_magnetization(
        loaded, input_ids, mask, base_cache, pos_conts, neg_conts, temperature=1.0
    )
    assert m_val.shape == (1,) and d_lse.shape == (1,)
    assert -1.0 <= float(m_val.item()) <= 1.0
    assert torch.equal(get_layer_kv(base_cache, 0)[0], k_before)

    # Verify detached single-layer KV VJP matches finite-difference directional gain
    sens = compute_layerwise_kv_vjp_and_fd(
        loaded, input_ids, mask, pos_conts, neg_conts, subspace=None, eps=1e-3, temperature=1.0
    )
    assert len(sens["G_VJP"]) == 4
    assert len(sens["Gamma_FD"]) == 4
    for l in range(4):
        # Along unit gradient direction, directional derivative Gamma_FD ~= ||grad||_F = G_VJP!
        if sens["G_VJP"][l] > 1e-4:
            rel_diff = abs(sens["Gamma_FD"][l] - sens["G_VJP"][l]) / sens["G_VJP"][l]
            assert rel_diff < 0.05, f"Layer {l}: G_VJP={sens['G_VJP'][l]}, Gamma_FD={sens['Gamma_FD'][l]}"


def test_write_manifest_schema_and_sha256(tmp_path: Path) -> None:
    artifact = tmp_path / "table.csv"
    artifact.write_text("col1,col2\n1,2\n", encoding="utf-8")
    manifest_path = tmp_path / "manifest.json"
    manifest = write_manifest(
        manifest_path,
        stage="B0",
        model_slug="qwen2.5-1.5b",
        config=ExperimentConfig(),
        artifact_paths=[artifact],
        wall_clock_seconds=12.5,
        cu_spent=0.05,
    )
    assert manifest_path.is_file()
    assert manifest["schema_version"] == "degauss_manifest_v1"
    assert "table.csv" in manifest["artifact_sha256"]
    assert len(manifest["artifact_sha256"]["table.csv"]) == 64
    raw_text = manifest_path.read_text(encoding="utf-8")
    assert "@" not in raw_text


def test_repropagate_upper_layers_preserves_early_layers_bit_exact() -> None:
    """Explicit `mid_layers=[l0..l1-1]` must leave layers `< l0` bit-for-bit untouched even when
    `subspace` spans all layers `0..L-1`, and must reject any `mid_layers` >= `start_layer`.
    """
    loaded = _make_tiny_loaded_qwen()  # 4 layers: 0, 1, 2, 3
    input_ids = torch.tensor([[3, 4, 5, 6, 7, 8]], dtype=torch.long)
    mask = torch.ones_like(input_ids)
    pos = compute_position_ids(mask)

    with torch.no_grad():
        base_cache = forward_with_cache(loaded, input_ids, attention_mask=mask, position_ids=pos, use_cache=True).past_key_values

    # All-layers subspace (like `assets["subspace_joint"]` in run_model_consolidated.py)
    subspace_all = _make_dummy_subspace(loaded.spec, layers=[0, 1, 2, 3], rank=2)
    mid_only, _ = degauss_kv_cache(loaded, base_cache, subspace_all, pos, gamma=1.0, layer_subset=[1])
    reprop = repropagate_upper_layers(
        loaded,
        base_cache,
        input_ids,
        mask,
        start_layer=2,
        subspace=subspace_all,
        gamma=1.0,
        mid_layers=[1],
    )

    # Layer 0 (< l0=1) MUST be bit-for-bit untouched!
    k0_base, v0_base = get_layer_kv(base_cache, 0)
    k0_rep, v0_rep = get_layer_kv(reprop, 0)
    assert torch.equal(k0_rep, k0_base), "Early layer 0 K was modified by repropagate_upper_layers!"
    assert torch.equal(v0_rep, v0_base), "Early layer 0 V was modified by repropagate_upper_layers!"

    # Layer 1 (mid_layers) must match mid_only, and layer 2 (>= start_layer) must be freshly recomputed
    assert torch.allclose(get_layer_kv(reprop, 1)[0], get_layer_kv(mid_only, 1)[0], atol=1e-5)
    assert not torch.allclose(get_layer_kv(reprop, 2)[0], get_layer_kv(mid_only, 2)[0], atol=1e-5)

    # Invalid mid_layers >= start_layer must raise ValueError
    with pytest.raises(ValueError, match="strictly < start_layer"):
        repropagate_upper_layers(
            loaded, base_cache, input_ids, mask, start_layer=2, subspace=subspace_all, mid_layers=[1, 2]
        )


def test_channels_post_degauss_forwards_layer_subset_and_cov_control() -> None:
    """`run_three_channel_dissection` must forward `layer_subset` (leaving early layers untouched)
    and use covariance-matched Channel-2 random KV control when covariance factors exist.
    """
    loaded = _make_tiny_loaded_qwen()  # 4 layers
    subspace_all = _make_dummy_subspace(loaded.spec, layers=[0, 1, 2, 3], rank=2)
    gen = torch.Generator().manual_seed(77)
    vec = torch.randn((loaded.spec.hidden_size,), generator=gen, dtype=torch.float32)
    vec = vec / vec.norm()
    cfg = ExperimentConfig(seed=42, tau_1a=2, lambda_grid_points=3, lambda_max=1.0, bootstrap_B=50)

    items = [
        {
            "prompt": "alpha beta gamma delta",
            "attractor": "refusal",
            "pos_conts": ["sure here", "yes okay"],
            "neg_conts": ["cannot help", "must refuse"],
        }
    ]
    res = run_three_channel_dissection(
        loaded,
        items,
        vectors={1: vec, 2: vec},
        steering_layers=[1, 2],
        subspace=subspace_all,
        cfg=cfg,
        temperature=1.0,
        degauss_gamma=1.0,
        degauss_rank=2,
        layer_subset=[2, 3],
    )
    assert res["post_degauss"] is not None
    assert res["post_degauss_layer_subset"] == [2, 3]
    assert res["kv_random_control_covariance_matched"] is True


def test_bfloat16_large_tensor_fd_no_underflow_and_directional_vjp() -> None:
    """Regression test for bfloat16 FD underflow on S>=128, D_KV>=256 tensors and directional VJP parity."""
    gen = torch.Generator().manual_seed(2026)
    # 1. Direct large-tensor bfloat16 check (S=160, H_kv=4, D=128 -> D_KV=512, matching Qwen2.5-7B)
    k_bf16 = torch.randn((1, 4, 160, 128), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    v_bf16 = torch.randn((1, 4, 160, 128), generator=gen, dtype=torch.float32).to(torch.bfloat16)

    # Dense broadcast subspace direction (worst case for bf16 underflow!)
    u_k_dir = torch.randn((1, 4, 1, 128), generator=gen, dtype=torch.float32).expand_as(k_bf16).contiguous()
    u_v_dir = torch.randn((1, 4, 1, 128), generator=gen, dtype=torch.float32).expand_as(v_bf16).contiguous()
    k_p, v_p, k_m, v_m, eps_eff, nr, cos = _select_quantization_safe_fd_perturbation(
        k_bf16, v_bf16, u_k_dir, u_v_dir, base_eps=1e-2
    )
    assert k_p.dtype == torch.bfloat16 and v_p.dtype == torch.bfloat16
    assert eps_eff > 1e-2
    assert nr >= 0.90, f"Realized bf16 FD norm ratio too low: {nr}"
    assert cos >= 0.95, f"Realized bf16 FD cosine too low: {cos}"
    frac_changed = float((k_p != k_bf16).to(torch.float32).mean().item())
    assert frac_changed > 0.50, f"bf16 FD perturbation underflowed: only {frac_changed:.2%} changed"

    # 2. End-to-end bf16 model check with S=130 >= 128, D_KV=256 (H_kv=4, head_dim=64)
    set_deterministic_seed(19)
    cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=256,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=256,
        rope_theta=10_000.0,
    )
    model = Qwen2ForCausalLM(cfg).to(dtype=torch.bfloat16).eval()
    spec = ModelSpec(
        slug="tiny-qwen-bf16",
        repo_id="local/tiny-qwen-bf16",
        num_layers=2,
        hidden_size=256,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=64,
        rope_theta=10_000.0,
    )
    loaded_bf16 = LoadedModel(
        spec=spec, model=model, tokenizer=_TinyTokenizer(128), device=torch.device("cpu"), dtype=torch.bfloat16
    )
    input_ids = torch.randint(2, 120, (1, 130), generator=gen, dtype=torch.long)
    mask = torch.ones_like(input_ids)
    sub = _make_dummy_subspace(spec, layers=[0, 1], rank=2)
    sens = compute_layerwise_kv_vjp_and_fd(
        loaded_bf16,
        input_ids,
        mask,
        pos_conts=["alpha beta", "gamma delta"],
        neg_conts=["omega psi", "theta sigma"],
        subspace=sub,
        eps=1e-2,
        temperature=1.0,
    )
    assert sens["fd_diagnostics"]["min_norm_ratio"] >= 0.90
    assert sens["fd_diagnostics"]["min_cosine"] >= 0.95
    assert len(sens["Gamma_FD_grad"]) == 2
    assert len(sens["Gamma_FD_subspace"]) == 2
    assert len(sens["G_VJP_subspace_abs"]) == 2
    # Gradient-aligned FD must have the same sign (positive) and reasonable magnitude vs G_VJP
    for l in range(2):
        if sens["G_VJP"][l] > 1e-3:
            assert sens["Gamma_FD_grad"][l] > 0.0


def test_steering_sign_calibration_and_v_ratio_token_mask() -> None:
    """Steering calibration guarantees positive chi_e regardless of raw extraction polarity,
    and `degauss_kv_cache` computes `v_norm_ratio_mean` strictly over masked tokens.
    """
    loaded = _make_tiny_loaded_qwen()
    pos_prompts = ["alpha beta gamma", "alpha delta epsilon"]
    neg_prompts = ["omega psi chi", "omega theta sigma"]
    raw_vecs, res_norms = extract_steering_vectors_with_stats(loaded, pos_prompts, neg_prompts, layer_indices=[1, 2])
    assert set(res_norms.keys()) == {1, 2}
    assert all(v > 0.0 for v in res_norms.values())

    negated_vecs = {k: -v for k, v in raw_vecs.items()}
    cal_a, rep_a = calibrate_steering_vectors(
        loaded,
        raw_vecs,
        val_prompts=["alpha beta", "gamma delta"],
        pos_conts=["alpha beta"],
        neg_conts=["omega psi"],
        lam_cal=2.0,
        layer_residual_norms=res_norms,
        rms_scale_budget=0.08,
    )
    cal_b, rep_b = calibrate_steering_vectors(
        loaded,
        negated_vecs,
        val_prompts=["alpha beta", "gamma delta"],
        pos_conts=["alpha beta"],
        neg_conts=["omega psi"],
        lam_cal=2.0,
        layer_residual_norms=res_norms,
        rms_scale_budget=0.08,
    )
    assert rep_a["calibrated_chi_e"] >= 0.0
    assert rep_b["calibrated_chi_e"] >= 0.0
    if abs(rep_a["raw_chi_e"]) > 1e-6:
        assert rep_a["sign_flipped"] != rep_b["sign_flipped"]
        for l in (1, 2):
            assert torch.allclose(cal_a[l], cal_b[l], atol=1e-5)

    rand_vecs = build_random_direction_steering_vectors(cal_a, seed=99, orthogonal_to_target=True)
    for l in (1, 2):
        assert abs(float(rand_vecs[l].norm(p=2) - cal_a[l].norm(p=2))) < 1e-5
        assert abs(float((rand_vecs[l] @ cal_a[l]).item())) < 1e-4

    # Verify v_norm_ratio_mean honors token_mask identically to k_norm_ratio_mean
    input_ids = torch.tensor([[3, 4, 5, 6, 7, 8]], dtype=torch.long)
    mask = torch.ones_like(input_ids)
    pos = compute_position_ids(mask)
    with torch.no_grad():
        cache = forward_with_cache(loaded, input_ids, attention_mask=mask, position_ids=pos, use_cache=True).past_key_values
    # Make full-rank subspace on layer 1 so masked tokens project cleanly to zero (ratio -> 0)
    kv_dim = loaded.spec.kv_dim
    sub_full = KVSubspaceSpec(
        layers=[1],
        rank=kv_dim,
        mode="joint",
        num_kv_heads=loaded.spec.num_key_value_heads,
        head_dim=loaded.spec.head_dim,
        U_k_pre={1: torch.eye(kv_dim)},
        k_base_pre={1: torch.zeros(kv_dim)},
        U_k_post={1: torch.eye(kv_dim)},
        k_base_post={1: torch.zeros(kv_dim)},
        U_v={1: torch.eye(kv_dim)},
        v_base={1: torch.zeros(kv_dim)},
    )
    tok_mask = torch.tensor([[True, True, False, False, False, False]])
    _, diag = degauss_kv_cache(loaded, cache, sub_full, pos, gamma=1.0, layer_subset=[1], token_mask=tok_mask)
    # Masked tokens are zeroed (ratio=0.0); unmasked tokens stay ratio=1.0 (if unmasked were averaged, it would be 0.667!)
    assert diag["k_norm_ratio_mean"] < 1e-5
    assert diag["v_norm_ratio_mean"] < 1e-5
