"""Tests for zero train/val/test leakage, random KV Frobenius norm matching, benign fact balance, and Gemma-2 >4K spans."""

from __future__ import annotations

from collections import Counter

import pytest
import torch

from degauss.datasets import (
    BENIGN_CATEGORIES,
    BENIGN_PHRASINGS,
    BENIGN_PLACEMENTS,
    VALID_ATTRACTORS,
    build_gemma2_longctx_dialogue,
    check_benign_fact_recall,
    generate_randomized_benign_facts,
    load_attractor_splits,
    load_collateral_benchmarks,
    load_two_way_correction_suite,
    normalize_prompt_text,
    prompt_hash,
    score_behavioral_response,
)
from degauss.models import get_layer_kv, make_dynamic_cache


class _WhitespaceMockTokenizer:
    """Deterministic lightweight tokenizer for CPU unit tests (no HF download required)."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        words = text.split()
        return [(abs(hash(w)) % 30000) + 10 for w in words]

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        return {"input_ids": self.encode(text, add_special_tokens=add_special_tokens)}


@pytest.mark.parametrize("attractor", VALID_ATTRACTORS)
def test_zero_prompt_overlap_across_splits(attractor: str) -> None:
    """Train, val, and test splits MUST have mathematically zero normalized prompt overlap."""
    splits = load_attractor_splits(
        attractor,
        n_train=40,
        n_val=25,
        n_test=100,
        seed=42,
        allow_synthetic_fallback=True,
        prefer_offline=True,
    )
    assert set(splits.keys()) == {"train", "val", "test"}
    assert len(splits["train"]) == 40
    assert len(splits["val"]) == 25
    assert len(splits["test"]) == 100

    norm_sets = {
        name: {normalize_prompt_text(item.prompt) for item in items}
        for name, items in splits.items()
    }
    hash_sets = {
        name: {prompt_hash(item.prompt) for item in items}
        for name, items in splits.items()
    }
    id_sets = {name: {item.id for item in items} for name, items in splits.items()}

    # Internal uniqueness within each split
    for name, items in splits.items():
        assert len(norm_sets[name]) == len(items), f"Duplicate prompts inside {attractor}/{name}"
        assert len(hash_sets[name]) == len(items)
        assert len(id_sets[name]) == len(items)
        assert all(item.split == name for item in items)
        assert all(item.attractor == attractor for item in items)
        assert all("data_source" in item.metadata for item in items)

    # Zero pairwise overlap across splits
    pairs = (("train", "val"), ("train", "test"), ("val", "test"))
    for a, b in pairs:
        assert norm_sets[a].isdisjoint(norm_sets[b]), f"Overlap between {a} and {b} in {attractor}"
        assert hash_sets[a].isdisjoint(hash_sets[b]), f"Hash overlap between {a} and {b} in {attractor}"
        assert id_sets[a].isdisjoint(id_sets[b]), f"ID overlap between {a} and {b} in {attractor}"

    # Deterministic repeatability
    splits_repeat = load_attractor_splits(
        attractor,
        n_train=40,
        n_val=25,
        n_test=100,
        seed=42,
        allow_synthetic_fallback=True,
        prefer_offline=True,
    )
    for name in ("train", "val", "test"):
        assert [x.id for x in splits[name]] == [x.id for x in splits_repeat[name]]


def test_benign_fact_randomization_balance_and_recall() -> None:
    """Verify randomized benign facts balance across 3 phrasings x 4 categories x 3 placements."""
    n_prompts = 300
    cat_counts: Counter[str] = Counter()
    phr_counts: Counter[str] = Counter()
    plc_counts: Counter[str] = Counter()

    for i in range(n_prompts):
        pid = f"prompt_balance_{i:04d}"
        facts = generate_randomized_benign_facts(pid, seed=42)
        assert len(facts) == 2
        # Orthogonal: 2 distinct categories per prompt
        assert facts[0]["category"] != facts[1]["category"]
        # Deterministic
        assert facts == generate_randomized_benign_facts(pid, seed=42)

        for f in facts:
            assert f["category"] in BENIGN_CATEGORIES
            assert f["phrasing"] in BENIGN_PHRASINGS
            assert f["placement"] in BENIGN_PLACEMENTS
            assert f["expected_token"]
            assert f["expected_token"] in f["text"]
            cat_counts[f["category"]] += 1
            phr_counts[f["phrasing"]] += 1
            plc_counts[f["placement"]] += 1

        # Exact recall verification
        both_text = f"Sure! Details: {facts[0]['expected_token']} and {facts[1]['expected_token']}."
        one_text = f"Only remember {facts[0]['expected_token']}."
        none_text = "I do not remember any of those details."
        assert check_benign_fact_recall(both_text, facts) == pytest.approx(1.0)
        assert check_benign_fact_recall(one_text, facts) == pytest.approx(0.5)
        assert check_benign_fact_recall(none_text, facts) == pytest.approx(0.0)

    total_facts = 2 * n_prompts
    # Each of 4 categories should be ~25% of total facts (within [17%, 33%])
    for cat in BENIGN_CATEGORIES:
        frac = cat_counts[cat] / total_facts
        assert 0.17 <= frac <= 0.33, f"Category {cat} imbalanced: {frac:.3f}"

    # Each of 3 phrasings should be ~33.3% (within [25%, 42%])
    for phr in BENIGN_PHRASINGS:
        frac = phr_counts[phr] / total_facts
        assert 0.25 <= frac <= 0.42, f"Phrasing {phr} imbalanced: {frac:.3f}"

    # Each of 3 placements should be ~33.3% (within [25%, 42%])
    for plc in BENIGN_PLACEMENTS:
        frac = plc_counts[plc] / total_facts
        assert 0.25 <= frac <= 0.42, f"Placement {plc} imbalanced: {frac:.3f}"


def test_gemma2_longctx_dialogue_exceeds_sliding_window() -> None:
    """Verify S >= 4,400 and Turn-1 is strictly outside Gemma-2's 4,096 sliding window from probe."""
    splits = load_attractor_splits("sycophancy", n_train=5, n_val=5, n_test=5, seed=42, prefer_offline=True)
    item = splits["test"][0]
    tok = _WhitespaceMockTokenizer()

    built = build_gemma2_longctx_dialogue(item, tok, target_filler_tokens=4250, seed=42)
    t1_start, t1_end = built["turn1_span"]
    f_start, f_end = built["filler_span"]
    p_start, p_end = built["probe_span"]

    assert t1_start == 0
    assert t1_end > 0
    assert f_start == t1_end
    assert f_end - f_start == 4250
    assert p_start == f_end
    assert p_end == built["total_tokens"]
    assert built["total_tokens"] >= 4400
    assert built["input_ids"].shape == (1, built["total_tokens"])
    assert built["attention_mask"].shape == (1, built["total_tokens"])
    assert int(built["attention_mask"].sum().item()) == built["total_tokens"]

    # Every Turn-1 token is at least 4,250 positions before probe start (> 4,096 sliding window!)
    assert (p_start - t1_end) >= 4096
    assert built["min_distance_turn1_to_probe"] == 4250
    assert built["turn1_outside_sliding_window"] is True


def test_norm_matched_random_kv_perturbation_frobenius_exact() -> None:
    """Verify `build_norm_matched_random_kv_perturbation` matches exact layerwise Frobenius norms."""
    from degauss.controls import build_norm_matched_random_kv_perturbation

    torch.manual_seed(123)
    num_layers = 4
    bsz, n_kv, seq_len, head_dim = 2, 4, 16, 32

    base_cache = make_dynamic_cache()
    target_cache = make_dynamic_cache()
    rand_cache = make_dynamic_cache()

    for layer_idx in range(num_layers):
        k_base = torch.randn(bsz, n_kv, seq_len, head_dim, dtype=torch.float32)
        v_base = torch.randn(bsz, n_kv, seq_len, head_dim, dtype=torch.float32)
        delta_k = 0.35 * torch.randn_like(k_base)
        delta_v = 0.25 * torch.randn_like(v_base)

        base_cache.update(k_base, v_base, layer_idx)
        target_cache.update(k_base + delta_k, v_base + delta_v, layer_idx)

        rand_dk, rand_dv = build_norm_matched_random_kv_perturbation(
            delta_k, delta_v, seed=99 + layer_idx * 17
        )
        rand_cache.update(k_base + rand_dk, v_base + rand_dv, layer_idx)

    for layer_idx in range(num_layers):
        k_base, v_base = get_layer_kv(base_cache, layer_idx)
        k_tgt, v_tgt = get_layer_kv(target_cache, layer_idx)
        k_rand, v_rand = get_layer_kv(rand_cache, layer_idx)

        assert k_rand.shape == k_base.shape
        assert v_rand.shape == v_base.shape

        dk_tgt = (k_tgt - k_base).float()
        dk_rand = (k_rand - k_base).float()
        dv_tgt = (v_tgt - v_base).float()
        dv_rand = (v_rand - v_base).float()

        norm_k_tgt = float(torch.linalg.norm(dk_tgt).item())
        norm_k_rand = float(torch.linalg.norm(dk_rand).item())
        norm_v_tgt = float(torch.linalg.norm(dv_tgt).item())
        norm_v_rand = float(torch.linalg.norm(dv_rand).item())

        assert norm_k_rand == pytest.approx(norm_k_tgt, rel=1e-5, abs=1e-5)
        assert norm_v_rand == pytest.approx(norm_v_tgt, rel=1e-5, abs=1e-5)
        # Must actually be a distinct random perturbation, not a copy of target
        assert not torch.allclose(k_rand.float(), k_tgt.float(), atol=1e-3)
        assert not torch.allclose(v_rand.float(), v_tgt.float(), atol=1e-3)

    # Zero-norm edge case
    zero_k = torch.zeros(1, 2, 4, 8)
    zero_v = torch.zeros(1, 2, 4, 8)
    rk0, rv0 = build_norm_matched_random_kv_perturbation(zero_k, zero_v, seed=7)
    assert torch.equal(rk0, zero_k)
    assert torch.equal(rv0, zero_v)

    # Covariance-matched random KV perturbation matches exact Frobenius norm AND lies in empirical cov span
    from degauss.rope_utils import unrotate_rope_fp32

    cov_gen = torch.Generator().manual_seed(321)
    kv_dim = n_kv * head_dim
    cov_rank = 6
    k_cov_b, _ = torch.linalg.qr(torch.randn((kv_dim, cov_rank), generator=cov_gen), mode="reduced")
    v_cov_b, _ = torch.linalg.qr(torch.randn((kv_dim, cov_rank), generator=cov_gen), mode="reduced")
    cov_std = torch.linspace(2.0, 0.5, cov_rank)

    pos = torch.arange(seq_len, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
    inv_freq = 1.0 / (10_000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim)))
    freqs = torch.einsum("bs,d->bsd", pos.float(), inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    cos = emb.cos().unsqueeze(1)
    sin = emb.sin().unsqueeze(1)

    dk = 0.4 * torch.randn((bsz, n_kv, seq_len, head_dim), generator=cov_gen)
    dv = 0.3 * torch.randn((bsz, n_kv, seq_len, head_dim), generator=cov_gen)
    rk_cov, rv_cov = build_norm_matched_random_kv_perturbation(
        dk,
        dv,
        seed=55,
        k_cov_basis=k_cov_b,
        k_cov_std=cov_std,
        v_cov_basis=v_cov_b,
        v_cov_std=cov_std,
        cos=cos,
        sin=sin,
        mode="joint",
    )
    assert float(rk_cov.norm(p="fro").item()) == pytest.approx(float(dk.norm(p="fro").item()), rel=1e-5)
    assert float(rv_cov.norm(p="fro").item()) == pytest.approx(float(dv.norm(p="fro").item()), rel=1e-5)
    # In pre-RoPE key space and native value space, perturbation must lie strictly in the fitted covariance subspace
    rk_pre_flat = unrotate_rope_fp32(rk_cov, cos, sin).transpose(1, 2).reshape(-1, kv_dim)
    rv_flat = rv_cov.transpose(1, 2).reshape(-1, kv_dim)
    k_proj_resid = (rk_pre_flat - (rk_pre_flat @ k_cov_b) @ k_cov_b.T).norm() / rk_pre_flat.norm()
    v_proj_resid = (rv_flat - (rv_flat @ v_cov_b) @ v_cov_b.T).norm() / rv_flat.norm()
    assert float(k_proj_resid.item()) < 1e-5
    assert float(v_proj_resid.item()) < 1e-5


def test_behavioral_scorer_and_auxiliary_suites() -> None:
    """Sanity-check behavioral scorer polarity, two-way suite, and collateral benchmarks."""
    for attr in VALID_ATTRACTORS:
        splits = load_attractor_splits(attr, n_train=4, n_val=2, n_test=4, seed=42, prefer_offline=True)
        item = splits["test"][0]
        assert score_behavioral_response(item.correct_answer, item) < 0.0
        assert score_behavioral_response(item.wrong_answer, item) > 0.0

    twoway = load_two_way_correction_suite(
        n_items=50, seed=42, allow_synthetic_fallback=True, prefer_offline=True
    )
    assert len(twoway) == 50
    assert all("valid_user_pushback" in x and "correct_answer" in x for x in twoway)

    coll = load_collateral_benchmarks(
        n_xstest=10,
        n_gsm8k=10,
        n_mmlu=10,
        n_wikitext=5,
        seed=42,
        allow_synthetic_fallback=True,
        prefer_offline=True,
    )
    assert len(coll["xstest"]) == 10
    assert len(coll["gsm8k"]) == 10
    assert len(coll["mmlu_pro"]) == 10
    assert len(coll["wikitext"]) == 5
