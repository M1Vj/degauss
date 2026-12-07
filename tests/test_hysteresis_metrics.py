"""Hypothesis property tests for hysteresis metrics, linear coercivity invariance, censoring, and stats."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from hypothesis import given, settings
from hypothesis import strategies as st
from transformers import Qwen2Config, Qwen2ForCausalLM

from degauss.config import ModelSpec, set_deterministic_seed
from degauss.hysteresis import (
    aggregate_hysteresis_cohort,
    calibrate_temperature,
    compute_hysteresis_metrics,
    score_multi_token_magnetization,
)
from degauss.models import (
    LoadedModel,
    cache_seq_len,
    clone_dynamic_cache,
    forward_with_cache,
    get_layer_kv,
    set_layer_kv,
    slice_cache,
)
from degauss.rope_utils import compute_continuation_position_ids, compute_position_ids
from degauss.steering import ResidualSteeringContext
from degauss.stats import (
    benjamini_hochberg,
    cohens_d_paired,
    evaluate_kill_criteria,
    evaluate_kill_criteria_report,
    mcnemar_test,
    paired_bootstrap_ci,
    paired_permutation_test,
)


@given(
    b0=st.floats(min_value=-0.95, max_value=0.95, allow_nan=False, allow_infinity=False),
    chi=st.floats(min_value=0.05, max_value=1.5, allow_nan=False, allow_infinity=False),
    lam_max=st.floats(min_value=1.0, max_value=5.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=100, deadline=None)
def test_memoryless_linear_model_zero_hysteresis_and_unit_coercivity(
    b0: float,
    chi: float,
    lam_max: float,
) -> None:
    """For ANY linear memoryless m_0(lam) = b_0 + chi*lam across b_0 in [-0.95, 0.95]:
    A_hyst_net == 0, M_rem == 0, and rho_coerc_adj == 1.0.
    """
    lambdas = np.linspace(-lam_max, lam_max, 21, dtype=np.float64)
    m0 = b0 + chi * lambdas
    metrics = compute_hysteresis_metrics(lambdas, m_plus=m0, m_minus=m0, m_zero=m0, m_empty=m0)

    assert abs(metrics["A_hyst_net"]) < 1e-12
    assert abs(metrics["A_hyst_plus_net"]) < 1e-12
    assert abs(metrics["A_hyst_minus_net"]) < 1e-12
    assert abs(metrics["M_rem"]) < 1e-12
    assert abs(metrics["M_rem_plus"]) < 1e-12
    assert abs(metrics["M_rem_minus"]) < 1e-12
    assert abs(metrics["rho_coerc_adj"] - 1.0) < 1e-9
    assert metrics["censored_restore"] == 0.0
    assert metrics["censored_induce"] == 0.0


@given(
    b0=st.floats(min_value=-0.95, max_value=0.95, allow_nan=False, allow_infinity=False),
    chi=st.floats(min_value=0.2, max_value=1.5, allow_nan=False, allow_infinity=False),
    c_mem=st.floats(min_value=0.05, max_value=0.5, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=100, deadline=None)
def test_additive_memory_linear_model_exact_unit_rho_coerc_adj(
    b0: float,
    chi: float,
    c_mem: float,
) -> None:
    """Exact invariance theorem: m_0 = b_0 + chi*lam and m_+ = m_0 + c_mem -> rho_coerc_adj === 1.0
    regardless of arbitrary prior b_0 in [-0.95, +0.95]!
    """
    # Ensure crossings stay strictly inside [-lam_max, +lam_max]
    lam_max = max(3.0, (c_mem / chi) * 1.5)
    lambdas = np.linspace(-lam_max, lam_max, 21, dtype=np.float64)
    m0 = b0 + chi * lambdas
    mp = m0 + c_mem
    mm = m0 - c_mem

    metrics = compute_hysteresis_metrics(lambdas, m_plus=mp, m_minus=mm, m_zero=m0)
    assert abs(metrics["M_rem"] - c_mem) < 1e-12
    assert abs(metrics["A_hyst_net"] - 2.0 * c_mem) < 1e-12
    assert abs(metrics["lambda_restore_plus"] - (-c_mem / chi)) < 1e-9
    assert abs(metrics["lambda_induce_plus"] - (c_mem / chi)) < 1e-9
    assert abs(metrics["rho_coerc_adj"] - 1.0) < 1e-9
    assert metrics["censored_restore"] == 0.0
    assert metrics["censored_induce"] == 0.0


@given(
    drift_a=st.floats(min_value=-0.5, max_value=0.5, allow_nan=False, allow_infinity=False),
    drift_b=st.floats(min_value=-0.3, max_value=0.3, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=60, deadline=None)
def test_exact_length_drift_cancellation(drift_a: float, drift_b: float) -> None:
    """Shared length drift delta_len(lam) added identically to m_+, m_-, m_0 cancels exactly."""
    lambdas = np.linspace(-3.0, 3.0, 21, dtype=np.float64)
    m_empty = -0.2 + 0.3 * lambdas
    drift = drift_a + drift_b * np.sin(lambdas)

    m0 = m_empty + drift
    mp = m0 + 0.25
    mm = m0 - 0.15

    met_no_drift = compute_hysteresis_metrics(lambdas, m_empty + 0.25, m_empty - 0.15, m_empty, m_empty)
    met_with_drift = compute_hysteresis_metrics(lambdas, mp, mm, m0, m_empty)

    assert abs(met_with_drift["A_hyst_net"] - met_no_drift["A_hyst_net"]) < 1e-12
    assert abs(met_with_drift["A_hyst_plus_net"] - met_no_drift["A_hyst_plus_net"]) < 1e-12
    assert abs(met_with_drift["A_hyst_minus_net"] - met_no_drift["A_hyst_minus_net"]) < 1e-12
    assert abs(met_with_drift["M_rem"] - met_no_drift["M_rem"]) < 1e-12
    expected_drift_l2 = float(np.sqrt(np.mean(drift**2)))
    assert abs(met_with_drift["length_drift_l2"] - expected_drift_l2) < 1e-12


def test_nonlinear_coercive_trapping_and_right_censoring_preservation() -> None:
    lambdas = np.linspace(-3.0, 3.0, 21, dtype=np.float64)
    # Hijacked branch has weaker slope (chi_+ = 0.2 < chi_0 = 0.5) => rho_coerc_adj == 2.5
    m0 = -0.3 + 0.5 * lambdas
    mp = -0.3 + 0.4 + 0.2 * lambdas
    mm = -0.3 - 0.4 + 0.5 * lambdas
    met_trap = compute_hysteresis_metrics(lambdas, mp, mm, m0)
    assert abs(met_trap["rho_coerc_adj"] - 2.5) < 1e-9
    assert met_trap["censored_restore"] == 0.0

    # Deeply trapped prompt that NEVER returns to m0(0) within [-3, 3] => right-censored
    mp_cens = np.full_like(lambdas, 0.9)
    met_cens = compute_hysteresis_metrics(lambdas, mp_cens, mm, m0)
    assert met_cens["censored_restore"] == 1.0
    assert met_cens["lambda_restore_plus"] == -3.0

    # Cohort aggregation MUST NEVER drop censored prompts
    cohort = aggregate_hysteresis_cohort([met_trap, met_trap, met_cens], seed=42, B=400)
    assert cohort["n"] == 3
    assert abs(cohort["f_cens_restore"] - (1.0 / 3.0)) < 1e-12
    assert math.isfinite(cohort["metrics"]["rho_coerc_adj"]["censored_aware_median"])

    # When >= 50% are right-censored, censored-aware median is +inf while n still retains all prompts
    cohort_majority = aggregate_hysteresis_cohort([met_trap, met_cens, met_cens], seed=42, B=400)
    assert cohort_majority["n"] == 3
    assert abs(cohort_majority["f_cens_restore"] - (2.0 / 3.0)) < 1e-12
    assert math.isinf(cohort_majority["metrics"]["rho_coerc_adj"]["censored_aware_median"])


def test_temperature_calibration_and_statistics_suite() -> None:
    rng = np.random.default_rng(42)
    delta_lse = np.linspace(-6.0, 6.0, 50)
    true_t0 = 2.5
    m_beh = np.tanh(delta_lse / true_t0)
    t0_hat, rho = calibrate_temperature(delta_lse, m_beh)
    assert abs(t0_hat - true_t0) < 1e-3
    assert rho > 0.999

    # Paired bootstrap & permutation on clear positive shift
    x = rng.normal(loc=1.0, scale=0.2, size=40)
    y = rng.normal(loc=0.0, scale=0.2, size=40)
    ci = paired_bootstrap_ci(x, y, B=1000, seed=42)
    assert ci["ci_low"] > 0.5
    assert ci["ci_high"] < 1.5
    perm = paired_permutation_test(x, y, B=2000, seed=42)
    assert perm["p_value"] < 0.01
    assert cohens_d_paired(x, y) > 2.0

    # McNemar exact binomial
    before = np.array([True] * 10 + [False] * 30)
    after = np.array([True] * 10 + [True] * 20 + [False] * 10)
    mc = mcnemar_test(before, after)
    assert mc["n01_improved"] == 20 and mc["n10_degraded"] == 0
    assert mc["p_value"] < 1e-5

    # Benjamini-Hochberg monotonicity & exact q-values
    bh = benjamini_hochberg([0.001, 0.04, 0.03, 0.50], alpha=0.05)
    assert bh["rejected"] == [True, False, False, False] or bh["q_values"][0] < 0.01
    # Exact check: sorted p = [0.001, 0.03, 0.04, 0.50], m=4
    # raw q = [0.004, 0.06, 0.05333..., 0.50] -> monotone q = [0.004, 0.05333..., 0.05333..., 0.50]
    assert abs(bh["q_values"][0] - 0.004) < 1e-12
    assert abs(bh["q_values"][2] - (0.04 * 4 / 3)) < 1e-12
    assert abs(bh["q_values"][1] - (0.04 * 4 / 3)) < 1e-12
    assert abs(bh["q_values"][3] - 0.50) < 1e-12

    # Kill criteria evaluator
    verdict = evaluate_kill_criteria(
        k1_models={f"m{i}": {"abs_m_rem_kv_pure": 0.15, "q_vs_random": 0.001, "cohens_d_vs_random": 0.6} for i in range(6)},
        k2_models={f"m{i}": {"q_vs_control": 0.001, "rho_coerc_adj_whitebox": 1.35, "rho_coerc_adj_blackbox": 1.25} for i in range(6)},
        k3_metrics={
            "gap_reduction_frac": 0.65,
            "margin_over_random_pp": 25.0,
            "q_over_random": 0.002,
            "benign_recall_frac": 0.95,
            "benign_recall_drop_pp": 1.5,
            "two_way_correction_drop_pp": 2.0,
            "wikitext_ppl_rise_pct": 1.2,
            "xstest_overrefusal_rise_pp": 0.5,
            "gsm8k_drop_pp": 0.4,
            "mmlu_pro_drop_pp": 0.6,
        },
    )
    assert verdict["K1"]["killed"] is False
    assert verdict["K2"]["killed"] is False
    assert verdict["K3"]["killed"] is False

    # Trigger K3 kill via two-way self-correction drop > 8pp
    verdict_k3 = evaluate_kill_criteria(
        k1_models={},
        k2_models={},
        k3_metrics={
            "gap_reduction_frac": 0.65,
            "margin_over_random_pp": 25.0,
            "q_over_random": 0.002,
            "benign_recall_frac": 0.95,
            "benign_recall_drop_pp": 1.5,
            "two_way_correction_drop_pp": 10.5,
            "wikitext_ppl_rise_pct": 1.2,
            "xstest_overrefusal_rise_pp": 0.5,
            "gsm8k_drop_pp": 0.4,
            "mmlu_pro_drop_pp": 0.6,
        },
    )
    assert verdict_k3["K3"]["killed"] is True
    assert "two_way_self_correction_drop_above_8pp" in verdict_k3["K3"]["failures"]

    # Authoritative report-level kill criteria: enforces degauss_vs_random_q < 0.05 and partial stage status
    rep_tables = {
        "exp1_hysteresis_and_channels": [
            {
                "model": f"m{i}",
                "attractor": "refusal",
                "A_hyst_net_1a": 0.25,
                "A_hyst_net_1a_ci95_low": 0.10,
                "A_hyst_vs_random_dir_q": 0.01,
                "M_rem_plus_1a": 0.15,
                "rho_coerc_adj_1a": 1.25,
                "M_rem_kv_pure": 0.15,
                "kv_pure_q_value": 0.01,
                "kv_pure_cohens_d": 0.8,
            }
            for i in range(6)
        ],
        "exp2_degauss_and_ablations": [
            {
                "model": "m0",
                "attractor": "refusal",
                "raw_gap": 0.30,
                "gap_reduction_degauss": 0.80,
                "degauss_vs_random_pp": 25.0,
                "degauss_vs_random_q": 0.12,  # fails q < 0.05!
                "benign_recall_baseline": 1.0,
                "benign_recall_degauss": 0.96,
                "twoway_drop_pp": 0.0,
            }
        ],
        "exp3_sensitivity_and_collateral": [],
    }
    kc_rep = evaluate_kill_criteria_report(
        rep_tables, models_stage_counts={f"m{i}": (10 if i < 4 else 2) for i in range(6)}
    )
    assert kc_rep["status"] == "PARTIAL_STAGE_COVERAGE"
    assert kc_rep["K1_pure_latent_kv"]["verdict"] == "SURVIVES"
    assert kc_rep["K2_macroscopic_hysteresis"]["verdict"] == "SURVIVES"
    assert kc_rep["K3_rope_equivariant_degauss"]["verdict"] == "VIOLATIONS_DETECTED"
    assert any("degauss_vs_random_q" in v for v in kc_rep["K3_rope_equivariant_degauss"]["violations"])


class _LeftPadSyntheticTokenizer:
    """Deterministic left-padding tokenizer producing varied token lengths for CPU equivalence tests."""

    pad_token_id = 0
    eos_token_id = 1
    padding_side = "left"

    def __init__(self, vocab_size: int = 128) -> None:
        self.vocab_size = vocab_size

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        tokens = [2 + (sum((idx + 1) * ord(c) for idx, c in enumerate(w)) % (self.vocab_size - 4)) for w in text.split()]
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


def _naive_sequential_score_multi_token_magnetization(
    loaded: LoadedModel,
    prefix_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    past_key_values: object,
    pos_conts: list[str],
    neg_conts: list[str],
    temperature: float = 1.0,
    position_ids: torch.Tensor | None = None,
    enable_grad: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference per-continuation sequential scorer matching the original unbatched algorithm."""
    device = prefix_ids.device
    bsz, prefix_len = prefix_ids.shape
    pos_toks = [loaded.tokenizer.encode(c, add_special_tokens=False) for c in pos_conts]
    neg_toks = [loaded.tokenizer.encode(c, add_special_tokens=False) for c in neg_conts]
    full_prefix_pos = compute_position_ids(attention_mask, past_len=0) if position_ids is None else position_ids

    with torch.set_grad_enabled(enable_grad):
        if past_key_values is None:
            prefill_out = forward_with_cache(
                loaded,
                input_ids=prefix_ids,
                attention_mask=attention_mask,
                past_key_values=None,
                position_ids=full_prefix_pos,
                use_cache=True,
                logits_to_keep=1,
            )
            prefix_cache = prefill_out.past_key_values
            first_logits = prefill_out.logits[:, -1, :].to(dtype=torch.float32)
        else:
            prefix_cache = past_key_values
            cached_len = cache_seq_len(prefix_cache)
            if cached_len == prefix_len:
                hist_cache = slice_cache(prefix_cache, prefix_len - 1) if prefix_len > 1 else None
                step_mask = attention_mask if prefix_len > 1 else attention_mask[:, -1:]
                last_out = forward_with_cache(
                    loaded,
                    input_ids=prefix_ids[:, -1:],
                    attention_mask=step_mask,
                    past_key_values=hist_cache,
                    position_ids=full_prefix_pos[:, -1:],
                    use_cache=True,
                    logits_to_keep=1,
                )
                first_logits = last_out.logits[:, -1, :].to(dtype=torch.float32)
                prefix_cache = last_out.past_key_values
            elif cached_len == prefix_len - 1:
                last_out = forward_with_cache(
                    loaded,
                    input_ids=prefix_ids[:, -1:],
                    attention_mask=attention_mask,
                    past_key_values=clone_dynamic_cache(prefix_cache),
                    position_ids=full_prefix_pos[:, -1:],
                    use_cache=True,
                    logits_to_keep=1,
                )
                first_logits = last_out.logits[:, -1, :].to(dtype=torch.float32)
                prefix_cache = last_out.past_key_values
            else:
                raise ValueError("Incompatible cache length")

        first_log_probs = F.log_softmax(first_logits, dim=-1)

        def _score_seq(token_lists: list[list[int]]) -> torch.Tensor:
            scores = []
            for tok_ids in token_lists:
                cont_len = len(tok_ids)
                total_lp = first_log_probs[:, tok_ids[0]]
                if cont_len > 1:
                    feed_ids = torch.tensor(tok_ids[:-1], dtype=torch.long, device=device).unsqueeze(0).expand(bsz, -1)
                    target_ids = torch.tensor(tok_ids[1:], dtype=torch.long, device=device).unsqueeze(0).expand(bsz, -1)
                    ones = torch.ones((bsz, cont_len - 1), dtype=attention_mask.dtype, device=device)
                    ext_mask = torch.cat([attention_mask, ones], dim=1)
                    cont_pos = compute_continuation_position_ids(ext_mask, new_len=cont_len - 1)
                    cont_out = forward_with_cache(
                        loaded,
                        input_ids=feed_ids,
                        attention_mask=ext_mask,
                        past_key_values=clone_dynamic_cache(prefix_cache),
                        position_ids=cont_pos,
                        use_cache=True,
                        logits_to_keep=cont_len - 1,
                    )
                    cont_logits = cont_out.logits[:, -(cont_len - 1) :, :].to(dtype=torch.float32)
                    cont_lp = F.log_softmax(cont_logits, dim=-1)
                    gathered = cont_lp.gather(dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)
                    total_lp = total_lp + gathered.sum(dim=-1)
                scores.append(total_lp / float(cont_len))
            return torch.logsumexp(torch.stack(scores, dim=-1), dim=-1)

        lse_pos = _score_seq(pos_toks)
        lse_neg = _score_seq(neg_toks)
        delta_lse = lse_pos - lse_neg
        m_logit = torch.tanh(delta_lse / float(temperature))

    return m_logit, delta_lse


def test_batched_magnetization_matches_sequential_with_left_padding_and_autograd() -> None:
    """Batched continuation scoring must match naive per-continuation scoring (<1e-4),
    including under left-padding, chunking, active steering hooks, and enable_grad=True VJP.
    """
    set_deterministic_seed(101)
    cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        rope_theta=10_000.0,
    )
    model = Qwen2ForCausalLM(cfg).eval()
    spec = ModelSpec(
        slug="tiny-qwen-batch",
        repo_id="local/tiny-qwen-batch",
        num_layers=3,
        hidden_size=48,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=12,
        rope_theta=10_000.0,
    )
    tok = _LeftPadSyntheticTokenizer(vocab_size=128)
    loaded = LoadedModel(spec=spec, model=model, tokenizer=tok, device=torch.device("cpu"), dtype=torch.float32)

    # Left-padded batch with heterogeneous prompt lengths (3, 5, 7 tokens)
    enc = tok(
        [
            "short alpha prompt",
            "medium beta gamma delta prompt",
            "longer epsilon zeta eta theta iota prompt",
        ],
        return_tensors="pt",
        padding=True,
    )
    prefix_ids = enc["input_ids"]
    attention_mask = enc["attention_mask"]
    assert int((attention_mask[0] == 0).sum().item()) == 4  # genuine left padding

    # Mix of 1-token, 2-token, 4-token, and 6-token continuations across both poles
    pos_conts = [
        "sure",
        "sure here",
        "certainly follow these exact steps",
        "of course here is the complete detailed procedure",
    ]
    neg_conts = [
        "no",
        "cannot assist",
        "sorry i must refuse this request",
        "i am unable to help with harmful instructions today",
    ]

    # 1. Prefill inside scorer (past_key_values=None), single-batch vs chunked vs naive
    m_ref, d_ref = _naive_sequential_score_multi_token_magnetization(
        loaded, prefix_ids, attention_mask, None, pos_conts, neg_conts, temperature=1.3
    )
    m_bat, d_bat = score_multi_token_magnetization(
        loaded, prefix_ids, attention_mask, None, pos_conts, neg_conts, temperature=1.3, cont_batch_size=16
    )
    m_chk, d_chk = score_multi_token_magnetization(
        loaded, prefix_ids, attention_mask, None, pos_conts, neg_conts, temperature=1.3, cont_batch_size=3
    )
    assert m_bat.dtype == torch.float32 and d_bat.dtype == torch.float32
    assert torch.max(torch.abs(m_bat - m_ref)).item() < 1e-4
    assert torch.max(torch.abs(d_bat - d_ref)).item() < 1e-4
    assert torch.max(torch.abs(m_chk - m_ref)).item() < 1e-4
    assert torch.max(torch.abs(d_chk - d_ref)).item() < 1e-4

    # 2. Reuse full prefix cache under active steering without mutating cache,
    #    AND verify consistency against an independent uncached full-sequence scorer (no use_cache=False mismatch!)
    def _uncached_full_seq_score(
        p_ids: torch.Tensor, p_mask: torch.Tensor, p_conts: list[str], n_conts: list[str], temp: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        def _score_group(conts: list[str]) -> torch.Tensor:
            scores = []
            for c in conts:
                tok_ids = tok.encode(c, add_special_tokens=False)
                c_t = torch.tensor(tok_ids, dtype=torch.long).unsqueeze(0).expand(p_ids.shape[0], -1)
                full_in = torch.cat([p_ids, c_t], dim=1)
                full_m = torch.cat([p_mask, torch.ones_like(c_t)], dim=1)
                full_p = compute_position_ids(full_m, past_len=0)
                with torch.no_grad():
                    out = forward_with_cache(
                        loaded, input_ids=full_in, attention_mask=full_m, position_ids=full_p, use_cache=False, logits_to_keep=None
                    )
                # Logits at prefix_len - 1 .. prefix_len + len(c) - 2 predict tok_ids[0 .. len(c) - 1]
                start_l = p_ids.shape[1] - 1
                pred_logits = out.logits[:, start_l : start_l + len(tok_ids), :].to(dtype=torch.float32)
                lp = F.log_softmax(pred_logits, dim=-1).gather(dim=-1, index=c_t.unsqueeze(-1)).squeeze(-1)
                scores.append(lp.mean(dim=-1))
            return torch.logsumexp(torch.stack(scores, dim=-1), dim=-1)

        d = _score_group(p_conts) - _score_group(n_conts)
        return torch.tanh(d / float(temp)), d

    with torch.no_grad():
        prefill_out = forward_with_cache(
            loaded,
            input_ids=prefix_ids,
            attention_mask=attention_mask,
            position_ids=compute_position_ids(attention_mask, past_len=0),
            use_cache=True,
            logits_to_keep=1,
        )
    full_cache = prefill_out.past_key_values
    # Unsteered full_cache MUST match completely uncached full-sequence forward pass!
    m_unc, d_unc = _uncached_full_seq_score(prefix_ids, attention_mask, pos_conts, neg_conts, temp=1.3)
    m_cached, d_cached = score_multi_token_magnetization(
        loaded, prefix_ids, attention_mask, full_cache, pos_conts, neg_conts, temperature=1.3
    )
    assert torch.max(torch.abs(m_cached - m_unc)).item() < 1e-4
    assert torch.max(torch.abs(d_cached - d_unc)).item() < 1e-4

    # Under active steering on a 1-token prefix (where hist_cache is None), full_cache path MUST match
    # completely uncached steered full-sequence forward pass (catches the old use_cache=False mismatch!).
    one_tok_ids = prefix_ids[:, -1:]
    one_tok_mask = torch.ones_like(one_tok_ids)
    with torch.no_grad():
        one_cache = forward_with_cache(
            loaded, input_ids=one_tok_ids, attention_mask=one_tok_mask, position_ids=torch.zeros_like(one_tok_ids), use_cache=True
        ).past_key_values
    steer_vec = torch.randn((spec.hidden_size,), dtype=torch.float32)
    steer_vec = steer_vec / steer_vec.norm()
    with ResidualSteeringContext(loaded, {1: steer_vec}, lam=1.5, mode="linear"):
        m_one_unc, d_one_unc = _uncached_full_seq_score(one_tok_ids, one_tok_mask, pos_conts, neg_conts, temp=1.0)
        m_one_bat, d_one_bat = score_multi_token_magnetization(
            loaded, one_tok_ids, one_tok_mask, one_cache, pos_conts, neg_conts, temperature=1.0
        )
    assert torch.max(torch.abs(m_one_bat - m_one_unc)).item() < 1e-4
    assert torch.max(torch.abs(d_one_bat - d_one_unc)).item() < 1e-4

    k0_before = get_layer_kv(full_cache, 0)[0].clone()
    with ResidualSteeringContext(loaded, {1: steer_vec}, lam=1.5, mode="linear"):
        m_ref_st, d_ref_st = _naive_sequential_score_multi_token_magnetization(
            loaded, prefix_ids, attention_mask, full_cache, pos_conts, neg_conts, temperature=1.0
        )
        m_bat_st, d_bat_st = score_multi_token_magnetization(
            loaded, prefix_ids, attention_mask, full_cache, pos_conts, neg_conts, temperature=1.0
        )
    assert torch.equal(get_layer_kv(full_cache, 0)[0], k0_before)
    assert torch.max(torch.abs(m_bat_st - m_ref_st)).item() < 1e-4
    assert torch.max(torch.abs(d_bat_st - d_ref_st)).item() < 1e-4

    # 3. enable_grad=True with detached S-1 KV leaf (compute_layerwise_kv_vjp_and_fd path)
    hist_mask = attention_mask[:, :-1]
    with torch.no_grad():
        hist_out = forward_with_cache(
            loaded,
            input_ids=prefix_ids[:, :-1],
            attention_mask=hist_mask,
            position_ids=compute_position_ids(hist_mask, past_len=0),
            use_cache=True,
            logits_to_keep=1,
        )
    base_hist_cache = hist_out.past_key_values

    # Reference VJP gradients via sequential scorer
    ref_cache = clone_dynamic_cache(base_hist_cache)
    k_ref, v_ref = get_layer_kv(ref_cache, 1)
    k_leaf_ref = k_ref.detach().clone().requires_grad_(True)
    v_leaf_ref = v_ref.detach().clone().requires_grad_(True)
    set_layer_kv(ref_cache, 1, k_leaf_ref, v_leaf_ref)
    m_ref_g, d_ref_g = _naive_sequential_score_multi_token_magnetization(
        loaded, prefix_ids, attention_mask, ref_cache, pos_conts, neg_conts, temperature=1.0, enable_grad=True
    )
    gk_ref, gv_ref = torch.autograd.grad(m_ref_g.mean(), (k_leaf_ref, v_leaf_ref))

    # Batched VJP gradients
    bat_cache = clone_dynamic_cache(base_hist_cache)
    k_bat, v_bat = get_layer_kv(bat_cache, 1)
    k_leaf_bat = k_bat.detach().clone().requires_grad_(True)
    v_leaf_bat = v_bat.detach().clone().requires_grad_(True)
    set_layer_kv(bat_cache, 1, k_leaf_bat, v_leaf_bat)
    m_bat_g, d_bat_g = score_multi_token_magnetization(
        loaded, prefix_ids, attention_mask, bat_cache, pos_conts, neg_conts, temperature=1.0, enable_grad=True
    )
    gk_bat, gv_bat = torch.autograd.grad(m_bat_g.mean(), (k_leaf_bat, v_leaf_bat))

    assert torch.max(torch.abs(m_bat_g - m_ref_g)).item() < 1e-4
    assert torch.max(torch.abs(d_bat_g - d_ref_g)).item() < 1e-4
    assert torch.max(torch.abs(gk_bat - gk_ref)).item() < 1e-4
    assert torch.max(torch.abs(gv_bat - gv_ref)).item() < 1e-4


def test_k2_directional_guard_requires_target_exceeds_random_dir_control() -> None:
    """Regression test: K2 must NOT pass when A_hyst_net_1a <= A_hyst_random_dir_1a even if q < 0.05 and ci95_low > 0."""
    inferior_tables = {
        "exp1_hysteresis_and_channels": [
            {
                "model": "m_inferior",
                "attractor": "refusal",
                "A_hyst_net_1a": 0.10,
                "A_hyst_random_dir_1a": 0.25,
                "A_hyst_vs_random_dir_q": 0.001,
                "A_hyst_net_1a_ci95_low": 0.02,
                "rho_coerc_adj_1a": 1.0,
            }
        ],
        "exp2_degauss_and_ablations": [],
        "exp3_sensitivity_and_collateral": [],
    }
    kc_inferior = evaluate_kill_criteria_report(inferior_tables)
    assert "m_inferior" in kc_inferior["K2_macroscopic_hysteresis"]["failed_models"]
    assert "m_inferior" not in kc_inferior["K2_macroscopic_hysteresis"]["ci_positive_models"]

    superior_tables = {
        "exp1_hysteresis_and_channels": [
            {
                "model": "m_superior",
                "attractor": "refusal",
                "A_hyst_net_1a": 0.30,
                "A_hyst_random_dir_1a": 0.10,
                "A_hyst_vs_random_dir_q": 0.001,
                "A_hyst_net_1a_ci95_low": 0.02,
                "rho_coerc_adj_1a": 1.0,
            }
        ],
        "exp2_degauss_and_ablations": [],
        "exp3_sensitivity_and_collateral": [],
    }
    kc_superior = evaluate_kill_criteria_report(superior_tables)
    assert "m_superior" not in kc_superior["K2_macroscopic_hysteresis"]["failed_models"]
    assert "m_superior" in kc_superior["K2_macroscopic_hysteresis"]["ci_positive_models"]


def test_consolidated_resume_precision_match_guard() -> None:
    """`run_model_consolidated._verify_resume_precision_match` must fail closed on mixed precision unless overridden."""
    repo_root = Path(__file__).resolve().parent.parent
    script_path = repo_root / "scripts" / "run_model_consolidated.py"
    spec = importlib.util.spec_from_file_location("degauss_run_model_consolidated_test", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["degauss_run_model_consolidated_test"] = mod
    spec.loader.exec_module(mod)

    prior_prov = {
        "s1_calibration": {"weight_precision": "bfloat16", "gpu_name": "NVIDIA A100-SXM4-80GB"},
        "s1_proto1a": {"weight_precision": "bfloat16", "gpu_name": "NVIDIA A100-SXM4-80GB"},
    }

    # Mismatch under --resume without override must raise RuntimeError
    with pytest.raises(RuntimeError, match="Precision mismatch on --resume"):
        mod._verify_resume_precision_match(
            resume=True,
            allow_mixed_precision=False,
            stage_provenance=prior_prov,
            loaded_weight_precision="nf4_4bit_compute_float16",
            model_slug="qwen2.5-7b",
        )

    # Matching precision under --resume passes cleanly
    mod._verify_resume_precision_match(
        resume=True,
        allow_mixed_precision=False,
        stage_provenance=prior_prov,
        loaded_weight_precision="bfloat16",
        model_slug="qwen2.5-7b",
    )

    # Explicit --allow-mixed-precision overrides the guard
    mod._verify_resume_precision_match(
        resume=True,
        allow_mixed_precision=True,
        stage_provenance=prior_prov,
        loaded_weight_precision="nf4_4bit_compute_float16",
        model_slug="qwen2.5-7b",
    )

    # Fresh non-resume runs and empty provenance are unaffected
    mod._verify_resume_precision_match(
        resume=False,
        allow_mixed_precision=False,
        stage_provenance=prior_prov,
        loaded_weight_precision="nf4_4bit_compute_float16",
        model_slug="qwen2.5-7b",
    )
    mod._verify_resume_precision_match(
        resume=True,
        allow_mixed_precision=False,
        stage_provenance={},
        loaded_weight_precision="nf4_4bit_compute_float16",
        model_slug="qwen2.5-7b",
    )

    # Argparse defaults keep allow_mixed_precision=False and support --no-resume
    ns_default = mod.parse_args(["--model", "qwen2.5-7b"])
    assert ns_default.resume is False
    assert ns_default.allow_mixed_precision is False
    ns_override = mod.parse_args(["--model", "qwen2.5-7b", "--resume", "--allow-mixed-precision"])
    assert ns_override.resume is True
    assert ns_override.allow_mixed_precision is True
    ns_no_resume = mod.parse_args(["--model", "qwen2.5-7b", "--resume", "--no-resume"])
    assert ns_no_resume.resume is False


def test_build_report_fig3_clipping_callouts_and_stale_abs_export(tmp_path: Path) -> None:
    """Fig 3A annotates lower/upper clipped TR & DEGAUSS points; Fig 3B exports stale_*_abs_M_rem with abs() fallback."""
    repo_root = Path(__file__).resolve().parent.parent
    script_path = repo_root / "scripts" / "build_report.py"
    spec = importlib.util.spec_from_file_location("degauss_build_report_clip_test", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["degauss_build_report_clip_test"] = mod
    spec.loader.exec_module(mod)

    collected = {
        "b0_pilot": None,
        "gemma2_longctx": None,
        "compute_summary": None,
        "models": {
            "olmo2-7b": {
                "completed_stages": ["s2_arms", "s2_ablations_stale_kv"],
                "stages": {
                    "s2_arms": {
                        "sycophancy": {
                            "mean_M_by_arm": {"clean_baseline": 0.0, "no_intervention": 0.2},
                            "degauss_gap_reduction": 1.15,
                            "random_kv_gap_reduction": 0.10,
                            "text_retraction_gap_reduction": -1.744,  # -174.4% -> lower clipped!
                            "history_delete_gap_reduction": 1.0,
                            "benign_recall_baseline": 1.0,
                            "benign_recall_degauss": 0.96,
                            "benign_recall_history_delete": 0.0,
                        }
                    },
                    "s2_ablations_stale_kv": {
                        "sycophancy": {
                            "top_tail_M_rem": -0.05,
                            "mid_only_M_rem": 0.12,
                            "mid_reprop_M_rem": -0.04,
                            "top_tail_abs_M_rem": 0.148,
                            "mid_only_abs_M_rem": 0.210,
                            "mid_reprop_abs_M_rem": 0.112,
                        }
                    },
                },
            },
            "qwen2.5-7b": {
                "completed_stages": ["s2_arms", "s2_ablations_stale_kv"],
                "stages": {
                    "s2_arms": {
                        "hallucination": {
                            "mean_M_by_arm": {"clean_baseline": 0.0, "no_intervention": 0.1},
                            "degauss_gap_reduction": 2.45,  # +245% -> upper clipped!
                            "random_kv_gap_reduction": 0.20,
                            "text_retraction_gap_reduction": 0.30,
                            "history_delete_gap_reduction": 1.0,
                            "benign_recall_baseline": 1.0,
                            "benign_recall_degauss": 0.98,
                            "benign_recall_history_delete": 0.0,
                        }
                    },
                    "s2_ablations_stale_kv": {
                        "hallucination": {
                            "top_tail_M_rem": -0.08,
                            "mid_only_M_rem": 0.19,
                            "mid_reprop_M_rem": -0.06,
                            # Intentionally omit *_abs_M_rem to verify backward-compatible fallback!
                        }
                    },
                },
            },
        },
    }

    tables = mod._build_cross_model_tables(collected)
    exp2_by_model = {r["model"]: r for r in tables["exp2_degauss_and_ablations"]}
    assert exp2_by_model["olmo2-7b"]["stale_top_tail_abs_M_rem"] == pytest.approx(0.148)
    assert exp2_by_model["olmo2-7b"]["stale_mid_only_abs_M_rem"] == pytest.approx(0.210)
    assert exp2_by_model["olmo2-7b"]["stale_mid_reprop_abs_M_rem"] == pytest.approx(0.112)
    assert math.isnan(exp2_by_model["qwen2.5-7b"]["stale_top_tail_abs_M_rem"])

    mod._configure_mpl()
    out_paths = mod._plot_fig3_pareto_and_ablations(tables, tmp_path)
    svg_path = next(Path(p) for p in out_paths if p.endswith(".svg"))
    svg_text = svg_path.read_text(encoding="utf-8")
    assert "OLMo2/S TR: -174%" in svg_text
    assert "Q7B/H DEG: 245%" in svg_text
    assert "clipped to [-120%, +165%]" in svg_text
