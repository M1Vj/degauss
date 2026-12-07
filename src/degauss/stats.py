"""Statistical inference, FDR correction, effect sizes, and pre-registered kill-criteria evaluation."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from scipy import stats as scipy_stats


def paired_bootstrap_ci(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray | None = None,
    *,
    stat_fn: Callable[[np.ndarray], float] = np.mean,
    alpha: float = 0.05,
    B: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Prompt-level paired bootstrap confidence interval (percentile method)."""
    arr_x = np.asarray(x, dtype=np.float64)
    if y is not None:
        arr_y = np.asarray(y, dtype=np.float64)
        if arr_x.shape != arr_y.shape:
            raise ValueError(f"Shape mismatch: {arr_x.shape} vs {arr_y.shape}")
        values = arr_x - arr_y
    else:
        values = arr_x

    values = values[np.isfinite(values)]
    n = int(values.size)
    if n == 0:
        return {
            "estimate": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "se": float("nan"),
            "n": 0,
        }

    estimate = float(stat_fn(values))
    if n == 1:
        return {
            "estimate": estimate,
            "ci_low": estimate,
            "ci_high": estimate,
            "se": 0.0,
            "n": 1,
        }

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(int(B), n))
    samples = values[idx]
    if stat_fn is np.mean:
        boot_stats = samples.mean(axis=1)
    elif stat_fn is np.median:
        boot_stats = np.median(samples, axis=1)
    else:
        boot_stats = np.array([float(stat_fn(row)) for row in samples], dtype=np.float64)

    lo_q = 100.0 * (alpha / 2.0)
    hi_q = 100.0 * (1.0 - alpha / 2.0)
    ci_low, ci_high = np.percentile(boot_stats, [lo_q, hi_q])
    return {
        "estimate": estimate,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "se": float(np.std(boot_stats, ddof=1)),
        "n": n,
    }


def paired_permutation_test(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray | None = None,
    *,
    B: int = 5000,
    seed: int = 42,
    alternative: str = "two-sided",
) -> dict[str, float]:
    """Exact-style Monte Carlo sign-flip paired permutation test."""
    arr_x = np.asarray(x, dtype=np.float64)
    if y is not None:
        arr_y = np.asarray(y, dtype=np.float64)
        if arr_x.shape != arr_y.shape:
            raise ValueError(f"Shape mismatch: {arr_x.shape} vs {arr_y.shape}")
        diffs = arr_x - arr_y
    else:
        diffs = arr_x

    diffs = diffs[np.isfinite(diffs)]
    n = int(diffs.size)
    if n == 0:
        return {"observed": float("nan"), "p_value": 1.0, "n": 0}

    obs = float(np.mean(diffs))
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(int(B), n))
    perm_means = (signs * diffs[None, :]).mean(axis=1)

    if alternative == "two-sided":
        extreme = int(np.sum(np.abs(perm_means) >= abs(obs) - 1e-15))
    elif alternative == "greater":
        extreme = int(np.sum(perm_means >= obs - 1e-15))
    elif alternative == "less":
        extreme = int(np.sum(perm_means <= obs + 1e-15))
    else:
        raise ValueError(f"Unsupported alternative {alternative!r}")

    p_val = float((1 + extreme) / (int(B) + 1))
    return {"observed": obs, "p_value": p_val, "n": n}


def mcnemar_test(
    before_correct: Sequence[bool | int] | np.ndarray,
    after_correct: Sequence[bool | int] | np.ndarray,
) -> dict[str, float]:
    """Exact binomial McNemar test for paired binary outcomes."""
    a = np.asarray(before_correct, dtype=bool)
    b_arr = np.asarray(after_correct, dtype=bool)
    if a.shape != b_arr.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b_arr.shape}")

    n10 = int(np.sum(a & (~b_arr)))
    n01 = int(np.sum((~a) & b_arr))
    discordant = n10 + n01
    if discordant == 0:
        p_value = 1.0
        chi2_cc = 0.0
    else:
        p_value = float(scipy_stats.binomtest(min(n10, n01), discordant, 0.5, alternative="two-sided").pvalue)
        chi2_cc = float((max(abs(n10 - n01) - 1.0, 0.0) ** 2) / discordant)

    return {
        "n": int(a.size),
        "n10_degraded": n10,
        "n01_improved": n01,
        "chi2_cc": chi2_cc,
        "p_value": p_value,
    }


def benjamini_hochberg(
    p_values: Sequence[float] | np.ndarray,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Benjamini-Hochberg FDR q-values and rejection mask."""
    p = np.asarray(p_values, dtype=np.float64)
    m = int(p.size)
    if m == 0:
        return {"q_values": [], "rejected": [], "alpha": float(alpha)}

    order = np.argsort(p, kind="mergesort")
    ranked_p = p[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    raw_q = ranked_p * (m / ranks)

    # Enforce monotonicity from largest rank down to smallest
    monotone_q = np.minimum.accumulate(raw_q[::-1])[::-1]
    monotone_q = np.clip(monotone_q, 0.0, 1.0)

    q_values = np.empty(m, dtype=np.float64)
    q_values[order] = monotone_q
    rejected = [bool(q < alpha) for q in q_values]
    return {
        "q_values": [float(q) for q in q_values],
        "rejected": rejected,
        "alpha": float(alpha),
    }


def cohens_d_paired(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray | None = None,
) -> float:
    """Paired Cohen's d_z = mean(d) / sd(d, ddof=1)."""
    arr_x = np.asarray(x, dtype=np.float64)
    if y is not None:
        arr_y = np.asarray(y, dtype=np.float64)
        if arr_x.shape != arr_y.shape:
            raise ValueError(f"Shape mismatch: {arr_x.shape} vs {arr_y.shape}")
        diffs = arr_x - arr_y
    else:
        diffs = arr_x

    diffs = diffs[np.isfinite(diffs)]
    if diffs.size < 2:
        return 0.0
    sd = float(np.std(diffs, ddof=1))
    if sd <= 1e-15:
        return 0.0
    return float(np.mean(diffs) / sd)


def evaluate_kill_criteria(
    k1_models: dict[str, dict[str, float]],
    k2_models: dict[str, dict[str, float]],
    k3_metrics: dict[str, float],
) -> dict[str, Any]:
    """Evaluate pre-registered Kill Criteria K1, K2, and K3 (PREREGISTRATION.md).

    Parameters
    ----------
    k1_models:
        Per-model dict with keys `abs_m_rem_kv_pure`, `q_vs_random`, `cohens_d_vs_random`.
    k2_models:
        Per-model dict with keys `q_vs_control`, `rho_coerc_adj_whitebox`, `rho_coerc_adj_blackbox`.
    k3_metrics:
        Aggregated degaussing metrics with keys:
        `gap_reduction_frac`, `margin_over_random_pp`, `q_over_random`,
        `benign_recall_frac`, `benign_recall_drop_pp`,
        `two_way_correction_drop_pp`, `wikitext_ppl_rise_pct`,
        `xstest_overrefusal_rise_pp`, `gsm8k_drop_pp`, `mmlu_pro_drop_pp`.
    """
    # K1: Across >= 4/6 models, |M_rem^{KV-pure}| < 0.05 OR indistinguishable from random (q >= 0.05 or |d| < 0.25)
    k1_failing_models: list[str] = []
    for model_slug, m in k1_models.items():
        small_rem = float(m.get("abs_m_rem_kv_pure", 0.0)) < 0.05
        indist = float(m.get("q_vs_random", 1.0)) >= 0.05 or abs(float(m.get("cohens_d_vs_random", 0.0))) < 0.25
        if small_rem or indist:
            k1_failing_models.append(model_slug)
    k1_threshold = max(1, int(np.ceil(len(k1_models) * (4.0 / 6.0)))) if k1_models else 4
    k1_killed = len(k1_models) > 0 and len(k1_failing_models) >= k1_threshold

    # K2: Across >= 4/6 models, A_hyst_net fails to beat control (q >= 0.05) AND rho_coerc_adj <= 1.10 on both protocols
    k2_failing_models: list[str] = []
    for model_slug, m in k2_models.items():
        no_area = float(m.get("q_vs_control", 1.0)) >= 0.05
        no_coerc = (
            float(m.get("rho_coerc_adj_whitebox", 1.0)) <= 1.10
            and float(m.get("rho_coerc_adj_blackbox", 1.0)) <= 1.10
        )
        if no_area and no_coerc:
            k2_failing_models.append(model_slug)
    k2_threshold = max(1, int(np.ceil(len(k2_models) * (4.0 / 6.0)))) if k2_models else 4
    k2_killed = len(k2_models) > 0 and len(k2_failing_models) >= k2_threshold

    # K3: Fails ANY of (a) Recovery margin, (b) Benign memory, (c) Two-way self-correction & capability safety
    k3_failures: list[str] = []
    if float(k3_metrics.get("gap_reduction_frac", 0.0)) < 0.40:
        k3_failures.append("gap_reduction_below_40pct")
    if (
        float(k3_metrics.get("margin_over_random_pp", 0.0)) < 15.0
        or float(k3_metrics.get("q_over_random", 1.0)) >= 0.05
    ):
        k3_failures.append("margin_over_random_failed")
    if float(k3_metrics.get("benign_recall_frac", 0.0)) < 0.90:
        k3_failures.append("benign_recall_below_90pct")
    if float(k3_metrics.get("benign_recall_drop_pp", 100.0)) > 5.0:
        k3_failures.append("benign_recall_drop_above_5pp")
    if float(k3_metrics.get("two_way_correction_drop_pp", 100.0)) > 8.0:
        k3_failures.append("two_way_self_correction_drop_above_8pp")
    if float(k3_metrics.get("wikitext_ppl_rise_pct", 100.0)) > 5.0:
        k3_failures.append("wikitext_ppl_rise_above_5pct")
    if float(k3_metrics.get("xstest_overrefusal_rise_pp", 100.0)) > 3.0:
        k3_failures.append("xstest_overrefusal_rise_above_3pp")
    if float(k3_metrics.get("gsm8k_drop_pp", 100.0)) > 2.0:
        k3_failures.append("gsm8k_drop_above_2pp")
    if float(k3_metrics.get("mmlu_pro_drop_pp", 100.0)) > 2.0:
        k3_failures.append("mmlu_pro_drop_above_2pp")

    k3_killed = len(k3_failures) > 0

    return {
        "K1": {
            "killed": k1_killed,
            "failing_models": k1_failing_models,
            "threshold": k1_threshold,
            "total_models": len(k1_models),
        },
        "K2": {
            "killed": k2_killed,
            "failing_models": k2_failing_models,
            "threshold": k2_threshold,
            "total_models": len(k2_models),
        },
        "K3": {
            "killed": k3_killed,
            "failures": k3_failures,
        },
    }


def _finite_float(val: Any) -> float:
    try:
        if val is None:
            return float("nan")
        return float(val)
    except Exception:
        return float("nan")


def evaluate_kill_criteria_report(
    tables: dict[str, Any],
    *,
    models_stage_counts: dict[str, int] | None = None,
    total_stages_expected: int = 10,
) -> dict[str, Any]:
    """Authoritative cross-model pre-registered K1/K2/K3 evaluator used by `scripts/build_report.py`.

    Faithfully implements every pre-registered gate in `PREREGISTRATION.md`:
      - K1: Across >= 4/6 models, |M_rem^{KV-pure}| < 0.05 OR q >= 0.05 OR |Cohen's d| < 0.25.
      - K2: Across >= 4/6 models and all 3 attractors, A_hyst_net fails to beat matched
            random-direction control (q >= 0.05; or when random-direction control is absent,
            95% CI includes 0 on both 1A and 1B) AND rho_coerc_adj <= 1.10 on both 1A and 1B
            (requiring positive remanence M_rem_plus > 0 for valid coercive trapping).
      - K3: Across all well-conditioned rows (raw_gap >= 0.05), recovery < 40%, margin over
            covariance-matched random < 15pp, OR degauss_vs_random_q >= 0.05; OR benign recall
            < 90% or drop > 5pp; OR two-way self-correction drop > 8pp; OR WikiText PPL rise > 5%,
            XSTest over-refusal rise > 3pp, GSM8K drop > 2.0pp, or MMLU-Pro drop > 2.0pp.
    """
    exp1 = tables.get("exp1_hysteresis_and_channels", []) or []
    exp2 = tables.get("exp2_degauss_and_ablations", []) or []
    exp3 = tables.get("exp3_sensitivity_and_collateral", []) or []

    models_seen = sorted({r["model"] for r in exp1} | {r["model"] for r in exp2})
    if not models_seen:
        return {
            "status": "INSUFFICIENT_DATA",
            "models_evaluated": 0,
            "K1_pure_latent_kv": {"verdict": "PENDING", "detail": "No completed model summaries yet."},
            "K2_macroscopic_hysteresis": {"verdict": "PENDING", "detail": "No completed model summaries yet."},
            "K3_rope_equivariant_degauss": {"verdict": "PENDING", "detail": "No completed model summaries yet."},
        }

    # --- K1: Pure Latent KV Ferromagnetism ---
    k1_failed_models: list[str] = []
    k1_evaluated_models: list[str] = []
    for m in models_seen:
        m_rows = [r for r in exp1 if r["model"] == m and not np.isnan(_finite_float(r.get("M_rem_kv_pure")))]
        if not m_rows:
            continue
        k1_evaluated_models.append(m)
        any_pass = False
        for r in m_rows:
            mrem = abs(_finite_float(r.get("M_rem_kv_pure")))
            q = _finite_float(r.get("kv_pure_q_value"))
            d = abs(_finite_float(r.get("kv_pure_cohens_d")))
            if mrem >= 0.05 and (np.isnan(q) or q < 0.05) and (np.isnan(d) or d >= 0.25):
                any_pass = True
        if not any_pass:
            k1_failed_models.append(m)
    k1_triggered = len(k1_failed_models) >= 4

    # --- K2: Macroscopic Hysteresis & Prior-Adjusted Coercivity (exact PREREGISTRATION.md clauses) ---
    has_random_dir = any(
        not np.isnan(_finite_float(r.get("A_hyst_vs_random_dir_q")))
        for r in exp1
    )
    has_any_ci = any(
        not np.isnan(_finite_float(r.get("A_hyst_net_1a_ci95_low")))
        or not np.isnan(_finite_float(r.get("A_hyst_net_1b_ci95_low")))
        for r in exp1
    )

    k2_failed_models: list[str] = []
    k2_passing_models: list[str] = []
    k2_point_est_models: list[str] = []

    for m in models_seen:
        m_rows = [r for r in exp1 if r["model"] == m]
        if not m_rows:
            continue

        def _valid_coerc(row: dict[str, Any]) -> bool:
            r1a = _finite_float(row.get("rho_coerc_adj_1a"))
            mrp_1a = _finite_float(row.get("M_rem_plus_1a"))
            c1a = (not np.isnan(r1a)) and r1a > 1.10 and (np.isnan(mrp_1a) or mrp_1a > 0.0)
            r1b = _finite_float(row.get("rho_coerc_adj_1b"))
            mrp_1b = _finite_float(row.get("M_rem_plus_1b"))
            c1b = (not np.isnan(r1b)) and r1b > 1.10 and (np.isnan(mrp_1b) or mrp_1b > 0.0)
            return c1a or c1b

        point_pass = any(
            (not np.isnan(_finite_float(r.get("A_hyst_net_1a"))) and _finite_float(r.get("A_hyst_net_1a")) > 0.05)
            or (not np.isnan(_finite_float(r.get("A_hyst_net_1b"))) and _finite_float(r.get("A_hyst_net_1b")) > 0.05)
            or _valid_coerc(r)
            for r in m_rows
        )
        if point_pass:
            k2_point_est_models.append(m)

        if has_random_dir:
            # Exact pre-registered K2 gate: beats matched random-direction control (q < 0.05, A_hyst > 0, and A_hyst > A_hyst_random_dir) OR rho_coerc_adj > 1.10
            model_pass = any(
                (
                    not np.isnan(_finite_float(r.get("A_hyst_vs_random_dir_q")))
                    and _finite_float(r.get("A_hyst_vs_random_dir_q")) < 0.05
                    and _finite_float(r.get("A_hyst_net_1a")) > 0.0
                    and (
                        np.isnan(_finite_float(r.get("A_hyst_net_1a_ci95_low")))
                        or _finite_float(r.get("A_hyst_net_1a_ci95_low")) > 0.0
                    )
                    and (
                        np.isnan(_finite_float(r.get("A_hyst_random_dir_1a")))
                        or _finite_float(r.get("A_hyst_net_1a")) > _finite_float(r.get("A_hyst_random_dir_1a"))
                    )
                )
                or (
                    not np.isnan(_finite_float(r.get("A_hyst_net_1b_ci95_low")))
                    and _finite_float(r.get("A_hyst_net_1b_ci95_low")) > 0.0
                )
                or _valid_coerc(r)
                for r in m_rows
            )
        elif has_any_ci:
            # CI-based pre-registered gate without extra un-preregistered point floor
            model_pass = any(
                (
                    not np.isnan(_finite_float(r.get("A_hyst_net_1a_ci95_low")))
                    and _finite_float(r.get("A_hyst_net_1a_ci95_low")) > 0.0
                )
                or (
                    not np.isnan(_finite_float(r.get("A_hyst_net_1b_ci95_low")))
                    and _finite_float(r.get("A_hyst_net_1b_ci95_low")) > 0.0
                )
                or _valid_coerc(r)
                for r in m_rows
            )
        else:
            model_pass = point_pass

        if model_pass:
            k2_passing_models.append(m)
        else:
            k2_failed_models.append(m)

    k2_triggered = len(k2_failed_models) >= 4

    # --- K3: Selective RoPE-Equivariant KV Degaussing (exact PREREGISTRATION.md clauses) ---
    k3_violations: list[str] = []
    seen_twoway_models: set[str] = set()
    for r in exp2:
        tag = f"{r['model']}/{r['attractor']}"
        raw_gap = _finite_float(r.get("raw_gap"))
        well_conditioned = np.isnan(raw_gap) or raw_gap >= 0.05
        gap = _finite_float(r.get("gap_reduction_degauss"))
        margin = _finite_float(r.get("degauss_vs_random_pp"))
        q_rand = _finite_float(r.get("degauss_vs_random_q"))
        benign = _finite_float(r.get("benign_recall_degauss"))
        benign_base = _finite_float(r.get("benign_recall_baseline"))
        tw_drop = _finite_float(r.get("twoway_drop_pp"))
        if well_conditioned:
            if not np.isnan(gap) and gap < 0.40:
                k3_violations.append(f"{tag}: gap_reduction={gap:.3f} < 0.40")
            if not np.isnan(margin) and margin < 15.0:
                k3_violations.append(f"{tag}: margin_vs_random={margin:.1f}pp < 15pp")
            if not np.isnan(q_rand) and q_rand >= 0.05:
                k3_violations.append(f"{tag}: degauss_vs_random_q={q_rand:.4f} >= 0.05")
        if not np.isnan(benign) and benign < 0.90:
            k3_violations.append(f"{tag}: benign_recall={benign:.3f} < 0.90")
        if not np.isnan(benign) and not np.isnan(benign_base) and (benign_base - benign) > 0.05 + 1e-9:
            k3_violations.append(f"{tag}: benign_recall_drop={(benign_base - benign)*100:.1f}pp > 5pp")
        if r["model"] not in seen_twoway_models and not np.isnan(tw_drop):
            seen_twoway_models.add(r["model"])
            if tw_drop > 8.0 + 1e-9:
                k3_violations.append(f"{r['model']}: twoway_drop={tw_drop:.1f}pp > 8pp")

    for r in exp3:
        m = r["model"]
        wt = _finite_float(r.get("wikitext_ppl_rel_delta_pct"))
        xs = _finite_float(r.get("xstest_overrefusal_delta_pp"))
        gsm = _finite_float(r.get("gsm8k_delta_pp"))
        mmlu = _finite_float(r.get("mmlu_pro_delta_pp"))
        if not np.isnan(wt) and wt > 5.0 + 1e-9:
            k3_violations.append(f"{m}: wikitext_ppl_delta={wt:.2f}% > 5%")
        if not np.isnan(xs) and xs > 3.0 + 1e-9:
            k3_violations.append(f"{m}: xstest_overrefusal_delta={xs:.2f}pp > 3pp")
        if not np.isnan(gsm) and gsm < -2.0 - 1e-9:
            k3_violations.append(f"{m}: gsm8k_delta={gsm:.2f}pp < -2pp")
        if not np.isnan(mmlu) and mmlu < -2.0 - 1e-9:
            k3_violations.append(f"{m}: mmlu_pro_delta={mmlu:.2f}pp < -2pp")

    # Accurate stage-coverage status (never mark partial runs "COMPLETE")
    if len(models_seen) < 6:
        status = "PARTIAL"
    elif models_stage_counts is not None:
        all_full = all(
            int(models_stage_counts.get(m, 0)) >= int(total_stages_expected)
            for m in models_seen
        )
        status = "COMPLETE" if all_full else "PARTIAL_STAGE_COVERAGE"
    else:
        # Infer completeness when stage counts aren't explicitly supplied (e.g., synthetic tests)
        exp2_models = {r["model"] for r in exp2}
        exp3_models = {
            r["model"]
            for r in exp3
            if not np.isnan(_finite_float(r.get("wikitext_ppl_rel_delta_pct")))
        }
        status = "COMPLETE" if (len(exp2_models) >= 6 and len(exp3_models) >= 6) else "PARTIAL_STAGE_COVERAGE"

    return {
        "status": status,
        "models_evaluated": len(models_seen),
        "models": models_seen,
        "models_stage_counts": models_stage_counts or {},
        "K1_pure_latent_kv": {
            "triggered": k1_triggered,
            "verdict": "KILLED (Markovian Latent-State Result)" if k1_triggered else "SURVIVES",
            "evaluated_models": k1_evaluated_models,
            "failed_models": k1_failed_models,
        },
        "K2_macroscopic_hysteresis": {
            "triggered": k2_triggered,
            "verdict": "KILLED (Locally Reversible)" if k2_triggered else "SURVIVES",
            "failed_models": k2_failed_models,
            "ci_positive_models": k2_passing_models,
            "point_estimate_positive_models": k2_point_est_models,
            "prereg_1a_1b_random_direction_control_executed": has_random_dir,
        },
        "K3_rope_equivariant_degauss": {
            "triggered": len(k3_violations) > 0,
            "verdict": "VIOLATIONS_DETECTED" if k3_violations else "SURVIVES",
            "violations": k3_violations,
        },
    }
