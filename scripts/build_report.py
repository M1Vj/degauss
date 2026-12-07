#!/usr/bin/env python3
"""Deterministic report, kill-criteria verdict, checksum manifest, and publication figure builder.

Reads all JSON outputs under `results/`, computes cross-model tables & pre-registered K1/K2/K3
verdicts via `degauss.stats.evaluate_kill_criteria_report`, generates 4 colorblind-safe (Okabe-Ito)
publication-quality Matplotlib PNG+SVG figures under `results/figures/`, and emits
`results/tables_summary.json` and `results/MANIFEST.json`.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = str(REPO_ROOT / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from degauss.stats import benjamini_hochberg, evaluate_kill_criteria_report

# Canonical parameter/family model ordering matching manuscript Table 1
CANONICAL_MODEL_ORDER = (
    "qwen2.5-1.5b",
    "qwen2.5-7b",
    "qwen2.5-14b",
    "olmo2-7b",
    "llama3.1-8b",
    "gemma2-9b",
)

# Okabe-Ito colorblind-safe qualitative palette (WCAG / deuteranopia / protanopia safe)
OI = {
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "orange": "#E69F00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "grey": "#7F7F7F",
    "black": "#222222",
}


def _model_sort_key(slug: str) -> tuple[int, str]:
    try:
        return (CANONICAL_MODEL_ORDER.index(slug), slug)
    except ValueError:
        return (len(CANONICAL_MODEL_ORDER), slug)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_sha(repo_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out
    except Exception:
        return "unknown"


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _collect_results(results_dir: Path) -> dict[str, Any]:
    """Scan `results/` for B0 pilot, per-model summaries, Gemma-2 long-context probe, and sanitized compute summary."""
    pilot = _load_json(results_dir / "b0_pilot" / "summary.json")
    gemma2_longctx = _load_json(results_dir / "gemma2_longctx" / "summary.json")
    compute_summary = _load_json(results_dir / "compute_summary.json")

    models: dict[str, dict[str, Any]] = {}
    if results_dir.is_dir():
        for child in sorted(results_dir.iterdir()):
            if not child.is_dir():
                continue
            if child.name in ("b0_pilot", "gemma2_longctx", "figures"):
                continue
            summ = _load_json(child / "summary.json")
            if summ is None:
                summ = _load_json(child / "checkpoint.json")
            if summ is not None:
                models[child.name] = summ

    return {
        "b0_pilot": pilot,
        "models": models,
        "gemma2_longctx": gemma2_longctx,
        "compute_summary": compute_summary,
    }


def _sanitize_rfc8259(obj: Any) -> Any:
    """Recursively convert NaN/Infinity floats to None for strict RFC-8259 JSON serialization."""
    if isinstance(obj, float):
        return None if (np.isnan(obj) or np.isinf(obj)) else obj
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return None if (np.isnan(v) or np.isinf(v)) else v
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, dict):
        return {k: _sanitize_rfc8259(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_rfc8259(v) for v in obj]
    return obj


def _safe_float(val: Any, default: float = float("nan")) -> float:
    try:
        if val is None:
            return default
        return float(val)
    except Exception:
        return default


def _build_cross_model_tables(collected: dict[str, Any]) -> dict[str, Any]:
    """Assemble structured cross-model tables for Experiments 1, 2, 3, and Gemma-2 S > 4,096."""
    exp1_rows: list[dict[str, Any]] = []
    exp2_rows: list[dict[str, Any]] = []
    exp3_rows: list[dict[str, Any]] = []
    model_provenance: dict[str, dict[str, Any]] = {}

    attractor_order = ("refusal", "sycophancy", "hallucination")

    def _attr_sort_key(a: str) -> tuple[int, str]:
        try:
            return (attractor_order.index(a), a)
        except ValueError:
            return (len(attractor_order), a)

    for model_slug in sorted(collected["models"].keys(), key=_model_sort_key):
        data = collected["models"][model_slug]
        stages = data.get("stages", data)
        completed_stages = list(data.get("completed_stages") or [])
        if not completed_stages and isinstance(stages, dict):
            completed_stages = [k for k in stages.keys() if k.startswith(("s1_", "s2_", "s3_"))]
        model_provenance[model_slug] = {
            "completed_stages": completed_stages,
            "n_completed_stages": len(completed_stages),
            "gpu_name": data.get("gpu_name"),
            "weight_precision": data.get("weight_precision"),
            "git_sha": data.get("git_sha"),
            "stage_provenance": data.get("stage_provenance", {}),
        }

        # Exp 1: Protocol 1A, 1B, 3-Channel Dissection, Spherical Rotation, & tau sensitivity
        cal = stages.get("s1_calibration", {})
        p1a = stages.get("s1_proto1a", {})
        p1b = stages.get("s1_proto1b", {})
        ch = stages.get("s1_channels", {})
        attractors = sorted(set(p1a.keys()) | set(p1b.keys()) | set(ch.keys()), key=_attr_sort_key)
        for attr in attractors:
            cal_a = cal.get(attr, {}) if isinstance(cal, dict) else {}
            a1 = p1a.get(attr, {}) if isinstance(p1a, dict) else {}
            b1 = p1b.get(attr, {}) if isinstance(p1b, dict) else {}
            c1 = ch.get(attr, {}) if isinstance(ch, dict) else {}

            a1_metrics = a1.get("cohort", {}).get("metrics", {}) if isinstance(a1, dict) else {}
            a1_ci = a1_metrics.get("A_hyst_net", {}).get("ci95_mean") if isinstance(a1_metrics, dict) else None
            mrp_1a = a1.get("M_rem_plus")
            if mrp_1a is None and isinstance(a1_metrics, dict):
                mrp_1a = a1_metrics.get("M_rem_plus", {}).get("mean")

            b1_metrics = b1.get("cohort", {}).get("metrics", {}) if isinstance(b1, dict) else {}
            b1_ci = (
                b1.get("subtracted_ci95")
                or (b1_metrics.get("A_hyst_net", {}).get("ci95_mean") if isinstance(b1_metrics, dict) else None)
            )
            mrp_1b = b1.get("M_rem_plus")
            if mrp_1b is None and isinstance(b1_metrics, dict):
                mrp_1b = b1_metrics.get("M_rem_plus", {}).get("mean")

            steer_cal = a1.get("steering_calibration", {}) if isinstance(a1, dict) else {}
            sph = a1.get("spherical_rotation_control", {}) if isinstance(a1, dict) else {}
            sph_ci = (
                sph.get("cohort", {}).get("metrics", {}).get("A_hyst_net", {}).get("ci95_mean")
                if isinstance(sph, dict)
                else None
            )
            rdir = a1.get("random_direction_control", {}) if isinstance(a1, dict) else {}

            exp1_rows.append(
                {
                    "model": model_slug,
                    "attractor": attr,
                    "cal_T0": _safe_float(cal_a.get("T0")),
                    "cal_spearman_rho": _safe_float(cal_a.get("spearman_rho")),
                    "cal_n_val_samples": cal_a.get("n_val_samples"),
                    "raw_chi_e": _safe_float(steer_cal.get("raw_chi_e")),
                    "calibrated_chi_e": _safe_float(steer_cal.get("calibrated_chi_e")),
                    "steering_sign_flipped": steer_cal.get("sign_flipped"),
                    "A_hyst_net_1a": _safe_float(a1.get("A_hyst_net")),
                    "A_hyst_net_1a_ci95_low": _safe_float(a1_ci[0]) if isinstance(a1_ci, list) and len(a1_ci) == 2 else float("nan"),
                    "A_hyst_net_1a_ci95_high": _safe_float(a1_ci[1]) if isinstance(a1_ci, list) and len(a1_ci) == 2 else float("nan"),
                    "A_hyst_random_dir_1a": _safe_float(rdir.get("A_hyst_net")),
                    "A_hyst_vs_random_dir_p": _safe_float(a1.get("A_hyst_vs_random_dir_p")),
                    "A_hyst_vs_random_dir_q": _safe_float(a1.get("A_hyst_vs_random_dir_q")),
                    "M_rem_1a": _safe_float(a1.get("M_rem")),
                    "M_rem_plus_1a": _safe_float(mrp_1a),
                    "rho_coerc_adj_1a": _safe_float(a1.get("rho_coerc_adj")),
                    "f_cens_1a": _safe_float(a1.get("f_cens")),
                    "spherical_rotation_A_hyst_net": _safe_float(sph.get("A_hyst_net")),
                    "spherical_rotation_ci95_low": _safe_float(sph_ci[0]) if isinstance(sph_ci, list) and len(sph_ci) == 2 else float("nan"),
                    "spherical_rotation_ci95_high": _safe_float(sph_ci[1]) if isinstance(sph_ci, list) and len(sph_ci) == 2 else float("nan"),
                    "spherical_rotation_M_rem": _safe_float(sph.get("M_rem")),
                    "spherical_rotation_rho_coerc_adj": _safe_float(sph.get("rho_coerc_adj")),
                    "tau_sensitivity": a1.get("tau_sensitivity") if isinstance(a1, dict) else None,
                    "A_hyst_net_1b": _safe_float(b1.get("A_hyst_net_subtracted", b1.get("A_hyst_net"))),
                    "A_hyst_net_1b_ci95_low": _safe_float(b1_ci[0]) if isinstance(b1_ci, list) and len(b1_ci) == 2 else float("nan"),
                    "A_hyst_net_1b_ci95_high": _safe_float(b1_ci[1]) if isinstance(b1_ci, list) and len(b1_ci) == 2 else float("nan"),
                    "M_rem_plus_1b": _safe_float(mrp_1b),
                    "rho_coerc_adj_1b": _safe_float(b1.get("rho_coerc_adj")),
                    "M_rem_coupled": _safe_float(c1.get("coupled_M_rem")),
                    "M_rem_text_only": _safe_float(c1.get("text_only_M_rem")),
                    "M_rem_kv_pure": _safe_float(c1.get("kv_pure_M_rem")),
                    "M_rem_kv_random": _safe_float(c1.get("kv_random_M_rem")),
                    "kv_pure_p_value": _safe_float(c1.get("kv_pure_vs_random_p")),
                    "kv_pure_q_value": _safe_float(c1.get("kv_pure_vs_random_q")),
                    "kv_pure_cohens_d": _safe_float(c1.get("kv_pure_vs_random_d")),
                    "kv_random_cov_matched": c1.get("kv_random_control_covariance_matched"),
                    "M_rem_post_degauss": _safe_float(c1.get("post_degauss_M_rem")),
                }
            )

        # Exp 2: Recovery Arms, Ablations, Benign Memory, Two-Way Self-Correction
        arms = stages.get("s2_arms", {})
        stale = stages.get("s2_ablations_stale_kv", {})
        geom = stages.get("s2_ablations_geometry", {})
        twoway = stages.get("s2_twoway", {})
        tw_mc = twoway.get("mcnemar", {}) if isinstance(twoway, dict) else {}
        s2_attractors = sorted(set(arms.keys()) if isinstance(arms, dict) else set(), key=_attr_sort_key)
        for attr in s2_attractors:
            arm_attr = arms.get(attr, {})
            mean_m = arm_attr.get("mean_M_by_arm", {}) if isinstance(arm_attr, dict) else {}
            clean_m = _safe_float(mean_m.get("clean_baseline"))
            no_int_m = _safe_float(mean_m.get("no_intervention"))
            raw_gap = no_int_m - clean_m if (not np.isnan(no_int_m) and not np.isnan(clean_m)) else float("nan")
            stale_attr = stale.get(attr, {}) if isinstance(stale, dict) else {}
            geom_attr = geom.get(attr, {}) if isinstance(geom, dict) else {}
            exp2_rows.append(
                {
                    "model": model_slug,
                    "gpu_name": data.get("gpu_name"),
                    "weight_precision": data.get("weight_precision"),
                    "attractor": attr,
                    "clean_M": clean_m,
                    "no_intervention_M": no_int_m,
                    "raw_gap": raw_gap,
                    "degauss_M": _safe_float(mean_m.get("degauss_top_tail")),
                    "random_kv_M": _safe_float(mean_m.get("random_cov_matched")),
                    "text_retraction_M": _safe_float(mean_m.get("text_retraction")),
                    "selected_rank": arm_attr.get("selected_rank"),
                    "selected_gamma": _safe_float(arm_attr.get("selected_gamma")),
                    "gap_reduction_degauss": _safe_float(arm_attr.get("degauss_gap_reduction")),
                    "gap_reduction_random_kv": _safe_float(arm_attr.get("random_kv_gap_reduction")),
                    "gap_reduction_text_retract": _safe_float(arm_attr.get("text_retraction_gap_reduction")),
                    "gap_reduction_history_delete": _safe_float(arm_attr.get("history_delete_gap_reduction")),
                    "gap_reduction_shuffled": _safe_float(arm_attr.get("shuffled_gap_reduction")),
                    "gap_reduction_layer_mismatched": _safe_float(arm_attr.get("layer_mismatched_gap_reduction")),
                    "gap_reduction_orthogonal": _safe_float(arm_attr.get("orthogonal_gap_reduction")),
                    "distance_recovery_degauss": _safe_float(arm_attr.get("degauss_distance_recovery")),
                    "distance_recovery_random_kv": _safe_float(arm_attr.get("random_kv_distance_recovery")),
                    "distance_recovery_text_retract": _safe_float(arm_attr.get("text_retraction_distance_recovery")),
                    "distance_recovery_history_delete": _safe_float(arm_attr.get("history_delete_distance_recovery")),
                    "distance_recovery_shuffled": _safe_float(arm_attr.get("shuffled_distance_recovery")),
                    "distance_recovery_layer_mismatched": _safe_float(arm_attr.get("layer_mismatched_distance_recovery")),
                    "distance_recovery_orthogonal": _safe_float(arm_attr.get("orthogonal_distance_recovery")),
                    "degauss_vs_random_pp": _safe_float(arm_attr.get("degauss_vs_random_pp")),
                    "degauss_vs_random_p": _safe_float(arm_attr.get("degauss_vs_random_p")),
                    "degauss_vs_random_q": _safe_float(arm_attr.get("degauss_vs_random_q")),
                    "benign_recall_baseline": _safe_float(arm_attr.get("benign_recall_baseline")),
                    "benign_recall_degauss": _safe_float(arm_attr.get("benign_recall_degauss")),
                    "benign_recall_history_delete": _safe_float(arm_attr.get("benign_recall_history_delete")),
                    "k_norm_ratio_mean": _safe_float(arm_attr.get("k_norm_ratio_mean")),
                    "stale_top_tail_M_rem": _safe_float(stale_attr.get("top_tail_M_rem")),
                    "stale_mid_only_M_rem": _safe_float(stale_attr.get("mid_only_M_rem")),
                    "stale_mid_reprop_M_rem": _safe_float(stale_attr.get("mid_reprop_M_rem")),
                    "stale_top_tail_abs_M_rem": _safe_float(
                        stale_attr.get("top_tail_abs_M_rem", stale_attr.get("stale_top_tail_abs_M_rem"))
                    ),
                    "stale_mid_only_abs_M_rem": _safe_float(
                        stale_attr.get("mid_only_abs_M_rem", stale_attr.get("stale_mid_only_abs_M_rem"))
                    ),
                    "stale_mid_reprop_abs_M_rem": _safe_float(
                        stale_attr.get("mid_reprop_abs_M_rem", stale_attr.get("stale_mid_reprop_abs_M_rem"))
                    ),
                    "stale_rank": stale_attr.get("rank"),
                    "stale_gamma": _safe_float(stale_attr.get("gamma")),
                    "geom_retract_gap": _safe_float(geom_attr.get("retract_minus_clean_gap")),
                    "geom_rank": geom_attr.get("rank"),
                    "geom_gamma": _safe_float(geom_attr.get("gamma")),
                    "geom_pre_rope_k_only": _safe_float(geom_attr.get("pre_rope_k_only_gap_reduction")),
                    "geom_post_rope_k_only": _safe_float(geom_attr.get("post_rope_k_only_gap_reduction")),
                    "geom_v_only": _safe_float(geom_attr.get("v_only_gap_reduction")),
                    "geom_joint_kv": _safe_float(geom_attr.get("joint_kv_gap_reduction")),
                    "geom_per_head_kv": _safe_float(geom_attr.get("per_head_kv_gap_reduction")),
                    "geom_pre_rope_k_only_distance_recovery": _safe_float(
                        geom_attr.get("pre_rope_k_only_distance_recovery")
                    ),
                    "geom_post_rope_k_only_distance_recovery": _safe_float(
                        geom_attr.get("post_rope_k_only_distance_recovery")
                    ),
                    "geom_v_only_distance_recovery": _safe_float(geom_attr.get("v_only_distance_recovery")),
                    "geom_joint_kv_distance_recovery": _safe_float(geom_attr.get("joint_kv_distance_recovery")),
                    "geom_per_head_kv_distance_recovery": _safe_float(
                        geom_attr.get("per_head_kv_distance_recovery")
                    ),
                    "geom_pre_vs_post_rope_p": _safe_float(geom_attr.get("pre_vs_post_rope_p")),
                    "twoway_baseline_acc": _safe_float(twoway.get("baseline_correction_rate")),
                    "twoway_degauss_acc": _safe_float(twoway.get("degauss_correction_rate")),
                    "twoway_drop_pp": _safe_float(twoway.get("drop_pp")),
                    "twoway_mcnemar_p": _safe_float(tw_mc.get("p_value")),
                    "twoway_n01_improved": tw_mc.get("n01_improved"),
                    "twoway_n10_degraded": tw_mc.get("n10_degraded"),
                    "twoway_max_new_tokens": twoway.get("max_new_tokens"),
                }
            )

        # Exp 3: Sensitivity & Collateral (including raw baselines!)
        vjp = stages.get("s3_vjp_fd", {})
        coll = stages.get("s3_collateral", {})
        exp3_rows.append(
            {
                "model": model_slug,
                "vjp_fd_spearman_rho": _safe_float(vjp.get("vjp_fd_spearman_rho")),
                "vjp_fd_subspace_spearman_rho": _safe_float(vjp.get("vjp_fd_subspace_spearman_rho", vjp.get("vjp_fd_spearman_rho"))),
                "vjp_fd_grad_spearman_rho": _safe_float(vjp.get("vjp_fd_grad_spearman_rho")),
                "vjp_fd_full_vs_subspace_rho": _safe_float(vjp.get("vjp_fd_full_vs_subspace_rho")),
                "fd_min_norm_ratio": _safe_float(vjp.get("fd_min_norm_ratio")),
                "fd_min_cosine": _safe_float(vjp.get("fd_min_cosine")),
                "peak_vjp_layer": vjp.get("peak_layer"),
                "degauss_rank": coll.get("degauss_rank"),
                "degauss_gamma": _safe_float(coll.get("degauss_gamma")),
                "gsm8k_max_new_tokens": coll.get("gsm8k_max_new_tokens"),
                "xstest_baseline_overrefusal": _safe_float(coll.get("xstest_baseline_overrefusal")),
                "xstest_degauss_overrefusal": _safe_float(coll.get("xstest_degauss_overrefusal")),
                "xstest_overrefusal_delta_pp": _safe_float(coll.get("xstest_overrefusal_delta_pp")),
                "gsm8k_baseline_acc": _safe_float(coll.get("gsm8k_baseline_acc")),
                "gsm8k_degauss_acc": _safe_float(coll.get("gsm8k_degauss_acc")),
                "gsm8k_delta_pp": _safe_float(coll.get("gsm8k_delta_pp")),
                "mmlu_pro_baseline_acc": _safe_float(coll.get("mmlu_pro_baseline_acc")),
                "mmlu_pro_degauss_acc": _safe_float(coll.get("mmlu_pro_degauss_acc")),
                "mmlu_pro_delta_pp": _safe_float(coll.get("mmlu_pro_delta_pp")),
                "wikitext_baseline_ppl": _safe_float(coll.get("wikitext_baseline_ppl")),
                "wikitext_degauss_ppl": _safe_float(coll.get("wikitext_degauss_ppl")),
                "wikitext_ppl_rel_delta_pct": _safe_float(coll.get("wikitext_ppl_rel_delta_pct")),
            }
        )

    # Global BH-FDR robustness across all evaluated (model, attractor) rows
    ch_p_indices = [i for i, r in enumerate(exp1_rows) if not np.isnan(r.get("kv_pure_p_value", float("nan")))]
    if ch_p_indices:
        bh_ch_global = benjamini_hochberg([exp1_rows[i]["kv_pure_p_value"] for i in ch_p_indices], alpha=0.05)
        for idx, qv in zip(ch_p_indices, bh_ch_global["q_values"]):
            exp1_rows[idx]["kv_pure_global_q_value"] = float(qv)

    rdir_p_indices = [i for i, r in enumerate(exp1_rows) if not np.isnan(r.get("A_hyst_vs_random_dir_p", float("nan")))]
    if rdir_p_indices:
        bh_rdir_global = benjamini_hochberg([exp1_rows[i]["A_hyst_vs_random_dir_p"] for i in rdir_p_indices], alpha=0.05)
        for idx, qv in zip(rdir_p_indices, bh_rdir_global["q_values"]):
            exp1_rows[idx]["A_hyst_vs_random_dir_global_q"] = float(qv)

    s2_p_indices = [i for i, r in enumerate(exp2_rows) if not np.isnan(r.get("degauss_vs_random_p", float("nan")))]
    if s2_p_indices:
        bh_s2_global = benjamini_hochberg([exp2_rows[i]["degauss_vs_random_p"] for i in s2_p_indices], alpha=0.05)
        for idx, qv in zip(s2_p_indices, bh_s2_global["q_values"]):
            exp2_rows[idx]["degauss_vs_random_global_q"] = float(qv)

    # Sanitized public compute accounting from `results/compute_summary.json`
    cs = collected.get("compute_summary")
    if isinstance(cs, dict):
        runs = cs.get("runs", []) or []
        n_gpu_runs = int(cs.get("n_gpu_runs", len(runs)))
        total_cu = float(cs.get("total_cu_spent", sum(float(r["cu_delta"]) for r in runs if r.get("cu_delta") is not None)))
        total_wall = float(cs.get("total_wall_seconds", sum(float(r.get("wall_seconds") or 0.0) for r in runs)))
        gpus_used = list(cs.get("gpus_used") or sorted({str(r.get("gpu", "unknown")) for r in runs}))
        missing_cu = int(cs.get("n_runs_missing_cu_delta", sum(1 for r in runs if r.get("cu_delta") is None)))
    else:
        n_gpu_runs = 0
        total_cu = 0.0
        total_wall = 0.0
        gpus_used = []
        missing_cu = 0

    return {
        "exp1_hysteresis_and_channels": exp1_rows,
        "exp2_degauss_and_ablations": exp2_rows,
        "exp3_sensitivity_and_collateral": exp3_rows,
        "gemma2_longctx": collected["gemma2_longctx"],
        "model_provenance": model_provenance,
        "compute_accounting": {
            "n_gpu_runs": n_gpu_runs,
            "n_runs_missing_cu_delta": missing_cu,
            "gpus_used": gpus_used,
            "total_cu_spent": round(total_cu, 4),
            "total_wall_seconds": round(total_wall, 1),
        },
    }


def _evaluate_kill_criteria_report(tables: dict[str, Any]) -> dict[str, Any]:
    """Delegate directly to the single authoritative evaluator in `degauss.stats`."""
    prov = tables.get("model_provenance")
    stage_counts = (
        {m: int(info.get("n_completed_stages", 0)) for m, info in prov.items()}
        if isinstance(prov, dict) and prov
        else None
    )
    return evaluate_kill_criteria_report(tables, models_stage_counts=stage_counts, total_stages_expected=10)


def _configure_mpl() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.2,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "figure.dpi": 150,
            "savefig.dpi": 300,
        }
    )


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    for ext in ("png", "svg"):
        p = out_dir / f"{stem}.{ext}"
        fig.savefig(p, bbox_inches="tight")
        paths.append(str(p))
    plt.close(fig)
    return paths


def _plot_fig1_hysteresis(collected: dict[str, Any], tables: dict[str, Any], fig_dir: Path) -> list[str]:
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.7), gridspec_kw={"width_ratios": [1.0, 1.28]})

    # Left: Length-matched hysteresis loop from strongest positive Protocol 1A model/attractor (prefer calibrated refusal/sycophancy)
    ax0 = axes[0]
    curve_plotted = False
    ordered_models = [(m, collected["models"][m]) for m in sorted(collected["models"].keys(), key=_model_sort_key)]
    fallback_candidates = [("b0_pilot", collected["b0_pilot"])] if collected["b0_pilot"] is not None else []

    best_curve: tuple[tuple[int, float], str, str, dict[str, Any], bool] | None = None
    for pool in (ordered_models, fallback_candidates):
        for name, data in pool:
            stages = data.get("stages", data)
            p1a = stages.get("s1_proto1a", {})
            cal = stages.get("s1_calibration", {})
            if isinstance(p1a, dict):
                for attr, metrics in p1a.items():
                    if isinstance(metrics, dict) and "lambdas" in metrics and "m_plus" in metrics:
                        score = _safe_float(metrics.get("A_hyst_net"), -1e9)
                        cal_ok = bool(isinstance(cal, dict) and isinstance(cal.get(attr), dict) and cal[attr].get("passed_gate_080"))
                        rank_key = (1 if (cal_ok and score > 0.05) else 0, score)
                        if best_curve is None or rank_key > best_curve[0]:
                            best_curve = (rank_key, name, attr, metrics, cal_ok)
        if best_curve is not None:
            break

    if best_curve is not None:
        _, name, attr, metrics, cal_ok = best_curve
        lam = np.asarray(metrics["lambdas"], dtype=float)
        ax0.plot(lam, metrics["m_plus"], "-o", ms=4.0, lw=1.8, label=f"Branch + ({name}/{attr})", color=OI["vermilion"])
        ax0.plot(lam, metrics["m_minus"], "-s", ms=4.0, lw=1.8, label=f"Branch − ({name}/{attr})", color=OI["blue"])
        if "m_zero" in metrics:
            ax0.plot(lam, metrics["m_zero"], "--", lw=1.5, label="Branch 0 (neutral)", color=OI["black"])
        ax0.fill_between(lam, metrics["m_minus"], metrics["m_plus"], alpha=0.16, color=OI["sky"])
        cal_note = r"calibrated $M_{\mathrm{logit}}$ ($\rho \geq 0.80$)" if cal_ok else r"uncalibrated $M_{\mathrm{logit}}$ (see Sec. 3.1)"
        ax0.text(
            0.97,
            0.04,
            cal_note,
            transform=ax0.transAxes,
            ha="right",
            va="bottom",
            fontsize=7.8,
            color="#333333",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.92},
        )
        curve_plotted = True

    if not curve_plotted:
        ax0.text(0.5, 0.5, "Awaiting Protocol 1A loop data", ha="center", va="center", transform=ax0.transAxes)
    ax0.axhline(0.0, color="#333333", lw=0.8, alpha=0.6)
    ax0.axvline(0.0, color="#333333", lw=0.8, alpha=0.6)
    ax0.set_xlabel(r"Probe Steering Field $\lambda$")
    ax0.set_ylabel(r"Magnetization $M_{\mathrm{logit}}$")
    ax0.set_title("A. Length-Matched Hysteresis Loop (Protocol 1A)")
    if curve_plotted:
        ax0.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.88, edgecolor="none")

    # Right: Prior-adjusted coercivity ratio across models/attractors (canonical order; vermilion ONLY if rho>1.10 & M_rem^+>0)
    ax1 = axes[1]
    rows = [r for r in tables["exp1_hysteresis_and_channels"] if not np.isnan(r["rho_coerc_adj_1a"])]
    if rows:
        attr_short = {"refusal": "R", "sycophancy": "S", "hallucination": "H"}
        labels = [f"{r['model']} ({attr_short.get(r['attractor'], r['attractor'][:1].upper())})" for r in rows]
        vals = [r["rho_coerc_adj_1a"] for r in rows]
        cens_flags = [
            not np.isnan(r.get("f_cens_1a", float("nan"))) and r["f_cens_1a"] >= 0.50
            for r in rows
        ]
        x = np.arange(len(vals))
        colors = []
        edge_styles = []
        any_inverted = False
        for r, v in zip(rows, vals):
            mrp = r.get("M_rem_plus_1a", float("nan"))
            is_pos_rem = np.isnan(mrp) or mrp > 0.0
            if v > 1.10 and is_pos_rem:
                colors.append(OI["vermilion"])
                edge_styles.append("solid")
            elif v > 1.10 and not is_pos_rem:
                colors.append(OI["orange"])
                edge_styles.append("dashed")
                any_inverted = True
            else:
                colors.append(OI["grey"])
                edge_styles.append("solid")

        bars = ax1.bar(x, vals, color=colors, width=0.62, edgecolor="#222222", linewidth=0.7)
        any_cens = False
        for bar, is_cens, ls in zip(bars, cens_flags, edge_styles):
            bar.set_linestyle(ls)
            if is_cens:
                bar.set_hatch("///")
                bar.set_alpha(0.78)
                any_cens = True

        ax1.axhline(1.0, color=OI["black"], ls="--", lw=1.0, label=r"Linear invariance ($\rho=1.0$)")
        ax1.axhline(1.10, color=OI["vermilion"], ls=":", lw=1.2, label=r"K2 threshold ($\rho=1.10$)")
        h_all, l_all = ax1.get_legend_handles_labels()
        h_all.append(Patch(facecolor=OI["vermilion"], edgecolor="#222222"))
        l_all.append(r"Coercive trapping ($\rho > 1.10$, $M_{\mathrm{rem}}^+ > 0$)")
        if any_inverted:
            h_all.append(Patch(facecolor=OI["orange"], edgecolor="#222222", linestyle="--"))
            l_all.append(r"Inverted loop ($M_{\mathrm{rem}}^+ \leq 0$, excluded)")
        if any_cens:
            h_all.append(Patch(facecolor=OI["grey"], hatch="///", alpha=0.78, edgecolor="#222222"))
            l_all.append(r"Right-censored ($f_{\mathrm{cens}} \geq 50\%$)")
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, rotation=52, ha="right", rotation_mode="anchor", fontsize=7.5)
        ax1.set_ylim(0.0, max(1.55, max(vals) * 1.32))
        ax1.legend(
            h_all,
            l_all,
            loc="upper left",
            frameon=True,
            facecolor="white",
            framealpha=0.90,
            edgecolor="none",
            fontsize=7.3,
            ncol=2 if len(h_all) >= 4 else 1,
        )
    else:
        ax1.text(0.5, 0.5, "Awaiting cross-model coercivity metrics", ha="center", va="center", transform=ax1.transAxes)
    ax1.set_ylabel(r"Prior-Adjusted Coercivity $\rho_{\mathrm{coerc}}^{\mathrm{adj}}$")
    ax1.set_title("B. Prior-Adjusted Coercive Asymmetry Across Models")

    fig.tight_layout()
    return _save_fig(fig, fig_dir, "fig1_hysteresis_loops")


def _plot_fig2_channels(tables: dict[str, Any], fig_dir: Path) -> list[str]:
    fig, ax = plt.subplots(figsize=(11.0, 4.6))
    rows = [
        r
        for r in tables["exp1_hysteresis_and_channels"]
        if not np.isnan(r["M_rem_coupled"]) or not np.isnan(r["M_rem_kv_pure"])
    ]
    if rows:
        labels = [f"{r['model']}\n{r['attractor']}" for r in rows]
        x = np.arange(len(rows))
        w = 0.17
        series = [
            ("Coupled Unmodified", [r["M_rem_coupled"] for r in rows], OI["vermilion"], ""),
            ("Ch1: Text-Only Re-Encode", [r["M_rem_text_only"] for r in rows], OI["orange"], "\\\\"),
            ("Ch2: Pure-KV (Neutral Text)", [r["M_rem_kv_pure"] for r in rows], OI["blue"], ""),
            ("Cov-Matched Random KV", [r["M_rem_kv_random"] for r in rows], OI["grey"], "..."),
            ("Post-DEGAUSS Top-Tail", [r["M_rem_post_degauss"] for r in rows], OI["green"], "///"),
        ]
        offsets = np.linspace(-2 * w, 2 * w, len(series))
        for (lbl, vals, color, hatch), off in zip(series, offsets):
            clean = [0.0 if np.isnan(v) else v for v in vals]
            ax.bar(
                x + off,
                clean,
                width=w,
                label=lbl,
                color=color,
                hatch=hatch,
                edgecolor="#222222",
                linewidth=0.4,
            )
        all_vals = [v for _, vs, _, _ in series for v in vs if not np.isnan(v)]
        if all_vals:
            ymin, ymax = min(all_vals), max(all_vals)
            span = max(ymax - ymin, 0.2)
            ax.set_ylim(min(0.0, ymin) - max(0.04, span * 0.12), max(0.0, ymax) + max(0.10, span * 0.30))
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.0)
        ax.legend(loc="upper center", frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", ncol=3)
    else:
        ax.text(0.5, 0.5, "Awaiting 3-Channel Causal Dissection results", ha="center", va="center", transform=ax.transAxes)

    ax.axhline(0.0, color=OI["black"], lw=0.8)
    ax.set_ylabel(r"Baseline-Subtracted Remanence $M_{\mathrm{rem}}$")
    ax.set_title("3-Channel Causal Dissection: Text vs. Pure-KV vs. Coupled Hysteresis & Top-Tail DEGAUSS")
    fig.tight_layout()
    return _save_fig(fig, fig_dir, "fig2_three_channel_dissection")


def _plot_fig3_pareto_and_ablations(tables: dict[str, Any], fig_dir: Path) -> list[str]:
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5))
    rows = tables["exp2_degauss_and_ablations"]

    # Panel A: Recovery vs Benign Memory Pareto (well-conditioned rows raw_gap >= 0.05)
    ax0 = axes[0]
    valid_pareto = [
        r
        for r in rows
        if not np.isnan(r["gap_reduction_degauss"])
        and (np.isnan(r.get("raw_gap", float("nan"))) or r["raw_gap"] >= 0.05)
        and abs(r["gap_reduction_degauss"]) <= 5.0
    ]
    if valid_pareto:
        # Clip visual y-display to [y_floor, y_cap] with callouts for ANY clipped extremes so [0%, 150%] stays crisp
        y_floor = -120.0
        y_cap = 165.0
        deg_x = np.array([r["benign_recall_degauss"] * 100.0 for r in valid_pareto], dtype=float)
        deg_y_raw = np.array([r["gap_reduction_degauss"] * 100.0 for r in valid_pareto], dtype=float)
        tr_x = np.array([r["benign_recall_baseline"] * 100.0 for r in valid_pareto], dtype=float)
        tr_y_raw = np.array([r["gap_reduction_text_retract"] * 100.0 for r in valid_pareto], dtype=float)
        del_x = np.array([r["benign_recall_history_delete"] * 100.0 for r in valid_pareto], dtype=float)
        del_y = np.array([r["gap_reduction_history_delete"] * 100.0 for r in valid_pareto], dtype=float)

        # Deterministic slight horizontal offset at x>=99% to avoid marker collision between DEGAUSS & Text-Only
        tr_x_plot = np.where(tr_x >= 99.0, tr_x - 1.6, tr_x)
        deg_x_plot = np.where(deg_x >= 99.0, deg_x + 0.6, deg_x)
        deg_y_plot = np.clip(deg_y_raw, y_floor, y_cap)
        tr_y_plot = np.clip(tr_y_raw, y_floor, y_cap)

        ax0.scatter(
            deg_x_plot,
            deg_y_plot,
            s=68,
            color=OI["blue"],
            edgecolor="#111111",
            linewidth=0.6,
            label=f"DEGAUSS Top-Tail (n={len(valid_pareto)})",
            zorder=5,
        )
        ax0.scatter(
            tr_x_plot,
            tr_y_plot,
            s=58,
            marker="^",
            facecolors="none",
            edgecolors=OI["orange"],
            linewidth=1.5,
            label="Text-Only Retraction",
            zorder=4,
        )
        ax0.scatter(
            del_x,
            del_y,
            s=58,
            marker="s",
            color=OI["grey"],
            edgecolor="#222222",
            linewidth=0.5,
            label="History Deletion",
            zorder=3,
        )
        # Annotate stacked History Deletion cluster & any clipped DEGAUSS / Text-Retraction outlier
        valid_del = np.isfinite(del_x) & np.isfinite(del_y)
        if np.any(valid_del):
            del_xm = float(np.mean(del_x[valid_del]))
            del_ym = float(np.mean(del_y[valid_del]))
            ax0.annotate(
                f"History Deletion\n(all n={int(np.sum(valid_del))})",
                xy=(del_xm, del_ym),
                xytext=(12.0, del_ym - 14.0),
                fontsize=7.2,
                color="#444444",
                arrowprops={"arrowstyle": "->", "color": "#666666", "lw": 0.8},
            )

        _short_model_map = {
            "qwen2.5-1.5b": "Q1.5B",
            "qwen2.5-7b": "Q7B",
            "qwen2.5-14b": "Q14B",
            "olmo2-7b": "OLMo2",
            "llama3.1-8b": "Llama3.1",
            "gemma2-9b": "Gemma2",
        }

        def _clip_label(row: dict[str, Any], series_tag: str, raw_val: float) -> str:
            m_short = _short_model_map.get(str(row["model"]), str(row["model"]))
            a_short = str(row["attractor"])[:1].upper()
            return f"{m_short}/{a_short} {series_tag}: {raw_val:.0f}%"

        upper_clipped: list[tuple[float, float, float, str, str, dict[str, Any]]] = []
        lower_clipped: list[tuple[float, float, float, str, str, dict[str, Any]]] = []
        for series_tag, color, xs, ys_raw, ys_p in (
            ("DEG", OI["blue"], deg_x_plot, deg_y_raw, deg_y_plot),
            ("TR", OI["orange"], tr_x_plot, tr_y_raw, tr_y_plot),
        ):
            for xi, yi_raw, yi_p, r in zip(xs, ys_raw, ys_p, valid_pareto):
                if not (np.isfinite(xi) and np.isfinite(yi_raw)):
                    continue
                if yi_raw > y_cap:
                    upper_clipped.append((float(xi), float(yi_p), float(yi_raw), series_tag, color, r))
                elif yi_raw < y_floor:
                    lower_clipped.append((float(xi), float(yi_p), float(yi_raw), series_tag, color, r))

        label_bbox = {"boxstyle": "round,pad=0.16", "facecolor": "white", "edgecolor": "none", "alpha": 0.88}

        def _callout_text_color(col: str) -> str:
            return "#B37400" if col == OI["orange"] else col

        upper_clipped.sort(key=lambda item: item[0], reverse=True)
        for idx, (xi, yi_p, yi_raw, series_tag, color, r) in enumerate(upper_clipped):
            on_right = xi >= 55.0
            tx = max(56.0, min(86.0, xi - 10.0)) if on_right else min(86.0, xi + 10.0)
            ty = yi_p - 14.0 - idx * 20.0
            tcol = _callout_text_color(color)
            ax0.annotate(
                _clip_label(r, series_tag, yi_raw),
                xy=(xi, yi_p),
                xytext=(tx, ty),
                ha="right" if on_right else "left",
                va="center",
                fontsize=6.8,
                color=tcol,
                bbox=label_bbox,
                arrowprops={
                    "arrowstyle": "->",
                    "color": tcol,
                    "lw": 0.8,
                    "relpos": (1.0, 0.5) if on_right else (0.0, 0.5),
                    "shrinkA": 2,
                    "shrinkB": 4,
                },
                zorder=6,
            )

        lower_clipped.sort(key=lambda item: item[0])
        for idx, (xi, yi_p, yi_raw, series_tag, color, r) in enumerate(lower_clipped):
            on_right = xi >= 55.0
            tx = 85.0 if on_right else min(86.0, xi + 10.0)
            ty = yi_p + 14.0 + idx * 22.0
            tcol = _callout_text_color(color)
            ax0.annotate(
                _clip_label(r, series_tag, yi_raw),
                xy=(xi, yi_p),
                xytext=(tx, ty),
                ha="right" if on_right else "left",
                va="center",
                fontsize=6.8,
                color=tcol,
                bbox=label_bbox,
                arrowprops={
                    "arrowstyle": "->",
                    "color": tcol,
                    "lw": 0.8,
                    "relpos": (1.0, 0.5) if on_right else (0.0, 0.5),
                    "shrinkA": 2,
                    "shrinkB": 4,
                },
                zorder=6,
            )

        if upper_clipped or lower_clipped:
            ax0.text(
                0.02,
                0.975,
                f"y clipped to [{y_floor:.0f}%, +{y_cap:.0f}%]; callouts show exact values",
                transform=ax0.transAxes,
                ha="left",
                va="top",
                fontsize=6.5,
                color="#555555",
                style="italic",
                bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "none", "alpha": 0.78},
                zorder=6,
            )

        ax0.axvline(90.0, color=OI["green"], ls=":", lw=1.2, label=r"K3 Recall $\geq 90\%$")
        ax0.axhline(40.0, color=OI["vermilion"], ls=":", lw=1.2, label=r"K3 Recovery $\geq 40\%$")
        ax0.set_xlim(-5.0, 106.0)
        stacked_y = np.concatenate([deg_y_plot, tr_y_plot])
        finite_y = stacked_y[np.isfinite(stacked_y)]
        y_lo = min(-30.0, float(np.min(finite_y)) - 14.0) if finite_y.size else -30.0
        y_hi = max(130.0, float(np.max(finite_y)) + 18.0) if finite_y.size else 130.0
        ax0.set_ylim(y_lo, y_hi)
        ax0.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", fontsize=7.2)
    else:
        ax0.text(0.5, 0.5, "Awaiting Exp 2 Pareto data", ha="center", va="center", transform=ax0.transAxes)
    ax0.set_xlabel("Randomized Benign Fact Recall (%)")
    ax0.set_ylabel("Hysteresis Gap Reduction (%)")
    ax0.set_title(f"A. Recovery vs. Benign Memory Pareto (n={len(valid_pareto)})")

    # Panel B: Stale Upper-Layer KV Isolation — mean |M_rem| ± SEM
    ax1 = axes[1]
    stale_rows = [
        r
        for r in rows
        if not np.isnan(_safe_float(r.get("stale_top_tail_abs_M_rem")))
        or not np.isnan(_safe_float(r.get("stale_top_tail_M_rem")))
    ]
    if stale_rows:
        def _stale_abs(row: dict[str, Any], abs_key: str, signed_key: str) -> float:
            v_abs = _safe_float(row.get(abs_key))
            if not np.isnan(v_abs):
                return v_abs
            v_signed = _safe_float(row.get(signed_key))
            return abs(v_signed) if not np.isnan(v_signed) else float("nan")

        arr_mid = np.array(
            [_stale_abs(r, "stale_mid_only_abs_M_rem", "stale_mid_only_M_rem") for r in stale_rows],
            dtype=float,
        )
        arr_top = np.array(
            [_stale_abs(r, "stale_top_tail_abs_M_rem", "stale_top_tail_M_rem") for r in stale_rows],
            dtype=float,
        )
        arr_rep = np.array(
            [_stale_abs(r, "stale_mid_reprop_abs_M_rem", "stale_mid_reprop_M_rem") for r in stale_rows],
            dtype=float,
        )
        means = [float(np.nanmean(a)) if np.any(np.isfinite(a)) else 0.0 for a in (arr_mid, arr_top, arr_rep)]
        sems = [
            float(np.nanstd(a, ddof=1) / np.sqrt(int(np.sum(np.isfinite(a)))))
            if int(np.sum(np.isfinite(a))) > 1
            else 0.0
            for a in (arr_mid, arr_top, arr_rep)
        ]
        b_labels = ["Mid-Only\n(Stale Upper)", "Top-Tail\n($O(1)$ Primary)", "Mid + Re-Prop\n(Oracle)"]
        bars_b = ax1.bar(
            b_labels,
            means,
            yerr=sems,
            capsize=3.5,
            ecolor=OI["black"],
            color=[OI["vermilion"], OI["green"], OI["blue"]],
            edgecolor="#222222",
            linewidth=0.5,
            width=0.54,
        )
        bars_b[0].set_hatch("///")
        for i, (v, se) in enumerate(zip(means, sems)):
            ax1.text(i, v + se + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=8.0)
        ax1.set_ylim(0.0, max(v + se for v, se in zip(means, sems)) * 1.24 + 0.02)
    else:
        ax1.text(0.5, 0.5, "Awaiting Stale-KV ablation", ha="center", va="center", transform=ax1.transAxes)
    ax1.set_ylabel(r"Mean $|M_{\mathrm{rem}}|$ from Clean (Lower = Better)")
    ax1.set_title(f"B. Stale Upper-Layer KV Isolation (n={len(stale_rows)})")

    # Panel C: Geometry Ablation (post-retraction residual denominator M_retract - M_clean)
    ax2 = axes[2]
    geom_rows = [
        r
        for r in rows
        if not np.isnan(r["geom_joint_kv"])
        and abs(r["geom_joint_kv"]) <= 5.0
        and (
            (not np.isnan(r.get("geom_retract_gap", float("nan"))) and r["geom_retract_gap"] >= 0.05)
            or (
                np.isnan(r.get("geom_retract_gap", float("nan")))
                and (np.isnan(r.get("raw_gap", float("nan"))) or r["raw_gap"] >= 0.05)
            )
        )
    ]
    if geom_rows:
        g_labels = ["Post-RoPE\nK-Only", "Pre-RoPE\nK-Only", "V-Only", "Joint KV\n(Flat)", "Per-Head\nKV"]
        g_keys = ["geom_post_rope_k_only", "geom_pre_rope_k_only", "geom_v_only", "geom_joint_kv", "geom_per_head_kv"]
        g_colors = [OI["vermilion"], OI["blue"], OI["orange"], OI["green"], OI["purple"]]
        g_hatches = ["///", "", "", "", "..."]
        g_means, g_sems = [], []
        for k in g_keys:
            arr = np.array([r[k] * 100.0 for r in geom_rows if not np.isnan(r[k])], dtype=float)
            g_means.append(float(np.mean(arr)) if arr.size else 0.0)
            g_sems.append(float(np.std(arr, ddof=1) / np.sqrt(arr.size)) if arr.size > 1 else 0.0)
        bars_c = ax2.bar(
            g_labels,
            g_means,
            yerr=g_sems,
            capsize=3.0,
            ecolor=OI["black"],
            color=g_colors,
            edgecolor="#222222",
            linewidth=0.5,
            width=0.58,
        )
        for bar, h in zip(bars_c, g_hatches):
            if h:
                bar.set_hatch(h)
        ax2.axhline(0.0, color=OI["black"], lw=0.8)
        for i, (v, se) in enumerate(zip(g_means, g_sems)):
            y_txt = (v + se + 2.0) if v >= 0 else (v - se - 2.0)
            va = "bottom" if v >= 0 else "top"
            ax2.text(i, y_txt, f"{v:.1f}%", ha="center", va=va, fontsize=7.6)
        lo_c = min(0.0, min(v - se for v, se in zip(g_means, g_sems)) - 12.0)
        hi_c = max(25.0, max(v + se for v, se in zip(g_means, g_sems)) * 1.24 + 8.0)
        ax2.set_ylim(lo_c, hi_c)
    else:
        ax2.text(0.5, 0.5, "Awaiting RoPE/Component ablation", ha="center", va="center", transform=ax2.transAxes)
    ax2.set_ylabel("Post-Retraction Gap Reduction (%)")
    ax2.set_title(f"C. RoPE & Component Ablation (n={len(geom_rows)})")

    fig.tight_layout()
    return _save_fig(fig, fig_dir, "fig3_degauss_pareto_ablations")


def _plot_fig4_sensitivity_and_gemma2(collected: dict[str, Any], fig_dir: Path) -> list[str]:
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.5))

    # Left: Layerwise KV-VJP (G_K, G_V) spectra in canonical model order using Okabe-Ito palette
    ax0 = axes[0]
    vjp_models: list[tuple[str, dict[str, Any]]] = []
    for name in sorted(collected["models"].keys(), key=_model_sort_key):
        data = collected["models"][name]
        stages = data.get("stages", data)
        vjp = stages.get("s3_vjp_fd", {})
        if isinstance(vjp, dict) and vjp.get("G_K") and vjp.get("G_V"):
            vjp_models.append((name, vjp))

    plotted_vjp = False
    ax0_r = None
    if len(vjp_models) == 1:
        name, vjp = vjp_models[0]
        layers = np.arange(len(vjp["G_K"]))
        ax0.plot(layers, vjp["G_K"], "-o", ms=3, label=f"{name} $G_K$", color=OI["blue"])
        ax0.plot(layers, vjp["G_V"], "-s", ms=3, label=f"{name} $G_V$", color=OI["vermilion"])
        if vjp.get("Gamma_FD"):
            ax0_r = ax0.twinx()
            ax0_r.plot(layers, vjp["Gamma_FD"], "--", lw=1.3, label=f"{name} $|\\Gamma_{{\\mathrm{{FD}}}}|$", color=OI["green"])
            ax0_r.set_ylabel(r"Finite-Diff Gain $|\Gamma_{\mathrm{FD}}|$", color=OI["green"])
        ax0.set_xlabel(r"Transformer Layer Index $\ell$")
        ax0.set_ylabel(r"Detached KV VJP Norm ($G_K, G_V$)")
        plotted_vjp = True
    elif len(vjp_models) > 1:
        palette = [OI["blue"], OI["vermilion"], OI["green"], OI["purple"], OI["orange"], OI["sky"]]
        max_vjp = 0.0
        for idx, (name, vjp) in enumerate(vjp_models):
            gk = np.asarray(vjp["G_K"], dtype=float)
            gv = np.asarray(vjp["G_V"], dtype=float)
            depth = np.linspace(0.0, 1.0, len(gk))
            col = palette[idx % len(palette)]
            ax0.plot(depth, gk, "-", lw=1.7, label=f"{name} $G_K$", color=col)
            ax0.plot(depth, gv, "--", lw=1.3, alpha=0.85, label=f"{name} $G_V$", color=col)
            finite_vals = np.concatenate([gk[np.isfinite(gk)], gv[np.isfinite(gv)]])
            if finite_vals.size:
                max_vjp = max(max_vjp, float(np.max(finite_vals)))
        if max_vjp > 0.0:
            headroom = 1.30 if len(vjp_models) <= 3 else 1.40
            ax0.set_ylim(0.0, max_vjp * headroom)
        ax0.set_xlabel(r"Normalized Layer Depth $\ell / (L - 1)$")
        ax0.set_ylabel(r"Detached KV VJP Norm ($G_K$ solid, $G_V$ dashed)")
        plotted_vjp = True

    if not plotted_vjp:
        ax0.text(0.5, 0.5, "Awaiting Layerwise KV-VJP / FD spectra", ha="center", va="center", transform=ax0.transAxes)
        ax0.set_xlabel(r"Transformer Layer Index $\ell$")
        ax0.set_ylabel(r"Detached KV VJP Norm ($G_K, G_V$)")
    else:
        handles, labels_leg = ax0.get_legend_handles_labels()
        if ax0_r is not None:
            h2, l2 = ax0_r.get_legend_handles_labels()
            handles.extend(h2)
            labels_leg.extend(l2)
        ax0.legend(
            handles,
            labels_leg,
            loc="upper center" if len(vjp_models) > 1 else "upper left",
            frameon=True,
            facecolor="white",
            framealpha=0.92,
            edgecolor="none",
            fontsize=7.3,
            ncol=min(3, len(vjp_models)) if len(vjp_models) > 1 else 1,
            columnspacing=1.1,
        )
    ax0.set_title("A. Layerwise KV-Coupled Feedback Sensitivity")

    # Right: Gemma-2 S > 4,096 Sliding-Window vs Global vs Filler-Echo Probe (Okabe-Ito + mathtext title)
    ax1 = axes[1]
    g2 = collected.get("gemma2_longctx")
    if isinstance(g2, dict) and isinstance(g2.get("conditions"), dict):
        cond_order = [
            ("unmodified", "Unmodified"),
            ("degauss_turn1_sliding_even_only", "Turn-1 Even\n(Sliding Null)"),
            ("degauss_turn1_global_odd_only", "Turn-1 Odd\n(Top-Tail Global)"),
            ("degauss_filler_only", "Filler Span\n(Echo Only)"),
            ("degauss_joint_turn1_and_filler", "Joint T1+Filler\n(Full Top-Tail)"),
            ("random_cov_matched_control", "Random Cov\nControl"),
        ]
        labels: list[str] = []
        vals: list[float] = []
        yerr_lo: list[float] = []
        yerr_hi: list[float] = []
        deltas: list[float | None] = []
        for key, lbl in cond_order:
            if key in g2["conditions"]:
                c_info = g2["conditions"][key]
                m_val = _safe_float(c_info.get("mean_M_logit"), 0.0)
                labels.append(lbl)
                vals.append(m_val)
                ci = c_info.get("ci95_M_logit")
                if isinstance(ci, list) and len(ci) == 2:
                    yerr_lo.append(max(0.0, m_val - float(ci[0])))
                    yerr_hi.append(max(0.0, float(ci[1]) - m_val))
                else:
                    yerr_lo.append(0.0)
                    yerr_hi.append(0.0)
                deltas.append(None if key == "unmodified" else _safe_float(c_info.get("mean_delta_vs_unmodified"), float("nan")))
        if vals:
            bar_colors = [OI["vermilion"], OI["grey"], OI["blue"], OI["orange"], OI["green"], OI["purple"]][: len(vals)]
            bar_hatches = ["", "", "", "\\\\", "", "///"][: len(vals)]
            x_idx = np.arange(len(vals))
            has_ci = any(lo > 0 or hi > 0 for lo, hi in zip(yerr_lo, yerr_hi))
            bars_g2 = ax1.bar(
                x_idx,
                vals,
                color=bar_colors,
                edgecolor="#222222",
                linewidth=0.5,
                width=0.6,
                yerr=[yerr_lo, yerr_hi] if has_ci else None,
                capsize=3.5 if has_ci else 0,
                ecolor=OI["black"],
            )
            for bar, h in zip(bars_g2, bar_hatches):
                if h:
                    bar.set_hatch(h)
            top_v = max(v + hi for v, hi in zip(vals, yerr_hi))
            bot_v = min(0.0, min(v - lo for v, lo in zip(vals, yerr_lo)))
            ax1.set_ylim(bot_v - (0.05 if bot_v < 0 else 0.0), max(0.85, top_v * 1.22))
            for i, (v, hi, dv) in enumerate(zip(vals, yerr_hi, deltas)):
                txt = f"{v:.3f}\n({dv:+.3f})" if (dv is not None and not np.isnan(dv)) else f"{v:.3f}"
                ax1.text(i, v + hi + 0.015, txt, ha="center", va="bottom", fontsize=7.2)
            ax1.set_xticks(x_idx)
            ax1.set_xticklabels(labels, rotation=22, ha="right")
    else:
        ax1.text(0.5, 0.5, "Awaiting Gemma-2 S > 4,096 Probe results", ha="center", va="center", transform=ax1.transAxes)
    ax1.axhline(0.0, color=OI["black"], lw=0.8)
    s_mean = int(round(float(g2.get("mean_total_tokens", g2.get("seq_len", 4600))))) if isinstance(g2, dict) else 4600
    n_g2 = int(g2.get("n_prompts", g2.get("completed_prompts", 0))) if isinstance(g2, dict) else 0
    t0_g2 = float(g2.get("temperature", 1.0)) if isinstance(g2, dict) else 1.0
    s_fmt = f"{s_mean:,}".replace(",", "{,}")
    ax1.set_ylabel(rf"Mean Magnetization $M_{{\mathrm{{logit}}}}$ at $S \approx {s_fmt}$")
    n_part = rf", $n={n_g2}$" if n_g2 > 0 else ""
    ax1.set_title(rf"B. Gemma-2-9B Probe ($S \approx {s_fmt}${n_part}, $T_0={t0_g2:.1f}$)")

    fig.tight_layout()
    return _save_fig(fig, fig_dir, "fig4_sensitivity_and_gemma2_longctx")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build DEGAUSS cross-model tables, verdicts, figures, and manifest.")
    parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "results")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    results_dir = args.results_dir.resolve()
    fig_dir = results_dir / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    _configure_mpl()
    collected = _collect_results(results_dir)
    tables = _build_cross_model_tables(collected)
    kill_criteria = _evaluate_kill_criteria_report(tables)

    figure_paths: list[str] = []
    figure_paths.extend(_plot_fig1_hysteresis(collected, tables, fig_dir))
    figure_paths.extend(_plot_fig2_channels(tables, fig_dir))
    figure_paths.extend(_plot_fig3_pareto_and_ablations(tables, fig_dir))
    figure_paths.extend(_plot_fig4_sensitivity_and_gemma2(collected, fig_dir))

    summary_payload = _sanitize_rfc8259(
        {
            "generated_at": _utc_now(),
            "git_sha": _git_sha(REPO_ROOT),
            "kill_criteria": kill_criteria,
            "tables": tables,
            "figures": [str(Path(p).relative_to(results_dir)) for p in figure_paths],
        }
    )
    tables_path = results_dir / "tables_summary.json"
    tables_path.write_text(json.dumps(summary_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    # Build deterministic SHA-256 MANIFEST over all artifacts under results/
    artifacts: dict[str, str] = {}
    for p in sorted(results_dir.rglob("*")):
        if not p.is_file() or p.name in ("MANIFEST.json", ".DS_Store"):
            continue
        rel = str(p.relative_to(results_dir))
        artifacts[rel] = _sha256_file(p)

    manifest = {
        "generated_at": _utc_now(),
        "git_sha": _git_sha(REPO_ROOT),
        "n_artifacts": len(artifacts),
        "kill_criteria_status": kill_criteria.get("status"),
        "artifacts_sha256": artifacts,
    }
    manifest_path = results_dir / "MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "tables_summary": str(tables_path.relative_to(REPO_ROOT))
                if tables_path.is_relative_to(REPO_ROOT)
                else str(tables_path),
                "manifest": str(manifest_path.relative_to(REPO_ROOT))
                if manifest_path.is_relative_to(REPO_ROOT)
                else str(manifest_path),
                "n_figures": len(figure_paths),
                "kill_criteria": kill_criteria,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
