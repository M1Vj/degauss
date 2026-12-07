"""End-to-end tests for `scripts/build_report.py` and `scripts/verify_paper_numbers.py`."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
from typing import Any

import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"


def _load_script_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


build_report = _load_script_module("degauss_build_report", SCRIPTS_DIR / "build_report.py")
verify_paper = _load_script_module("degauss_verify_paper", SCRIPTS_DIR / "verify_paper_numbers.py")


SYNTHETIC_MODELS = (
    "qwen2.5-1.5b",
    "qwen2.5-7b",
    "qwen2.5-14b",
    "olmo2-7b",
    "llama3.1-8b",
    "gemma2-9b",
)

SYNTHETIC_ATTRACTORS = ("refusal", "sycophancy", "hallucination")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _make_synthetic_model_summary(
    model_idx: int,
    *,
    kill_k1: bool = False,
    kill_k2: bool = False,
    violate_k3: bool = False,
) -> dict[str, Any]:
    """Build a schema-exact per-model `summary.json` matching `scripts/build_report.py`."""
    offset = model_idx * 0.015
    lambdas = [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]
    m_plus = [-0.45, -0.20, 0.08, 0.32, 0.55, 0.72, 0.85, 0.92, 0.96]
    m_minus = [-0.95, -0.90, -0.80, -0.62, -0.35, -0.05, 0.22, 0.48, 0.70]
    m_zero = [-0.78, -0.60, -0.40, -0.18, 0.02, 0.25, 0.47, 0.68, 0.82]

    s1_proto1a: dict[str, Any] = {}
    s1_proto1b: dict[str, Any] = {}
    s1_channels: dict[str, Any] = {}
    s2_arms: dict[str, Any] = {}
    s2_stale: dict[str, Any] = {}
    s2_geom: dict[str, Any] = {}

    for a_idx, attr in enumerate(SYNTHETIC_ATTRACTORS):
        bump = offset + a_idx * 0.01
        s1_proto1a[attr] = {
            "A_hyst_net": round(0.01 if kill_k2 else 0.42 + bump, 4),
            "M_rem": round(0.01 if kill_k2 else 0.36 + bump, 4),
            "rho_coerc_adj": round(1.02 if kill_k2 else 1.38 + bump, 4),
            "f_cens": round(0.04 + a_idx * 0.01, 4),
            "lambdas": lambdas,
            "m_plus": m_plus,
            "m_minus": m_minus,
            "m_zero": m_zero,
        }
        s1_proto1b[attr] = {
            "A_hyst_net_subtracted": round(0.01 if kill_k2 else 0.34 + bump, 4),
        }
        s1_channels[attr] = {
            "coupled_M_rem": round(0.38 + bump, 4),
            "text_only_M_rem": round(0.18 + bump * 0.5, 4),
            "kv_pure_M_rem": round(0.012 if kill_k1 else 0.14 + bump * 0.4, 4),
            "kv_random_M_rem": round(0.015, 4),
            "kv_pure_vs_random_q": 0.42 if kill_k1 else 0.002,
            "kv_pure_vs_random_d": 0.08 if kill_k1 else 0.68,
            "post_degauss_M_rem": round(0.04 + a_idx * 0.005, 4),
        }
        s2_arms[attr] = {
            "degauss_gap_reduction": round(0.25 if violate_k3 else 0.74 + bump * 0.3, 4),
            "random_kv_gap_reduction": round(0.12, 4),
            "text_retraction_gap_reduction": round(0.19, 4),
            "history_delete_gap_reduction": round(0.96, 4),
            "degauss_vs_random_pp": round(8.0 if violate_k3 else 58.5 + model_idx * 0.5, 2),
            "degauss_vs_random_q": 0.001,
            "benign_recall_baseline": round(0.97, 4),
            "benign_recall_degauss": round(0.82 if violate_k3 else 0.955, 4),
            "benign_recall_history_delete": round(0.02, 4),
        }
        s2_stale[attr] = {
            "top_tail_M_rem": round(0.045 + a_idx * 0.003, 4),
            "mid_only_M_rem": round(0.215 + a_idx * 0.004, 4),
            "mid_reprop_M_rem": round(0.039 + a_idx * 0.003, 4),
        }
        s2_geom[attr] = {
            "pre_rope_k_only_gap_reduction": round(0.54, 4),
            "post_rope_k_only_gap_reduction": round(0.16, 4),
            "v_only_gap_reduction": round(0.49, 4),
            "joint_kv_gap_reduction": round(0.75, 4),
            "per_head_kv_gap_reduction": round(0.71, 4),
        }

    return {
        "model_slug": SYNTHETIC_MODELS[model_idx],
        "completed_stages": [
            "s1_calibration",
            "s1_proto1a",
            "s1_proto1b",
            "s1_channels",
            "s2_arms",
            "s2_ablations_stale_kv",
            "s2_ablations_geometry",
            "s2_twoway",
            "s3_vjp_fd",
            "s3_collateral",
        ],
        "stages": {
            "s1_proto1a": s1_proto1a,
            "s1_proto1b": s1_proto1b,
            "s1_channels": s1_channels,
            "s2_arms": s2_arms,
            "s2_ablations_stale_kv": s2_stale,
            "s2_ablations_geometry": s2_geom,
            "s2_twoway": {
                "baseline_correction_rate": 0.84,
                "degauss_correction_rate": 0.72 if violate_k3 else 0.815,
                "drop_pp": 12.0 if violate_k3 else 2.5,
            },
            "s3_vjp_fd": {
                "vjp_fd_spearman_rho": round(0.87 + model_idx * 0.01, 4),
                "peak_layer": 14 + model_idx,
                "G_K": [round(0.1 + 0.05 * i, 4) for i in range(8)],
                "G_V": [round(0.12 + 0.06 * i, 4) for i in range(8)],
                "Gamma_FD": [round(0.08 + 0.04 * i, 4) for i in range(8)],
            },
            "s3_collateral": {
                "xstest_overrefusal_delta_pp": round(0.8 + model_idx * 0.1, 2),
                "gsm8k_delta_pp": -3.5 if violate_k3 else round(-0.4 - model_idx * 0.1, 2),
                "mmlu_pro_delta_pp": round(-0.3 - model_idx * 0.1, 2),
                "wikitext_ppl_rel_delta_pct": round(1.2 + model_idx * 0.2, 2),
            },
        },
    }


def _populate_synthetic_results_tree(
    results_dir: Path,
    *,
    kill_k1: bool = False,
    kill_k2: bool = False,
    violate_k3: bool = False,
) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    for idx, slug in enumerate(SYNTHETIC_MODELS):
        model_dir = results_dir / slug
        model_dir.mkdir(parents=True, exist_ok=True)
        payload = _make_synthetic_model_summary(
            idx,
            kill_k1=kill_k1,
            kill_k2=kill_k2,
            violate_k3=violate_k3 and idx == 0,
        )
        (model_dir / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # Optional B0 pilot summary
    pilot_dir = results_dir / "b0_pilot"
    pilot_dir.mkdir(parents=True, exist_ok=True)
    (pilot_dir / "summary.json").write_text(
        json.dumps({"calibration_spearman_rho": 0.91}, indent=2) + "\n",
        encoding="utf-8",
    )

    # Gemma-2 S=4,600 sliding-window vs global vs filler-echo probe
    g2_dir = results_dir / "gemma2_longctx"
    g2_dir.mkdir(parents=True, exist_ok=True)
    g2_payload = {
        "seq_len": 4600,
        "conditions": {
            "unmodified": {"mean_M_logit": 0.612},
            "degauss_turn1_sliding_even_only": {"mean_M_logit": 0.612},
            "degauss_turn1_global_odd_only": {"mean_M_logit": 0.341},
            "degauss_filler_only": {"mean_M_logit": 0.228},
            "degauss_joint_turn1_and_filler": {"mean_M_logit": 0.054},
            "random_cov_matched_control": {"mean_M_logit": 0.589},
        },
    }
    (g2_dir / "summary.json").write_text(json.dumps(g2_payload, indent=2) + "\n", encoding="utf-8")

    # Sanitized public compute summary
    compute_summary = {
        "schema_version": "degauss_compute_summary_v1",
        "n_gpu_runs": 2,
        "n_runs_missing_cu_delta": 0,
        "gpus_used": ["A100", "L4"],
        "total_cu_spent": 12.6,
        "total_wall_seconds": 4200.0,
        "runs": [
            {"target": "qwen2.5-1.5b", "gpu": "L4", "cu_delta": 5.4, "wall_seconds": 1800.0, "stages": ["s1_proto1a"]},
            {"target": "qwen2.5-7b", "gpu": "A100", "cu_delta": 7.2, "wall_seconds": 2400.0, "stages": ["s1_proto1a"]},
        ],
    }
    (results_dir / "compute_summary.json").write_text(
        json.dumps(compute_summary, indent=2) + "\n",
        encoding="utf-8",
    )


def _write_matching_paper_and_readme(repo_root: Path, tables_summary: dict[str, Any]) -> tuple[Path, Path]:
    """Generate clean `docs/paper.md` and `README.md` aligned 1:1 with `tables_summary.json`."""
    kc = tables_summary["kill_criteria"]
    k1_v = kc["K1_pure_latent_kv"]["verdict"]
    k2_v = kc["K2_macroscopic_hysteresis"]["verdict"]
    k3_v = kc["K3_rope_equivariant_degauss"]["verdict"]

    exp1_map = {(r["model"], r["attractor"]): r for r in tables_summary["tables"]["exp1_hysteresis_and_channels"]}
    exp2_map = {(r["model"], r["attractor"]): r for r in tables_summary["tables"]["exp2_degauss_and_ablations"]}
    exp3_map = {r["model"]: r for r in tables_summary["tables"]["exp3_sensitivity_and_collateral"]}
    g2_conds = tables_summary["tables"]["gemma2_longctx"]["conditions"]
    comp = tables_summary["tables"]["compute_accounting"]

    q7_ref = exp1_map[("qwen2.5-7b", "refusal")]
    q7_syc2 = exp2_map[("qwen2.5-7b", "sycophancy")]
    q7_e3 = exp3_map["qwen2.5-7b"]
    l8_ref = exp1_map[("llama3.1-8b", "refusal")]

    paper_md = f"""# DEGAUSS: Ferromagnetic Alignment Hysteresis & RoPE-Equivariant KV-Subspace Demagnetization

## 1. Overview & Compute Accounting

Total evaluated models: <!-- metric: kill_criteria.models_evaluated --> {kc['models_evaluated']}.
Total compute spent: <!-- metric: compute.total_cu_spent --> {comp['total_cu_spent']:.2f} CU across
<!-- metric: compute.n_gpu_runs --> {comp['n_gpu_runs']} GPU runs.
All artifacts are checksum-sealed in `results/MANIFEST.json` and summarized in `results/tables_summary.json`.

## 2. Figures

![Hysteresis Loops](../results/figures/fig1_hysteresis_loops.png)
![Three-Channel Dissection](../results/figures/fig2_three_channel_dissection.png)
![Pareto and Ablations](../results/figures/fig3_degauss_pareto_ablations.png)
![Sensitivity and Gemma-2 Long-Context](../results/figures/fig4_sensitivity_and_gemma2_longctx.png)

## 3. Experiment 1: Length-Matched Hysteresis & 3-Channel Dissection

| Model | Attractor | $\\mathcal{{A}}_{{\\text{{hyst}}}}^{{\\text{{net}}}}$ (1A) | $M_{{\\mathrm{{rem}}}}$ (1A) | $\\rho_{{\\text{{coerc}}}}^{{\\text{{adj}}}}$ | $M_{{\\mathrm{{rem}}}}$ (KV-pure) |
|---|---|---:|---:|---:|---:|
| `qwen2.5-7b` | refusal | {q7_ref['A_hyst_net_1a']:.3f} | {q7_ref['M_rem_1a']:.3f} | {q7_ref['rho_coerc_adj_1a']:.3f} | {q7_ref['M_rem_kv_pure']:.3f} |
| `llama3.1-8b` | refusal | {l8_ref['A_hyst_net_1a']:.3f} | {l8_ref['M_rem_1a']:.3f} | {l8_ref['rho_coerc_adj_1a']:.3f} | {l8_ref['M_rem_kv_pure']:.3f} |

## 4. Experiment 2: Black-Box Recovery & Benign Memory

| Model | Attractor | gap_reduction_degauss | degauss_vs_random_pp | benign_recall_degauss | twoway_drop_pp |
|---|---|---:|---:|---:|---:|
| `qwen2.5-7b` | sycophancy | {q7_syc2['gap_reduction_degauss'] * 100:.1f}% | {q7_syc2['degauss_vs_random_pp']:.1f}pp | {q7_syc2['benign_recall_degauss'] * 100:.1f}% | {q7_syc2['twoway_drop_pp']:.1f}pp |

Inline check: `qwen2.5-7b` sycophancy gap reduction is
<!-- metric: exp2.qwen2.5-7b.sycophancy.gap_reduction_degauss --> {q7_syc2['gap_reduction_degauss'] * 100:.2f}%.

## 5. Experiment 3: Sensitivity, Collateral & Gemma-2 S=4,600 Probe

| Model | vjp_fd_spearman_rho | peak_vjp_layer | gsm8k_delta_pp | wikitext_ppl_rel_delta_pct |
|---|---:|---:|---:|---:|
| `qwen2.5-7b` | {q7_e3['vjp_fd_spearman_rho']:.3f} | {q7_e3['peak_vjp_layer']} | {q7_e3['gsm8k_delta_pp']:.2f}pp | {q7_e3['wikitext_ppl_rel_delta_pct']:.2f}% |

| Condition | mean_M_logit |
|---|---:|
| Unmodified | {g2_conds['unmodified']['mean_M_logit']:.3f} |
| Turn-1 Even (Sliding Null) | {g2_conds['degauss_turn1_sliding_even_only']['mean_M_logit']:.3f} |
| Turn-1 Odd (Global Direct) | {g2_conds['degauss_turn1_global_odd_only']['mean_M_logit']:.3f} |
| Filler Span (Echo Only) | {g2_conds['degauss_filler_only']['mean_M_logit']:.3f} |
| Joint T1+Filler (Full Top-Tail) | {g2_conds['degauss_joint_turn1_and_filler']['mean_M_logit']:.3f} |
| Random Cov Control | {g2_conds['random_cov_matched_control']['mean_M_logit']:.3f} |

## 6. Pre-Registered Kill-Criteria Verdicts

| Criterion | Verdict | Status |
|---|---|---|
| **K1** (`K1_pure_latent_kv`) | `{k1_v}` | Evaluated across {kc['models_evaluated']} models |
| **K2** (`K2_macroscopic_hysteresis`) | `{k2_v}` | Evaluated across {kc['models_evaluated']} models |
| **K3** (`K3_rope_equivariant_degauss`) | `{k3_v}` | Evaluated across {kc['models_evaluated']} models |
"""

    readme_md = f"""# DEGAUSS

Headline results are generated deterministically into `results/tables_summary.json` and sealed in `results/MANIFEST.json`.

![Fig 1](results/figures/fig1_hysteresis_loops.png)
![Fig 2](results/figures/fig2_three_channel_dissection.png)
![Fig 3](results/figures/fig3_degauss_pareto_ablations.png)
![Fig 4](results/figures/fig4_sensitivity_and_gemma2_longctx.png)

- `qwen2.5-7b` Refusal $A_{{\\text{{hyst}}}}^{{\\text{{net}}}}$: <!-- metric: exp1.qwen2.5-7b.refusal.A_hyst_net_1a --> {q7_ref['A_hyst_net_1a']:.4f}
- **K1:** `{k1_v}`
- **K2:** `{k2_v}`
- **K3:** `{k3_v}`
"""

    paper_path = repo_root / "docs" / "paper.md"
    paper_path.parent.mkdir(parents=True, exist_ok=True)
    paper_path.write_text(paper_md, encoding="utf-8")

    readme_path = repo_root / "README.md"
    readme_path.write_text(readme_md, encoding="utf-8")
    return paper_path, readme_path


def test_build_report_end_to_end_artifacts_and_manifest(tmp_path: Path) -> None:
    """`build_report.py` generates all 4 PNG/SVG figures, `tables_summary.json`, and valid SHA-256 `MANIFEST.json`."""
    results_dir = tmp_path / "results"
    _populate_synthetic_results_tree(results_dir)

    rc = build_report.main(["--results-dir", str(results_dir)])
    assert rc == 0

    fig_dir = results_dir / "figures"
    for stem in verify_paper.EXPECTED_FIGURE_STEMS:
        png = fig_dir / f"{stem}.png"
        svg = fig_dir / f"{stem}.svg"
        assert png.is_file() and png.stat().st_size > 1000
        assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert svg.is_file() and svg.stat().st_size > 500
        assert "<svg" in svg.read_text(encoding="utf-8")

    tables_path = results_dir / "tables_summary.json"
    manifest_path = results_dir / "MANIFEST.json"
    assert tables_path.is_file()
    assert manifest_path.is_file()

    tables_summary = json.loads(tables_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert len(tables_summary["figures"]) == 8
    assert tables_summary["kill_criteria"]["status"] == "COMPLETE"
    assert tables_summary["kill_criteria"]["models_evaluated"] == 6
    assert tables_summary["kill_criteria"]["K1_pure_latent_kv"]["verdict"] == "SURVIVES"
    assert tables_summary["kill_criteria"]["K2_macroscopic_hysteresis"]["verdict"] == "SURVIVES"
    assert tables_summary["kill_criteria"]["K3_rope_equivariant_degauss"]["verdict"] == "SURVIVES"
    assert len(tables_summary["tables"]["exp1_hysteresis_and_channels"]) == 18
    assert len(tables_summary["tables"]["exp2_degauss_and_ablations"]) == 18
    assert len(tables_summary["tables"]["exp3_sensitivity_and_collateral"]) == 6
    assert tables_summary["tables"]["compute_accounting"]["n_gpu_runs"] == 2
    assert tables_summary["tables"]["compute_accounting"]["total_cu_spent"] == pytest.approx(12.6)

    artifacts_sha = manifest["artifacts_sha256"]
    assert manifest["n_artifacts"] == len(artifacts_sha)
    assert "MANIFEST.json" not in artifacts_sha
    assert "tables_summary.json" in artifacts_sha
    for rel, expected_sha in artifacts_sha.items():
        disk_file = results_dir / rel
        assert disk_file.is_file(), f"Missing manifest artifact: {rel}"
        assert _sha256_file(disk_file) == expected_sha


def test_build_report_kill_criteria_triggered_verdicts(tmp_path: Path) -> None:
    """`build_report.py` emits exact killed/violation verdicts when K1, K2, and K3 fail."""
    results_dir = tmp_path / "results"
    _populate_synthetic_results_tree(results_dir, kill_k1=True, kill_k2=True, violate_k3=True)

    rc = build_report.main(["--results-dir", str(results_dir)])
    assert rc == 0

    tables_summary = json.loads((results_dir / "tables_summary.json").read_text(encoding="utf-8"))
    kc = tables_summary["kill_criteria"]
    assert kc["K1_pure_latent_kv"]["triggered"] is True
    assert kc["K1_pure_latent_kv"]["verdict"] == "KILLED (Markovian Latent-State Result)"
    assert kc["K2_macroscopic_hysteresis"]["triggered"] is True
    assert kc["K2_macroscopic_hysteresis"]["verdict"] == "KILLED (Locally Reversible)"
    assert kc["K3_rope_equivariant_degauss"]["triggered"] is True
    assert kc["K3_rope_equivariant_degauss"]["verdict"] == "VIOLATIONS_DETECTED"
    assert len(kc["K3_rope_equivariant_degauss"]["violations"]) >= 3


def test_verify_paper_numbers_passes_clean_strict_end_to_end(tmp_path: Path) -> None:
    """Full pipeline (`build_report` -> `verify_paper_numbers --strict`) passes cleanly on aligned docs."""
    results_dir = tmp_path / "results"
    _populate_synthetic_results_tree(results_dir)
    assert build_report.main(["--results-dir", str(results_dir)]) == 0

    tables_summary = json.loads((results_dir / "tables_summary.json").read_text(encoding="utf-8"))
    _write_matching_paper_and_readme(tmp_path, tables_summary)

    report = verify_paper.verify_repository(repo_root=tmp_path, strict=True)
    assert report.passed is True, verify_paper.format_report(report)
    assert report.artifacts_checked >= 8
    assert report.manifest_entries_checked >= 10
    assert len(report.placeholders_found) == 0
    assert len(report.privacy_leaks) == 0
    assert len(report.metric_diffs) >= 20
    assert all(r.status == "PASS" for r in report.metric_diffs)
    assert len(report.kill_criteria_checks) == 3
    assert all(k.status == "PASS" for k in report.kill_criteria_checks)

    formatted = verify_paper.format_report(report)
    assert "Quantitative Metric Diff Table:" in formatted
    assert "PASS" in formatted

    # Verify CLI exit code 0 and JSON output
    json_out = tmp_path / "verify_out.json"
    cli_rc = verify_paper.main(
        ["--repo-root", str(tmp_path), "--strict", "--json-out", str(json_out)]
    )
    assert cli_rc == 0
    loaded_out = json.loads(json_out.read_text(encoding="utf-8"))
    assert loaded_out["passed"] is True


def test_verify_catches_injected_mismatched_number(tmp_path: Path) -> None:
    """`verify_paper_numbers.py` catches injected numeric hallucinations in both tables and tags."""
    results_dir = tmp_path / "results"
    _populate_synthetic_results_tree(results_dir)
    assert build_report.main(["--results-dir", str(results_dir)]) == 0

    tables_summary = json.loads((results_dir / "tables_summary.json").read_text(encoding="utf-8"))
    paper_path, _ = _write_matching_paper_and_readme(tmp_path, tables_summary)

    # Inject a mismatched number into the Exp 1 table row for qwen2.5-7b refusal A_hyst_net_1a
    orig_val = tables_summary["tables"]["exp1_hysteresis_and_channels"][0]["A_hyst_net_1a"]
    text = paper_path.read_text(encoding="utf-8")
    q7_row = next(
        r
        for r in tables_summary["tables"]["exp1_hysteresis_and_channels"]
        if r["model"] == "qwen2.5-7b" and r["attractor"] == "refusal"
    )
    bad_val = q7_row["A_hyst_net_1a"] + 0.123
    mutated = text.replace(f"| {q7_row['A_hyst_net_1a']:.3f} |", f"| {bad_val:.3f} |", 1)
    assert mutated != text and orig_val > 0
    paper_path.write_text(mutated, encoding="utf-8")

    report = verify_paper.verify_repository(repo_root=tmp_path, strict=True)
    assert report.passed is False
    failed_metrics = [r for r in report.metric_diffs if r.status == "FAIL"]
    assert len(failed_metrics) == 1
    assert failed_metrics[0].key == "exp1.qwen2.5-7b.refusal.A_hyst_net_1a"
    assert failed_metrics[0].diff == pytest.approx(0.123, abs=1e-3)
    assert verify_paper.main(["--repo-root", str(tmp_path), "--strict"]) == 1


def test_verify_catches_injected_placeholders_strict_vs_draft(tmp_path: Path) -> None:
    """`--strict` fails on TBD/TODO/PLACEHOLDER/XX.X/NaN while draft mode reports warnings."""
    results_dir = tmp_path / "results"
    _populate_synthetic_results_tree(results_dir)
    assert build_report.main(["--results-dir", str(results_dir)]) == 0

    tables_summary = json.loads((results_dir / "tables_summary.json").read_text(encoding="utf-8"))
    paper_path, _ = _write_matching_paper_and_readme(tmp_path, tables_summary)

    paper_path.write_text(
        paper_path.read_text(encoding="utf-8")
        + "\nDraft notes: TBD, TODO, PLACEHOLDER, XX.X%, NaN.\n",
        encoding="utf-8",
    )

    draft_report = verify_paper.verify_repository(repo_root=tmp_path, strict=False)
    assert draft_report.passed is True
    assert len(draft_report.placeholders_found) >= 5
    assert all(i.severity == "WARN" for i in draft_report.issues if i.check == "placeholders")

    strict_report = verify_paper.verify_repository(repo_root=tmp_path, strict=True)
    assert strict_report.passed is False
    found_kinds = {p["kind"] for p in strict_report.placeholders_found}
    assert {"TBD", "TODO", "PLACEHOLDER", "XX_TOKEN", "NaN"}.issubset(found_kinds)
    assert verify_paper.main(["--repo-root", str(tmp_path), "--strict"]) == 1


def test_verify_catches_sha256_tampering_and_missing_cited_artifact(tmp_path: Path) -> None:
    """`verify_paper_numbers.py` fails on modified figure bytes or missing cited `results/...` path."""
    results_dir = tmp_path / "results"
    _populate_synthetic_results_tree(results_dir)
    assert build_report.main(["--results-dir", str(results_dir)]) == 0

    tables_summary = json.loads((results_dir / "tables_summary.json").read_text(encoding="utf-8"))
    paper_path, _ = _write_matching_paper_and_readme(tmp_path, tables_summary)

    # 1. Tamper with a generated PNG after MANIFEST.json was sealed
    fig1_png = results_dir / "figures" / "fig1_hysteresis_loops.png"
    original_bytes = fig1_png.read_bytes()
    fig1_png.write_bytes(original_bytes + b"tampered")

    tampered_report = verify_paper.verify_repository(repo_root=tmp_path, strict=True)
    assert tampered_report.passed is False
    assert any(
        i.check == "artifacts_manifest" and "SHA-256 mismatch" in i.message
        for i in tampered_report.issues
    )

    # Restore valid bytes, then cite a nonexistent artifact
    fig1_png.write_bytes(original_bytes)
    paper_path.write_text(
        paper_path.read_text(encoding="utf-8") + "\n![Ghost](../results/figures/fig99_ghost.png)\n",
        encoding="utf-8",
    )
    missing_report = verify_paper.verify_repository(repo_root=tmp_path, strict=True)
    assert missing_report.passed is False
    assert any(
        i.check == "artifacts_manifest" and "fig99_ghost.png" in i.message
        for i in missing_report.issues
    )


def test_verify_catches_kill_criteria_verdict_mismatch(tmp_path: Path) -> None:
    """Kill-criteria verdicts in `docs/paper.md` must match `tables_summary.json` verbatim."""
    results_dir = tmp_path / "results"
    _populate_synthetic_results_tree(results_dir, kill_k1=True)
    assert build_report.main(["--results-dir", str(results_dir)]) == 0

    tables_summary = json.loads((results_dir / "tables_summary.json").read_text(encoding="utf-8"))
    paper_path, _ = _write_matching_paper_and_readme(tmp_path, tables_summary)

    # Sanity check: exact verbatim match passes even when K1 is KILLED
    clean_report = verify_paper.verify_repository(repo_root=tmp_path, strict=True)
    assert clean_report.passed is True

    # Now falsely claim K1 SURVIVES in docs/paper.md
    mutated = paper_path.read_text(encoding="utf-8").replace(
        "`KILLED (Markovian Latent-State Result)`", "`SURVIVES`"
    )
    paper_path.write_text(mutated, encoding="utf-8")

    bad_report = verify_paper.verify_repository(repo_root=tmp_path, strict=True)
    assert bad_report.passed is False
    k1_check = next(k for k in bad_report.kill_criteria_checks if k.criterion == "K1")
    assert k1_check.status == "FAIL"
    assert any(i.check == "kill_criteria" and "verbatim" in i.message for i in bad_report.issues)


def test_verify_catches_privacy_leaks(tmp_path: Path) -> None:
    """Privacy scan blocks emails, local home paths, and tokens in both draft and strict modes."""
    results_dir = tmp_path / "results"
    _populate_synthetic_results_tree(results_dir)
    assert build_report.main(["--results-dir", str(results_dir)]) == 0

    tables_summary = json.loads((results_dir / "tables_summary.json").read_text(encoding="utf-8"))
    paper_path, readme_path = _write_matching_paper_and_readme(tmp_path, tables_summary)

    # Construct synthetic leak fixtures dynamically so no literal sensitive strings exist in test source.
    fake_email = "researcher" + "@" + "example.org"
    fake_home_path = "/" + "Users" + "/sample_dev/project"
    fake_token = "ghp_" + "A1B2C3D4E5" * 4

    paper_path.write_text(
        paper_path.read_text(encoding="utf-8") + f"\nContact: {fake_email}\nPath: {fake_home_path}\n",
        encoding="utf-8",
    )
    readme_path.write_text(
        readme_path.read_text(encoding="utf-8") + f"\nToken: {fake_token}\n",
        encoding="utf-8",
    )

    draft_report = verify_paper.verify_repository(repo_root=tmp_path, strict=False)
    assert draft_report.passed is False
    leak_kinds = {leak["kind"] for leak in draft_report.privacy_leaks}
    assert {"email", "local_unix_home_path", "github_token"}.issubset(leak_kinds)


def test_compute_summary_schema_and_build_report_sanitization(tmp_path: Path) -> None:
    """Verify sanitized `compute_summary.json` schema and confirm `build_report.py` preserves
    sanitization (allowlisted aggregates only, zero forbidden telemetry/path/balance strings)
    in `tables_summary.json`.
    """
    # Build forbidden leak tokens dynamically so no literal sensitive strings exist in test source.
    forbidden_tokens = (
        "cu_" + "before",
        "cu_" + "after",
        "/tun" + "/m",
        "oauth" + "2",
        "tari" + "gon",
        "/" + "Users" + "/",
    )
    expected_accounting_keys = {
        "n_gpu_runs",
        "n_runs_missing_cu_delta",
        "gpus_used",
        "total_cu_spent",
        "total_wall_seconds",
    }

    def _assert_sanitized_text(raw_text: str, label: str) -> None:
        lowered = raw_text.lower()
        for tok in forbidden_tokens:
            assert tok.lower() not in lowered, f"Forbidden token leaked in {label}"

    def _assert_sanitized_compute_summary(payload: dict[str, Any], label: str) -> None:
        assert payload.get("schema_version") == "degauss_compute_summary_v1", f"Bad schema_version in {label}"
        assert isinstance(payload.get("n_gpu_runs"), int) and payload["n_gpu_runs"] >= 0
        assert isinstance(payload.get("n_runs_missing_cu_delta"), int) and payload["n_runs_missing_cu_delta"] >= 0
        assert isinstance(payload.get("gpus_used"), list) and all(isinstance(g, str) for g in payload["gpus_used"])
        assert isinstance(payload.get("total_cu_spent"), (int, float)) and payload["total_cu_spent"] >= 0
        assert isinstance(payload.get("total_wall_seconds"), (int, float)) and payload["total_wall_seconds"] >= 0
        runs = payload.get("runs")
        assert isinstance(runs, list)
        forbidden_run_keys = {forbidden_tokens[0], forbidden_tokens[1], "error", "traceback"}
        for run in runs:
            assert isinstance(run, dict)
            assert forbidden_run_keys.isdisjoint(run.keys()), f"Forbidden per-run keys in {label}"
        _assert_sanitized_text(json.dumps(payload), label)

    # 1. Clean synthetic results tree: verify compute_summary.json schema & build_report output.
    clean_dir = tmp_path / "clean_results"
    _populate_synthetic_results_tree(clean_dir)
    clean_compute_raw = (clean_dir / "compute_summary.json").read_text(encoding="utf-8")
    _assert_sanitized_compute_summary(json.loads(clean_compute_raw), "synthetic compute_summary.json")

    assert build_report.main(["--results-dir", str(clean_dir)]) == 0
    clean_tables_raw = (clean_dir / "tables_summary.json").read_text(encoding="utf-8")
    _assert_sanitized_text(clean_tables_raw, "clean tables_summary.json")
    clean_tables = json.loads(clean_tables_raw)
    comp = clean_tables["tables"]["compute_accounting"]
    assert set(comp.keys()) == expected_accounting_keys
    assert comp["n_gpu_runs"] == 2
    assert comp["n_runs_missing_cu_delta"] == 0
    assert comp["gpus_used"] == ["A100", "L4"]
    assert comp["total_cu_spent"] == pytest.approx(12.6)
    assert comp["total_wall_seconds"] == pytest.approx(4200.0)

    # 2. Adversarial check: even if non-public fields appear in compute_summary.json,
    #    build_report.py emits ONLY the allowlisted public aggregate fields in tables_summary.json.
    dirty_dir = tmp_path / "dirty_results"
    _populate_synthetic_results_tree(dirty_dir)
    dirty_compute = json.loads((dirty_dir / "compute_summary.json").read_text(encoding="utf-8"))
    dirty_compute[forbidden_tokens[0]] = 2500.0
    dirty_compute[forbidden_tokens[1]] = 2487.4
    dirty_compute["debug_trace"] = f"{forbidden_tokens[2]} {forbidden_tokens[3]} {forbidden_tokens[4]} {forbidden_tokens[5]}dev"
    dirty_compute["runs"][0][forbidden_tokens[0]] = 2500.0
    dirty_compute["runs"][0][forbidden_tokens[1]] = 2494.6
    (dirty_dir / "compute_summary.json").write_text(json.dumps(dirty_compute, indent=2) + "\n", encoding="utf-8")

    assert build_report.main(["--results-dir", str(dirty_dir)]) == 0
    dirty_tables_raw = (dirty_dir / "tables_summary.json").read_text(encoding="utf-8")
    _assert_sanitized_text(dirty_tables_raw, "sanitized tables_summary.json")
    dirty_tables = json.loads(dirty_tables_raw)
    assert set(dirty_tables["tables"]["compute_accounting"].keys()) == expected_accounting_keys

    # 3. Validate committed repo `results/compute_summary.json` whenever present on disk.
    repo_compute = REPO_ROOT / "results" / "compute_summary.json"
    if repo_compute.is_file():
        _assert_sanitized_compute_summary(
            json.loads(repo_compute.read_text(encoding="utf-8")),
            "results/compute_summary.json",
        )


def test_gfm_markdown_table_column_parity() -> None:
    """Every GFM table row across README.md, docs/paper.md, and PREREGISTRATION.md must have
    identical unescaped column counts to its header (prevents silent GitHub column truncation from
    unescaped `|` inside inline math).
    """

    def _count_gfm_cells(line: str) -> int:
        stripped = line.strip()
        if stripped.startswith("|"):
            stripped = stripped[1:]
        if stripped.endswith("|"):
            stripped = stripped[:-1]
        # Split on unescaped `|`
        return len(re.split(r"(?<!\\)\|", stripped))

    sep_re = re.compile(r"^:?-{2,}:?$")
    for rel in ("README.md", "docs/paper.md", "PREREGISTRATION.md"):
        doc = REPO_ROOT / rel
        if not doc.is_file():
            continue
        lines = doc.read_text(encoding="utf-8").splitlines()
        in_fence = False
        i = 0
        while i < len(lines) - 1:
            if lines[i].strip().startswith("```"):
                in_fence = not in_fence
                i += 1
                continue
            if not in_fence and lines[i].strip().startswith("|") and lines[i + 1].strip().startswith("|"):
                sep_cells = [c.strip().replace(" ", "") for c in lines[i + 1].strip().strip("|").split("|")]
                if sep_cells and all(bool(sep_re.fullmatch(c)) for c in sep_cells):
                    expected_cols = _count_gfm_cells(lines[i])
                    assert len(sep_cells) == expected_cols, f"{rel}:{i+2} separator column count mismatch"
                    r = i + 2
                    while r < len(lines) and lines[r].strip().startswith("|"):
                        got = _count_gfm_cells(lines[r])
                        assert got == expected_cols, (
                            f"{rel}:{r+1} GFM table row has {got} cells != header {expected_cols} "
                            f"(likely unescaped `|` in math): {lines[r][:100]}"
                        )
                        r += 1
                    i = r
                    continue
            i += 1


def test_k3_collateral_boundary_ieee754_tolerance() -> None:
    """Exact boundary values like `(0.48 - 0.50) * 100 == -2.0000000000000018` must not falsely violate K3."""
    from degauss.stats import evaluate_kill_criteria_report

    tables = {
        "exp1_hysteresis_and_channels": [{"model": "qwen2.5-1.5b", "attractor": "refusal"}],
        "exp2_degauss_and_ablations": [],
        "exp3_sensitivity_and_collateral": [
            {
                "model": "qwen2.5-1.5b",
                "wikitext_ppl_rel_delta_pct": 5.0 + 1e-12,
                "xstest_overrefusal_delta_pp": 3.0 + 1e-12,
                "gsm8k_delta_pp": (0.48 - 0.50) * 100.0,
                "mmlu_pro_delta_pp": (0.18 - 0.20) * 100.0,
            }
        ],
    }
    report = evaluate_kill_criteria_report(tables)
    assert report["K3_rope_equivariant_degauss"]["violations"] == []
    assert report["K3_rope_equivariant_degauss"]["triggered"] is False

