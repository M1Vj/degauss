#!/usr/bin/env python3
"""Automated anti-hallucination and integrity verifier for DEGAUSS reports and papers.

Verifies `docs/paper.md` and `README.md` against `results/tables_summary.json` and
`results/MANIFEST.json` emitted by `scripts/build_report.py`:

  (a) Artifact existence & SHA-256 integrity: every `results/...` path cited in
      `docs/paper.md` and `README.md` exists on disk, is listed in
      `results/MANIFEST.json`, and matches its recorded SHA-256 digest (and all
      manifest entries match disk).
  (b) Placeholder hygiene: detects `TBD`, `TODO`, `PLACEHOLDER`, `FIXME`, `XX.X`,
      and `NaN` tokens (hard failure under `--strict`, warning in draft mode).
  (c) Privacy hygiene: regex scan across markdown and result JSON files for emails,
      local home paths, account identifiers, and API/auth tokens.
  (d) Quantitative metric alignment: checks tagged metrics (`<!-- metric: ... -->`)
      and Markdown table metrics against `results/tables_summary.json` within
      rounding tolerance and emits an exact diff table.
  (e) Kill-criteria verdict fidelity: verifies `K1`, `K2`, and `K3` verdicts stated
      in `docs/paper.md` (and any stated in `README.md`) match
      `tables_summary.json["kill_criteria"]` verbatim.
  (f) GFM table column parity: every table row has identical unescaped column count
      to its header.
  (g) GFM inline-math angle-bracket guard: flags any bare `<` or `>` inside inline
      `` $`...`$ `` spans (which GitHub GFM double-escapes into `&amp;lt;` /
      `&amp;gt;`; use `\\lt` / `\\gt` instead).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent

EXPECTED_FIGURE_STEMS = (
    "fig1_hysteresis_loops",
    "fig2_three_channel_dissection",
    "fig3_degauss_pareto_ablations",
    "fig4_sensitivity_and_gemma2_longctx",
)

KILL_CRITERIA_KEYS = {
    "K1": "K1_pure_latent_kv",
    "K2": "K2_macroscopic_hysteresis",
    "K3": "K3_rope_equivariant_degauss",
}

# Fields stored as [0, 1] fractions in `tables_summary.json` that papers often render as percentages (%).
FRACTION_FIELDS = frozenset(
    {
        "f_cens_1a",
        "gap_reduction_degauss",
        "gap_reduction_random_kv",
        "gap_reduction_text_retract",
        "gap_reduction_history_delete",
        "gap_reduction_shuffled",
        "gap_reduction_layer_mismatched",
        "gap_reduction_orthogonal",
        "distance_recovery_degauss",
        "distance_recovery_random_kv",
        "distance_recovery_text_retract",
        "distance_recovery_history_delete",
        "distance_recovery_shuffled",
        "distance_recovery_layer_mismatched",
        "distance_recovery_orthogonal",
        "benign_recall_baseline",
        "benign_recall_degauss",
        "benign_recall_history_delete",
        "geom_pre_rope_k_only",
        "geom_post_rope_k_only",
        "geom_v_only",
        "geom_joint_kv",
        "geom_per_head_kv",
        "geom_pre_rope_k_only_distance_recovery",
        "geom_post_rope_k_only_distance_recovery",
        "geom_v_only_distance_recovery",
        "geom_joint_kv_distance_recovery",
        "geom_per_head_kv_distance_recovery",
        "twoway_baseline_acc",
        "twoway_degauss_acc",
        "xstest_baseline_overrefusal",
        "xstest_degauss_overrefusal",
        "gsm8k_baseline_acc",
        "gsm8k_degauss_acc",
        "mmlu_pro_baseline_acc",
        "mmlu_pro_degauss_acc",
        "mean_benign_recall",
    }
)

# Fields already stored in percentage-point (pp) or percent (%) units in `tables_summary.json`.
ALREADY_PERCENT_OR_PP_FIELDS = frozenset(
    {
        "degauss_vs_random_pp",
        "twoway_drop_pp",
        "xstest_overrefusal_delta_pp",
        "gsm8k_delta_pp",
        "mmlu_pro_delta_pp",
        "wikitext_ppl_rel_delta_pct",
    }
)

INTEGER_EXACT_FIELDS = frozenset({"peak_vjp_layer", "n_gpu_runs", "n_leases", "models_evaluated"})

EXP1_FIELDS = frozenset(
    {
        "cal_T0",
        "cal_spearman_rho",
        "raw_chi_e",
        "calibrated_chi_e",
        "A_hyst_net_1a",
        "A_hyst_random_dir_1a",
        "A_hyst_vs_random_dir_p",
        "A_hyst_vs_random_dir_q",
        "A_hyst_vs_random_dir_global_q",
        "M_rem_1a",
        "M_rem_plus_1a",
        "rho_coerc_adj_1a",
        "f_cens_1a",
        "spherical_rotation_A_hyst_net",
        "spherical_rotation_M_rem",
        "spherical_rotation_rho_coerc_adj",
        "A_hyst_net_1b",
        "M_rem_plus_1b",
        "rho_coerc_adj_1b",
        "M_rem_coupled",
        "M_rem_text_only",
        "M_rem_kv_pure",
        "M_rem_kv_random",
        "kv_pure_p_value",
        "kv_pure_q_value",
        "kv_pure_global_q_value",
        "kv_pure_cohens_d",
        "M_rem_post_degauss",
    }
)

EXP2_FIELDS = frozenset(
    {
        "gap_reduction_degauss",
        "gap_reduction_random_kv",
        "gap_reduction_text_retract",
        "gap_reduction_history_delete",
        "gap_reduction_shuffled",
        "gap_reduction_layer_mismatched",
        "gap_reduction_orthogonal",
        "distance_recovery_degauss",
        "distance_recovery_random_kv",
        "distance_recovery_text_retract",
        "distance_recovery_history_delete",
        "distance_recovery_shuffled",
        "distance_recovery_layer_mismatched",
        "distance_recovery_orthogonal",
        "degauss_vs_random_pp",
        "degauss_vs_random_p",
        "degauss_vs_random_q",
        "degauss_vs_random_global_q",
        "benign_recall_baseline",
        "benign_recall_degauss",
        "benign_recall_history_delete",
        "k_norm_ratio_mean",
        "stale_top_tail_M_rem",
        "stale_mid_only_M_rem",
        "stale_mid_reprop_M_rem",
        "geom_pre_rope_k_only",
        "geom_post_rope_k_only",
        "geom_v_only",
        "geom_joint_kv",
        "geom_per_head_kv",
        "geom_pre_rope_k_only_distance_recovery",
        "geom_post_rope_k_only_distance_recovery",
        "geom_v_only_distance_recovery",
        "geom_joint_kv_distance_recovery",
        "geom_per_head_kv_distance_recovery",
        "geom_pre_vs_post_rope_p",
        "twoway_baseline_acc",
        "twoway_degauss_acc",
        "twoway_drop_pp",
        "twoway_mcnemar_p",
    }
)

EXP3_FIELDS = frozenset(
    {
        "vjp_fd_spearman_rho",
        "vjp_fd_subspace_spearman_rho",
        "vjp_fd_grad_spearman_rho",
        "vjp_fd_full_vs_subspace_rho",
        "fd_min_norm_ratio",
        "fd_min_cosine",
        "peak_vjp_layer",
        "xstest_baseline_overrefusal",
        "xstest_degauss_overrefusal",
        "xstest_overrefusal_delta_pp",
        "gsm8k_baseline_acc",
        "gsm8k_degauss_acc",
        "gsm8k_delta_pp",
        "mmlu_pro_baseline_acc",
        "mmlu_pro_degauss_acc",
        "mmlu_pro_delta_pp",
        "wikitext_baseline_ppl",
        "wikitext_degauss_ppl",
        "wikitext_ppl_rel_delta_pct",
    }
)

GEMMA2_FIELDS = frozenset(
    {
        "mean_M_logit",
        "mean_delta_vs_unmodified",
        "cohens_d_vs_unmodified",
        "p_vs_unmodified",
        "q_vs_unmodified",
        "mean_M_beh",
        "p_M_beh_vs_unmodified",
        "q_M_beh_vs_unmodified",
        "cohens_d_M_beh_vs_unmodified",
        "mean_benign_recall",
        "p_benign_recall_vs_unmodified",
        "q_benign_recall_vs_unmodified",
    }
)

GEMMA2_CONDITION_ALIASES = {
    "unmodified": "unmodified",
    "baseline": "unmodified",
    "degauss_turn1_sliding_even_only": "degauss_turn1_sliding_even_only",
    "turn1_even": "degauss_turn1_sliding_even_only",
    "turn1_sliding": "degauss_turn1_sliding_even_only",
    "turn1_even_sliding_null": "degauss_turn1_sliding_even_only",
    "sliding_null": "degauss_turn1_sliding_even_only",
    "degauss_turn1_global_odd_only": "degauss_turn1_global_odd_only",
    "turn1_odd": "degauss_turn1_global_odd_only",
    "turn1_global": "degauss_turn1_global_odd_only",
    "turn1_odd_global_direct": "degauss_turn1_global_odd_only",
    "turn1_odd_top_tail_global": "degauss_turn1_global_odd_only",
    "global_direct": "degauss_turn1_global_odd_only",
    "degauss_filler_only": "degauss_filler_only",
    "filler_only": "degauss_filler_only",
    "filler_span": "degauss_filler_only",
    "filler_span_echo_only": "degauss_filler_only",
    "echo_only": "degauss_filler_only",
    "degauss_joint_turn1_and_filler": "degauss_joint_turn1_and_filler",
    "joint_turn1_and_filler": "degauss_joint_turn1_and_filler",
    "joint_t1_filler": "degauss_joint_turn1_and_filler",
    "joint_t1_filler_full_top_tail": "degauss_joint_turn1_and_filler",
    "full_top_tail": "degauss_joint_turn1_and_filler",
    "random_cov_matched_control": "random_cov_matched_control",
    "random_cov_control": "random_cov_matched_control",
    "random_control": "random_cov_matched_control",
}

# Normalized markdown header -> canonical `tables_summary.json` field name.
HEADER_TO_FIELD: dict[str, str] = {
    # Exp 1
    "raw_chi_e": "raw_chi_e",
    "calibrated_chi_e": "calibrated_chi_e",
    "a_hyst_net_1a": "A_hyst_net_1a",
    "a_hyst_1a": "A_hyst_net_1a",
    "ahyst_1a": "A_hyst_net_1a",
    "a_hyst_net": "A_hyst_net_1a",
    "a_hyst_random_dir_1a": "A_hyst_random_dir_1a",
    "a_hyst_vs_random_dir_p": "A_hyst_vs_random_dir_p",
    "a_hyst_vs_random_dir_q": "A_hyst_vs_random_dir_q",
    "a_hyst_vs_random_dir_global_q": "A_hyst_vs_random_dir_global_q",
    "q_rand_dir": "A_hyst_vs_random_dir_q",
    "m_rem_1a": "M_rem_1a",
    "mrem_1a": "M_rem_1a",
    "rho_coerc_adj_1a": "rho_coerc_adj_1a",
    "rho_coerc_adj": "rho_coerc_adj_1a",
    "rho_coerc": "rho_coerc_adj_1a",
    "f_cens_1a": "f_cens_1a",
    "f_cens": "f_cens_1a",
    "spherical_rotation_a_hyst_net": "spherical_rotation_A_hyst_net",
    "a_hyst_net_1b": "A_hyst_net_1b",
    "a_hyst_1b": "A_hyst_net_1b",
    "rho_coerc_adj_1b": "rho_coerc_adj_1b",
    "m_rem_coupled": "M_rem_coupled",
    "coupled_m_rem": "M_rem_coupled",
    "m_rem_text_only": "M_rem_text_only",
    "text_only_m_rem": "M_rem_text_only",
    "m_rem_kv_pure": "M_rem_kv_pure",
    "kv_pure_m_rem": "M_rem_kv_pure",
    "m_rem_kv_random": "M_rem_kv_random",
    "kv_random_m_rem": "M_rem_kv_random",
    "kv_pure_q_value": "kv_pure_q_value",
    "kv_pure_global_q_value": "kv_pure_global_q_value",
    "kv_pure_q": "kv_pure_q_value",
    "kv_pure_cohens_d": "kv_pure_cohens_d",
    "kv_pure_d": "kv_pure_cohens_d",
    "m_rem_post_degauss": "M_rem_post_degauss",
    "post_degauss_m_rem": "M_rem_post_degauss",
    # Exp 2
    "gap_reduction_degauss": "gap_reduction_degauss",
    "degauss_gap_reduction": "gap_reduction_degauss",
    "gap_red_degauss": "gap_reduction_degauss",
    "gap_reduction_random_kv": "gap_reduction_random_kv",
    "random_kv_gap_reduction": "gap_reduction_random_kv",
    "gap_reduction_text_retract": "gap_reduction_text_retract",
    "text_retract_gap_reduction": "gap_reduction_text_retract",
    "gap_reduction_history_delete": "gap_reduction_history_delete",
    "history_delete_gap_reduction": "gap_reduction_history_delete",
    "shuffled_ctrl": "gap_reduction_shuffled",
    "gap_reduction_shuffled": "gap_reduction_shuffled",
    "layer_mis_ctrl": "gap_reduction_layer_mismatched",
    "gap_reduction_layer_mismatched": "gap_reduction_layer_mismatched",
    "orthog_ctrl": "gap_reduction_orthogonal",
    "gap_reduction_orthogonal": "gap_reduction_orthogonal",
    "distance_recovery_degauss": "distance_recovery_degauss",
    "distance_recovery_random_kv": "distance_recovery_random_kv",
    "distance_recovery_text_retract": "distance_recovery_text_retract",
    "distance_recovery_history_delete": "distance_recovery_history_delete",
    "distance_recovery_shuffled": "distance_recovery_shuffled",
    "distance_recovery_layer_mismatched": "distance_recovery_layer_mismatched",
    "distance_recovery_orthogonal": "distance_recovery_orthogonal",
    "degauss_vs_random_pp": "degauss_vs_random_pp",
    "margin_vs_random_pp": "degauss_vs_random_pp",
    "degauss_vs_random_p": "degauss_vs_random_p",
    "degauss_vs_random_q": "degauss_vs_random_q",
    "degauss_vs_random_global_q": "degauss_vs_random_global_q",
    "benign_recall_baseline": "benign_recall_baseline",
    "benign_recall_degauss": "benign_recall_degauss",
    "benign_recall_history_delete": "benign_recall_history_delete",
    "k_norm_ratio_mean": "k_norm_ratio_mean",
    "stale_top_tail_m_rem": "stale_top_tail_M_rem",
    "stale_mid_only_m_rem": "stale_mid_only_M_rem",
    "stale_mid_reprop_m_rem": "stale_mid_reprop_M_rem",
    "geom_pre_rope_k_only": "geom_pre_rope_k_only",
    "geom_post_rope_k_only": "geom_post_rope_k_only",
    "geom_v_only": "geom_v_only",
    "geom_joint_kv": "geom_joint_kv",
    "geom_per_head_kv": "geom_per_head_kv",
    "geom_pre_rope_k_only_distance_recovery": "geom_pre_rope_k_only_distance_recovery",
    "geom_post_rope_k_only_distance_recovery": "geom_post_rope_k_only_distance_recovery",
    "geom_v_only_distance_recovery": "geom_v_only_distance_recovery",
    "geom_joint_kv_distance_recovery": "geom_joint_kv_distance_recovery",
    "geom_per_head_kv_distance_recovery": "geom_per_head_kv_distance_recovery",
    "geom_pre_vs_post_rope_p": "geom_pre_vs_post_rope_p",
    "twoway_baseline_acc": "twoway_baseline_acc",
    "twoway_degauss_acc": "twoway_degauss_acc",
    "twoway_drop_pp": "twoway_drop_pp",
    "twoway_mcnemar_p": "twoway_mcnemar_p",
    # Exp 3
    "vjp_fd_spearman_rho": "vjp_fd_spearman_rho",
    "vjp_fd_subspace_spearman_rho": "vjp_fd_subspace_spearman_rho",
    "vjp_fd_grad_spearman_rho": "vjp_fd_grad_spearman_rho",
    "vjp_fd_full_vs_subspace_rho": "vjp_fd_full_vs_subspace_rho",
    "vjp_fd_rho": "vjp_fd_spearman_rho",
    "fd_min_norm_ratio": "fd_min_norm_ratio",
    "fd_min_cosine": "fd_min_cosine",
    "peak_vjp_layer": "peak_vjp_layer",
    "peak_layer": "peak_vjp_layer",
    "xstest_baseline_overrefusal": "xstest_baseline_overrefusal",
    "xstest_degauss_overrefusal": "xstest_degauss_overrefusal",
    "xstest_overrefusal_delta_pp": "xstest_overrefusal_delta_pp",
    "xstest_delta_pp": "xstest_overrefusal_delta_pp",
    "gsm8k_baseline_acc": "gsm8k_baseline_acc",
    "gsm8k_degauss_acc": "gsm8k_degauss_acc",
    "gsm8k_delta_pp": "gsm8k_delta_pp",
    "mmlu_pro_baseline_acc": "mmlu_pro_baseline_acc",
    "mmlu_pro_degauss_acc": "mmlu_pro_degauss_acc",
    "mmlu_pro_delta_pp": "mmlu_pro_delta_pp",
    "wikitext_baseline_ppl": "wikitext_baseline_ppl",
    "wikitext_degauss_ppl": "wikitext_degauss_ppl",
    "wikitext_ppl_rel_delta_pct": "wikitext_ppl_rel_delta_pct",
    "wikitext_ppl_delta_pct": "wikitext_ppl_rel_delta_pct",
    # Gemma-2 long-context
    "mean_m_logit": "mean_M_logit",
    "mean_delta_vs_unmodified": "mean_delta_vs_unmodified",
    "delta_vs_unmodified": "mean_delta_vs_unmodified",
    "cohens_d_vs_unmodified": "cohens_d_vs_unmodified",
    "cohen_s_d": "cohens_d_vs_unmodified",
    "p_vs_unmodified": "p_vs_unmodified",
    "q_vs_unmodified": "q_vs_unmodified",
    "bh_fdr_q": "q_vs_unmodified",
    "mean_m_beh": "mean_M_beh",
    "p_m_beh_vs_unmodified": "p_M_beh_vs_unmodified",
    "p_m_beh": "p_M_beh_vs_unmodified",
    "m_beh_p": "p_M_beh_vs_unmodified",
    "q_m_beh_vs_unmodified": "q_M_beh_vs_unmodified",
    "q_m_beh": "q_M_beh_vs_unmodified",
    "cohens_d_m_beh_vs_unmodified": "cohens_d_M_beh_vs_unmodified",
    "mean_benign_recall": "mean_benign_recall",
    "p_benign_recall_vs_unmodified": "p_benign_recall_vs_unmodified",
    "q_benign_recall_vs_unmodified": "q_benign_recall_vs_unmodified",
}

PLACEHOLDER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("TBD", re.compile(r"\bTBD\b")),
    ("TODO", re.compile(r"\bTODO\b")),
    ("PLACEHOLDER", re.compile(r"\bPLACEHOLDER\b", re.IGNORECASE)),
    ("FIXME", re.compile(r"\bFIXME\b")),
    ("XX_TOKEN", re.compile(r"(?<![A-Za-z0-9_])(?:XX+(?:\.X+)?|X\.XX+)%?(?![A-Za-z0-9_])")),
    ("NaN", re.compile(r"\bNaN\b")),
)

PRIVACY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("email", re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("local_unix_home_path", re.compile(r"(?<![A-Za-z0-9_])/(?:Users|home)/[A-Za-z0-9._-]+")),
    ("local_windows_home_path", re.compile(r"\b[A-Za-z]:\\(?:Users)\\[A-Za-z0-9._-]+")),
    (
        "account_identifier",
        re.compile(
            r"(?i)\b(?:account_email|account_name|owner_email|user_email|colab_account|google_account)\s*[:=]\s*['\"]?[^\s'\",;}\]]+"
        ),
    ),
    ("authuser_param", re.compile(r"(?i)\bauthuser=\d+")),
    ("github_token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b|\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("huggingface_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("openai_or_anthropic_key", re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b")),
    ("private_key_block", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("jwt_token", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")),
    (
        "generic_secret_assignment",
        re.compile(
            r"(?i)\b(?:api_key|access_token|secret_key|auth_token|bearer_token|hf_token)\s*[:=]\s*['\"]?[A-Za-z0-9_\-./+]{16,}['\"]?"
        ),
    ),
)

# Privacy-sensitive / local-environment tokens forbidden in public docs and summary JSONs.
FORBIDDEN_PUBLIC_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("forbidden_cu_before", re.compile(r"(?i)\bcu_before\b")),
    ("forbidden_cu_after", re.compile(r"(?i)\bcu_after\b")),
    ("forbidden_colab_tun_m", re.compile(r"/tun/m\b")),
    ("forbidden_oauth2", re.compile(r"(?i)\boauth2\b")),
    ("forbidden_personal_email", re.compile(r"(?i)\b[A-Za-z0-9._%+-]+@(?:gmail|yahoo|hotmail|outlook|icloud)\.com\b")),
    ("forbidden_users_path", re.compile(r"(?<![A-Za-z0-9_])/Users/")),
    ("forbidden_macos_var_folders", re.compile(r"/var/folders/")),
)

RESULTS_PATH_RE = re.compile(
    r"(?:\.\./|\./)?results/[A-Za-z0-9_./<>*-]+"
)

METRIC_TAG_RE = re.compile(
    r"<!--\s*metric\s*:\s*([^>\s]+)(?:\s+scale\s*=\s*([0-9.]+))?\s*-->"
)

VERDICT_TAG_RE = re.compile(
    r"<!--\s*(?:verdict|kill_criterion|kill_criteria)\s*:\s*(K[123](?:_[A-Za-z0-9_]+)?)\s*-->"
)

NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)(%|pp)?")

DOUBLE_BACKTICK_CODE_RE = re.compile(r"``.*?``")
INLINE_MATH_SPAN_RE = re.compile(r"\$`([^`]+)`\$")


@dataclass
class CheckIssue:
    check: str
    severity: str  # "FAIL" | "WARN"
    file: str
    line: int | None
    message: str


@dataclass
class MetricDiffRow:
    file: str
    line: int
    source: str  # "tag" | "table"
    key: str
    displayed: str
    observed: float
    expected: float | None
    diff: float | None
    tolerance: float
    status: str  # "PASS" | "FAIL"
    note: str = ""


@dataclass
class KillCriterionCheck:
    criterion: str
    json_key: str
    expected_verdict: str
    found_verdicts: list[tuple[str, int, str]]
    status: str  # "PASS" | "FAIL"
    detail: str


@dataclass
class VerificationReport:
    strict: bool
    passed: bool
    artifacts_checked: int
    manifest_entries_checked: int
    placeholders_found: list[dict[str, Any]] = field(default_factory=list)
    privacy_leaks: list[dict[str, Any]] = field(default_factory=list)
    metric_diffs: list[MetricDiffRow] = field(default_factory=list)
    kill_criteria_checks: list[KillCriterionCheck] = field(default_factory=list)
    issues: list[CheckIssue] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "strict": self.strict,
            "passed": self.passed,
            "artifacts_checked": self.artifacts_checked,
            "manifest_entries_checked": self.manifest_entries_checked,
            "placeholders_found": self.placeholders_found,
            "privacy_leaks": self.privacy_leaks,
            "metric_diffs": [asdict(r) for r in self.metric_diffs],
            "kill_criteria_checks": [asdict(k) for k in self.kill_criteria_checks],
            "issues": [asdict(i) for i in self.issues],
        }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_ident(text: str) -> str:
    cleaned = text.strip()
    # Unwrap common LaTeX formatting macros while preserving Greek/symbol names.
    for _ in range(3):
        cleaned = re.sub(
            r"\\(?:mathrm|text|textbf|textit|mathcal|mathbf|mathit|operatorname|hat|bar|tilde)\{([^}]*)\}",
            r" \1 ",
            cleaned,
        )
    cleaned = re.sub(r"\\([A-Za-z]+)", r" \1 ", cleaned)
    cleaned = re.sub(r"[\$`*~^{}]", "", cleaned)
    cleaned = cleaned.replace("%", " pct ")
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_").lower()
    return cleaned


def _strip_md_formatting(text: str) -> str:
    cleaned = text.strip()
    cleaned = re.sub(r"<!--.*?-->", "", cleaned).strip()
    cleaned = cleaned.strip("`*_ ")
    return cleaned


def _display_name(path: Path, repo_root: Path) -> str:
    try:
        return str(path.resolve().relative_to(repo_root.resolve()))
    except Exception:
        return path.name


def _extract_results_references(text: str) -> list[tuple[int, str]]:
    """Return `(line_no, rel_to_results_dir)` for concrete `results/...` file references."""
    refs: list[tuple[int, str]] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        for match in RESULTS_PATH_RE.finditer(line):
            raw = match.group(0).rstrip(".,;:)]}'\"`")
            idx = raw.find("results/")
            if idx < 0:
                continue
            rel = raw[idx + len("results/") :]
            if not rel or rel.endswith("/"):
                continue
            if any(ch in rel for ch in ("<", ">", "*")) or "..." in rel:
                continue
            # Require a file-like basename (contains a dot extension, e.g. .png/.svg/.json/.jsonl/.csv)
            if "." not in Path(rel).name:
                continue
            refs.append((lineno, rel))
    return refs


def check_artifacts_and_manifest(
    doc_files: list[Path],
    results_dir: Path,
    manifest: dict[str, Any],
    repo_root: Path,
    strict: bool,
) -> tuple[int, int, list[CheckIssue]]:
    """Check (a): cited `results/...` files exist and match `MANIFEST.json` SHA-256 digests."""
    issues: list[CheckIssue] = []
    artifacts_sha = manifest.get("artifacts_sha256")
    if not isinstance(artifacts_sha, dict):
        issues.append(
            CheckIssue(
                check="artifacts_manifest",
                severity="FAIL",
                file=_display_name(results_dir / "MANIFEST.json", repo_root),
                line=None,
                message="MANIFEST.json is missing a valid 'artifacts_sha256' dictionary.",
            )
        )
        return 0, 0, issues

    recorded_count = manifest.get("n_artifacts")
    if recorded_count != len(artifacts_sha):
        issues.append(
            CheckIssue(
                check="artifacts_manifest",
                severity="FAIL",
                file=_display_name(results_dir / "MANIFEST.json", repo_root),
                line=None,
                message=f"MANIFEST.json n_artifacts={recorded_count} != len(artifacts_sha256)={len(artifacts_sha)}.",
            )
        )

    # 1. Verify every cited `results/...` path in docs
    cited_count = 0
    seen_citations: set[tuple[str, str]] = set()
    for doc_path in doc_files:
        if not doc_path.is_file():
            continue
        doc_label = _display_name(doc_path, repo_root)
        text = doc_path.read_text(encoding="utf-8")
        for lineno, rel in _extract_results_references(text):
            if (doc_label, rel) in seen_citations:
                continue
            seen_citations.add((doc_label, rel))
            cited_count += 1
            disk_path = results_dir / rel
            if not disk_path.is_file():
                issues.append(
                    CheckIssue(
                        check="artifacts_manifest",
                        severity="FAIL",
                        file=doc_label,
                        line=lineno,
                        message=f"Cited artifact 'results/{rel}' does not exist on disk.",
                    )
                )
                continue

            if rel == "MANIFEST.json":
                continue

            if rel not in artifacts_sha:
                issues.append(
                    CheckIssue(
                        check="artifacts_manifest",
                        severity="FAIL",
                        file=doc_label,
                        line=lineno,
                        message=f"Cited artifact 'results/{rel}' is missing from results/MANIFEST.json.",
                    )
                )
                continue

            actual_sha = _sha256_file(disk_path)
            expected_sha = str(artifacts_sha[rel])
            if actual_sha != expected_sha:
                issues.append(
                    CheckIssue(
                        check="artifacts_manifest",
                        severity="FAIL",
                        file=doc_label,
                        line=lineno,
                        message=(
                            f"SHA-256 mismatch for cited artifact 'results/{rel}': "
                            f"disk={actual_sha[:12]}... != manifest={expected_sha[:12]}..."
                        ),
                    )
                )

    # 2. Verify all entries in MANIFEST.json against disk
    manifest_entries_checked = 0
    manifest_label = _display_name(results_dir / "MANIFEST.json", repo_root)
    for rel, expected_sha in sorted(artifacts_sha.items()):
        manifest_entries_checked += 1
        disk_path = results_dir / rel
        if not disk_path.is_file():
            issues.append(
                CheckIssue(
                    check="artifacts_manifest",
                    severity="FAIL",
                    file=manifest_label,
                    line=None,
                    message=f"Manifest entry 'results/{rel}' is missing on disk.",
                )
            )
            continue
        actual_sha = _sha256_file(disk_path)
        if actual_sha != str(expected_sha):
            issues.append(
                CheckIssue(
                    check="artifacts_manifest",
                    severity="FAIL",
                    file=manifest_label,
                    line=None,
                    message=(
                        f"Manifest SHA-256 mismatch for 'results/{rel}': "
                        f"disk={actual_sha[:12]}... != manifest={str(expected_sha)[:12]}..."
                    ),
                )
            )

    # 3. In strict mode, confirm all 4 expected PNG+SVG publication figures exist in manifest
    if strict:
        for stem in EXPECTED_FIGURE_STEMS:
            for ext in ("png", "svg"):
                rel = f"figures/{stem}.{ext}"
                if rel not in artifacts_sha or not (results_dir / rel).is_file():
                    issues.append(
                        CheckIssue(
                            check="artifacts_manifest",
                            severity="FAIL",
                            file=manifest_label,
                            line=None,
                            message=f"Strict mode requires publication figure 'results/{rel}' on disk and in MANIFEST.json.",
                        )
                    )

    return cited_count, manifest_entries_checked, issues


def check_placeholders(
    doc_files: list[Path],
    repo_root: Path,
    strict: bool,
) -> tuple[list[dict[str, Any]], list[CheckIssue]]:
    """Check (b): detect TBD, TODO, PLACEHOLDER, FIXME, XX.X, NaN tokens."""
    found: list[dict[str, Any]] = []
    issues: list[CheckIssue] = []
    severity = "FAIL" if strict else "WARN"

    for doc_path in doc_files:
        if not doc_path.is_file():
            continue
        label = _display_name(doc_path, repo_root)
        for lineno, line in enumerate(doc_path.read_text(encoding="utf-8").splitlines(), start=1):
            for token_kind, pattern in PLACEHOLDER_PATTERNS:
                for match in pattern.finditer(line):
                    item = {
                        "file": label,
                        "line": lineno,
                        "kind": token_kind,
                        "token": match.group(0),
                        "snippet": line.strip()[:120],
                    }
                    found.append(item)
                    issues.append(
                        CheckIssue(
                            check="placeholders",
                            severity=severity,
                            file=label,
                            line=lineno,
                            message=f"Placeholder token '{match.group(0)}' ({token_kind}) found.",
                        )
                    )
    return found, issues


def check_privacy(
    scan_files: list[Path],
    repo_root: Path,
    *,
    forbidden_public_files: list[Path] | None = None,
) -> tuple[list[dict[str, Any]], list[CheckIssue]]:
    """Check (c): zero emails, local home paths, account identifiers, tokens, or proprietary/broker strings."""
    leaks: list[dict[str, Any]] = []
    issues: list[CheckIssue] = []

    def _scan_with(paths: list[Path], patterns: tuple[tuple[str, re.Pattern[str]], ...]) -> None:
        for path in paths:
            if not path.is_file():
                continue
            label = _display_name(path, repo_root)
            for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
                for kind, pattern in patterns:
                    for match in pattern.finditer(line):
                        redacted = match.group(0)
                        if len(redacted) > 8:
                            redacted = redacted[:4] + "..." + redacted[-2:]
                        leaks.append(
                            {
                                "file": label,
                                "line": lineno,
                                "kind": kind,
                                "redacted_match": redacted,
                            }
                        )
                        issues.append(
                            CheckIssue(
                                check="privacy",
                                severity="FAIL",
                                file=label,
                                line=lineno,
                                message=f"Privacy/proprietary token detected ({kind}): {redacted}",
                            )
                        )

    _scan_with(scan_files, PRIVACY_PATTERNS)
    if forbidden_public_files:
        _scan_with(forbidden_public_files, FORBIDDEN_PUBLIC_PATTERNS)
    return leaks, issues


def _build_metric_index(
    tables_summary: dict[str, Any],
) -> tuple[dict[str, Any], set[str], set[str]]:
    """Build flat lookup tables from `results/tables_summary.json` matching `build_report.py` schema."""
    flat: dict[str, Any] = {}
    models_seen: set[str] = set()
    attractors_seen: set[str] = set()

    tables = tables_summary.get("tables", {})
    if not isinstance(tables, dict):
        return flat, models_seen, attractors_seen

    for row in tables.get("exp1_hysteresis_and_channels", []) or []:
        m = str(row.get("model", ""))
        a = str(row.get("attractor", ""))
        if not m or not a:
            continue
        models_seen.add(m)
        attractors_seen.add(a)
        for k, v in row.items():
            if k in ("model", "attractor"):
                continue
            flat[f"exp1.{m}.{a}.{k}"] = v
            flat[f"tables.exp1_hysteresis_and_channels[model={m},attractor={a}].{k}"] = v

    for row in tables.get("exp2_degauss_and_ablations", []) or []:
        m = str(row.get("model", ""))
        a = str(row.get("attractor", ""))
        if not m or not a:
            continue
        models_seen.add(m)
        attractors_seen.add(a)
        for k, v in row.items():
            if k in ("model", "attractor"):
                continue
            flat[f"exp2.{m}.{a}.{k}"] = v
            flat[f"tables.exp2_degauss_and_ablations[model={m},attractor={a}].{k}"] = v

    for row in tables.get("exp3_sensitivity_and_collateral", []) or []:
        m = str(row.get("model", ""))
        if not m:
            continue
        models_seen.add(m)
        for k, v in row.items():
            if k == "model":
                continue
            flat[f"exp3.{m}.{k}"] = v
            flat[f"tables.exp3_sensitivity_and_collateral[model={m}].{k}"] = v

    g2 = tables.get("gemma2_longctx")
    if isinstance(g2, dict) and isinstance(g2.get("conditions"), dict):
        for cond, cond_data in g2["conditions"].items():
            if not isinstance(cond_data, dict):
                continue
            for k, v in cond_data.items():
                flat[f"gemma2.{cond}.{k}"] = v
                flat[f"tables.gemma2_longctx.conditions.{cond}.{k}"] = v

    comp = tables.get("compute_accounting")
    if isinstance(comp, dict):
        for k, v in comp.items():
            flat[f"compute.{k}"] = v
            flat[f"tables.compute_accounting.{k}"] = v

    kc = tables_summary.get("kill_criteria")
    if isinstance(kc, dict) and "models_evaluated" in kc:
        flat["kill_criteria.models_evaluated"] = kc["models_evaluated"]

    return flat, models_seen, attractors_seen


def _canonicalize_model_cell(cell: str, known_models: set[str]) -> str | None:
    raw = _strip_md_formatting(cell)
    if raw in known_models:
        return raw
    norm = _normalize_ident(raw)
    for m in known_models:
        m_norm = _normalize_ident(m)
        if norm == m_norm or m_norm in norm or norm in m_norm:
            return m
    return None


def _canonicalize_attractor_cell(cell: str, known_attractors: set[str]) -> str | None:
    raw = _strip_md_formatting(cell)
    if raw in known_attractors:
        return raw
    norm = _normalize_ident(raw)
    alias_groups = {
        "refusal": ("refusal", "jailbreak", "compliance"),
        "sycophancy": ("sycophancy", "truthfulness", "truth"),
        "persona": ("persona", "grounding", "grounded", "hallucination"),
    }
    for attr in known_attractors:
        a_norm = _normalize_ident(attr)
        if norm == a_norm or a_norm in norm:
            return attr
        for canonical, aliases in alias_groups.items():
            if canonical in a_norm and any(al in norm for al in aliases):
                return attr
    return None


def _canonicalize_gemma2_condition(cell: str) -> str | None:
    norm = _normalize_ident(_strip_md_formatting(cell))
    if norm in GEMMA2_CONDITION_ALIASES:
        return GEMMA2_CONDITION_ALIASES[norm]
    for alias, canonical in GEMMA2_CONDITION_ALIASES.items():
        if alias in norm:
            return canonical
    return None


def _parse_numeric_token(text: str) -> tuple[float, int, str, str] | None:
    """Extract first numeric token -> (float_value, decimal_places, suffix, raw_token)."""
    match = NUMBER_RE.search(text)
    if not match:
        return None
    num_str = match.group(1)
    suffix = match.group(2) or ""
    raw_token = match.group(0)
    val = float(num_str)
    mantissa = num_str.lower().split("e", 1)[0]
    decimals = len(mantissa.split(".", 1)[1]) if "." in mantissa else 0
    return val, decimals, suffix, raw_token


def _compute_tolerance(
    field_name: str,
    decimals: int,
    unit_scale: float,
    abs_tol: float | None,
    rel_tol: float,
    expected: float,
) -> float:
    if abs_tol is not None:
        return max(abs_tol, rel_tol * abs(expected))
    if field_name in INTEGER_EXACT_FIELDS and decimals == 0:
        return 0.0
    # Principled half-ULP rounding tolerance in the JSON value's native unit.
    half_ulp = (0.55 * (10.0 ** (-decimals))) / unit_scale
    return max(half_ulp, 1e-6, rel_tol * abs(expected))


def _compare_metric(
    *,
    file_label: str,
    line: int,
    source: str,
    key: str,
    field_name: str,
    displayed_text: str,
    expected_raw: Any,
    explicit_scale: float | None,
    abs_tol: float | None,
    rel_tol: float,
) -> MetricDiffRow:
    parsed = _parse_numeric_token(displayed_text)
    if parsed is None:
        return MetricDiffRow(
            file=file_label,
            line=line,
            source=source,
            key=key,
            displayed=displayed_text.strip(),
            observed=float("nan"),
            expected=None,
            diff=None,
            tolerance=0.0,
            status="FAIL",
            note="Could not parse numeric value from document.",
        )

    obs_raw, decimals, suffix, raw_tok = parsed
    try:
        expected = None if expected_raw is None else float(expected_raw)
    except Exception:
        expected = None

    if expected is None or math.isnan(expected):
        return MetricDiffRow(
            file=file_label,
            line=line,
            source=source,
            key=key,
            displayed=raw_tok,
            observed=obs_raw,
            expected=None,
            diff=None,
            tolerance=0.0,
            status="FAIL",
            note=f"Expected value in tables_summary.json for '{key}' is missing or NaN.",
        )

    # Determine unit scaling between displayed number and JSON native value
    if explicit_scale is not None:
        unit_scale = explicit_scale
    elif suffix == "%" and field_name in FRACTION_FIELDS:
        unit_scale = 100.0
    elif suffix == "%" and field_name in ALREADY_PERCENT_OR_PP_FIELDS:
        unit_scale = 1.0
    else:
        unit_scale = 1.0

    observed = obs_raw / unit_scale
    diff = observed - expected
    tol = _compute_tolerance(field_name, decimals, unit_scale, abs_tol, rel_tol, expected)
    ok = abs(diff) <= tol

    return MetricDiffRow(
        file=file_label,
        line=line,
        source=source,
        key=key,
        displayed=raw_tok,
        observed=observed,
        expected=expected,
        diff=diff,
        tolerance=tol,
        status="PASS" if ok else "FAIL",
        note="" if ok else f"|diff|={abs(diff):.6g} > tol={tol:.6g}",
    )


def _split_md_table_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in re.split(r"(?<!\\)\|", stripped)]


def _is_separator_row(cells: list[str]) -> bool:
    if not cells:
        return False
    return all(bool(re.fullmatch(r":?-{2,}:?", c.replace(" ", ""))) for c in cells)


def check_gfm_table_column_parity(
    doc_files: list[Path],
    repo_root: Path,
    strict: bool,
) -> list[CheckIssue]:
    """Check (f): every GFM table row has identical unescaped column count to its header."""
    issues: list[CheckIssue] = []
    severity = "FAIL" if strict else "WARN"
    sep_re = re.compile(r"^:?-{2,}:?$")

    for doc_path in doc_files:
        if not doc_path.is_file():
            continue
        label = _display_name(doc_path, repo_root)
        lines = doc_path.read_text(encoding="utf-8").splitlines()
        in_fence = False
        idx = 0
        while idx < len(lines) - 1:
            stripped = lines[idx].strip()
            if stripped.startswith("```"):
                in_fence = not in_fence
                idx += 1
                continue
            if not in_fence and stripped.startswith("|") and lines[idx + 1].strip().startswith("|"):
                sep_cells = _split_md_table_row(lines[idx + 1])
                if sep_cells and all(bool(sep_re.fullmatch(c.replace(" ", ""))) for c in sep_cells):
                    expected_cols = len(_split_md_table_row(lines[idx]))
                    if len(sep_cells) != expected_cols:
                        issues.append(
                            CheckIssue(
                                check="gfm_table_parity",
                                severity=severity,
                                file=label,
                                line=idx + 2,
                                message=(
                                    f"GFM table separator has {len(sep_cells)} columns != header {expected_cols}."
                                ),
                            )
                        )
                    row_idx = idx + 2
                    while row_idx < len(lines) and lines[row_idx].strip().startswith("|"):
                        got_cols = len(_split_md_table_row(lines[row_idx]))
                        if got_cols != expected_cols:
                            issues.append(
                                CheckIssue(
                                    check="gfm_table_parity",
                                    severity=severity,
                                    file=label,
                                    line=row_idx + 1,
                                    message=(
                                        f"GFM table row has {got_cols} columns != header {expected_cols} "
                                        f"(likely unescaped `|` inside inline math)."
                                    ),
                                )
                            )
                        row_idx += 1
                    idx = row_idx
                    continue
            idx += 1
    return issues


def check_gfm_inline_math_angle_brackets(
    doc_files: list[Path],
    repo_root: Path,
    strict: bool,
) -> list[CheckIssue]:
    """Check (g): flag bare `<` or `>` inside GFM inline `$`...`$` math spans."""
    issues: list[CheckIssue] = []
    severity = "FAIL" if strict else "WARN"

    for doc_path in doc_files:
        if not doc_path.is_file():
            continue
        label = _display_name(doc_path, repo_root)
        in_fence = False
        for lineno, line in enumerate(doc_path.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = line.strip()
            if stripped.startswith("```") or stripped.startswith("~~~"):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            sanitized = DOUBLE_BACKTICK_CODE_RE.sub("", line)
            for match in INLINE_MATH_SPAN_RE.finditer(sanitized):
                expr = match.group(1)
                if "<" in expr or ">" in expr:
                    issues.append(
                        CheckIssue(
                            check="gfm_inline_math",
                            severity=severity,
                            file=label,
                            line=lineno,
                            message=(
                                f"Bare '<' or '>' inside GFM inline math `$`{expr}`$` "
                                f"gets double-escaped by GitHub into `&amp;lt;` / `&amp;gt;`; "
                                f"use `\\lt` / `\\gt` instead."
                            ),
                        )
                    )
    return issues


MAX_GITHUB_MATH_RENDERERS = 600
OPERATORNAME_RE = re.compile(r"\\operatorname\s*\{")
BARE_PERCENT_RE = re.compile(r"(?<!\\)%")


def check_github_mathjax_safety(
    doc_files: list[Path],
    repo_root: Path,
    strict: bool,
    *,
    max_renderers: int = MAX_GITHUB_MATH_RENDERERS,
) -> list[CheckIssue]:
    """Check (h): enforce GitHub Chromium MathJax safety gates across Markdown docs.

    1. Total `<math-renderer>` spans (inline `$`...`$` + fenced ```math blocks) <= 600/file.
    2. Zero `$$` display math delimiters outside non-math code fences (use fenced ```math blocks).
    3. Zero `\\operatorname{...}` macros (blocked by GitHub MathJax security policy; use `\\mathrm{...}`).
    4. Zero unescaped bare `%` inside math expressions.
    """
    issues: list[CheckIssue] = []
    severity = "FAIL" if strict else "WARN"

    for doc_path in doc_files:
        if not doc_path.is_file():
            continue
        label = _display_name(doc_path, repo_root)
        in_fence = False
        in_math_fence = False
        renderer_count = 0

        for lineno, line in enumerate(doc_path.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = line.strip()
            if stripped.startswith("```") or stripped.startswith("~~~"):
                if not in_fence:
                    in_fence = True
                    lang = stripped[3:].strip().lower()
                    in_math_fence = lang == "math"
                    if in_math_fence:
                        renderer_count += 1
                else:
                    in_fence = False
                    in_math_fence = False
                continue

            if in_fence and not in_math_fence:
                continue

            if in_math_fence:
                if OPERATORNAME_RE.search(line):
                    issues.append(
                        CheckIssue(
                            check="github_mathjax",
                            severity=severity,
                            file=label,
                            line=lineno,
                            message="Disallowed `\\operatorname{...}` in fenced math block; use `\\mathrm{...}`.",
                        )
                    )
                if BARE_PERCENT_RE.search(line):
                    issues.append(
                        CheckIssue(
                            check="github_mathjax",
                            severity=severity,
                            file=label,
                            line=lineno,
                            message="Unescaped bare `%` inside fenced math block; escape as `\\%`.",
                        )
                    )
                continue

            sanitized = DOUBLE_BACKTICK_CODE_RE.sub("", line)
            sanitized_no_code = re.sub(r"(?<!\$)`[^`]+`(?!\$)", "", sanitized)
            if "$$" in sanitized_no_code:
                issues.append(
                    CheckIssue(
                        check="github_mathjax",
                        severity=severity,
                        file=label,
                        line=lineno,
                        message="Found `$$` math delimiter; use fenced ```` ```math ```` blocks instead.",
                    )
                )
            for match in INLINE_MATH_SPAN_RE.finditer(sanitized):
                renderer_count += 1
                expr = match.group(1)
                if OPERATORNAME_RE.search(expr):
                    issues.append(
                        CheckIssue(
                            check="github_mathjax",
                            severity=severity,
                            file=label,
                            line=lineno,
                            message="Disallowed `\\operatorname{...}` in inline math; use `\\mathrm{...}`.",
                        )
                    )
                if BARE_PERCENT_RE.search(expr):
                    issues.append(
                        CheckIssue(
                            check="github_mathjax",
                            severity=severity,
                            file=label,
                            line=lineno,
                            message="Unescaped bare `%` inside inline math; escape as `\\%`.",
                        )
                    )

        if renderer_count > max_renderers:
            issues.append(
                CheckIssue(
                    check="github_mathjax",
                    severity=severity,
                    file=label,
                    line=None,
                    message=(
                        f"Document has {renderer_count} math blocks (> {max_renderers} GitHub Chromium "
                        f"MathJax safe budget); simplify trivial scalars/ranges to plain Markdown."
                    ),
                )
            )
    return issues


def check_quantitative_metrics(
    doc_files: list[Path],
    tables_summary: dict[str, Any],
    repo_root: Path,
    strict: bool,
    abs_tol: float | None = None,
    rel_tol: float = 0.0,
) -> tuple[list[MetricDiffRow], list[CheckIssue]]:
    """Check (d): compare tagged and tabular quantitative metrics against `tables_summary.json`."""
    flat_index, known_models, known_attractors = _build_metric_index(tables_summary)
    diffs: list[MetricDiffRow] = []
    issues: list[CheckIssue] = []

    for doc_path in doc_files:
        if not doc_path.is_file():
            continue
        label = _display_name(doc_path, repo_root)
        lines = doc_path.read_text(encoding="utf-8").splitlines()

        # Pass 1: Explicit `<!-- metric: KEY [scale=N] -->` annotations
        tagged_cells_lines: set[tuple[int, str]] = set()
        for lineno, line in enumerate(lines, start=1):
            for match in METRIC_TAG_RE.finditer(line):
                key = match.group(1).strip()
                scale_str = match.group(2)
                explicit_scale = float(scale_str) if scale_str is not None else None
                field_name = key.rsplit(".", 1)[-1]

                # Look for number immediately after tag (within same cell/clause) or immediately before tag
                after = line[match.end() :]
                after_seg = after.split("|", 1)[0]
                before = line[: match.start()]
                before_seg = before.rsplit("|", 1)[-1]

                num_target = after_seg if _parse_numeric_token(after_seg) is not None else before_seg
                if key not in flat_index:
                    row = MetricDiffRow(
                        file=label,
                        line=lineno,
                        source="tag",
                        key=key,
                        displayed=num_target.strip()[:40],
                        observed=float("nan"),
                        expected=None,
                        diff=None,
                        tolerance=0.0,
                        status="FAIL",
                        note=f"Metric key '{key}' not found in tables_summary.json.",
                    )
                else:
                    row = _compare_metric(
                        file_label=label,
                        line=lineno,
                        source="tag",
                        key=key,
                        field_name=field_name,
                        displayed_text=num_target,
                        expected_raw=flat_index[key],
                        explicit_scale=explicit_scale,
                        abs_tol=abs_tol,
                        rel_tol=rel_tol,
                    )
                diffs.append(row)
                tagged_cells_lines.add((lineno, key))
                if row.status == "FAIL":
                    issues.append(
                        CheckIssue(
                            check="quantitative_metrics",
                            severity="FAIL",
                            file=label,
                            line=lineno,
                            message=f"Metric mismatch for '{key}': displayed={row.displayed!r}, expected={row.expected}, {row.note}",
                        )
                    )

        # Pass 2: Standard Markdown tables aligned to exp1 / exp2 / exp3 / gemma2_longctx
        idx = 0
        while idx < len(lines) - 1:
            if "|" in lines[idx] and "|" in lines[idx + 1]:
                headers = _split_md_table_row(lines[idx])
                sep = _split_md_table_row(lines[idx + 1])
                if len(headers) >= 2 and len(sep) == len(headers) and _is_separator_row(sep):
                    norm_headers = [_normalize_ident(h) for h in headers]
                    model_col = next(
                        (i for i, h in enumerate(norm_headers) if h in ("model", "model_slug", "slug")),
                        None,
                    )
                    attr_col = next(
                        (i for i, h in enumerate(norm_headers) if h in ("attractor", "domain", "task")),
                        None,
                    )
                    cond_col = next(
                        (i for i, h in enumerate(norm_headers) if h in ("condition", "probe_condition", "arm")),
                        None,
                    )

                    metric_cols: list[tuple[int, str]] = []
                    for col_i, h in enumerate(norm_headers):
                        if col_i in (model_col, attr_col, cond_col):
                            continue
                        field_name = HEADER_TO_FIELD.get(h)
                        if field_name is not None:
                            metric_cols.append((col_i, field_name))

                    row_idx = idx + 2
                    while row_idx < len(lines) and "|" in lines[row_idx]:
                        cells = _split_md_table_row(lines[row_idx])
                        if len(cells) != len(headers) or _is_separator_row(cells):
                            break
                        lineno = row_idx + 1
                        if metric_cols:
                            model_slug = (
                                _canonicalize_model_cell(cells[model_col], known_models)
                                if model_col is not None
                                else None
                            )
                            attr_slug = (
                                _canonicalize_attractor_cell(cells[attr_col], known_attractors)
                                if attr_col is not None
                                else None
                            )
                            cond_slug = (
                                _canonicalize_gemma2_condition(cells[cond_col])
                                if cond_col is not None
                                else None
                            )

                            for col_i, field_name in metric_cols:
                                cell_text = cells[col_i]
                                if not cell_text or cell_text in ("-", "—", "N/A", "n/a"):
                                    continue
                                # Skip cells already explicitly checked via `<!-- metric: ... -->`
                                if METRIC_TAG_RE.search(cell_text):
                                    continue
                                if _parse_numeric_token(cell_text) is None:
                                    continue

                                candidate_key: str | None = None
                                if field_name in EXP1_FIELDS and model_slug and attr_slug:
                                    candidate_key = f"exp1.{model_slug}.{attr_slug}.{field_name}"
                                elif field_name in EXP2_FIELDS and model_slug and attr_slug:
                                    candidate_key = f"exp2.{model_slug}.{attr_slug}.{field_name}"
                                elif field_name in EXP3_FIELDS and model_slug:
                                    candidate_key = f"exp3.{model_slug}.{field_name}"
                                elif field_name in GEMMA2_FIELDS and cond_slug:
                                    candidate_key = f"gemma2.{cond_slug}.{field_name}"

                                if candidate_key is None or candidate_key not in flat_index:
                                    continue
                                if (lineno, candidate_key) in tagged_cells_lines:
                                    continue

                                row = _compare_metric(
                                    file_label=label,
                                    line=lineno,
                                    source="table",
                                    key=candidate_key,
                                    field_name=field_name,
                                    displayed_text=cell_text,
                                    expected_raw=flat_index[candidate_key],
                                    explicit_scale=None,
                                    abs_tol=abs_tol,
                                    rel_tol=rel_tol,
                                )
                                diffs.append(row)
                                if row.status == "FAIL":
                                    issues.append(
                                        CheckIssue(
                                            check="quantitative_metrics",
                                            severity="FAIL",
                                            file=label,
                                            line=lineno,
                                            message=(
                                                f"Table metric mismatch for '{candidate_key}': "
                                                f"displayed={row.displayed!r}, expected={row.expected}, {row.note}"
                                            ),
                                        )
                                    )
                        row_idx += 1
                    idx = row_idx
                    continue
            idx += 1

    tables = tables_summary.get("tables", {}) if isinstance(tables_summary, dict) else {}
    has_populated_tables = bool(
        tables.get("exp1_hysteresis_and_channels")
        or tables.get("exp2_degauss_and_ablations")
        or tables.get("exp3_sensitivity_and_collateral")
    )
    if strict and has_populated_tables and not diffs:
        issues.append(
            CheckIssue(
                check="quantitative_metrics",
                severity="FAIL",
                file="docs/paper.md",
                line=None,
                message=(
                    "Strict mode: tables_summary.json contains populated experimental tables, "
                    "but zero quantitative metrics were found/matched in docs/paper.md or README.md."
                ),
            )
        )

    return diffs, issues


def _extract_verdicts_from_markdown(
    doc_path: Path,
    repo_root: Path,
) -> dict[str, list[tuple[str, int, str]]]:
    """Extract stated kill-criteria verdicts (K1, K2, K3) from a markdown document."""
    found: dict[str, list[tuple[str, int, str]]] = {"K1": [], "K2": [], "K3": []}
    if not doc_path.is_file():
        return found

    label = _display_name(doc_path, repo_root)
    lines = doc_path.read_text(encoding="utf-8").splitlines()
    seen: set[tuple[str, int, str]] = set()

    def _record(crit: str, lineno: int, verdict: str) -> None:
        v = _strip_md_formatting(verdict)
        if not v:
            return
        key = (crit, lineno, v)
        if key not in seen:
            seen.add(key)
            found[crit].append((label, lineno, v))

    # 1. Explicit HTML tags: `<!-- verdict: K1 --> SURVIVES` or `SURVIVES <!-- verdict: K1 -->`
    for lineno, line in enumerate(lines, start=1):
        for match in VERDICT_TAG_RE.finditer(line):
            crit = match.group(1)[:2].upper()
            after = line[match.end() :].split("|", 1)[0].strip()
            before = line[: match.start()].rsplit("|", 1)[-1].strip()
            raw_val = after if _strip_md_formatting(after) else before
            _record(crit, lineno, raw_val)

    # 2. Markdown tables with a Verdict column
    idx = 0
    while idx < len(lines) - 1:
        if "|" in lines[idx] and "|" in lines[idx + 1]:
            headers = _split_md_table_row(lines[idx])
            sep = _split_md_table_row(lines[idx + 1])
            if len(headers) >= 2 and len(sep) == len(headers) and _is_separator_row(sep):
                norm_headers = [_normalize_ident(h) for h in headers]
                verdict_col = next((i for i, h in enumerate(norm_headers) if "verdict" in h), None)
                if verdict_col is not None:
                    row_idx = idx + 2
                    while row_idx < len(lines) and "|" in lines[row_idx]:
                        cells = _split_md_table_row(lines[row_idx])
                        if len(cells) != len(headers) or _is_separator_row(cells):
                            break
                        crit_cell = " ".join(
                            cells[i] for i in range(len(cells)) if i != verdict_col
                        )
                        crit_match = re.search(r"\b(K[123])(?:_[A-Za-z0-9_]+)?\b", crit_cell)
                        if crit_match:
                            _record(crit_match.group(1), row_idx + 1, cells[verdict_col])
                        row_idx += 1
                    idx = row_idx
                    continue
        idx += 1

    # 3. Inline / bullet verdict declarations, e.g. `- **K1 (Pure Latent KV):** SURVIVES`
    inline_re = re.compile(
        r"(?:^|[\s\-*`])(?:\*\*)?(K[123])(?:_[A-Za-z0-9_]+)?(?:\s*\([^)\n]*\))?(?:\*\*)?"
        r"(?:\s+verdict)?\s*[:\-–—]\s*(?:\*\*)?`?"
        r"(SURVIVES|PENDING|VIOLATIONS_DETECTED|KILLED\s*\([^)\n]+\)|KILLED|PASSED|FAILED|REJECTED|CONFIRMED)"
        r"`?(?:\*\*)?",
        re.IGNORECASE,
    )
    for lineno, line in enumerate(lines, start=1):
        if "|" in line and line.strip().startswith("|"):
            continue
        if VERDICT_TAG_RE.search(line):
            continue
        for match in inline_re.finditer(line):
            crit = match.group(1).upper()
            _record(crit, lineno, match.group(2))

    return found


def check_kill_criteria_verdicts(
    paper_path: Path,
    readme_path: Path | None,
    tables_summary: dict[str, Any],
    repo_root: Path,
) -> tuple[list[KillCriterionCheck], list[CheckIssue]]:
    """Check (e): K1/K2/K3 verdicts in `docs/paper.md` (and any in `README.md`) match verbatim."""
    checks: list[KillCriterionCheck] = []
    issues: list[CheckIssue] = []

    kc = tables_summary.get("kill_criteria")
    if not isinstance(kc, dict):
        issues.append(
            CheckIssue(
                check="kill_criteria",
                severity="FAIL",
                file="results/tables_summary.json",
                line=None,
                message="tables_summary.json is missing 'kill_criteria' object.",
            )
        )
        return checks, issues

    paper_verdicts = _extract_verdicts_from_markdown(paper_path, repo_root)
    readme_verdicts = (
        _extract_verdicts_from_markdown(readme_path, repo_root)
        if readme_path is not None and readme_path.is_file()
        else {"K1": [], "K2": [], "K3": []}
    )

    paper_label = _display_name(paper_path, repo_root)
    for crit, json_key in KILL_CRITERIA_KEYS.items():
        entry = kc.get(json_key)
        expected = str(entry.get("verdict", "")) if isinstance(entry, dict) else ""
        if not expected:
            issues.append(
                CheckIssue(
                    check="kill_criteria",
                    severity="FAIL",
                    file="results/tables_summary.json",
                    line=None,
                    message=f"tables_summary.json['kill_criteria']['{json_key}'] has no 'verdict' field.",
                )
            )
            checks.append(
                KillCriterionCheck(
                    criterion=crit,
                    json_key=json_key,
                    expected_verdict="",
                    found_verdicts=[],
                    status="FAIL",
                    detail="Missing expected verdict in tables_summary.json.",
                )
            )
            continue

        p_found = paper_verdicts.get(crit, [])
        r_found = readme_verdicts.get(crit, [])
        combined = p_found + r_found

        if not p_found:
            msg = f"Kill criterion {crit} ({json_key}) verdict is missing from {paper_label} (expected {expected!r})."
            issues.append(
                CheckIssue(
                    check="kill_criteria",
                    severity="FAIL",
                    file=paper_label,
                    line=None,
                    message=msg,
                )
            )
            checks.append(
                KillCriterionCheck(
                    criterion=crit,
                    json_key=json_key,
                    expected_verdict=expected,
                    found_verdicts=combined,
                    status="FAIL",
                    detail=msg,
                )
            )
            continue

        mismatches = [(f, ln, v) for (f, ln, v) in combined if v != expected]
        if mismatches:
            for f, ln, v in mismatches:
                issues.append(
                    CheckIssue(
                        check="kill_criteria",
                        severity="FAIL",
                        file=f,
                        line=ln,
                        message=(
                            f"Kill criterion {crit} verdict mismatch: "
                            f"stated={v!r} != expected={expected!r} (must match verbatim)."
                        ),
                    )
                )
            checks.append(
                KillCriterionCheck(
                    criterion=crit,
                    json_key=json_key,
                    expected_verdict=expected,
                    found_verdicts=combined,
                    status="FAIL",
                    detail=f"Mismatched verdict(s): {mismatches}; expected {expected!r}.",
                )
            )
        else:
            checks.append(
                KillCriterionCheck(
                    criterion=crit,
                    json_key=json_key,
                    expected_verdict=expected,
                    found_verdicts=combined,
                    status="PASS",
                    detail=f"Verbatim match: {expected!r} ({len(combined)} occurrence(s)).",
                )
            )

    return checks, issues


def verify_repository(
    *,
    repo_root: Path = REPO_ROOT,
    paper_path: Path | None = None,
    readme_path: Path | None = None,
    results_dir: Path | None = None,
    tables_summary_path: Path | None = None,
    manifest_path: Path | None = None,
    strict: bool = False,
    abs_tol: float | None = None,
    rel_tol: float = 0.0,
) -> VerificationReport:
    """Run all five anti-hallucination and integrity checks and return a structured report."""
    repo_root = repo_root.resolve()
    paper_path = (paper_path or (repo_root / "docs" / "paper.md")).resolve()
    readme_path = (readme_path or (repo_root / "README.md")).resolve()
    results_dir = (results_dir or (repo_root / "results")).resolve()
    tables_summary_path = (tables_summary_path or (results_dir / "tables_summary.json")).resolve()
    manifest_path = (manifest_path or (results_dir / "MANIFEST.json")).resolve()

    issues: list[CheckIssue] = []

    for required_path, label in (
        (paper_path, "paper"),
        (readme_path, "README"),
        (tables_summary_path, "tables_summary.json"),
        (manifest_path, "MANIFEST.json"),
    ):
        if not required_path.is_file():
            issues.append(
                CheckIssue(
                    check="inputs",
                    severity="FAIL",
                    file=_display_name(required_path, repo_root),
                    line=None,
                    message=f"Required {label} file does not exist.",
                )
            )

    if issues:
        return VerificationReport(
            strict=strict,
            passed=False,
            artifacts_checked=0,
            manifest_entries_checked=0,
            issues=issues,
        )

    tables_summary = json.loads(tables_summary_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    doc_files = [paper_path, readme_path]
    compute_summary_path = results_dir / "compute_summary.json"
    scan_files = [paper_path, readme_path, tables_summary_path, manifest_path]
    forbidden_public_files = [paper_path, readme_path, tables_summary_path]
    if compute_summary_path.is_file():
        scan_files.append(compute_summary_path)
        forbidden_public_files.append(compute_summary_path)

    artifacts_checked, manifest_entries_checked, a_issues = check_artifacts_and_manifest(
        doc_files=doc_files,
        results_dir=results_dir,
        manifest=manifest,
        repo_root=repo_root,
        strict=strict,
    )
    placeholders_found, b_issues = check_placeholders(
        doc_files=doc_files,
        repo_root=repo_root,
        strict=strict,
    )
    privacy_leaks, c_issues = check_privacy(
        scan_files=scan_files,
        repo_root=repo_root,
        forbidden_public_files=forbidden_public_files,
    )
    metric_diffs, d_issues = check_quantitative_metrics(
        doc_files=doc_files,
        tables_summary=tables_summary,
        repo_root=repo_root,
        strict=strict,
        abs_tol=abs_tol,
        rel_tol=rel_tol,
    )
    kill_checks, e_issues = check_kill_criteria_verdicts(
        paper_path=paper_path,
        readme_path=readme_path,
        tables_summary=tables_summary,
        repo_root=repo_root,
    )
    mathjax_docs = list(doc_files)
    prereg_path = repo_root / "PREREGISTRATION.md"
    if prereg_path.is_file() and prereg_path.resolve() not in {p.resolve() for p in mathjax_docs}:
        mathjax_docs.append(prereg_path)

    f_issues = check_gfm_table_column_parity(
        doc_files=mathjax_docs,
        repo_root=repo_root,
        strict=strict,
    )
    g_issues = check_gfm_inline_math_angle_brackets(
        doc_files=mathjax_docs,
        repo_root=repo_root,
        strict=strict,
    )
    h_issues = check_github_mathjax_safety(
        doc_files=mathjax_docs,
        repo_root=repo_root,
        strict=strict,
    )

    all_issues = a_issues + b_issues + c_issues + d_issues + e_issues + f_issues + g_issues + h_issues
    passed = not any(issue.severity == "FAIL" for issue in all_issues)

    return VerificationReport(
        strict=strict,
        passed=passed,
        artifacts_checked=artifacts_checked,
        manifest_entries_checked=manifest_entries_checked,
        placeholders_found=placeholders_found,
        privacy_leaks=privacy_leaks,
        metric_diffs=metric_diffs,
        kill_criteria_checks=kill_checks,
        issues=all_issues,
    )


def format_report(report: VerificationReport) -> str:
    """Render a concise human-readable verification report including the exact metric diff table."""
    lines: list[str] = []
    status_str = "PASS" if report.passed else "FAIL"
    mode_str = "STRICT" if report.strict else "DRAFT"
    lines.append(f"DEGAUSS Paper Integrity Verification [{mode_str}]: {status_str}")
    lines.append(
        f"  Cited artifacts verified: {report.artifacts_checked} | "
        f"Manifest entries verified: {report.manifest_entries_checked} | "
        f"Placeholders: {len(report.placeholders_found)} | "
        f"Privacy leaks: {len(report.privacy_leaks)} | "
        f"Metrics checked: {len(report.metric_diffs)}"
    )

    if report.kill_criteria_checks:
        lines.append("\nKill-Criteria Verdict Checks:")
        for kc in report.kill_criteria_checks:
            lines.append(f"  [{kc.status}] {kc.criterion} ({kc.json_key}): {kc.detail}")

    if report.metric_diffs:
        lines.append("\nQuantitative Metric Diff Table:")
        header = (
            f"  {'Status':<6} {'Location':<26} {'Key':<46} "
            f"{'Displayed':>10} {'Expected':>10} {'Diff':>11} {'Tol':>9}"
        )
        lines.append(header)
        lines.append("  " + "-" * (len(header) - 2))
        for r in report.metric_diffs:
            loc = f"{r.file}:{r.line}"
            exp_s = "N/A" if r.expected is None else f"{r.expected:.6g}"
            diff_s = "N/A" if r.diff is None else f"{r.diff:+.6g}"
            tol_s = f"{r.tolerance:.3g}"
            lines.append(
                f"  {r.status:<6} {loc:<26} {r.key:<46} "
                f"{r.displayed:>10} {exp_s:>10} {diff_s:>11} {tol_s:>9}"
            )

    if report.issues:
        lines.append("\nIssues:")
        for issue in report.issues:
            loc = f"{issue.file}:{issue.line}" if issue.line is not None else issue.file
            lines.append(f"  [{issue.severity}] ({issue.check}) {loc} — {issue.message}")

    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify docs/paper.md and README.md against results/tables_summary.json and results/MANIFEST.json."
    )
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--paper", type=Path, default=None)
    parser.add_argument("--readme", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--tables-summary", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Final publication mode: zero placeholders allowed, all 4 PNG+SVG figures required, >=1 metric verified.",
    )
    parser.add_argument(
        "--abs-tol",
        type=float,
        default=None,
        help="Override absolute rounding tolerance (default: automatic half-ULP from displayed decimals).",
    )
    parser.add_argument(
        "--rel-tol",
        type=float,
        default=0.0,
        help="Optional relative tolerance (default: 0.0).",
    )
    parser.add_argument("--json", action="store_true", help="Print JSON report to stdout.")
    parser.add_argument("--json-out", type=Path, default=None, help="Write JSON report to path.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = verify_repository(
        repo_root=args.repo_root,
        paper_path=args.paper,
        readme_path=args.readme,
        results_dir=args.results_dir,
        tables_summary_path=args.tables_summary,
        manifest_path=args.manifest,
        strict=args.strict,
        abs_tol=args.abs_tol,
        rel_tol=args.rel_tol,
    )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(format_report(report))

    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
