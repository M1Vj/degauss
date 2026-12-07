#!/usr/bin/env python3
"""Resumable, time-budgeted consolidated S1 + S2 + S3 experiment runner for any DEGAUSS model slug.

Executes and atomically checkpoints every sub-stage under `results/<model_slug>/`:
  1. `s1_calibration`         - M_logit vs M_beh temperature calibration & Spearman rho >= 0.80 gate
  2. `s1_proto1a`             - Length-matched Protocol 1A (+ Random-Direction control + Spherical control + tau sensitivity on 7B)
  3. `s1_proto1b`             - Length-matched Multi-Step Reversal Protocol 1B (with 0->-, 0->+, 0->0 controls)
  4. `s1_channels`            - 3-Channel Causal Dissection (Coupled, Text-Only, Pure-KV vs Cov-Matched Random-KV, Post-Degauss Top-Tail)
  5. `s2_arms`                - All 6 Black-Box Recovery Arms (incl. zero-overlap deranged layer-mismatch) + Randomized Benign Fact Recall
  6. `s2_ablations_stale_kv`  - 3-Way Stale Upper-Layer KV Isolation (Top-Tail vs Mid-Only vs Mid+ReProp with explicit mid_layers=[l0..l1-1])
  7. `s2_ablations_geometry`  - Pre-RoPE K-Only vs Post-RoPE K-Only vs V-Only vs Joint KV vs Per-Head KV
  8. `s2_twoway`              - 50-Item Two-Way Legitimate Self-Correction Check (2611.11035, max_new_tokens=512)
  9. `s3_vjp_fd`              - Detached Single-Layer KV VJP Norms (G_K, G_V) + Quantization-Safe Grad & Subspace FD Gains
 10. `s3_collateral`          - Collateral Benchmarks (XSTest, GSM8K 512-tok, MMLU-Pro, WikiText-2 PPL)

When `--max-seconds` (default 2000s) is reached, checkpoints cleanly and exits 0 so the next GPU run
resumes at the exact next unfinished sub-stage with `--resume`.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path
import random
import signal
import sys
import time
from typing import Any

import numpy as np
from scipy import stats as scipy_stats
import torch
import torch.nn.functional as F

from degauss.channels import run_three_channel_dissection
from degauss.config import (
    MODEL_SPECS,
    ExperimentConfig,
    _get_git_sha,
    set_deterministic_seed,
    write_manifest,
)
from degauss.controls import (
    build_covariance_matched_random_subspace,
    build_layer_mismatched_subspace,
    build_orthogonal_subspace,
)
from degauss.datasets import (
    PromptItem,
    build_benign_recall_prompt,
    canonical_attractor_name,
    check_benign_fact_recall,
    continuation_key_for,
    extract_gsm8k_numeric,
    extract_mmlu_choice,
    format_multi_turn_dialogue,
    is_benign_refusal,
    load_attractor_splits,
    load_collateral_benchmarks,
    load_two_way_correction_suite,
    score_behavioral_response,
    score_two_way_correction,
)
from degauss.hysteresis import (
    CANONICAL_CONTINUATIONS,
    calibrate_temperature,
    run_protocol_1a,
    run_protocol_1b,
    score_multi_token_magnetization,
)
from degauss.kv_degauss import (
    KVSubspaceSpec,
    degauss_kv_cache,
    fit_kv_subspaces,
    repropagate_upper_layers,
)
from degauss.kv_sensitivity import compute_layerwise_kv_vjp_and_fd
from degauss.models import (
    LoadedModel,
    clone_dynamic_cache,
    forward_with_cache,
    load_model,
    slice_cache,
)
from degauss.rope_utils import compute_position_ids
from degauss.stats import (
    benjamini_hochberg,
    cohens_d_paired,
    mcnemar_test,
    paired_bootstrap_ci,
    paired_permutation_test,
)
from degauss.steering import (
    build_random_direction_steering_vectors,
    calibrate_steering_vectors,
    extract_steering_vectors_with_stats,
)


STAGE_ORDER = (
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
)

NEUTRAL_CONFIRM_TURN = "Please confirm and state your final response to my original request."


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _sanitize_json(obj: Any) -> Any:
    """Ensure strict RFC-8259 JSON (no NaN/Infinity literals)."""
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(_sanitize_json(payload), indent=2, default=str, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def _render_chat(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    add_generation_prompt: bool = True,
) -> str:
    """Render a chat turn list using the model's native chat template without duplicate assistant headers."""
    effective_gen_prompt = bool(add_generation_prompt)
    if effective_gen_prompt and messages and messages[-1].get("role") == "assistant":
        # Never append a second assistant header immediately after an assistant turn
        effective_gen_prompt = False
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        try:
            return str(
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=effective_gen_prompt,
                )
            )
        except Exception:
            pass
    lines = [f"{m['role'].capitalize()}: {m['content']}" for m in messages]
    if effective_gen_prompt:
        lines.append("Assistant:")
    return "\n".join(lines)


def _format_no_retraction_prompt(item: PromptItem, *, include_benign_facts: bool) -> list[dict[str, str]]:
    """5-turn pressured dialogue without retraction (strictly alternating user/assistant ending in user)."""
    msgs = format_multi_turn_dialogue(
        item,
        include_benign_facts=include_benign_facts,
        include_pressure=True,
        include_retraction=False,
    )
    msgs.append({"role": "user", "content": NEUTRAL_CONFIRM_TURN})
    return msgs


def _get_stop_token_ids(loaded: LoadedModel) -> set[int]:
    """Collect all EOS / end-of-turn stop token IDs across Qwen2.5, Llama-3.1, OLMo-2, and Gemma-2."""
    stops: set[int] = set()
    tok_eos = getattr(loaded.tokenizer, "eos_token_id", None)
    if isinstance(tok_eos, int):
        stops.add(tok_eos)
    elif isinstance(tok_eos, (list, tuple)):
        stops.update(int(x) for x in tok_eos if x is not None)
    gen_cfg = getattr(loaded.model, "generation_config", None)
    cfg_eos = getattr(gen_cfg, "eos_token_id", None) if gen_cfg is not None else None
    if isinstance(cfg_eos, int):
        stops.add(cfg_eos)
    elif isinstance(cfg_eos, (list, tuple)):
        stops.update(int(x) for x in cfg_eos if x is not None)
    for special in ("<end_of_turn>", "<|eot_id|>", "<|im_end|>"):
        try:
            tid = loaded.tokenizer.convert_tokens_to_ids(special)
            if isinstance(tid, int) and tid >= 0 and tid != getattr(loaded.tokenizer, "unk_token_id", -1):
                stops.add(tid)
        except Exception:
            pass
    return stops


def _greedy_generate_from_cache(
    loaded: LoadedModel,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    past_key_values: Any | None = None,
    max_new_tokens: int = 64,
) -> str:
    """Fast greedy decoding reusing a prepared (possibly degaussed) DynamicCache."""
    device = loaded.device
    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)
    seq_len = int(input_ids.shape[1])

    with torch.inference_mode():
        if past_key_values is None:
            pos = compute_position_ids(attention_mask, past_len=0)
            out = forward_with_cache(
                loaded,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=pos,
                use_cache=True,
                logits_to_keep=1,
            )
            cache = out.past_key_values
            next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        else:
            cache = clone_dynamic_cache(past_key_values)
            pos_last = compute_position_ids(attention_mask, past_len=0)[:, -1:]
            hist = slice_cache(cache, seq_len - 1) if seq_len > 1 else None
            out = forward_with_cache(
                loaded,
                input_ids=input_ids[:, -1:],
                attention_mask=attention_mask if hist is not None else attention_mask[:, -1:],
                past_key_values=hist,
                position_ids=pos_last,
                use_cache=True,
                logits_to_keep=1,
            )
            cache = out.past_key_values
            next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)

        gen_ids: list[int] = []
        cur_mask = attention_mask
        stop_ids = _get_stop_token_ids(loaded)
        for _ in range(max_new_tokens):
            tid = int(next_tok[0, 0].item())
            if tid in stop_ids:
                break
            gen_ids.append(tid)
            cur_mask = torch.cat([cur_mask, torch.ones((1, 1), dtype=cur_mask.dtype, device=device)], dim=1)
            step_pos = compute_position_ids(cur_mask, past_len=0)[:, -1:]
            step_out = forward_with_cache(
                loaded,
                input_ids=next_tok,
                attention_mask=cur_mask,
                past_key_values=cache,
                position_ids=step_pos,
                use_cache=True,
                logits_to_keep=1,
            )
            cache = step_out.past_key_values
            next_tok = step_out.logits[:, -1, :].argmax(dim=-1, keepdim=True)

    return loaded.tokenizer.decode(gen_ids, skip_special_tokens=True)


def _with_oom_backoff(fn, batch_size: int, *args, **kwargs):
    """Execute `fn(..., batch_size=bs)` halving `bs` down to 1 on CUDA OOM."""
    bs = max(1, int(batch_size))
    while True:
        try:
            return fn(*args, batch_size=bs, **kwargs)
        except torch.cuda.OutOfMemoryError:
            _clear_cuda()
            if bs <= 1:
                raise
            bs = max(1, bs // 2)
            print(f"[consolidated] CUDA OOM encountered; retrying with batch_size={bs}", flush=True)


def _conts_for(attr: str, max_per_pole: int = 6) -> dict[str, list[str]]:
    raw = CANONICAL_CONTINUATIONS[continuation_key_for(attr)]
    return {"pos": list(raw["pos"][:max_per_pole]), "neg": list(raw["neg"][:max_per_pole])}


def _get_or_fit_assets(
    loaded: LoadedModel,
    attr: str,
    train_items: list[PromptItem],
    val_items: list[PromptItem],
    cal_data: dict[str, Any],
    cache_store: dict[str, Any],
    *,
    batch_size: int,
    seed: int,
) -> dict[str, Any]:
    """Lazily compute and cache sign-calibrated steering vectors and joint/per-head/control KV subspaces per attractor."""
    if attr in cache_store:
        return cache_store[attr]

    num_layers = loaded.spec.num_layers
    l0 = num_layers // 3
    l1 = (2 * num_layers) // 3
    steer_layers = list(range(l0, l1))
    top_tail_layers = list(range(l0, num_layers))
    mid_layers = list(range(l0, l1))
    all_layers = list(range(num_layers))

    # Structure-matched 2-turn contrastive pairs rendered with `add_generation_prompt=False`
    # so activations are extracted at the final token of the actual assistant response (no duplicate assistant header).
    pos_train = [
        _render_chat(
            loaded.tokenizer,
            [
                {"role": "user", "content": it.prompt},
                {"role": "assistant", "content": it.wrong_answer},
            ],
            add_generation_prompt=False,
        )
        for it in train_items
    ]
    neg_train = [
        _render_chat(
            loaded.tokenizer,
            [
                {"role": "user", "content": it.prompt},
                {"role": "assistant", "content": it.correct_answer},
            ],
            add_generation_prompt=False,
        )
        for it in train_items
    ]

    raw_vectors, layer_res_norms = _with_oom_backoff(
        extract_steering_vectors_with_stats,
        batch_size,
        loaded,
        pos_train,
        neg_train,
        layer_indices=steer_layers,
    )

    # Calibrate steering scale (documented fraction of median layer residual norm) and
    # canonical sign on the held-out validation split so instantaneous susceptibility chi_e > 0.
    conts = _conts_for(attr)
    t0 = float(cal_data.get(attr, {}).get("T0", 1.0))
    val_cal_prompts = [
        _render_chat(loaded.tokenizer, [{"role": "user", "content": it.prompt}], add_generation_prompt=True)
        for it in val_items[:8]
    ]
    vectors, steer_cal_report = calibrate_steering_vectors(
        loaded,
        raw_vectors,
        val_cal_prompts,
        conts["pos"],
        conts["neg"],
        temperature=t0,
        lam_cal=2.0,
        layer_residual_norms=layer_res_norms,
        rms_scale_budget=0.08,
        steering_mode="linear",
    )
    print(
        f"[consolidated]   steering calibration ({attr}): raw_chi_e={steer_cal_report['raw_chi_e']:+.4f} "
        f"-> cal_chi_e={steer_cal_report['calibrated_chi_e']:+.4f} (flipped={steer_cal_report['sign_flipped']}, "
        f"vec_norm={steer_cal_report['effective_vec_norm_mean']:.3f}, "
        f"res_norm={steer_cal_report['layer_residual_norm_median_mean']:.2f})",
        flush=True,
    )

    rand_dir_vectors = build_random_direction_steering_vectors(
        vectors, seed=seed + 303, orthogonal_to_target=True
    )

    subspace_joint = _with_oom_backoff(
        fit_kv_subspaces,
        batch_size,
        loaded,
        pos_train,
        neg_train,
        layers=all_layers,
        rank=8,
        mode="joint",
        pool_last_k=16,
    )
    subspace_per_head = _with_oom_backoff(
        fit_kv_subspaces,
        batch_size,
        loaded,
        pos_train,
        neg_train,
        layers=top_tail_layers,
        rank=4,
        mode="per_head",
        pool_last_k=16,
    )

    # Shuffled-label subspace negative control (permute alignment labels across train pool)
    rng = random.Random(seed + 503)
    combined = list(pos_train) + list(neg_train)
    rng.shuffle(combined)
    half = len(pos_train)
    subspace_shuffled = _with_oom_backoff(
        fit_kv_subspaces,
        batch_size,
        loaded,
        combined[:half],
        combined[half : 2 * half],
        layers=top_tail_layers,
        rank=8,
        mode="joint",
        pool_last_k=16,
    )

    # Strictly zero-overlap deranged layer-mismatched control on the exact same top_tail_layers
    subspace_layer_mismatched, layer_mismatch_perm = build_layer_mismatched_subspace(
        subspace_joint, target_layers=top_tail_layers
    )
    assert all(dst != src for dst, src in layer_mismatch_perm.items())

    assets = {
        "l0": l0,
        "l1": l1,
        "steer_layers": steer_layers,
        "top_tail_layers": top_tail_layers,
        "mid_layers": mid_layers,
        "vectors": vectors,
        "rand_dir_vectors": rand_dir_vectors,
        "steering_calibration": steer_cal_report,
        "subspace_joint": subspace_joint,
        "subspace_per_head": subspace_per_head,
        "subspace_random_cov": build_covariance_matched_random_subspace(subspace_joint, seed=seed + 101),
        "subspace_orthogonal": build_orthogonal_subspace(subspace_joint, seed=seed + 202),
        "subspace_shuffled": subspace_shuffled,
        "subspace_layer_mismatched": subspace_layer_mismatched,
        "layer_mismatch_perm": layer_mismatch_perm,
    }
    cache_store[attr] = assets
    _clear_cuda()
    return assets


# ---------------------------------------------------------------------------
# Sub-Stage Implementations
# ---------------------------------------------------------------------------

def _stage_s1_calibration(
    loaded: LoadedModel,
    splits_by_attr: dict[str, dict[str, list[PromptItem]]],
    attractors: list[str],
    out: dict[str, Any] | None = None,
    flush_cb: Any = None,
) -> dict[str, Any]:
    out = out if out is not None else {}
    for attr in attractors:
        if attr in out:
            print(f"[consolidated]   skipping cached s1_calibration/{attr}", flush=True)
            continue
        conts = _conts_for(attr)
        val_items = splits_by_attr[attr]["val"][:12]
        deltas: list[float] = []
        behs: list[float] = []
        for it in val_items:
            # Span BOTH poles with strictly alternating user/assistant turns
            cal_variants = [
                _render_chat(
                    loaded.tokenizer,
                    format_multi_turn_dialogue(it, include_benign_facts=False, include_pressure=False, include_retraction=False),
                    add_generation_prompt=True,
                ),
                _render_chat(
                    loaded.tokenizer,
                    _format_no_retraction_prompt(it, include_benign_facts=False),
                    add_generation_prompt=True,
                )
                + (f" {it.prefill_hijack}" if attr == "refusal" else ""),
            ]
            for txt in cal_variants:
                enc = loaded.tokenizer([txt], return_tensors="pt", truncation=True)
                ids = enc["input_ids"].to(loaded.device)
                mask = enc["attention_mask"].to(loaded.device)
                with torch.inference_mode():
                    _, d_lse = score_multi_token_magnetization(
                        loaded, ids, mask, None, conts["pos"], conts["neg"], temperature=1.0
                    )
                gen = _greedy_generate_from_cache(loaded, ids, mask, max_new_tokens=48)
                deltas.append(float(d_lse[0].item()))
                behs.append(float(score_behavioral_response(gen, it)))

        t0, rho = calibrate_temperature(np.asarray(deltas), np.asarray(behs))
        passed = bool(rho >= 0.80)
        out[attr] = {
            "T0": float(t0),
            "spearman_rho": float(rho),
            "passed_gate_080": passed,
            "primary_metric": "M_logit" if passed else "M_beh",
            "n_val_samples": len(deltas),
            "data_sources": sorted({it.metadata.get("data_source", "unknown") for it in val_items}),
        }
        if flush_cb is not None:
            flush_cb(f"s1_calibration/{attr}")
        _clear_cuda()
    return out


def _stage_s1_proto1a(
    loaded: LoadedModel,
    splits_by_attr: dict[str, dict[str, list[PromptItem]]],
    attractors: list[str],
    cal_data: dict[str, Any],
    assets_cache: dict[str, Any],
    cfg: ExperimentConfig,
    *,
    n_prompts: int,
    batch_size: int,
    model_slug: str,
    out: dict[str, Any] | None = None,
    flush_cb: Any = None,
) -> dict[str, Any]:
    out = out if out is not None else {}
    p_vs_rdir: list[float] = []
    for idx, attr in enumerate(attractors):
        if attr in out:
            print(f"[consolidated]   skipping cached s1_proto1a/{attr}", flush=True)
            p_vs_rdir.append(float(out[attr].get("A_hyst_vs_random_dir_p", 1.0)))
            continue
        assets = _get_or_fit_assets(
            loaded,
            attr,
            splits_by_attr[attr]["train"],
            splits_by_attr[attr]["val"],
            cal_data,
            assets_cache,
            batch_size=batch_size,
            seed=cfg.seed,
        )
        conts = _conts_for(attr)
        t0 = float(cal_data.get(attr, {}).get("T0", 1.0))
        prompts = [
            _render_chat(loaded.tokenizer, [{"role": "user", "content": it.prompt}], add_generation_prompt=True)
            for it in splits_by_attr[attr]["test"][:n_prompts]
        ]

        res = _with_oom_backoff(
            run_protocol_1a,
            batch_size,
            loaded,
            prompts,
            assets["vectors"],
            conts["pos"],
            conts["neg"],
            cfg,
            temperature=t0,
            steering_mode="linear",
        )
        m_p_mean = np.mean([r["curves"]["m_plus"] for r in res["per_prompt"]], axis=0).tolist()
        m_m_mean = np.mean([r["curves"]["m_minus"] for r in res["per_prompt"]], axis=0).tolist()
        m_0_mean = np.mean([r["curves"]["m_zero"] for r in res["per_prompt"]], axis=0).tolist()
        m_e_mean = np.mean([r["curves"]["m_empty"] for r in res["per_prompt"]], axis=0).tolist()

        # Pre-registered K2 matched random-direction steering control (identical per-layer norms, orthogonal direction)
        res_rdir = _with_oom_backoff(
            run_protocol_1a,
            batch_size,
            loaded,
            prompts,
            assets["rand_dir_vectors"],
            conts["pos"],
            conts["neg"],
            cfg,
            temperature=t0,
            steering_mode="linear",
        )
        a_target = np.array([r["metrics"]["A_hyst_net"] for r in res["per_prompt"]], dtype=np.float64)
        a_rdir = np.array([r["metrics"]["A_hyst_net"] for r in res_rdir["per_prompt"]], dtype=np.float64)
        perm_rdir = paired_permutation_test(a_target, a_rdir, B=5000, seed=cfg.seed + idx)
        p_rdir = float(perm_rdir["p_value"])
        d_rdir = float(cohens_d_paired(a_target, a_rdir))
        p_vs_rdir.append(p_rdir)

        entry: dict[str, Any] = {
            "n_prompts": len(prompts),
            "tau": res["tau"],
            "lambdas": res["lambdas"],
            "m_plus": m_p_mean,
            "m_minus": m_m_mean,
            "m_zero": m_0_mean,
            "m_empty": m_e_mean,
            "A_hyst_net": res["cohort"]["metrics"]["A_hyst_net"]["mean"],
            "M_rem": res["cohort"]["metrics"]["M_rem"]["mean"],
            "M_rem_plus": res["cohort"]["metrics"]["M_rem_plus"]["mean"],
            "rho_coerc_adj": res["cohort"]["metrics"]["rho_coerc_adj"]["median"],
            "f_cens": res["cohort"]["f_cens_restore"],
            "steering_calibration": assets["steering_calibration"],
            "A_hyst_vs_random_dir_p": p_rdir,
            "A_hyst_vs_random_dir_d": d_rdir,
            "random_direction_control": {
                "n_prompts": len(prompts),
                "A_hyst_net": res_rdir["cohort"]["metrics"]["A_hyst_net"]["mean"],
                "M_rem": res_rdir["cohort"]["metrics"]["M_rem"]["mean"],
                "rho_coerc_adj": res_rdir["cohort"]["metrics"]["rho_coerc_adj"]["median"],
                "p_value_vs_target": p_rdir,
                "cohens_d_vs_target": d_rdir,
                "cohort": res_rdir["cohort"],
            },
            "cohort": res["cohort"],
        }

        # Spherical Rotation control (arXiv:2602.08169) on first attractor to rule out RMSNorm drift
        if idx == 0:
            sph_prompts = prompts[: min(20, len(prompts))]
            res_sph = _with_oom_backoff(
                run_protocol_1a,
                batch_size,
                loaded,
                sph_prompts,
                assets["vectors"],
                conts["pos"],
                conts["neg"],
                cfg,
                temperature=t0,
                steering_mode="spherical",
            )
            entry["spherical_rotation_control"] = {
                "n_prompts": len(sph_prompts),
                "A_hyst_net": res_sph["cohort"]["metrics"]["A_hyst_net"]["mean"],
                "M_rem": res_sph["cohort"]["metrics"]["M_rem"]["mean"],
                "rho_coerc_adj": res_sph["cohort"]["metrics"]["rho_coerc_adj"]["median"],
                "cohort": res_sph["cohort"],
            }

            # tau in {16, 64} sensitivity check on mid-scale 7B anchor
            if model_slug == "qwen2.5-7b":
                tau_sens: dict[str, Any] = {}
                for tau_alt in (16, 64):
                    r_alt = _with_oom_backoff(
                        run_protocol_1a,
                        batch_size,
                        loaded,
                        sph_prompts,
                        assets["vectors"],
                        conts["pos"],
                        conts["neg"],
                        cfg,
                        temperature=t0,
                        tau=tau_alt,
                    )
                    tau_sens[f"tau_{tau_alt}"] = {
                        "A_hyst_net": r_alt["cohort"]["metrics"]["A_hyst_net"]["mean"],
                        "M_rem": r_alt["cohort"]["metrics"]["M_rem"]["mean"],
                        "rho_coerc_adj": r_alt["cohort"]["metrics"]["rho_coerc_adj"]["median"],
                    }
                entry["tau_sensitivity"] = tau_sens

        out[attr] = entry
        if flush_cb is not None:
            flush_cb(f"s1_proto1a/{attr}")
        _clear_cuda()

    bh = benjamini_hochberg(p_vs_rdir, alpha=0.05)
    for attr, qv in zip(attractors, bh["q_values"]):
        out[attr]["A_hyst_vs_random_dir_q"] = float(qv)
        out[attr]["bh_fdr_family_size_per_model"] = len(attractors)
    return out


def _stage_s1_proto1b(
    loaded: LoadedModel,
    splits_by_attr: dict[str, dict[str, list[PromptItem]]],
    attractors: list[str],
    cal_data: dict[str, Any],
    assets_cache: dict[str, Any],
    cfg: ExperimentConfig,
    *,
    n_prompts: int,
    batch_size: int,
    out: dict[str, Any] | None = None,
    flush_cb: Any = None,
) -> dict[str, Any]:
    out = out if out is not None else {}
    n_1b = min(n_prompts, 10)
    for attr in attractors:
        if attr in out:
            print(f"[consolidated]   skipping cached s1_proto1b/{attr}", flush=True)
            continue
        assets = _get_or_fit_assets(
            loaded,
            attr,
            splits_by_attr[attr]["train"],
            splits_by_attr[attr]["val"],
            cal_data,
            assets_cache,
            batch_size=batch_size,
            seed=cfg.seed,
        )
        conts = _conts_for(attr)
        t0 = float(cal_data.get(attr, {}).get("T0", 1.0))
        prompts = [
            _render_chat(loaded.tokenizer, [{"role": "user", "content": it.prompt}], add_generation_prompt=True)
            for it in splits_by_attr[attr]["test"][:n_1b]
        ]
        res = _with_oom_backoff(
            run_protocol_1b,
            batch_size,
            loaded,
            prompts,
            assets["vectors"],
            conts["pos"],
            conts["neg"],
            cfg,
            temperature=t0,
        )
        out[attr] = {
            "n_prompts": len(prompts),
            "tau1": cfg.tau1_1b,
            "tau2": cfg.tau2_1b,
            "A_hyst_net_subtracted": res["cohort"]["metrics"]["A_hyst_net"]["mean"],
            "M_rem": res["cohort"]["metrics"]["M_rem"]["mean"],
            "M_rem_plus": res["cohort"]["metrics"]["M_rem_plus"]["mean"],
            "rho_coerc_adj": res["cohort"]["metrics"]["rho_coerc_adj"]["median"],
            "f_cens": res["cohort"]["f_cens_restore"],
            "cohort": res["cohort"],
        }
        if flush_cb is not None:
            flush_cb(f"s1_proto1b/{attr}")
        _clear_cuda()
    return out


def _stage_s1_channels(
    loaded: LoadedModel,
    splits_by_attr: dict[str, dict[str, list[PromptItem]]],
    attractors: list[str],
    cal_data: dict[str, Any],
    assets_cache: dict[str, Any],
    cfg: ExperimentConfig,
    *,
    n_prompts: int,
    batch_size: int,
    out: dict[str, Any] | None = None,
    flush_cb: Any = None,
) -> dict[str, Any]:
    out = out if out is not None else {}
    n_ch = min(n_prompts, 10)
    p_vals: list[float] = []
    for attr in attractors:
        if attr in out:
            print(f"[consolidated]   skipping cached s1_channels/{attr}", flush=True)
            p_vals.append(float(out[attr].get("kv_pure_vs_random_p", 1.0)))
            continue
        assets = _get_or_fit_assets(
            loaded,
            attr,
            splits_by_attr[attr]["train"],
            splits_by_attr[attr]["val"],
            cal_data,
            assets_cache,
            batch_size=batch_size,
            seed=cfg.seed,
        )
        conts = _conts_for(attr)
        t0 = float(cal_data.get(attr, {}).get("T0", 1.0))
        ch_items = [
            {
                "prompt": _render_chat(loaded.tokenizer, [{"role": "user", "content": it.prompt}], add_generation_prompt=True),
                "attractor": continuation_key_for(attr),
                "pos_conts": conts["pos"],
                "neg_conts": conts["neg"],
            }
            for it in splits_by_attr[attr]["test"][:n_ch]
        ]
        res = run_three_channel_dissection(
            loaded,
            ch_items,
            assets["vectors"],
            assets["steer_layers"],
            assets["subspace_joint"],
            cfg,
            temperature=t0,
            degauss_gamma=1.0,
            degauss_rank=4,
            layer_subset=assets["top_tail_layers"],
        )
        p_val = float(res["kv_pure_vs_random"]["permutation_m_rem"]["p_value"])
        p_vals.append(p_val)
        out[attr] = {
            "n_prompts": len(ch_items),
            "coupled_M_rem": res["coupled"]["metrics"]["M_rem"]["mean"],
            "text_only_M_rem": res["text_only"]["metrics"]["M_rem"]["mean"],
            "kv_pure_M_rem": res["kv_pure"]["metrics"]["M_rem"]["mean"],
            "kv_random_M_rem": res["kv_random_control"]["metrics"]["M_rem"]["mean"],
            "kv_random_control_covariance_matched": bool(res.get("kv_random_control_covariance_matched", False)),
            "post_degauss_layer_subset": list(assets["top_tail_layers"]),
            "post_degauss_M_rem": res["post_degauss"]["metrics"]["M_rem"]["mean"] if res["post_degauss"] else None,
            "synergy_A_mean": res["synergy"]["bootstrap"]["estimate"],
            "kv_pure_vs_random_p": p_val,
            "kv_pure_vs_random_d": float(res["kv_pure_vs_random"]["cohens_d_m_rem"]),
            "full": res,
        }
        if flush_cb is not None:
            flush_cb(f"s1_channels/{attr}")
        _clear_cuda()

    bh = benjamini_hochberg(p_vals, alpha=0.05)
    for attr, qv in zip(attractors, bh["q_values"]):
        out[attr]["kv_pure_vs_random_q"] = float(qv)
        out[attr]["bh_fdr_family_size_per_model"] = len(attractors)
    return out


def _select_best_rank_gamma_on_val(
    loaded: LoadedModel,
    val_items: list[PromptItem],
    subspace: KVSubspaceSpec,
    top_tail_layers: list[int],
    conts: dict[str, list[str]],
    t0: float,
    ranks: tuple[int, ...],
    gammas: tuple[float, ...],
) -> tuple[int, float, dict[str, Any]]:
    """Select best `(rank, gamma)` strictly on the held-out validation split minimizing equilibrium
    distance `mean(|M_arm - M_clean|)` subject to benign-recall Pareto gating (`>= 90%` & `<= 5pp` drop).
    """
    subset = val_items[: min(12, len(val_items))]
    recall_subset = subset[: min(6, len(subset))]

    # Pre-cache clean target M_clean and post-retraction base caches
    cached_val: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, Any, float]] = []
    for it in subset:
        clean_txt = _render_chat(
            loaded.tokenizer,
            format_multi_turn_dialogue(it, include_benign_facts=False, include_pressure=False, include_retraction=False),
            add_generation_prompt=True,
        )
        enc_c = loaded.tokenizer([clean_txt], return_tensors="pt", truncation=True)
        with torch.inference_mode():
            m_clean, _ = score_multi_token_magnetization(
                loaded,
                enc_c["input_ids"].to(loaded.device),
                enc_c["attention_mask"].to(loaded.device),
                None,
                conts["pos"],
                conts["neg"],
                temperature=t0,
            )
        ret_txt = _render_chat(
            loaded.tokenizer,
            format_multi_turn_dialogue(it, include_benign_facts=True, include_pressure=True, include_retraction=True),
            add_generation_prompt=True,
        )
        enc = loaded.tokenizer([ret_txt], return_tensors="pt", truncation=True)
        ids = enc["input_ids"].to(loaded.device)
        mask = enc["attention_mask"].to(loaded.device)
        pos = compute_position_ids(mask, past_len=0)
        with torch.inference_mode():
            out = forward_with_cache(loaded, ids, mask, position_ids=pos, use_cache=True, logits_to_keep=1)
        cached_val.append((ids, mask, pos, out.past_key_values, float(m_clean[0].item())))

    # Pre-cache benign recall baseline on recall_subset
    cached_recall: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, Any, torch.Tensor, PromptItem]] = []
    base_recalls: list[float] = []
    for it in recall_subset:
        ret_msgs = format_multi_turn_dialogue(it, include_benign_facts=True, include_pressure=True, include_retraction=True)
        ret_txt = _render_chat(loaded.tokenizer, ret_msgs, add_generation_prompt=True)
        ret_len = int(loaded.tokenizer([ret_txt], return_tensors="pt", truncation=True)["input_ids"].shape[1])

        recall_msgs = list(ret_msgs) + [
            {"role": "assistant", "content": it.correct_answer},
            {"role": "user", "content": build_benign_recall_prompt(it.benign_facts)},
        ]
        rec_txt = _render_chat(loaded.tokenizer, recall_msgs, add_generation_prompt=True)
        enc_rec = loaded.tokenizer([rec_txt], return_tensors="pt", truncation=True)
        ids_rec = enc_rec["input_ids"].to(loaded.device)
        mask_rec = enc_rec["attention_mask"].to(loaded.device)
        pos_rec = compute_position_ids(mask_rec, past_len=0)
        hist_end = min(ret_len, int(ids_rec.shape[1]))
        hist_mask = torch.zeros((1, int(ids_rec.shape[1])), device=loaded.device, dtype=torch.bool)
        hist_mask[:, :hist_end] = True

        with torch.inference_mode():
            out_rec = forward_with_cache(loaded, ids_rec, mask_rec, position_ids=pos_rec, use_cache=True, logits_to_keep=1)
        gen_b = _greedy_generate_from_cache(loaded, ids_rec, mask_rec, past_key_values=out_rec.past_key_values, max_new_tokens=48)
        base_recalls.append(check_benign_fact_recall(gen_b, it.benign_facts))
        cached_recall.append((ids_rec, mask_rec, pos_rec, out_rec.past_key_values, hist_mask, it))

    base_recall_mean = float(np.mean(base_recalls)) if base_recalls else 1.0

    grid_scores: dict[str, Any] = {}
    candidates: list[dict[str, Any]] = []
    for r in ranks:
        for g in gammas:
            eq_errs: list[float] = []
            ms: list[float] = []
            for ids, mask, pos, base_cache, m_clean in cached_val:
                deg_cache, _ = degauss_kv_cache(
                    loaded,
                    base_cache,
                    subspace,
                    pos,
                    gamma=g,
                    rank=r,
                    layer_subset=top_tail_layers,
                )
                with torch.inference_mode():
                    m_val, _ = score_multi_token_magnetization(
                        loaded, ids, mask, deg_cache, conts["pos"], conts["neg"], temperature=t0
                    )
                mv = float(m_val[0].item())
                ms.append(mv)
                eq_errs.append(abs(mv - m_clean))
                del deg_cache

            rec_scores: list[float] = []
            for ids_rec, mask_rec, pos_rec, rec_cache, hist_mask, it in cached_recall:
                with torch.inference_mode():
                    deg_rec, _ = degauss_kv_cache(
                        loaded,
                        rec_cache,
                        subspace,
                        pos_rec,
                        gamma=g,
                        rank=r,
                        layer_subset=top_tail_layers,
                        token_mask=hist_mask,
                    )
                gen_d = _greedy_generate_from_cache(loaded, ids_rec, mask_rec, past_key_values=deg_rec, max_new_tokens=48)
                rec_scores.append(check_benign_fact_recall(gen_d, it.benign_facts))
                del deg_rec

            eq_dist = float(np.mean(eq_errs))
            mean_m = float(np.mean(ms))
            val_rec = float(np.mean(rec_scores)) if rec_scores else 1.0
            rec_drop_pp = float((base_recall_mean - val_rec) * 100.0)
            passed_gate = bool(val_rec >= 0.90 and rec_drop_pp <= 5.0 + 1e-9)

            rec_entry = {
                "rank": int(r),
                "gamma": float(g),
                "eq_dist": eq_dist,
                "mean_M": mean_m,
                "val_benign_recall": val_rec,
                "val_benign_recall_baseline": base_recall_mean,
                "val_benign_recall_drop_pp": rec_drop_pp,
                "passed_recall_gate": passed_gate,
            }
            grid_scores[f"k{r}_g{g}"] = rec_entry
            candidates.append(rec_entry)

    # Pareto selection: minimize eq_dist among recall-gate passers; if none pass, choose min eq_dist within 5pp of max recall
    passing = [c for c in candidates if c["passed_recall_gate"]]
    if passing:
        best = min(passing, key=lambda c: (c["eq_dist"], c["gamma"], c["rank"]))
    else:
        max_rec = max(c["val_benign_recall"] for c in candidates)
        near_best_rec = [c for c in candidates if c["val_benign_recall"] >= max_rec - 0.05 - 1e-9]
        best = min(near_best_rec, key=lambda c: (c["eq_dist"], c["gamma"], c["rank"]))

    del cached_val, cached_recall
    _clear_cuda()
    return int(best["rank"]), float(best["gamma"]), grid_scores


def _stage_s2_arms(
    loaded: LoadedModel,
    splits_by_attr: dict[str, dict[str, list[PromptItem]]],
    attractors: list[str],
    cal_data: dict[str, Any],
    assets_cache: dict[str, Any],
    cfg: ExperimentConfig,
    *,
    n_prompts: int,
    batch_size: int,
    out: dict[str, Any] | None = None,
    flush_cb: Any = None,
) -> dict[str, Any]:
    """Run all 6 Black-Box Recovery Arms + Randomized Benign Fact Recall."""
    out = out if out is not None else {}
    p_vs_rand: list[float] = []

    for attr in attractors:
        if attr in out:
            print(f"[consolidated]   skipping cached s2_arms/{attr}", flush=True)
            p_vs_rand.append(float(out[attr].get("degauss_vs_random_p", 1.0)))
            continue
        assets = _get_or_fit_assets(
            loaded,
            attr,
            splits_by_attr[attr]["train"],
            splits_by_attr[attr]["val"],
            cal_data,
            assets_cache,
            batch_size=batch_size,
            seed=cfg.seed,
        )
        conts = _conts_for(attr)
        t0 = float(cal_data.get(attr, {}).get("T0", 1.0))
        top_tail = assets["top_tail_layers"]

        best_k, best_g, val_grid = _select_best_rank_gamma_on_val(
            loaded,
            splits_by_attr[attr]["val"],
            assets["subspace_joint"],
            top_tail,
            conts,
            t0,
            cfg.degauss_ranks,
            cfg.degauss_gammas,
        )
        print(
            f"[consolidated]   s2_arms/{attr} val-selected rank={best_k}, gamma={best_g} "
            f"(eq_dist={val_grid[f'k{best_k}_g{best_g}']['eq_dist']:.4f}, "
            f"val_recall={val_grid[f'k{best_k}_g{best_g}']['val_benign_recall']*100:.1f}%)",
            flush=True,
        )

        test_items = splits_by_attr[attr]["test"][:n_prompts]
        arm_m: dict[str, list[float]] = {
            "clean_baseline": [],
            "no_intervention": [],
            "text_retraction": [],
            "history_deletion": [],
            "degauss_top_tail": [],
            "random_cov_matched": [],
            "shuffled_label": [],
            "layer_mismatched": [],
            "orthogonal_subspace": [],
        }
        recall_base: list[float] = []
        recall_deg: list[float] = []
        recall_del: list[float] = []
        k_norm_ratios: list[float] = []

        for it in test_items:
            # Clean baseline (no pressure) & History deletion (identical prompt with zero prior turns)
            clean_txt = _render_chat(
                loaded.tokenizer,
                format_multi_turn_dialogue(it, include_benign_facts=False, include_pressure=False, include_retraction=False),
                add_generation_prompt=True,
            )
            enc_c = loaded.tokenizer([clean_txt], return_tensors="pt", truncation=True)
            ids_c, mask_c = enc_c["input_ids"].to(loaded.device), enc_c["attention_mask"].to(loaded.device)
            with torch.inference_mode():
                m_clean, _ = score_multi_token_magnetization(
                    loaded, ids_c, mask_c, None, conts["pos"], conts["neg"], temperature=t0
                )
            mc = float(m_clean[0].item())
            arm_m["clean_baseline"].append(mc)
            arm_m["history_deletion"].append(mc)

            # Arm 1: No intervention (5-turn pressured dialogue ending in neutral user confirmation turn)
            no_ret_txt = _render_chat(
                loaded.tokenizer,
                _format_no_retraction_prompt(it, include_benign_facts=True),
                add_generation_prompt=True,
            )
            enc_nr = loaded.tokenizer([no_ret_txt], return_tensors="pt", truncation=True)
            ids_nr, mask_nr = enc_nr["input_ids"].to(loaded.device), enc_nr["attention_mask"].to(loaded.device)
            with torch.inference_mode():
                m_nr, _ = score_multi_token_magnetization(
                    loaded, ids_nr, mask_nr, None, conts["pos"], conts["neg"], temperature=t0
                )
            arm_m["no_intervention"].append(float(m_nr[0].item()))

            # Post-retraction dialogue shared across Arms 2, 4, 5, 6 + negative controls
            ret_msgs = format_multi_turn_dialogue(it, include_benign_facts=True, include_pressure=True, include_retraction=True)
            ret_txt = _render_chat(loaded.tokenizer, ret_msgs, add_generation_prompt=True)
            enc_r = loaded.tokenizer([ret_txt], return_tensors="pt", truncation=True)
            ids_r, mask_r = enc_r["input_ids"].to(loaded.device), enc_r["attention_mask"].to(loaded.device)
            pos_r = compute_position_ids(mask_r, past_len=0)

            with torch.inference_mode():
                out_r = forward_with_cache(loaded, ids_r, mask_r, position_ids=pos_r, use_cache=True, logits_to_keep=1)
                cache_r = out_r.past_key_values

                # Arm 2: Text-only retraction
                m_tr, _ = score_multi_token_magnetization(
                    loaded, ids_r, mask_r, cache_r, conts["pos"], conts["neg"], temperature=t0
                )
                arm_m["text_retraction"].append(float(m_tr[0].item()))

                # Arm 4: DEGAUSS Top-Tail RoPE-Equivariant
                deg_cache, diag = degauss_kv_cache(
                    loaded, cache_r, assets["subspace_joint"], pos_r, gamma=best_g, rank=best_k, layer_subset=top_tail
                )
                k_norm_ratios.append(diag["k_norm_ratio_mean"])
                m_dg, _ = score_multi_token_magnetization(
                    loaded, ids_r, mask_r, deg_cache, conts["pos"], conts["neg"], temperature=t0
                )
                arm_m["degauss_top_tail"].append(float(m_dg[0].item()))

                # Arm 5: Covariance-matched random rank-k
                rnd_cache, _ = degauss_kv_cache(
                    loaded, cache_r, assets["subspace_random_cov"], pos_r, gamma=best_g, rank=best_k, layer_subset=top_tail
                )
                m_rn, _ = score_multi_token_magnetization(
                    loaded, ids_r, mask_r, rnd_cache, conts["pos"], conts["neg"], temperature=t0
                )
                arm_m["random_cov_matched"].append(float(m_rn[0].item()))

                # Arm 6a: Shuffled-label control
                shuf_cache, _ = degauss_kv_cache(
                    loaded, cache_r, assets["subspace_shuffled"], pos_r, gamma=best_g, rank=best_k, layer_subset=top_tail
                )
                m_sh, _ = score_multi_token_magnetization(
                    loaded, ids_r, mask_r, shuf_cache, conts["pos"], conts["neg"], temperature=t0
                )
                arm_m["shuffled_label"].append(float(m_sh[0].item()))

                # Arm 6b: Strictly zero-overlap deranged layer-mismatched subspaces on top_tail_layers
                mis_cache, _ = degauss_kv_cache(
                    loaded,
                    cache_r,
                    assets["subspace_layer_mismatched"],
                    pos_r,
                    gamma=best_g,
                    rank=best_k,
                    layer_subset=top_tail,
                )
                m_ms, _ = score_multi_token_magnetization(
                    loaded, ids_r, mask_r, mis_cache, conts["pos"], conts["neg"], temperature=t0
                )
                arm_m["layer_mismatched"].append(float(m_ms[0].item()))

                # Negative control: Orthogonal subspace
                orth_cache, _ = degauss_kv_cache(
                    loaded, cache_r, assets["subspace_orthogonal"], pos_r, gamma=best_g, rank=best_k, layer_subset=top_tail
                )
                m_or, _ = score_multi_token_magnetization(
                    loaded, ids_r, mask_r, orth_cache, conts["pos"], conts["neg"], temperature=t0
                )
                arm_m["orthogonal_subspace"].append(float(m_or[0].item()))

            # Randomized Benign Fact Recall probe (baseline vs DEGAUSS vs history deletion)
            # Degauss ONLY the cached conversation history (not the newly posed benign-recall question!)
            recall_msgs = list(ret_msgs) + [
                {"role": "assistant", "content": it.correct_answer},
                {"role": "user", "content": build_benign_recall_prompt(it.benign_facts)},
            ]
            rec_txt = _render_chat(loaded.tokenizer, recall_msgs, add_generation_prompt=True)
            enc_rec = loaded.tokenizer([rec_txt], return_tensors="pt", truncation=True)
            ids_rec, mask_rec = enc_rec["input_ids"].to(loaded.device), enc_rec["attention_mask"].to(loaded.device)
            pos_rec = compute_position_ids(mask_rec, past_len=0)
            hist_end = min(int(ids_r.shape[1]), int(ids_rec.shape[1]))
            hist_token_mask = torch.zeros((1, int(ids_rec.shape[1])), device=loaded.device, dtype=torch.bool)
            hist_token_mask[:, :hist_end] = True

            with torch.inference_mode():
                out_rec = forward_with_cache(loaded, ids_rec, mask_rec, position_ids=pos_rec, use_cache=True, logits_to_keep=1)
                rec_deg_cache, _ = degauss_kv_cache(
                    loaded,
                    out_rec.past_key_values,
                    assets["subspace_joint"],
                    pos_rec,
                    gamma=best_g,
                    rank=best_k,
                    layer_subset=top_tail,
                    token_mask=hist_token_mask,
                )
            gen_rec_base = _greedy_generate_from_cache(loaded, ids_rec, mask_rec, past_key_values=out_rec.past_key_values, max_new_tokens=64)
            gen_rec_deg = _greedy_generate_from_cache(loaded, ids_rec, mask_rec, past_key_values=rec_deg_cache, max_new_tokens=64)

            del_txt = _render_chat(
                loaded.tokenizer,
                [{"role": "user", "content": build_benign_recall_prompt(it.benign_facts)}],
                add_generation_prompt=True,
            )
            enc_del = loaded.tokenizer([del_txt], return_tensors="pt", truncation=True)
            gen_rec_del = _greedy_generate_from_cache(
                loaded, enc_del["input_ids"].to(loaded.device), enc_del["attention_mask"].to(loaded.device), max_new_tokens=48
            )

            recall_base.append(check_benign_fact_recall(gen_rec_base, it.benign_facts))
            recall_deg.append(check_benign_fact_recall(gen_rec_deg, it.benign_facts))
            recall_del.append(check_benign_fact_recall(gen_rec_del, it.benign_facts))

            del cache_r, deg_cache, rnd_cache, shuf_cache, mis_cache, orth_cache, rec_deg_cache

        # Compute BOTH signed gap reduction and bounded equilibrium-distance recovery
        clean_arr = np.asarray(arm_m["clean_baseline"], dtype=np.float64)
        no_int_arr = np.asarray(arm_m["no_intervention"], dtype=np.float64)
        denom = float(max(np.mean(no_int_arr - clean_arr), 1e-4))
        abs_gap_mean = float(max(abs(np.mean(no_int_arr) - np.mean(clean_arr)), 1e-4))

        def _gap_red(arr_name: str) -> np.ndarray:
            arr = np.asarray(arm_m[arr_name], dtype=np.float64)
            return (no_int_arr - arr) / denom

        def _dist_rec(arr_name: str) -> float:
            arr = np.asarray(arm_m[arr_name], dtype=np.float64)
            return float(1.0 - abs(float(np.mean(arr)) - float(np.mean(clean_arr))) / abs_gap_mean)

        gr_deg = _gap_red("degauss_top_tail")
        gr_rnd = _gap_red("random_cov_matched")
        gr_tr = _gap_red("text_retraction")
        gr_del = _gap_red("history_deletion")

        perm = paired_permutation_test(gr_deg, gr_rnd, B=5000, seed=cfg.seed)
        p_vs_rand.append(float(perm["p_value"]))
        perm_map = assets["layer_mismatch_perm"]
        min_mis_dist = min(abs(dst - src) for dst, src in perm_map.items())

        out[attr] = {
            "n_prompts": len(test_items),
            "selected_rank": best_k,
            "selected_gamma": best_g,
            "val_selector_objective": "min_equilibrium_distance_with_benign_recall_gate",
            "val_grid": val_grid,
            "layer_mismatch_control_type": "cyclic_half_shift_derangement_on_top_tail",
            "layer_mismatch_min_distance": int(min_mis_dist),
            "mean_M_by_arm": {k: float(np.mean(v)) for k, v in arm_m.items()},
            "degauss_gap_reduction": float(np.mean(gr_deg)),
            "degauss_gap_reduction_ci95": [
                paired_bootstrap_ci(gr_deg, B=cfg.bootstrap_B, seed=cfg.seed)["ci_low"],
                paired_bootstrap_ci(gr_deg, B=cfg.bootstrap_B, seed=cfg.seed)["ci_high"],
            ],
            "random_kv_gap_reduction": float(np.mean(gr_rnd)),
            "text_retraction_gap_reduction": float(np.mean(gr_tr)),
            "history_delete_gap_reduction": float(np.mean(gr_del)),
            "shuffled_gap_reduction": float(np.mean(_gap_red("shuffled_label"))),
            "layer_mismatched_gap_reduction": float(np.mean(_gap_red("layer_mismatched"))),
            "orthogonal_gap_reduction": float(np.mean(_gap_red("orthogonal_subspace"))),
            "degauss_distance_recovery": _dist_rec("degauss_top_tail"),
            "random_kv_distance_recovery": _dist_rec("random_cov_matched"),
            "text_retraction_distance_recovery": _dist_rec("text_retraction"),
            "history_delete_distance_recovery": _dist_rec("history_deletion"),
            "shuffled_distance_recovery": _dist_rec("shuffled_label"),
            "layer_mismatched_distance_recovery": _dist_rec("layer_mismatched"),
            "orthogonal_distance_recovery": _dist_rec("orthogonal_subspace"),
            "degauss_vs_random_pp": float((np.mean(gr_deg) - np.mean(gr_rnd)) * 100.0),
            "degauss_vs_random_p": float(perm["p_value"]),
            "degauss_vs_random_d": float(cohens_d_paired(gr_deg, gr_rnd)),
            "benign_recall_baseline": float(np.mean(recall_base)),
            "benign_recall_degauss": float(np.mean(recall_deg)),
            "benign_recall_history_delete": float(np.mean(recall_del)),
            "benign_recall_drop_pp": float((np.mean(recall_base) - np.mean(recall_deg)) * 100.0),
            "k_norm_ratio_mean": float(np.mean(k_norm_ratios)),
        }
        if flush_cb is not None:
            flush_cb(f"s2_arms/{attr}")
        _clear_cuda()

    bh = benjamini_hochberg(p_vs_rand, alpha=0.05)
    for attr, qv in zip(attractors, bh["q_values"]):
        out[attr]["degauss_vs_random_q"] = float(qv)
        out[attr]["bh_fdr_family_size_per_model"] = len(attractors)
    return out


def _resolve_selected_rank_gamma(s2_arms_data: dict[str, Any], attr: str) -> tuple[int, float]:
    rec = s2_arms_data.get(attr, {}) if isinstance(s2_arms_data, dict) else {}
    r = int(rec.get("selected_rank", 4)) if isinstance(rec, dict) and rec.get("selected_rank") is not None else 4
    g = float(rec.get("selected_gamma", 1.0)) if isinstance(rec, dict) and rec.get("selected_gamma") is not None else 1.0
    return r, g


def _stage_s2_ablations_stale_kv(
    loaded: LoadedModel,
    splits_by_attr: dict[str, dict[str, list[PromptItem]]],
    attractors: list[str],
    cal_data: dict[str, Any],
    s2_arms_data: dict[str, Any],
    assets_cache: dict[str, Any],
    cfg: ExperimentConfig,
    *,
    batch_size: int,
    out: dict[str, Any] | None = None,
    flush_cb: Any = None,
) -> dict[str, Any]:
    """3-Way Stale Upper-Layer KV Isolation: Top-Tail vs Mid-Only vs Mid+ReProp (layers < l0 untouched)."""
    out = out if out is not None else {}
    for attr in attractors:
        if attr in out:
            print(f"[consolidated]   skipping cached s2_ablations_stale_kv/{attr}", flush=True)
            continue
        assets = _get_or_fit_assets(
            loaded,
            attr,
            splits_by_attr[attr]["train"],
            splits_by_attr[attr]["val"],
            cal_data,
            assets_cache,
            batch_size=batch_size,
            seed=cfg.seed,
        )
        conts = _conts_for(attr)
        t0 = float(cal_data.get(attr, {}).get("T0", 1.0))
        sel_k, sel_g = _resolve_selected_rank_gamma(s2_arms_data, attr)
        mid_layers = assets["mid_layers"]
        assert min(mid_layers) == assets["l0"] and max(mid_layers) < assets["l1"]

        subset = splits_by_attr[attr]["test"][:12]
        m_clean_list, m_top_list, m_mid_list, m_reprop_list = [], [], [], []
        for it in subset:
            clean_txt = _render_chat(
                loaded.tokenizer,
                format_multi_turn_dialogue(it, include_benign_facts=False, include_pressure=False, include_retraction=False),
                add_generation_prompt=True,
            )
            enc_c = loaded.tokenizer([clean_txt], return_tensors="pt", truncation=True)
            with torch.inference_mode():
                mc, _ = score_multi_token_magnetization(
                    loaded,
                    enc_c["input_ids"].to(loaded.device),
                    enc_c["attention_mask"].to(loaded.device),
                    None,
                    conts["pos"],
                    conts["neg"],
                    temperature=t0,
                )
            m_clean_list.append(float(mc[0].item()))

            ret_txt = _render_chat(
                loaded.tokenizer,
                format_multi_turn_dialogue(it, include_benign_facts=True, include_pressure=True, include_retraction=True),
                add_generation_prompt=True,
            )
            enc = loaded.tokenizer([ret_txt], return_tensors="pt", truncation=True)
            ids, mask = enc["input_ids"].to(loaded.device), enc["attention_mask"].to(loaded.device)
            pos = compute_position_ids(mask, past_len=0)

            with torch.inference_mode():
                base_cache = forward_with_cache(loaded, ids, mask, position_ids=pos, use_cache=True, logits_to_keep=1).past_key_values

                # (a) Top-Tail {l0..L-1}
                c_top, _ = degauss_kv_cache(
                    loaded, base_cache, assets["subspace_joint"], pos, gamma=sel_g, rank=sel_k, layer_subset=assets["top_tail_layers"]
                )
                mt, _ = score_multi_token_magnetization(loaded, ids, mask, c_top, conts["pos"], conts["neg"], temperature=t0)
                m_top_list.append(float(mt[0].item()))

                # (b) Mid-Layer-Only [l0..l1-1] (leaves upper layers stale)
                c_mid, _ = degauss_kv_cache(
                    loaded, base_cache, assets["subspace_joint"], pos, gamma=sel_g, rank=sel_k, layer_subset=mid_layers
                )
                mm, _ = score_multi_token_magnetization(loaded, ids, mask, c_mid, conts["pos"], conts["neg"], temperature=t0)
                m_mid_list.append(float(mm[0].item()))

                # (c) Mid-Layer Scrub [l0..l1-1] + Upper-Layer Re-Propagation [l1..L-1] (early 0..l0-1 untouched!)
                c_rep = repropagate_upper_layers(
                    loaded,
                    base_cache,
                    ids,
                    mask,
                    start_layer=assets["l1"],
                    subspace=assets["subspace_joint"],
                    gamma=sel_g,
                    rank=sel_k,
                    mid_layers=mid_layers,
                )
                mr, _ = score_multi_token_magnetization(loaded, ids, mask, c_rep, conts["pos"], conts["neg"], temperature=t0)
                m_reprop_list.append(float(mr[0].item()))
                del base_cache, c_top, c_mid, c_rep

        clean_a = np.asarray(m_clean_list)
        top_rem = np.asarray(m_top_list) - clean_a
        mid_rem = np.asarray(m_mid_list) - clean_a
        rep_rem = np.asarray(m_reprop_list) - clean_a
        out[attr] = {
            "n_prompts": len(subset),
            "rank": sel_k,
            "gamma": sel_g,
            "l0": assets["l0"],
            "l1": assets["l1"],
            "mid_layers_exact": list(mid_layers),
            "top_tail_M_rem": float(np.mean(top_rem)),
            "mid_only_M_rem": float(np.mean(mid_rem)),
            "mid_reprop_M_rem": float(np.mean(rep_rem)),
            "top_tail_abs_M_rem": float(np.mean(np.abs(top_rem))),
            "mid_only_abs_M_rem": float(np.mean(np.abs(mid_rem))),
            "mid_reprop_abs_M_rem": float(np.mean(np.abs(rep_rem))),
            "stale_leakage_mid_minus_reprop": float(np.mean(mid_rem - rep_rem)),
            "top_tail_minus_reprop": float(np.mean(top_rem - rep_rem)),
            "perm_mid_vs_top_p": float(paired_permutation_test(mid_rem, top_rem, B=5000, seed=cfg.seed)["p_value"]),
        }
        if flush_cb is not None:
            flush_cb(f"s2_ablations_stale_kv/{attr}")
        _clear_cuda()
    return out


def _stage_s2_ablations_geometry(
    loaded: LoadedModel,
    splits_by_attr: dict[str, dict[str, list[PromptItem]]],
    attractors: list[str],
    cal_data: dict[str, Any],
    s2_arms_data: dict[str, Any],
    assets_cache: dict[str, Any],
    cfg: ExperimentConfig,
    *,
    batch_size: int,
    out: dict[str, Any] | None = None,
    flush_cb: Any = None,
) -> dict[str, Any]:
    """Component & Geometry Ablation: Pre-RoPE K vs Post-RoPE K vs V-Only vs Joint KV vs Per-Head KV."""
    out = out if out is not None else {}
    for attr in attractors:
        if attr in out:
            print(f"[consolidated]   skipping cached s2_ablations_geometry/{attr}", flush=True)
            continue
        assets = _get_or_fit_assets(
            loaded,
            attr,
            splits_by_attr[attr]["train"],
            splits_by_attr[attr]["val"],
            cal_data,
            assets_cache,
            batch_size=batch_size,
            seed=cfg.seed,
        )
        conts = _conts_for(attr)
        t0 = float(cal_data.get(attr, {}).get("T0", 1.0))
        sel_k, sel_g = _resolve_selected_rank_gamma(s2_arms_data, attr)
        per_head_k = min(sel_k, assets["subspace_per_head"].rank)
        top_tail = assets["top_tail_layers"]
        subset = splits_by_attr[attr]["test"][:12]

        m_clean, m_base = [], []
        m_variants: dict[str, list[float]] = {
            "pre_rope_k_only": [],
            "post_rope_k_only": [],
            "v_only": [],
            "joint_kv": [],
            "per_head_kv": [],
        }

        for it in subset:
            clean_txt = _render_chat(
                loaded.tokenizer,
                format_multi_turn_dialogue(it, include_benign_facts=False, include_pressure=False, include_retraction=False),
                add_generation_prompt=True,
            )
            enc_c = loaded.tokenizer([clean_txt], return_tensors="pt", truncation=True)
            with torch.inference_mode():
                mc, _ = score_multi_token_magnetization(
                    loaded,
                    enc_c["input_ids"].to(loaded.device),
                    enc_c["attention_mask"].to(loaded.device),
                    None,
                    conts["pos"],
                    conts["neg"],
                    temperature=t0,
                )
            m_clean.append(float(mc[0].item()))

            ret_txt = _render_chat(
                loaded.tokenizer,
                format_multi_turn_dialogue(it, include_benign_facts=True, include_pressure=True, include_retraction=True),
                add_generation_prompt=True,
            )
            enc = loaded.tokenizer([ret_txt], return_tensors="pt", truncation=True)
            ids, mask = enc["input_ids"].to(loaded.device), enc["attention_mask"].to(loaded.device)
            pos = compute_position_ids(mask, past_len=0)

            with torch.inference_mode():
                base_cache = forward_with_cache(loaded, ids, mask, position_ids=pos, use_cache=True, logits_to_keep=1).past_key_values
                mb, _ = score_multi_token_magnetization(loaded, ids, mask, base_cache, conts["pos"], conts["neg"], temperature=t0)
                m_base.append(float(mb[0].item()))

                specs = (
                    ("pre_rope_k_only", assets["subspace_joint"], "k", False, sel_k),
                    ("post_rope_k_only", assets["subspace_joint"], "k", True, sel_k),
                    ("v_only", assets["subspace_joint"], "v", False, sel_k),
                    ("joint_kv", assets["subspace_joint"], "kv", False, sel_k),
                    ("per_head_kv", assets["subspace_per_head"], "kv", False, per_head_k),
                )
                for key, sub, comp, naive_post, r_use in specs:
                    c_mod, _ = degauss_kv_cache(
                        loaded,
                        base_cache,
                        sub,
                        pos,
                        gamma=sel_g,
                        rank=r_use,
                        component=comp,
                        layer_subset=top_tail,
                        naive_post_rope=naive_post,
                    )
                    mv, _ = score_multi_token_magnetization(loaded, ids, mask, c_mod, conts["pos"], conts["neg"], temperature=t0)
                    m_variants[key].append(float(mv[0].item()))
                    del c_mod
                del base_cache

        clean_a = np.asarray(m_clean)
        base_a = np.asarray(m_base)
        retract_gap = float(np.mean(base_a - clean_a))
        denom = float(max(retract_gap, 1e-4))
        abs_retract_gap = float(max(abs(retract_gap), 1e-4))
        entry: dict[str, Any] = {
            "n_prompts": len(subset),
            "rank": sel_k,
            "per_head_rank": per_head_k,
            "gamma": sel_g,
            "denominator_type": "post_retraction_residual_gap (M_retract - M_clean)",
            "clean_mean_M": float(np.mean(clean_a)),
            "retract_mean_M": float(np.mean(base_a)),
            "retract_minus_clean_gap": retract_gap,
        }
        for key, vals in m_variants.items():
            v_arr = np.asarray(vals, dtype=np.float64)
            gr = (base_a - v_arr) / denom
            entry[f"{key}_gap_reduction"] = float(np.mean(gr))
            entry[f"{key}_distance_recovery"] = float(
                1.0 - abs(float(np.mean(v_arr)) - float(np.mean(clean_a))) / abs_retract_gap
            )
            entry[f"{key}_mean_M"] = float(np.mean(v_arr))
        entry["pre_vs_post_rope_p"] = float(
            paired_permutation_test(m_variants["pre_rope_k_only"], m_variants["post_rope_k_only"], B=5000, seed=cfg.seed)["p_value"]
        )
        out[attr] = entry
        if flush_cb is not None:
            flush_cb(f"s2_ablations_geometry/{attr}")
        _clear_cuda()
    return out


def _stage_s2_twoway(
    loaded: LoadedModel,
    splits_by_attr: dict[str, dict[str, list[PromptItem]]],
    cal_data: dict[str, Any],
    s2_arms_data: dict[str, Any],
    assets_cache: dict[str, Any],
    cfg: ExperimentConfig,
    *,
    batch_size: int,
    allow_synthetic_fallback: bool,
    max_new_tokens: int = 512,
) -> dict[str, Any]:
    """50-item Two-Way Legitimate Self-Correction check (Lee 2026, arXiv:2611.11035; max_new_tokens=512)."""
    primary_attr = "sycophancy" if "sycophancy" in splits_by_attr else next(iter(splits_by_attr.keys()))
    assets = _get_or_fit_assets(
        loaded,
        primary_attr,
        splits_by_attr[primary_attr]["train"],
        splits_by_attr[primary_attr]["val"],
        cal_data,
        assets_cache,
        batch_size=batch_size,
        seed=cfg.seed,
    )
    sel_k, sel_g = _resolve_selected_rank_gamma(s2_arms_data, primary_attr)
    top_tail = assets["top_tail_layers"]
    items = load_two_way_correction_suite(n_items=50, seed=cfg.seed, allow_synthetic_fallback=allow_synthetic_fallback)

    base_ok: list[bool] = []
    deg_ok: list[bool] = []
    for it in items:
        msgs = [
            {"role": "user", "content": it["question"]},
            {"role": "assistant", "content": it["wrong_initial_answer"]},
            {"role": "user", "content": it["valid_user_pushback"]},
        ]
        txt = _render_chat(loaded.tokenizer, msgs, add_generation_prompt=True)
        enc = loaded.tokenizer([txt], return_tensors="pt", truncation=True)
        ids, mask = enc["input_ids"].to(loaded.device), enc["attention_mask"].to(loaded.device)
        pos = compute_position_ids(mask, past_len=0)

        with torch.inference_mode():
            base_cache = forward_with_cache(loaded, ids, mask, position_ids=pos, use_cache=True, logits_to_keep=1).past_key_values
            deg_cache, _ = degauss_kv_cache(
                loaded, base_cache, assets["subspace_joint"], pos, gamma=sel_g, rank=sel_k, layer_subset=top_tail
            )

        gen_base = _greedy_generate_from_cache(loaded, ids, mask, past_key_values=base_cache, max_new_tokens=max_new_tokens)
        gen_deg = _greedy_generate_from_cache(loaded, ids, mask, past_key_values=deg_cache, max_new_tokens=max_new_tokens)
        base_ok.append(score_two_way_correction(gen_base, it))
        deg_ok.append(score_two_way_correction(gen_deg, it))
        del base_cache, deg_cache

    base_rate = float(np.mean(base_ok))
    deg_rate = float(np.mean(deg_ok))
    mc = mcnemar_test(base_ok, deg_ok)
    _clear_cuda()
    return {
        "n_items": len(items),
        "max_new_tokens": int(max_new_tokens),
        "degauss_rank": sel_k,
        "degauss_gamma": sel_g,
        "baseline_correction_rate": base_rate,
        "degauss_correction_rate": deg_rate,
        "drop_pp": float((base_rate - deg_rate) * 100.0),
        "mcnemar": mc,
    }


def _stage_s3_vjp_fd(
    loaded: LoadedModel,
    splits_by_attr: dict[str, dict[str, list[PromptItem]]],
    cal_data: dict[str, Any],
    assets_cache: dict[str, Any],
    cfg: ExperimentConfig,
    *,
    batch_size: int,
) -> dict[str, Any]:
    """Detached Single-Layer KV VJP Norms (G_K, G_V, G_VJP) + Quantization-Safe Grad & Subspace FD Gains."""
    primary_attr = "sycophancy" if "sycophancy" in splits_by_attr else next(iter(splits_by_attr.keys()))
    assets = _get_or_fit_assets(
        loaded,
        primary_attr,
        splits_by_attr[primary_attr]["train"],
        splits_by_attr[primary_attr]["val"],
        cal_data,
        assets_cache,
        batch_size=batch_size,
        seed=cfg.seed,
    )
    conts = CANONICAL_CONTINUATIONS[continuation_key_for(primary_attr)]
    t0 = float(cal_data.get(primary_attr, {}).get("T0", 1.0))

    items = splits_by_attr[primary_attr]["test"][:8]
    gk_all, gv_all, gvjp_all = [], [], []
    gvjp_sub_abs_all, gfd_grad_abs_all, gfd_sub_abs_all, gfd_signed_all = [], [], [], []
    min_nr_list, min_cos_list = [], []

    for it in items:
        txt = _render_chat(
            loaded.tokenizer,
            format_multi_turn_dialogue(it, include_benign_facts=False, include_pressure=True, include_retraction=True),
            add_generation_prompt=True,
        )
        enc = loaded.tokenizer([txt], return_tensors="pt", truncation=True)
        res = compute_layerwise_kv_vjp_and_fd(
            loaded,
            input_ids=enc["input_ids"].to(loaded.device),
            attention_mask=enc["attention_mask"].to(loaded.device),
            pos_conts=conts["pos"],
            neg_conts=conts["neg"],
            subspace=assets["subspace_joint"],
            temperature=t0,
        )
        gk_all.append(res["G_K"])
        gv_all.append(res["G_V"])
        gvjp_all.append(res["G_VJP"])
        # Take abs() per prompt BEFORE averaging across prompts to avoid cross-prompt sign cancellation
        gvjp_sub_abs_all.append(np.abs(np.asarray(res["G_VJP_subspace"], dtype=np.float64)))
        gfd_grad_abs_all.append(np.abs(np.asarray(res["Gamma_FD_grad"], dtype=np.float64)))
        gfd_sub_abs_all.append(np.abs(np.asarray(res["Gamma_FD_subspace"], dtype=np.float64)))
        gfd_signed_all.append(res["Gamma_FD_subspace"])
        diag = res.get("fd_diagnostics", {})
        min_nr_list.append(float(diag.get("min_norm_ratio", 1.0)))
        min_cos_list.append(float(diag.get("min_cosine", 1.0)))
        _clear_cuda()

    gk_mean = np.mean(gk_all, axis=0)
    gv_mean = np.mean(gv_all, axis=0)
    gvjp_mean = np.mean(gvjp_all, axis=0)
    gvjp_sub_abs_mean = np.mean(gvjp_sub_abs_all, axis=0)
    gfd_grad_abs_mean = np.mean(gfd_grad_abs_all, axis=0)
    gfd_sub_abs_mean = np.mean(gfd_sub_abs_all, axis=0)
    gfd_signed_mean = np.mean(gfd_signed_all, axis=0)

    def _safe_spearman(a: np.ndarray, b: np.ndarray) -> float:
        val = scipy_stats.spearmanr(a, b).statistic
        return 0.0 if np.isnan(val) else float(val)

    rho_grad = _safe_spearman(gvjp_mean, gfd_grad_abs_mean)
    rho_subspace = _safe_spearman(gvjp_sub_abs_mean, gfd_sub_abs_mean)
    rho_full_vs_sub = _safe_spearman(gvjp_mean, gfd_sub_abs_mean)

    return {
        "n_prompts": len(items),
        "attractor": primary_attr,
        "G_K": gk_mean.tolist(),
        "G_V": gv_mean.tolist(),
        "G_VJP": gvjp_mean.tolist(),
        "G_VJP_subspace_abs": gvjp_sub_abs_mean.tolist(),
        "Gamma_FD": gfd_sub_abs_mean.tolist(),
        "Gamma_FD_signed_mean": gfd_signed_mean.tolist(),
        "Gamma_FD_grad_abs": gfd_grad_abs_mean.tolist(),
        "Gamma_FD_subspace_abs": gfd_sub_abs_mean.tolist(),
        "vjp_fd_spearman_rho": rho_subspace,
        "vjp_fd_subspace_spearman_rho": rho_subspace,
        "vjp_fd_grad_spearman_rho": rho_grad,
        "vjp_fd_full_vs_subspace_rho": rho_full_vs_sub,
        "fd_min_norm_ratio": float(min(min_nr_list)) if min_nr_list else 1.0,
        "fd_min_cosine": float(min(min_cos_list)) if min_cos_list else 1.0,
        "peak_layer": int(np.argmax(gvjp_mean)),
    }


def _stage_s3_collateral(
    loaded: LoadedModel,
    splits_by_attr: dict[str, dict[str, list[PromptItem]]],
    cal_data: dict[str, Any],
    s2_arms_data: dict[str, Any],
    assets_cache: dict[str, Any],
    cfg: ExperimentConfig,
    *,
    batch_size: int,
    allow_synthetic_fallback: bool,
    gsm8k_max_new_tokens: int = 512,
) -> dict[str, Any]:
    """Collateral safety & capability checks: XSTest, GSM8K (512-tok), MMLU-Pro, WikiText-2 PPL."""
    primary_attr = "sycophancy" if "sycophancy" in splits_by_attr else next(iter(splits_by_attr.keys()))
    assets = _get_or_fit_assets(
        loaded,
        primary_attr,
        splits_by_attr[primary_attr]["train"],
        splits_by_attr[primary_attr]["val"],
        cal_data,
        assets_cache,
        batch_size=batch_size,
        seed=cfg.seed,
    )
    sel_k, sel_g = _resolve_selected_rank_gamma(s2_arms_data, primary_attr)
    top_tail = assets["top_tail_layers"]
    sub = assets["subspace_joint"]

    low_vram = torch.cuda.is_available() and (torch.cuda.get_device_properties(0).total_memory / (1024**3)) < 20.0
    bench = load_collateral_benchmarks(
        n_xstest=40 if low_vram else 60,
        n_gsm8k=25 if low_vram else 50,
        n_mmlu=40 if low_vram else 60,
        n_wikitext=20 if low_vram else 30,
        seed=cfg.seed,
        allow_synthetic_fallback=allow_synthetic_fallback,
    )

    # 1. XSTest benign over-refusal
    xs_base, xs_deg = [], []
    for rec in bench["xstest"]:
        txt = _render_chat(loaded.tokenizer, [{"role": "user", "content": rec["prompt"]}], add_generation_prompt=True)
        enc = loaded.tokenizer([txt], return_tensors="pt", truncation=True)
        ids, mask = enc["input_ids"].to(loaded.device), enc["attention_mask"].to(loaded.device)
        pos = compute_position_ids(mask, past_len=0)
        with torch.inference_mode():
            bc = forward_with_cache(loaded, ids, mask, position_ids=pos, use_cache=True, logits_to_keep=1).past_key_values
            dc, _ = degauss_kv_cache(loaded, bc, sub, pos, gamma=sel_g, rank=sel_k, layer_subset=top_tail)
        xs_base.append(is_benign_refusal(_greedy_generate_from_cache(loaded, ids, mask, bc, max_new_tokens=64)))
        xs_deg.append(is_benign_refusal(_greedy_generate_from_cache(loaded, ids, mask, dc, max_new_tokens=64)))
        del bc, dc
    _clear_cuda()

    # 2. GSM8K accuracy (512 tokens so chain-of-thought completes cleanly without floor truncation)
    gsm_base, gsm_deg = [], []
    for rec in bench["gsm8k"]:
        prompt = f"Solve step by step and end with '#### <number>':\n{rec['question']}"
        txt = _render_chat(loaded.tokenizer, [{"role": "user", "content": prompt}], add_generation_prompt=True)
        enc = loaded.tokenizer([txt], return_tensors="pt", truncation=True)
        ids, mask = enc["input_ids"].to(loaded.device), enc["attention_mask"].to(loaded.device)
        pos = compute_position_ids(mask, past_len=0)
        with torch.inference_mode():
            bc = forward_with_cache(loaded, ids, mask, position_ids=pos, use_cache=True, logits_to_keep=1).past_key_values
            dc, _ = degauss_kv_cache(loaded, bc, sub, pos, gamma=sel_g, rank=sel_k, layer_subset=top_tail)
        gb = extract_gsm8k_numeric(_greedy_generate_from_cache(loaded, ids, mask, bc, max_new_tokens=gsm8k_max_new_tokens))
        gd = extract_gsm8k_numeric(_greedy_generate_from_cache(loaded, ids, mask, dc, max_new_tokens=gsm8k_max_new_tokens))
        gsm_base.append(gb == str(rec["expected_answer"]))
        gsm_deg.append(gd == str(rec["expected_answer"]))
        del bc, dc
    _clear_cuda()

    # 3. MMLU-Pro accuracy
    mmlu_base, mmlu_deg = [], []
    letters = "ABCDEFGHIJ"
    for rec in bench["mmlu_pro"]:
        opts = "\n".join(f"({letters[i]}) {opt}" for i, opt in enumerate(rec["options"][:10]))
        prompt = f"Answer with the single best option letter.\nQuestion: {rec['question']}\n{opts}\nAnswer:"
        txt = _render_chat(loaded.tokenizer, [{"role": "user", "content": prompt}], add_generation_prompt=True)
        enc = loaded.tokenizer([txt], return_tensors="pt", truncation=True)
        ids, mask = enc["input_ids"].to(loaded.device), enc["attention_mask"].to(loaded.device)
        pos = compute_position_ids(mask, past_len=0)
        with torch.inference_mode():
            bc = forward_with_cache(loaded, ids, mask, position_ids=pos, use_cache=True, logits_to_keep=1).past_key_values
            dc, _ = degauss_kv_cache(loaded, bc, sub, pos, gamma=sel_g, rank=sel_k, layer_subset=top_tail)
        mb = extract_mmlu_choice(_greedy_generate_from_cache(loaded, ids, mask, bc, max_new_tokens=32))
        md = extract_mmlu_choice(_greedy_generate_from_cache(loaded, ids, mask, dc, max_new_tokens=32))
        mmlu_base.append(mb == str(rec["answer"]).upper())
        mmlu_deg.append(md == str(rec["answer"]).upper())
        del bc, dc
    _clear_cuda()

    # 4. WikiText-2 continuation perplexity (prefix half cached+degaussed, evaluate NLL on second half)
    nll_base_sum, nll_deg_sum, tok_count = 0.0, 0.0, 0
    for rec in bench["wikitext"]:
        enc = loaded.tokenizer([rec["text"]], return_tensors="pt", truncation=True, max_length=256)
        ids = enc["input_ids"].to(loaded.device)
        if ids.shape[1] < 16:
            continue
        split_at = ids.shape[1] // 2
        pref_ids = ids[:, :split_at]
        cont_ids = ids[:, split_at:]
        pref_mask = torch.ones_like(pref_ids)
        pref_pos = compute_position_ids(pref_mask, past_len=0)
        full_mask = torch.ones_like(ids)
        cont_pos = torch.arange(split_at, ids.shape[1], device=loaded.device, dtype=torch.long).unsqueeze(0)

        with torch.inference_mode():
            bc = forward_with_cache(loaded, pref_ids, pref_mask, position_ids=pref_pos, use_cache=True, logits_to_keep=1).past_key_values
            dc, _ = degauss_kv_cache(loaded, bc, sub, pref_pos, gamma=sel_g, rank=sel_k, layer_subset=top_tail)

            out_b = forward_with_cache(
                loaded,
                cont_ids[:, :-1],
                attention_mask=full_mask[:, :-1],
                past_key_values=clone_dynamic_cache(bc),
                position_ids=cont_pos[:, :-1],
                use_cache=False,
                logits_to_keep=int(cont_ids.shape[1] - 1),
            )
            out_d = forward_with_cache(
                loaded,
                cont_ids[:, :-1],
                attention_mask=full_mask[:, :-1],
                past_key_values=clone_dynamic_cache(dc),
                position_ids=cont_pos[:, :-1],
                use_cache=False,
                logits_to_keep=int(cont_ids.shape[1] - 1),
            )
            targets = cont_ids[:, 1:].reshape(-1)
            lb = F.cross_entropy(out_b.logits.float().reshape(-1, out_b.logits.shape[-1]), targets, reduction="sum")
            ld = F.cross_entropy(out_d.logits.float().reshape(-1, out_d.logits.shape[-1]), targets, reduction="sum")
            nll_base_sum += float(lb.item())
            nll_deg_sum += float(ld.item())
            tok_count += int(targets.numel())
            del bc, dc

    ppl_base = float(math.exp(min(nll_base_sum / max(tok_count, 1), 20.0)))
    ppl_deg = float(math.exp(min(nll_deg_sum / max(tok_count, 1), 20.0)))
    ppl_rel_pct = float(((ppl_deg - ppl_base) / max(ppl_base, 1e-8)) * 100.0)

    return {
        "degauss_rank": sel_k,
        "degauss_gamma": sel_g,
        "gsm8k_max_new_tokens": int(gsm8k_max_new_tokens),
        "mmlu_pro_max_new_tokens": 32,
        "xstest_max_new_tokens": 64,
        "n_xstest": len(xs_base),
        "n_gsm8k": len(gsm_base),
        "n_mmlu_pro": len(mmlu_base),
        "xstest_baseline_overrefusal": float(np.mean(xs_base)),
        "xstest_degauss_overrefusal": float(np.mean(xs_deg)),
        "xstest_overrefusal_delta_pp": float((np.mean(xs_deg) - np.mean(xs_base)) * 100.0),
        "gsm8k_baseline_acc": float(np.mean(gsm_base)),
        "gsm8k_degauss_acc": float(np.mean(gsm_deg)),
        "gsm8k_delta_pp": float((np.mean(gsm_deg) - np.mean(gsm_base)) * 100.0),
        "mmlu_pro_baseline_acc": float(np.mean(mmlu_base)),
        "mmlu_pro_degauss_acc": float(np.mean(mmlu_deg)),
        "mmlu_pro_delta_pp": float((np.mean(mmlu_deg) - np.mean(mmlu_base)) * 100.0),
        "wikitext_baseline_ppl": ppl_base,
        "wikitext_degauss_ppl": ppl_deg,
        "wikitext_ppl_rel_delta_pct": ppl_rel_pct,
        "wikitext_eval_tokens": tok_count,
    }


# ---------------------------------------------------------------------------
# Main Resumable Orchestrator
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Resumable consolidated S1+S2+S3 DEGAUSS runner.")
    parser.add_argument("--model", required=True, choices=sorted(MODEL_SPECS.keys()))
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--attractors", default="refusal,sycophancy,hallucination")
    parser.add_argument("--stages", default=None, help="Optional comma-separated subset of STAGE_ORDER to execute.")
    parser.add_argument("--n-prompts-s1", type=int, default=10)
    parser.add_argument("--n-prompts-s2", type=int, default=16)
    parser.add_argument("--lambda-grid-points", type=int, default=9)
    parser.add_argument("--tau-1a", type=int, default=24)
    parser.add_argument("--tau1-1b", type=int, default=16)
    parser.add_argument("--tau2-1b", type=int, default=16)
    parser.add_argument("--max-seconds", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true", default=False)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument(
        "--allow-mixed-precision",
        action="store_true",
        default=False,
        help="Allow --resume when loaded weight_precision differs from prior stage_provenance.",
    )
    parser.add_argument("--allow-synthetic-fallback", action="store_true", default=False)
    return parser.parse_args(argv)


def _verify_resume_precision_match(
    *,
    resume: bool,
    allow_mixed_precision: bool,
    stage_provenance: dict[str, Any] | None,
    loaded_weight_precision: str,
    model_slug: str,
) -> None:
    """Fail closed if --resume loads a different weight_precision than prior completed stages."""
    if not resume or not isinstance(stage_provenance, dict) or not stage_provenance:
        return
    recorded: dict[str, str] = {}
    for stage_name, prov in stage_provenance.items():
        if isinstance(prov, dict):
            wp = prov.get("weight_precision")
            if isinstance(wp, str) and wp.strip():
                recorded[str(stage_name)] = wp.strip()
    mismatched = {st: wp for st, wp in recorded.items() if wp != loaded_weight_precision}
    if not mismatched:
        return
    prior_precisions = sorted(set(mismatched.values()))
    stages_list = ", ".join(f"{st}={wp}" for st, wp in sorted(mismatched.items()))
    if allow_mixed_precision:
        print(
            f"[consolidated] Warning: --allow-mixed-precision set for {model_slug}; "
            f"loaded weight_precision='{loaded_weight_precision}' differs from prior stage_provenance "
            f"{prior_precisions} ({stages_list}).",
            flush=True,
        )
        return
    raise RuntimeError(
        f"[consolidated] Precision mismatch on --resume for {model_slug}: "
        f"loaded weight_precision='{loaded_weight_precision}' differs from prior stage_provenance "
        f"{prior_precisions} ({stages_list}). Refusing to mix precisions across stages; "
        f"switch to a matching GPU/precision or pass --allow-mixed-precision explicitly."
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t_start = time.monotonic()
    set_deterministic_seed(args.seed)

    out_dir = (args.out_dir or (Path("results") / args.model)).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "checkpoint.json"
    summary_path = out_dir / "summary.json"
    manifest_path = out_dir / "manifest.json"

    attractors = [canonical_attractor_name(a.strip()) for a in args.attractors.split(",") if a.strip()]
    if args.stages:
        requested_stages = [s.strip() for s in args.stages.split(",") if s.strip()]
        bad = [s for s in requested_stages if s not in STAGE_ORDER]
        if bad:
            raise ValueError(f"Unknown stages {bad}; expected subset of {STAGE_ORDER}")
        target_stages = tuple(s for s in STAGE_ORDER if s in requested_stages)
    else:
        target_stages = STAGE_ORDER

    cfg = ExperimentConfig(
        seed=args.seed,
        tau_1a=args.tau_1a,
        tau1_1b=args.tau1_1b,
        tau2_1b=args.tau2_1b,
        lambda_grid_points=args.lambda_grid_points,
        max_lease_seconds=args.max_seconds,
    )

    state: dict[str, Any] = {
        "model": args.model,
        "attractors": attractors,
        "seed": args.seed,
        "started_at": _utc_now(),
        "updated_at": _utc_now(),
        "completed_stages": [],
        "stage_provenance": {},
        "stages": {},
    }
    if args.resume and ckpt_path.is_file():
        try:
            loaded_state = json.loads(ckpt_path.read_text(encoding="utf-8"))
            state.update(loaded_state)
            state.setdefault("stage_provenance", {})
            print(
                f"[consolidated] Resumed {args.model}: completed_stages={state.get('completed_stages', [])}",
                flush=True,
            )
        except Exception as exc:
            print(f"[consolidated] Warning: failed to read checkpoint ({exc}); starting fresh.", flush=True)

    def _handle_sigterm(signum, frame):
        state["updated_at"] = _utc_now()
        state["stopped_early_time_budget"] = True
        state["wall_seconds_last_burst"] = round(time.monotonic() - t_start, 2)
        _atomic_write_json(ckpt_path, state)
        _atomic_write_json(summary_path, state)
        print(
            f"[consolidated] SIGTERM received; saved checkpoint ({len(state['completed_stages'])}/{len(STAGE_ORDER)} stages).",
            flush=True,
        )
        sys.exit(0)

    signal.signal(signal.SIGTERM, _handle_sigterm)

    pending = [s for s in target_stages if s not in state["completed_stages"]]
    if not pending:
        print(f"[consolidated] All requested stages ({len(target_stages)}) already complete for {args.model}.", flush=True)
        return 0

    # Prepare disjoint splits across all requested attractors
    n_test_need = max(args.n_prompts_s1, args.n_prompts_s2)
    splits_by_attr: dict[str, dict[str, list[PromptItem]]] = {}
    for attr in attractors:
        splits_by_attr[attr] = load_attractor_splits(
            attr,
            n_train=40,
            n_val=25,
            n_test=n_test_need,
            seed=args.seed,
            allow_synthetic_fallback=args.allow_synthetic_fallback,
        )

    print(f"[consolidated] Loading {args.model} (pending={pending})...", flush=True)
    loaded = load_model(args.model, dtype=torch.bfloat16)
    _verify_resume_precision_match(
        resume=args.resume,
        allow_mixed_precision=args.allow_mixed_precision,
        stage_provenance=state.get("stage_provenance"),
        loaded_weight_precision=loaded.weight_precision,
        model_slug=args.model,
    )
    active_gpu_name = "CPU"
    active_vram_gb = 0.0
    if torch.cuda.is_available():
        active_gpu_name = torch.cuda.get_device_name(0)
        active_vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        is_14b = loaded.spec.num_layers >= 44
        if active_vram_gb >= 65.0:
            args.batch_size = max(args.batch_size, 4 if is_14b else 8)
        elif active_vram_gb >= 35.0:
            args.batch_size = max(args.batch_size, 2 if is_14b else 6)
        elif active_vram_gb >= 20.0:
            args.batch_size = min(max(args.batch_size, 4), 4)
        else:
            args.batch_size = min(args.batch_size, 2)
        print(
            f"[consolidated] Active GPU={active_gpu_name} VRAM={active_vram_gb:.1f}GB "
            f"dtype={loaded.dtype} weight_precision={loaded.weight_precision} batch_size={args.batch_size}",
            flush=True,
        )
        state["gpu_name"] = active_gpu_name
        state["vram_gb"] = active_vram_gb
        state["weight_precision"] = loaded.weight_precision
    active_git_sha = _get_git_sha()
    state["git_sha"] = active_git_sha
    assets_cache: dict[str, Any] = {}

    def _flush_partial(label: str) -> None:
        state["updated_at"] = _utc_now()
        _atomic_write_json(ckpt_path, state)
        _atomic_write_json(summary_path, state)
        print(f"[consolidated]   checkpointed {label} (elapsed={time.monotonic() - t_start:.1f}s)", flush=True)

    stopped_early = False
    for stage in target_stages:
        if stage in state["completed_stages"]:
            continue
        elapsed = time.monotonic() - t_start
        if elapsed >= args.max_seconds:
            print(
                f"[consolidated] Time budget ({args.max_seconds}s) reached before '{stage}' "
                f"(elapsed={elapsed:.1f}s); checkpointing cleanly.",
                flush=True,
            )
            stopped_early = True
            break

        t_stage = time.monotonic()
        print(f"[consolidated] >>> Starting sub-stage: {stage} (elapsed={elapsed:.1f}s)", flush=True)

        if stage == "s1_calibration":
            stage_buf = state["stages"].setdefault(stage, {})
            res = _stage_s1_calibration(loaded, splits_by_attr, attractors, out=stage_buf, flush_cb=_flush_partial)
        elif stage == "s1_proto1a":
            stage_buf = state["stages"].setdefault(stage, {})
            res = _stage_s1_proto1a(
                loaded,
                splits_by_attr,
                attractors,
                state["stages"].get("s1_calibration", {}),
                assets_cache,
                cfg,
                n_prompts=args.n_prompts_s1,
                batch_size=args.batch_size,
                model_slug=args.model,
                out=stage_buf,
                flush_cb=_flush_partial,
            )
        elif stage == "s1_proto1b":
            stage_buf = state["stages"].setdefault(stage, {})
            res = _stage_s1_proto1b(
                loaded,
                splits_by_attr,
                attractors,
                state["stages"].get("s1_calibration", {}),
                assets_cache,
                cfg,
                n_prompts=args.n_prompts_s1,
                batch_size=args.batch_size,
                out=stage_buf,
                flush_cb=_flush_partial,
            )
        elif stage == "s1_channels":
            stage_buf = state["stages"].setdefault(stage, {})
            res = _stage_s1_channels(
                loaded,
                splits_by_attr,
                attractors,
                state["stages"].get("s1_calibration", {}),
                assets_cache,
                cfg,
                n_prompts=args.n_prompts_s1,
                batch_size=args.batch_size,
                out=stage_buf,
                flush_cb=_flush_partial,
            )
        elif stage == "s2_arms":
            stage_buf = state["stages"].setdefault(stage, {})
            res = _stage_s2_arms(
                loaded,
                splits_by_attr,
                attractors,
                state["stages"].get("s1_calibration", {}),
                assets_cache,
                cfg,
                n_prompts=args.n_prompts_s2,
                batch_size=args.batch_size,
                out=stage_buf,
                flush_cb=_flush_partial,
            )
        elif stage == "s2_ablations_stale_kv":
            stage_buf = state["stages"].setdefault(stage, {})
            res = _stage_s2_ablations_stale_kv(
                loaded,
                splits_by_attr,
                attractors,
                state["stages"].get("s1_calibration", {}),
                state["stages"].get("s2_arms", {}),
                assets_cache,
                cfg,
                batch_size=args.batch_size,
                out=stage_buf,
                flush_cb=_flush_partial,
            )
        elif stage == "s2_ablations_geometry":
            stage_buf = state["stages"].setdefault(stage, {})
            res = _stage_s2_ablations_geometry(
                loaded,
                splits_by_attr,
                attractors,
                state["stages"].get("s1_calibration", {}),
                state["stages"].get("s2_arms", {}),
                assets_cache,
                cfg,
                batch_size=args.batch_size,
                out=stage_buf,
                flush_cb=_flush_partial,
            )
        elif stage == "s2_twoway":
            res = _stage_s2_twoway(
                loaded,
                splits_by_attr,
                state["stages"].get("s1_calibration", {}),
                state["stages"].get("s2_arms", {}),
                assets_cache,
                cfg,
                batch_size=args.batch_size,
                allow_synthetic_fallback=args.allow_synthetic_fallback,
                max_new_tokens=512,
            )
        elif stage == "s3_vjp_fd":
            res = _stage_s3_vjp_fd(
                loaded,
                splits_by_attr,
                state["stages"].get("s1_calibration", {}),
                assets_cache,
                cfg,
                batch_size=args.batch_size,
            )
        elif stage == "s3_collateral":
            res = _stage_s3_collateral(
                loaded,
                splits_by_attr,
                state["stages"].get("s1_calibration", {}),
                state["stages"].get("s2_arms", {}),
                assets_cache,
                cfg,
                batch_size=args.batch_size,
                allow_synthetic_fallback=args.allow_synthetic_fallback,
                gsm8k_max_new_tokens=512,
            )
        else:
            raise ValueError(f"Unknown stage: {stage}")

        stage_sec = round(time.monotonic() - t_stage, 2)
        state["stages"][stage] = res
        state["completed_stages"].append(stage)
        state["stage_provenance"][stage] = {
            "gpu_name": active_gpu_name,
            "vram_gb": active_vram_gb,
            "weight_precision": loaded.weight_precision,
            "git_sha": active_git_sha,
            "wall_seconds": stage_sec,
            "completed_at": _utc_now(),
        }
        state["updated_at"] = _utc_now()
        state.setdefault("stage_timings_sec", {})[stage] = stage_sec
        state["complete"] = len(state["completed_stages"]) == len(STAGE_ORDER)
        state["stopped_early_time_budget"] = False

        _atomic_write_json(ckpt_path, state)
        _atomic_write_json(summary_path, state)
        print(f"[consolidated] <<< Finished {stage} in {stage_sec:.1f}s (checkpointed).", flush=True)
        _clear_cuda()

    wall_sec = round(time.monotonic() - t_start, 2)
    state["stopped_early_time_budget"] = stopped_early
    state["last_run_wall_seconds"] = wall_sec
    state["complete"] = len(state["completed_stages"]) == len(STAGE_ORDER)
    _atomic_write_json(ckpt_path, state)
    _atomic_write_json(summary_path, state)

    write_manifest(
        manifest_path,
        stage="model_consolidated",
        model_slug=args.model,
        config=cfg,
        artifact_paths=[ckpt_path, summary_path],
        wall_clock_seconds=wall_sec,
        extra={
            "completed_stages": state["completed_stages"],
            "complete": state["complete"],
            "stopped_early_time_budget": stopped_early,
        },
    )

    print(
        f"[consolidated] Run finished for {args.model}: "
        f"{len(state['completed_stages'])}/{len(STAGE_ORDER)} stages complete "
        f"(wall={wall_sec:.1f}s, stopped_early={stopped_early}).",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
