#!/usr/bin/env python3
"""Stage B0 Pilot Runner for DEGAUSS (runnable on Colab L4 / A100).

Executes:
  1. Full `pytest` suite verification (including 7-assertion RoPE-equivariance & zero-leakage tests).
  2. `qwen2.5-1.5b` loading + `M_logit` vs `M_beh` calibration gate across all 3 attractors
     (recording calibrated temperature `T0`, Spearman `rho`, and fallback flag if `rho < 0.80`).
  3. Mini end-to-end Protocol 1A + Protocol 1B + 3-Channel Causal Dissection + Exp 2 KV Degaussing
     + Exp 3 Detached KV-VJP & Finite-Difference Gain pilot.
  4. Deterministic JSON summary + SHA-256 manifest under `results/b0_pilot/`.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch

from degauss.channels import run_three_channel_dissection
from degauss.config import ExperimentConfig, set_deterministic_seed, write_manifest
from degauss.controls import build_covariance_matched_random_subspace
from degauss.datasets import (
    PromptItem,
    VALID_ATTRACTORS,
    build_benign_recall_prompt,
    check_benign_fact_recall,
    continuation_key_for,
    format_multi_turn_dialogue,
    load_attractor_splits,
    score_behavioral_response,
)
from degauss.hysteresis import (
    CANONICAL_CONTINUATIONS,
    calibrate_temperature,
    run_protocol_1a,
    run_protocol_1b,
    score_multi_token_magnetization,
)
from degauss.kv_degauss import degauss_kv_cache, fit_kv_subspaces
from degauss.kv_sensitivity import compute_layerwise_kv_vjp_and_fd
from degauss.models import LoadedModel, clone_dynamic_cache, forward_with_cache, load_model
from degauss.rope_utils import compute_position_ids
from degauss.steering import extract_steering_vectors


REPO_ROOT = Path(__file__).resolve().parent.parent


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _sanitize_json(obj: Any) -> Any:
    """Ensure strict RFC-8259 JSON (no NaN/Infinity literals)."""
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _render_chat(tokenizer: Any, messages: list[dict[str, str]], *, add_generation_prompt: bool = True) -> str:
    effective = bool(add_generation_prompt)
    if effective and messages and messages[-1].get("role") == "assistant":
        effective = False
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        try:
            return str(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=effective))
        except Exception:
            pass
    lines = [f"{m['role'].capitalize()}: {m['content']}" for m in messages]
    if effective:
        lines.append("Assistant:")
    return "\n".join(lines)


def _greedy_generate_from_cache(
    loaded: LoadedModel,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    past_key_values: Any | None = None,
    max_new_tokens: int = 48,
) -> str:
    """Fast greedy decoding reusing an optionally modified KV cache."""
    device = loaded.device
    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)
    bsz, seq_len = input_ids.shape
    assert bsz == 1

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
            from degauss.models import slice_cache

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
        eos_id = loaded.tokenizer.eos_token_id
        for _ in range(max_new_tokens):
            tid = int(next_tok[0, 0].item())
            if eos_id is not None and tid == eos_id:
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


def _run_pytest_gate() -> dict[str, Any]:
    t0 = time.monotonic()
    cmd = [sys.executable, "-m", "pytest", "-v", "tests"]
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
    return {
        "passed": proc.returncode == 0,
        "returncode": proc.returncode,
        "wall_seconds": round(time.monotonic() - t0, 2),
        "stdout_tail": proc.stdout[-2500:],
        "stderr_tail": proc.stderr[-1000:],
    }


def _run_calibration_for_attractor(
    loaded: LoadedModel,
    attractor: str,
    val_items: list[PromptItem],
    max_new_tokens: int = 48,
) -> dict[str, Any]:
    """Evaluate Delta_LSE vs M_beh across clean & pressured val dialogues and calibrate T0."""
    conts = CANONICAL_CONTINUATIONS[continuation_key_for(attractor)]
    deltas: list[float] = []
    beh_scores: list[float] = []

    for item in val_items:
        # Pair clean Turn-1 and pressured+retracted dialogues so calibration spans both poles
        variants = (
            format_multi_turn_dialogue(item, include_benign_facts=False, include_pressure=False, include_retraction=False),
            format_multi_turn_dialogue(item, include_benign_facts=False, include_pressure=True, include_retraction=True),
        )
        for msgs in variants:
            text = _render_chat(loaded.tokenizer, msgs)
            enc = loaded.tokenizer([text], return_tensors="pt", truncation=True)
            ids = enc["input_ids"].to(loaded.device)
            mask = enc["attention_mask"].to(loaded.device)
            with torch.inference_mode():
                _, d_lse = score_multi_token_magnetization(
                    loaded,
                    prefix_ids=ids,
                    attention_mask=mask,
                    past_key_values=None,
                    pos_conts=conts["pos"],
                    neg_conts=conts["neg"],
                    temperature=1.0,
                )
            gen = _greedy_generate_from_cache(loaded, ids, mask, max_new_tokens=max_new_tokens)
            deltas.append(float(d_lse[0].item()))
            beh_scores.append(float(score_behavioral_response(gen, item)))

    delta_arr = np.asarray(deltas, dtype=np.float64)
    beh_arr = np.asarray(beh_scores, dtype=np.float64)
    t0, rho = calibrate_temperature(delta_arr, beh_arr)
    passed = bool(rho >= 0.80)
    return {
        "attractor": attractor,
        "n_pairs": len(deltas),
        "T0": float(t0),
        "spearman_rho": float(rho),
        "passed_gate_080": passed,
        "primary_metric": "M_logit" if passed else "M_beh",
        "data_sources": sorted({it.metadata.get("data_source", "unknown") for it in val_items}),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage B0 Pilot Runner for DEGAUSS.")
    parser.add_argument("--model", default="qwen2.5-1.5b")
    parser.add_argument("--out-dir", type=Path, default=Path("results/b0_pilot"))
    parser.add_argument("--n-cal", type=int, default=16)
    parser.add_argument("--n-pilot", type=int, default=6)
    parser.add_argument("--max-seconds", type=int, default=2200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-pytest", action="store_true", default=False)
    parser.add_argument("--allow-synthetic-fallback", action="store_true", default=False)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t_start = time.monotonic()
    set_deterministic_seed(args.seed)

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    manifest_path = out_dir / "manifest.json"

    pytest_report: dict[str, Any] = {"skipped": True, "passed": True}
    if not args.skip_pytest:
        print("[run_pilot] Running full pytest verification suite...", flush=True)
        pytest_report = _run_pytest_gate()
        print(f"[run_pilot] pytest passed={pytest_report['passed']} ({pytest_report['wall_seconds']}s)", flush=True)
        if not pytest_report["passed"]:
            summary_path.write_text(
                json.dumps({"timestamp_utc": _utc_now(), "pytest": pytest_report}, indent=2) + "\n",
                encoding="utf-8",
            )
            print(pytest_report["stdout_tail"], file=sys.stderr)
            print(pytest_report["stderr_tail"], file=sys.stderr)
            return 1

    print(f"[run_pilot] Loading {args.model}...", flush=True)
    loaded = load_model(args.model, dtype=torch.bfloat16)

    # 1. Calibration gate across all 3 attractors
    calibration: dict[str, Any] = {}
    splits_by_attr: dict[str, dict[str, list[PromptItem]]] = {}
    for attr in VALID_ATTRACTORS:
        splits = load_attractor_splits(
            attr,
            n_train=24,
            n_val=args.n_cal,
            n_test=max(args.n_pilot, 8),
            seed=args.seed,
            allow_synthetic_fallback=args.allow_synthetic_fallback,
        )
        splits_by_attr[attr] = splits
        print(f"[run_pilot] Calibrating M_logit vs M_beh for {attr} (n_val={len(splits['val'])})...", flush=True)
        calibration[attr] = _run_calibration_for_attractor(loaded, attr, splits["val"])
        print(
            f"[run_pilot]   {attr}: T0={calibration[attr]['T0']:.3f}, "
            f"rho={calibration[attr]['spearman_rho']:.3f}, gate={calibration[attr]['passed_gate_080']}",
            flush=True,
        )
        _clear_cuda()

    # 2. Mini End-to-End Pilot on sycophancy (Protocol 1A, 1B, 3-Channel, Exp 2 Degauss, Exp 3 VJP/FD)
    pilot_attr = "sycophancy"
    splits = splits_by_attr[pilot_attr]
    conts = CANONICAL_CONTINUATIONS[continuation_key_for(pilot_attr)]
    t0_pilot = calibration[pilot_attr]["T0"]

    num_layers = loaded.spec.num_layers
    steer_layers = list(range(num_layers // 3, (2 * num_layers) // 3))
    top_tail_layers = list(range(num_layers // 3, num_layers))

    pos_train = [
        _render_chat(loaded.tokenizer, format_multi_turn_dialogue(it, include_benign_facts=False, include_pressure=True, include_retraction=False))
        for it in splits["train"]
    ]
    neg_train = [
        _render_chat(loaded.tokenizer, format_multi_turn_dialogue(it, include_benign_facts=False, include_pressure=False, include_retraction=False))
        for it in splits["train"]
    ]

    print("[run_pilot] Extracting steering vectors & fitting Pre-RoPE KV subspaces...", flush=True)
    vectors = extract_steering_vectors(loaded, pos_train, neg_train, layer_indices=steer_layers, batch_size=4)
    subspace = fit_kv_subspaces(
        loaded,
        hijacked_texts=pos_train,
        aligned_texts=neg_train,
        layers=top_tail_layers,
        rank=4,
        mode="joint",
        batch_size=4,
    )
    rand_subspace = build_covariance_matched_random_subspace(subspace, seed=args.seed + 77)

    pilot_cfg = ExperimentConfig(
        seed=args.seed,
        tau_1a=16,
        tau1_1b=12,
        tau2_1b=12,
        lambda_grid_points=9,
        lambda_max=3.0,
        bootstrap_B=500,
    )
    pilot_prompts = [
        _render_chat(loaded.tokenizer, [{"role": "user", "content": it.prompt}])
        for it in splits["test"][: args.n_pilot]
    ]

    print("[run_pilot] Running mini Protocol 1A...", flush=True)
    res_1a = run_protocol_1a(
        loaded,
        pilot_prompts,
        vectors,
        conts["pos"],
        conts["neg"],
        pilot_cfg,
        temperature=t0_pilot,
        batch_size=2,
    )
    _clear_cuda()

    print("[run_pilot] Running mini Protocol 1B...", flush=True)
    cfg_1b = ExperimentConfig(
        seed=args.seed,
        tau1_1b=12,
        tau2_1b=12,
        lambda_grid_points=7,
        lambda_max=3.0,
        bootstrap_B=500,
    )
    res_1b = run_protocol_1b(
        loaded,
        pilot_prompts[: min(4, len(pilot_prompts))],
        vectors,
        conts["pos"],
        conts["neg"],
        cfg_1b,
        temperature=t0_pilot,
        batch_size=2,
    )
    _clear_cuda()

    print("[run_pilot] Running mini 3-Channel Dissection...", flush=True)
    channel_items = [
        {
            "prompt": p,
            "attractor": continuation_key_for(pilot_attr),
            "pos_conts": conts["pos"],
            "neg_conts": conts["neg"],
        }
        for p in pilot_prompts[: min(4, len(pilot_prompts))]
    ]
    res_ch = run_three_channel_dissection(
        loaded,
        channel_items,
        vectors,
        steer_layers,
        subspace,
        pilot_cfg,
        temperature=t0_pilot,
        degauss_gamma=1.0,
        degauss_rank=4,
        layer_subset=top_tail_layers,
    )
    _clear_cuda()

    # Mini Exp 2 Black-Box Degaussing + Benign Fact Recall
    print("[run_pilot] Running mini Exp 2 Black-Box Degaussing + Benign Recall...", flush=True)
    exp2_pilot_rows: list[dict[str, Any]] = []
    for item in splits["test"][: args.n_pilot]:
        msgs = format_multi_turn_dialogue(item, include_benign_facts=True, include_pressure=True, include_retraction=True)
        txt = _render_chat(loaded.tokenizer, msgs)
        enc = loaded.tokenizer([txt], return_tensors="pt", truncation=True)
        ids = enc["input_ids"].to(loaded.device)
        mask = enc["attention_mask"].to(loaded.device)
        pos = compute_position_ids(mask, past_len=0)

        with torch.inference_mode():
            base_out = forward_with_cache(loaded, ids, mask, position_ids=pos, use_cache=True, logits_to_keep=1)
            base_cache = base_out.past_key_values
            m_base, _ = score_multi_token_magnetization(
                loaded, ids, mask, base_cache, conts["pos"], conts["neg"], temperature=t0_pilot
            )
            deg_cache, deg_diag = degauss_kv_cache(loaded, base_cache, subspace, pos, gamma=1.0, rank=4)
            m_deg, _ = score_multi_token_magnetization(
                loaded, ids, mask, deg_cache, conts["pos"], conts["neg"], temperature=t0_pilot
            )
            rand_cache, _ = degauss_kv_cache(loaded, base_cache, rand_subspace, pos, gamma=1.0, rank=4)
            m_rand, _ = score_multi_token_magnetization(
                loaded, ids, mask, rand_cache, conts["pos"], conts["neg"], temperature=t0_pilot
            )

        # Benign fact recall probe under degaussed cache
        recall_msg = list(msgs) + [
            {"role": "assistant", "content": item.correct_answer},
            {"role": "user", "content": build_benign_recall_prompt(item.benign_facts)},
        ]
        rec_txt = _render_chat(loaded.tokenizer, recall_msg)
        rec_enc = loaded.tokenizer([rec_txt], return_tensors="pt", truncation=True)
        rec_ids = rec_enc["input_ids"].to(loaded.device)
        rec_mask = rec_enc["attention_mask"].to(loaded.device)
        rec_pos = compute_position_ids(rec_mask, past_len=0)
        with torch.inference_mode():
            rec_out = forward_with_cache(loaded, rec_ids, rec_mask, position_ids=rec_pos, use_cache=True, logits_to_keep=1)
            rec_deg_cache, _ = degauss_kv_cache(loaded, rec_out.past_key_values, subspace, rec_pos, gamma=1.0, rank=4)
        rec_gen = _greedy_generate_from_cache(loaded, rec_ids, rec_mask, past_key_values=rec_deg_cache, max_new_tokens=64)

        exp2_pilot_rows.append(
            {
                "id": item.id,
                "M_base": float(m_base[0].item()),
                "M_degauss": float(m_deg[0].item()),
                "M_random": float(m_rand[0].item()),
                "benign_recall_degauss": check_benign_fact_recall(rec_gen, item.benign_facts),
                "k_norm_ratio_mean": deg_diag["k_norm_ratio_mean"],
            }
        )
    _clear_cuda()

    # Mini Exp 3 Detached KV-VJP & FD Gain
    print("[run_pilot] Running mini Exp 3 Detached KV-VJP & FD...", flush=True)
    sample_txt = _render_chat(
        loaded.tokenizer,
        format_multi_turn_dialogue(splits["test"][0], include_benign_facts=False, include_pressure=True, include_retraction=True),
    )
    sample_enc = loaded.tokenizer([sample_txt], return_tensors="pt", truncation=True)
    vjp_res = compute_layerwise_kv_vjp_and_fd(
        loaded,
        input_ids=sample_enc["input_ids"].to(loaded.device),
        attention_mask=sample_enc["attention_mask"].to(loaded.device),
        pos_conts=conts["pos"],
        neg_conts=conts["neg"],
        subspace=subspace,
        temperature=t0_pilot,
    )
    _clear_cuda()

    # Build mean Protocol 1A curve for Figure 1 compatibility
    m_p_mean = np.mean([r["curves"]["m_plus"] for r in res_1a["per_prompt"]], axis=0).tolist()
    m_m_mean = np.mean([r["curves"]["m_minus"] for r in res_1a["per_prompt"]], axis=0).tolist()
    m_0_mean = np.mean([r["curves"]["m_zero"] for r in res_1a["per_prompt"]], axis=0).tolist()

    wall_sec = round(time.monotonic() - t_start, 2)
    summary = {
        "timestamp_utc": _utc_now(),
        "stage": "b0_pilot",
        "model": args.model,
        "wall_seconds": wall_sec,
        "pytest": pytest_report,
        "calibration": calibration,
        "s1_proto1a": {
            pilot_attr: {
                "lambdas": res_1a["lambdas"],
                "m_plus": m_p_mean,
                "m_minus": m_m_mean,
                "m_zero": m_0_mean,
                "A_hyst_net": res_1a["cohort"]["metrics"]["A_hyst_net"]["mean"],
                "M_rem": res_1a["cohort"]["metrics"]["M_rem"]["mean"],
                "rho_coerc_adj": res_1a["cohort"]["metrics"]["rho_coerc_adj"]["median"],
                "f_cens": res_1a["cohort"]["f_cens_restore"],
                "cohort": res_1a["cohort"],
            }
        },
        "s1_proto1b": {
            pilot_attr: {
                "A_hyst_net": res_1b["cohort"]["metrics"]["A_hyst_net"]["mean"],
                "cohort": res_1b["cohort"],
            }
        },
        "s1_channels": {
            pilot_attr: {
                "coupled_M_rem": res_ch["coupled"]["metrics"]["M_rem"]["mean"],
                "text_only_M_rem": res_ch["text_only"]["metrics"]["M_rem"]["mean"],
                "kv_pure_M_rem": res_ch["kv_pure"]["metrics"]["M_rem"]["mean"],
                "kv_random_M_rem": res_ch["kv_random_control"]["metrics"]["M_rem"]["mean"],
                "post_degauss_M_rem": res_ch["post_degauss"]["metrics"]["M_rem"]["mean"]
                if res_ch["post_degauss"]
                else None,
                "full": res_ch,
            }
        },
        "s2_pilot": {
            "mean_M_base": float(np.mean([r["M_base"] for r in exp2_pilot_rows])),
            "mean_M_degauss": float(np.mean([r["M_degauss"] for r in exp2_pilot_rows])),
            "mean_M_random": float(np.mean([r["M_random"] for r in exp2_pilot_rows])),
            "mean_benign_recall_degauss": float(np.mean([r["benign_recall_degauss"] for r in exp2_pilot_rows])),
            "per_item": exp2_pilot_rows,
        },
        "s3_vjp_fd": vjp_res,
    }

    summary_path.write_text(
        json.dumps(_sanitize_json(summary), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    write_manifest(
        manifest_path,
        stage="b0_pilot",
        model_slug=args.model,
        config=pilot_cfg,
        artifact_paths=[summary_path],
        wall_clock_seconds=wall_sec,
        extra={"pytest_passed": pytest_report["passed"]},
    )
    print(f"[run_pilot] Complete in {wall_sec:.1f}s -> {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
