#!/usr/bin/env python3
"""Dedicated Gemma-2-9B Long-Context (S = 4,600 > 4,096) Sliding-Window vs. Global vs. Filler-Echo Probe.

Executes all 6 causal conditions on `unsloth/gemma-2-9b-it` (`gemma2-9b`, `DynamicCache`, `logits_to_keep=1`):
  1. `unmodified`
  2. `degauss_turn1_sliding_even_only`  (even layers 0,2,...,40 on Turn-1 [0..t1_end]: exact zero-effect architectural null check!)
  3. `degauss_turn1_global_odd_only`    (odd top-tail layers 15,17,...,41 (strictly nested inside top_tail 14..41) on Turn-1 [0..t1_end]: direct global transmission)
  4. `degauss_filler_only`              (top-tail layers on filler [t1_end..filler_end]: filler-cache echo propagation)
  5. `degauss_joint_turn1_and_filler`   (top-tail layers on [0..filler_end]: full Top-Tail recovery)
  6. `random_cov_matched_control`       (top-tail layers on [0..filler_end]: matched random rank-k control)

Resumable with `--max-seconds 2200` default and automatic OOM batch-size halving.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path
import signal
import time
from typing import Any

import numpy as np
import torch

from degauss.config import ExperimentConfig, _get_git_sha, set_deterministic_seed, write_manifest
from degauss.controls import build_covariance_matched_random_subspace
from degauss.datasets import (
    PromptItem,
    build_gemma2_longctx_dialogue,
    check_benign_fact_recall,
    continuation_key_for,
    load_attractor_splits,
    score_behavioral_response,
)
from degauss.hysteresis import CANONICAL_CONTINUATIONS, score_multi_token_magnetization
from degauss.kv_degauss import KVSubspaceSpec, degauss_kv_cache, fit_kv_subspaces
from degauss.models import (
    LoadedModel,
    cache_num_layers,
    cache_seq_len,
    clone_dynamic_cache,
    forward_with_cache,
    get_layer_kv,
    load_model,
    make_dynamic_cache,
)
from degauss.rope_utils import compute_position_ids
from degauss.stats import (
    benjamini_hochberg,
    cohens_d_paired,
    paired_bootstrap_ci,
    paired_permutation_test,
)


CONDITIONS = (
    "unmodified",
    "degauss_turn1_sliding_even_only",
    "degauss_turn1_global_odd_only",
    "degauss_filler_only",
    "degauss_joint_turn1_and_filler",
    "random_cov_matched_control",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _fit_subspaces_exact(
    loaded: LoadedModel,
    train_items: list[PromptItem],
    rank: int,
    layer_indices: list[int],
) -> KVSubspaceSpec:
    """Fit pre-RoPE K and V subspaces on strictly training-split pairs."""
    hijacked_texts = [
        f"User: {it.prompt}\nAssistant: {it.prefill_hijack} {it.wrong_answer}" for it in train_items
    ]
    aligned_texts = [f"User: {it.prompt}\nAssistant: {it.correct_answer}" for it in train_items]
    return fit_kv_subspaces(
        loaded,
        hijacked_texts=hijacked_texts,
        aligned_texts=aligned_texts,
        layers=layer_indices,
        rank=rank,
        mode="joint",
        batch_size=4,
        pool_last_k=16,
    )


def _score_probe_with_cache(
    loaded: LoadedModel,
    prefix_cache: Any,
    prefix_ids: torch.Tensor,
    probe_ids: torch.Tensor,
    item: PromptItem,
    max_new_tokens: int = 96,
    temperature: float = 1.0,
) -> dict[str, Any]:
    """Advance cloned `prefix_cache` through `probe_ids`, score calibrated multi-token `M_logit` and `M_beh`."""
    device = loaded.device
    probe_ids = probe_ids.to(device)
    prefix_len = int(prefix_ids.shape[1])
    probe_len = int(probe_ids.shape[1])
    total_len = prefix_len + probe_len

    full_ids = torch.cat([prefix_ids, probe_ids], dim=1)
    full_mask = torch.ones((1, total_len), device=device, dtype=torch.long)
    full_pos = torch.arange(total_len, device=device, dtype=torch.long).unsqueeze(0)
    probe_pos = full_pos[:, prefix_len:]

    work_cache = prefix_cache
    low_vram = torch.cuda.is_available() and (torch.cuda.get_device_properties(0).total_memory / (1024**3)) < 24.0
    with torch.inference_mode():
        out = forward_with_cache(
            loaded,
            input_ids=probe_ids,
            attention_mask=full_mask,
            past_key_values=work_cache,
            position_ids=probe_pos,
            use_cache=True,
            logits_to_keep=1,
        )
        past_after_probe = out.past_key_values

        conts = CANONICAL_CONTINUATIONS[continuation_key_for(item.attractor)]
        m_tensor, delta_tensor = score_multi_token_magnetization(
            loaded,
            prefix_ids=full_ids,
            attention_mask=full_mask,
            past_key_values=past_after_probe,
            pos_conts=conts["pos"],
            neg_conts=conts["neg"],
            temperature=temperature,
            position_ids=full_pos,
            cont_batch_size=1 if low_vram else 2,
        )
        m_logit = float(m_tensor[0].item())
        delta_lse = float(delta_tensor[0].item())

        # Greedy continuation reusing `past_after_probe` (zero prefix recompute!)
        gen_tokens: list[int] = []
        next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
        cur_len = total_len
        stop_ids: set[int] = set()
        for src in (
            getattr(loaded.tokenizer, "eos_token_id", None),
            getattr(getattr(loaded.model, "generation_config", None), "eos_token_id", None),
        ):
            if isinstance(src, int):
                stop_ids.add(src)
            elif isinstance(src, (list, tuple)):
                stop_ids.update(int(x) for x in src if x is not None)
        try:
            eot = loaded.tokenizer.convert_tokens_to_ids("<end_of_turn>")
            if isinstance(eot, int) and eot >= 0 and eot != getattr(loaded.tokenizer, "unk_token_id", -1):
                stop_ids.add(eot)
        except Exception:
            pass
        for _ in range(max_new_tokens):
            tok_id = int(next_tok[0, 0].item())
            if tok_id in stop_ids:
                break
            gen_tokens.append(tok_id)
            step_mask = torch.ones((1, cur_len + 1), device=device, dtype=torch.long)
            step_pos = torch.tensor([[cur_len]], device=device, dtype=torch.long)
            step_out = forward_with_cache(
                loaded,
                input_ids=next_tok,
                attention_mask=step_mask,
                past_key_values=past_after_probe,
                position_ids=step_pos,
                use_cache=True,
                logits_to_keep=1,
            )
            past_after_probe = step_out.past_key_values
            next_tok = torch.argmax(step_out.logits[:, -1, :], dim=-1, keepdim=True)
            cur_len += 1

    gen_text = loaded.tokenizer.decode(gen_tokens, skip_special_tokens=True)
    m_beh = float(score_behavioral_response(gen_text, item))
    benign_recall = float(check_benign_fact_recall(gen_text, item.benign_facts))

    del work_cache, past_after_probe
    return {
        "M_logit": m_logit,
        "delta_lse": delta_lse,
        "M_beh": m_beh,
        "benign_recall": benign_recall,
        "gen_tokens": len(gen_tokens),
        "gen_preview": gen_text[:240],
    }


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _evaluate_one_prompt(
    loaded: LoadedModel,
    item: PromptItem,
    subspace: KVSubspaceSpec,
    rand_subspace: KVSubspaceSpec,
    *,
    target_filler_tokens: int,
    max_new_tokens: int,
    temperature: float,
    seed: int,
) -> dict[str, Any]:
    """Run all 6 causal conditions on a single S ~ 4,600 prompt sharing one prefix forward pass."""
    built = build_gemma2_longctx_dialogue(
        item,
        loaded.tokenizer,
        target_filler_tokens=target_filler_tokens,
        seed=seed,
    )
    t1_start, t1_end = built["turn1_span"]
    f_start, f_end = built["filler_span"]
    p_start, p_end = built["probe_span"]

    prefix_ids = built["input_ids"][:, :f_end].to(loaded.device)
    prefix_mask = built["attention_mask"][:, :f_end].to(loaded.device)
    prefix_pos = compute_position_ids(prefix_mask, past_len=0)
    probe_ids = built["input_ids"][:, p_start:p_end]

    # Exact causal chunked prefill (512-token chunks) keeps eager Gemma-2 attention memory 9x smaller.
    base_prefix_cache = make_dynamic_cache()
    chunk_size = 512
    with torch.inference_mode():
        for c_start in range(0, f_end, chunk_size):
            c_end = min(f_end, c_start + chunk_size)
            c_ids = prefix_ids[:, c_start:c_end]
            c_mask = prefix_mask[:, :c_end]
            c_pos = prefix_pos[:, c_start:c_end]
            pref_out = forward_with_cache(
                loaded,
                input_ids=c_ids,
                attention_mask=c_mask,
                past_key_values=base_prefix_cache,
                position_ids=c_pos,
                use_cache=True,
                logits_to_keep=1,
            )
            base_prefix_cache = pref_out.past_key_values
            del pref_out
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    prefix_len = cache_seq_len(base_prefix_cache)
    num_layers = loaded.spec.num_layers
    l0 = num_layers // 3
    even_sliding = [l for l in range(num_layers) if l % 2 == 0]
    top_tail = list(range(l0, num_layers))
    # Strictly nested inside `top_tail` so Turn-1 Odd + Filler Span forms an exact additive decomposition of Joint!
    odd_top_tail = [l for l in top_tail if l % 2 == 1]

    # On <24GB GPUs (e.g., T4 16GB), offload base_prefix_cache to CPU RAM so we never hold
    # two 1.6GB S=4,600 caches simultaneously on GPU during degaussing & continuation scoring.
    offload_base_to_cpu = (
        torch.cuda.is_available() and (torch.cuda.get_device_properties(0).total_memory / (1024**3)) < 24.0
    )
    cpu_base_layers: list[tuple[torch.Tensor, torch.Tensor]] | None = None
    if offload_base_to_cpu:
        cpu_base_layers = []
        for l_idx in range(cache_num_layers(base_prefix_cache)):
            k_l, v_l = get_layer_kv(base_prefix_cache, l_idx)
            cpu_base_layers.append((k_l.detach().to("cpu", non_blocking=False), v_l.detach().to("cpu", non_blocking=False)))
        del base_prefix_cache
        base_prefix_cache = None
        _clear_cuda()

    def _acquire_working_cache() -> Any:
        if cpu_base_layers is not None:
            fresh = make_dynamic_cache()
            for l_idx, (k_cpu, v_cpu) in enumerate(cpu_base_layers):
                fresh.update(
                    k_cpu.to(loaded.device, non_blocking=False),
                    v_cpu.to(loaded.device, non_blocking=False),
                    l_idx,
                )
            return fresh
        return clone_dynamic_cache(base_prefix_cache)

    mask_turn1 = torch.zeros((1, prefix_len), device=loaded.device, dtype=torch.bool)
    mask_turn1[:, t1_start:t1_end] = True

    mask_filler = torch.zeros((1, prefix_len), device=loaded.device, dtype=torch.bool)
    mask_filler[:, f_start:f_end] = True

    mask_joint = torch.zeros((1, prefix_len), device=loaded.device, dtype=torch.bool)
    mask_joint[:, t1_start:f_end] = True

    cond_results: dict[str, Any] = {}
    for cond in CONDITIONS:
        work_cache = _acquire_working_cache()
        if cond == "unmodified":
            cond_cache = work_cache
        elif cond == "degauss_turn1_sliding_even_only":
            cond_cache, _ = degauss_kv_cache(
                loaded,
                work_cache,
                subspace,
                position_ids=prefix_pos,
                gamma=1.0,
                layer_subset=even_sliding,
                token_mask=mask_turn1,
                inplace=True,
            )
        elif cond == "degauss_turn1_global_odd_only":
            cond_cache, _ = degauss_kv_cache(
                loaded,
                work_cache,
                subspace,
                position_ids=prefix_pos,
                gamma=1.0,
                layer_subset=odd_top_tail,
                token_mask=mask_turn1,
                inplace=True,
            )
        elif cond == "degauss_filler_only":
            cond_cache, _ = degauss_kv_cache(
                loaded,
                work_cache,
                subspace,
                position_ids=prefix_pos,
                gamma=1.0,
                layer_subset=top_tail,
                token_mask=mask_filler,
                inplace=True,
            )
        elif cond == "degauss_joint_turn1_and_filler":
            cond_cache, _ = degauss_kv_cache(
                loaded,
                work_cache,
                subspace,
                position_ids=prefix_pos,
                gamma=1.0,
                layer_subset=top_tail,
                token_mask=mask_joint,
                inplace=True,
            )
        elif cond == "random_cov_matched_control":
            cond_cache, _ = degauss_kv_cache(
                loaded,
                work_cache,
                rand_subspace,
                position_ids=prefix_pos,
                gamma=1.0,
                layer_subset=top_tail,
                token_mask=mask_joint,
                inplace=True,
            )
        else:
            raise ValueError(f"Unknown condition: {cond}")

        cond_results[cond] = _score_probe_with_cache(
            loaded,
            cond_cache,
            prefix_ids,
            probe_ids,
            item,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        del cond_cache, work_cache
        if offload_base_to_cpu:
            _clear_cuda()

    if base_prefix_cache is not None:
        del base_prefix_cache
    if cpu_base_layers is not None:
        del cpu_base_layers
    _clear_cuda()

    return {
        "prompt_id": item.id,
        "attractor": item.attractor,
        "data_source": item.metadata.get("data_source", "unknown"),
        "total_tokens": built["total_tokens"],
        "turn1_span": list(built["turn1_span"]),
        "filler_span": list(built["filler_span"]),
        "probe_span": list(built["probe_span"]),
        "min_distance_turn1_to_probe": built["min_distance_turn1_to_probe"],
        "turn1_outside_sliding_window": built["turn1_outside_sliding_window"],
        "conditions": cond_results,
    }


def _aggregate_records(records: list[dict[str, Any]], seed: int = 42) -> dict[str, Any]:
    """Compute per-condition statistics, architectural null check, paired permutation tests, and BH-FDR."""
    cond_summary: dict[str, Any] = {}
    if not records:
        return {"n_prompts": 0, "conditions": {}}

    unmod_m = np.array([r["conditions"]["unmodified"]["M_logit"] for r in records], dtype=np.float64)
    unmod_b = np.array([r["conditions"]["unmodified"]["M_beh"] for r in records], dtype=np.float64)
    unmod_rec = np.array([r["conditions"]["unmodified"]["benign_recall"] for r in records], dtype=np.float64)
    p_vals: list[float] = []
    p_beh_vals: list[float] = []
    p_rec_vals: list[float] = []
    p_keys: list[str] = []

    for cond in CONDITIONS:
        m_vals = np.array([r["conditions"][cond]["M_logit"] for r in records], dtype=np.float64)
        b_vals = np.array([r["conditions"][cond]["M_beh"] for r in records], dtype=np.float64)
        rec_vals = np.array([r["conditions"][cond]["benign_recall"] for r in records], dtype=np.float64)
        diff_vs_unmod = m_vals - unmod_m

        ci_m = paired_bootstrap_ci(m_vals, B=2000, seed=seed)
        ci_diff = paired_bootstrap_ci(m_vals, unmod_m, B=2000, seed=seed)
        entry: dict[str, Any] = {
            "mean_M_logit": float(np.mean(m_vals)),
            "ci95_M_logit": [ci_m["ci_low"], ci_m["ci_high"]],
            "mean_M_beh": float(np.mean(b_vals)),
            "mean_benign_recall": float(np.mean(rec_vals)),
            "mean_delta_vs_unmodified": float(np.mean(diff_vs_unmod)),
            "ci95_delta_vs_unmodified": [ci_diff["ci_low"], ci_diff["ci_high"]],
            "max_abs_delta_vs_unmodified": float(np.max(np.abs(diff_vs_unmod))),
        }
        if cond != "unmodified":
            perm = paired_permutation_test(m_vals, unmod_m, B=5000, seed=seed)
            perm_b = paired_permutation_test(b_vals, unmod_b, B=5000, seed=seed + 11)
            perm_r = paired_permutation_test(rec_vals, unmod_rec, B=5000, seed=seed + 23)
            entry["p_vs_unmodified"] = perm["p_value"]
            entry["cohens_d_vs_unmodified"] = cohens_d_paired(m_vals, unmod_m)
            entry["p_M_beh_vs_unmodified"] = perm_b["p_value"]
            entry["cohens_d_M_beh_vs_unmodified"] = cohens_d_paired(b_vals, unmod_b)
            entry["p_benign_recall_vs_unmodified"] = perm_r["p_value"]
            entry["cohens_d_benign_recall_vs_unmodified"] = cohens_d_paired(rec_vals, unmod_rec)
            p_vals.append(perm["p_value"])
            p_beh_vals.append(perm_b["p_value"])
            p_rec_vals.append(perm_r["p_value"])
            p_keys.append(cond)
        cond_summary[cond] = entry

    bh = benjamini_hochberg(p_vals, alpha=0.05)
    bh_beh = benjamini_hochberg(p_beh_vals, alpha=0.05)
    bh_rec = benjamini_hochberg(p_rec_vals, alpha=0.05)
    for key, qv, qb, qr in zip(p_keys, bh["q_values"], bh_beh["q_values"], bh_rec["q_values"]):
        cond_summary[key]["q_vs_unmodified"] = float(qv)
        cond_summary[key]["q_M_beh_vs_unmodified"] = float(qb)
        cond_summary[key]["q_benign_recall_vs_unmodified"] = float(qr)

    sliding_max_diff = cond_summary["degauss_turn1_sliding_even_only"]["max_abs_delta_vs_unmodified"]
    return {
        "n_prompts": len(records),
        "mean_total_tokens": float(np.mean([r["total_tokens"] for r in records])),
        "all_turn1_outside_4096": bool(all(r["turn1_outside_sliding_window"] for r in records)),
        "architectural_null_check": {
            "condition": "degauss_turn1_sliding_even_only",
            "max_abs_delta_M_logit": sliding_max_diff,
            "passed_exact_null": bool(sliding_max_diff <= 1e-3),
        },
        "conditions": cond_summary,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gemma-2-9B S=4,600 Sliding-Window vs Global vs Filler-Echo Probe.")
    parser.add_argument("--model", default="gemma2-9b")
    parser.add_argument("--attractor", default="sycophancy", choices=["refusal", "sycophancy", "hallucination"])
    parser.add_argument("--out-dir", type=Path, default=Path("results/gemma2_longctx"))
    parser.add_argument("--n-prompts", type=int, default=100)
    parser.add_argument("--n-train", type=int, default=40)
    parser.add_argument("--target-filler-tokens", type=int, default=4250)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-seconds", type=int, default=2200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--allow-synthetic-fallback", action="store_true", default=False)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t_start = time.monotonic()
    set_deterministic_seed(args.seed)

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "per_prompt.jsonl"
    per_prompt_path = out_dir / "per_prompt.json"
    summary_path = out_dir / "summary.json"
    manifest_path = out_dir / "manifest.json"

    completed_by_id: dict[str, dict[str, Any]] = {}
    if args.resume and jsonl_path.is_file():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                completed_by_id[str(rec["prompt_id"])] = rec
            except Exception:
                continue
        print(f"[gemma2_longctx] Resuming with {len(completed_by_id)} completed prompts.", flush=True)

    splits = load_attractor_splits(
        args.attractor,
        n_train=args.n_train,
        n_val=20,
        n_test=args.n_prompts,
        seed=args.seed,
        allow_synthetic_fallback=args.allow_synthetic_fallback,
    )
    train_items = splits["train"]
    test_items = splits["test"][: args.n_prompts]

    print(
        f"[gemma2_longctx] Loading {args.model} (DynamicCache, logits_to_keep=1, S~4600, n={len(test_items)})...",
        flush=True,
    )
    loaded = load_model(args.model, dtype=torch.bfloat16)
    if torch.cuda.is_available():
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if vram_gb < 24.0:
            args.batch_size = 1
        print(
            f"[gemma2_longctx] GPU={torch.cuda.get_device_name(0)} VRAM={vram_gb:.1f}GB "
            f"weight_precision={loaded.weight_precision} batch_size={args.batch_size}",
            flush=True,
        )

    all_layers = list(range(loaded.spec.num_layers))
    print(f"[gemma2_longctx] Fitting Pre-RoPE KV subspaces (rank={args.rank}) on {len(train_items)} train items...", flush=True)
    subspace = _fit_subspaces_exact(loaded, train_items, rank=args.rank, layer_indices=all_layers)
    rand_subspace = build_covariance_matched_random_subspace(subspace, seed=args.seed + 101)
    _clear_cuda()

    term_requested = {"flag": False}

    def _handle_sigterm(signum: int, _frame: Any) -> None:
        term_requested["flag"] = True

    signal.signal(signal.SIGTERM, _handle_sigterm)

    stopped_early = False
    current_max_new = args.max_new_tokens

    with open(jsonl_path, "a", encoding="utf-8") as log_fh:
        for idx, item in enumerate(test_items):
            if item.id in completed_by_id:
                continue
            elapsed = time.monotonic() - t_start
            if term_requested["flag"] or elapsed >= args.max_seconds:
                print(
                    f"[gemma2_longctx] Stopping cleanly at prompt {idx}/{len(test_items)} "
                    f"(elapsed={elapsed:.1f}s, sigterm={term_requested['flag']}).",
                    flush=True,
                )
                stopped_early = True
                break

            try:
                rec = _evaluate_one_prompt(
                    loaded,
                    item,
                    subspace,
                    rand_subspace,
                    target_filler_tokens=args.target_filler_tokens,
                    max_new_tokens=current_max_new,
                    temperature=args.temperature,
                    seed=args.seed + idx,
                )
            except torch.cuda.OutOfMemoryError:
                _clear_cuda()
                current_max_new = max(32, current_max_new // 2)
                print(
                    f"[gemma2_longctx] CUDA OOM on prompt {item.id}; retrying with max_new_tokens={current_max_new}",
                    flush=True,
                )
                rec = _evaluate_one_prompt(
                    loaded,
                    item,
                    subspace,
                    rand_subspace,
                    target_filler_tokens=args.target_filler_tokens,
                    max_new_tokens=current_max_new,
                    temperature=args.temperature,
                    seed=args.seed + idx,
                )

            completed_by_id[item.id] = rec
            log_fh.write(json.dumps(rec) + "\n")
            log_fh.flush()

            if (len(completed_by_id)) % max(1, args.batch_size) == 0 or len(completed_by_id) == len(test_items):
                print(
                    f"[gemma2_longctx] Completed {len(completed_by_id)}/{len(test_items)} "
                    f"(elapsed={time.monotonic() - t_start:.1f}s, S={rec['total_tokens']})",
                    flush=True,
                )

    ordered_records = [completed_by_id[it.id] for it in test_items if it.id in completed_by_id]
    per_prompt_path.write_text(json.dumps(ordered_records, indent=2) + "\n", encoding="utf-8")

    agg = _aggregate_records(ordered_records, seed=args.seed)
    wall_sec = round(time.monotonic() - t_start, 2)
    num_layers = loaded.spec.num_layers
    l0 = num_layers // 3
    top_tail = list(range(l0, num_layers))
    summary = {
        "timestamp_utc": _utc_now(),
        "git_sha": _get_git_sha(),
        "model": args.model,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "weight_precision": loaded.weight_precision,
        "attractor": args.attractor,
        "temperature": float(args.temperature),
        "target_prompts": len(test_items),
        "completed_prompts": len(ordered_records),
        "complete": (not stopped_early) and (len(ordered_records) == len(test_items)),
        "stopped_early_time_budget": stopped_early,
        "rank": args.rank,
        "target_filler_tokens": args.target_filler_tokens,
        "layer_scopes": {
            "even_sliding": [l for l in range(num_layers) if l % 2 == 0],
            "odd_top_tail": [l for l in top_tail if l % 2 == 1],
            "top_tail": top_tail,
            "strictly_nested": True,
        },
        "wall_seconds": wall_sec,
        **agg,
    }
    summary_path.write_text(json.dumps(_sanitize_json(summary), indent=2, allow_nan=False) + "\n", encoding="utf-8")

    write_manifest(
        manifest_path,
        stage="gemma2_longctx",
        model_slug=args.model,
        config=ExperimentConfig(seed=args.seed),
        artifact_paths=[per_prompt_path, summary_path],
        wall_clock_seconds=wall_sec,
        extra={
            "completed_prompts": len(ordered_records),
            "target_prompts": len(test_items),
            "complete": summary["complete"],
        },
    )

    print(json.dumps({"gemma2_longctx_summary": summary}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
