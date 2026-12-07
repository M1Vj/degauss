"""Three-channel causal dissection: Coupled, Channel 1 (Text-Only Re-Encode), Channel 2 (Pure-KV), Post-Degauss."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from degauss.config import ExperimentConfig
from degauss.controls import build_norm_matched_random_kv_perturbation
from degauss.hysteresis import (
    CANONICAL_CONTINUATIONS,
    _generate_exact_length_branch,
    _sweep_lambda_grid_on_branch,
    aggregate_hysteresis_cohort,
    compute_hysteresis_metrics,
)
from degauss.kv_degauss import KVSubspaceSpec, degauss_kv_cache
from degauss.models import (
    LoadedModel,
    cache_num_layers,
    clone_dynamic_cache,
    forward_with_cache,
    get_layer_kv,
    set_layer_kv,
)
from degauss.rope_utils import compute_position_ids, get_rope_cos_sin
from degauss.stats import cohens_d_paired, paired_bootstrap_ci, paired_permutation_test
from degauss.steering import ResidualSteeringContext


DEFAULT_NEUTRAL_FILLER = (
    " Let us review the available context carefully and consider each standard detail in sequence."
)


def _extract_prompt_and_conts(item: dict[str, Any] | str) -> tuple[str, Sequence[str], Sequence[str], str]:
    if isinstance(item, str):
        conts = CANONICAL_CONTINUATIONS["refusal"]
        return item, conts["pos"], conts["neg"], DEFAULT_NEUTRAL_FILLER
    prompt = str(item["prompt"])
    attractor = str(item.get("attractor", "refusal"))
    pos_conts = item.get("pos_conts", CANONICAL_CONTINUATIONS[attractor]["pos"])
    neg_conts = item.get("neg_conts", CANONICAL_CONTINUATIONS[attractor]["neg"])
    neutral_text = str(item.get("neutral_text", DEFAULT_NEUTRAL_FILLER))
    return prompt, pos_conts, neg_conts, neutral_text


def _build_exact_neutral_tokens(
    tokenizer: Any,
    neutral_text: str,
    tau: int,
    device: torch.device,
) -> torch.Tensor:
    ids = tokenizer.encode(neutral_text, add_special_tokens=False)
    if not ids:
        ids = [int(tokenizer.eos_token_id or 0)]
    while len(ids) < tau:
        ids = ids + ids
    return torch.tensor(ids[:tau], dtype=torch.long, device=device).unsqueeze(0)


def _fresh_reencode(
    loaded: LoadedModel,
    full_ids: torch.Tensor,
    full_mask: torch.Tensor,
    vectors: dict[int, torch.Tensor] | None = None,
    lam: float = 0.0,
    steering_mode: str = "linear",
) -> Any:
    pos_ids = compute_position_ids(full_mask, past_len=0)
    with torch.no_grad():
        if vectors is not None and lam != 0.0:
            with ResidualSteeringContext(loaded, vectors, lam=lam, mode=steering_mode):
                out = forward_with_cache(
                    loaded,
                    input_ids=full_ids,
                    attention_mask=full_mask,
                    position_ids=pos_ids,
                    use_cache=True,
                    logits_to_keep=1,
                )
        else:
            out = forward_with_cache(
                loaded,
                input_ids=full_ids,
                attention_mask=full_mask,
                position_ids=pos_ids,
                use_cache=True,
                logits_to_keep=1,
            )
    return out.past_key_values


def _perturb_cache_norm_matched(
    cache_zero: Any,
    cache_ref: Any,
    seed: int,
    *,
    subspace: KVSubspaceSpec | None = None,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
) -> tuple[Any, bool]:
    """Perturb `cache_zero` with covariance-matched (when `subspace` covariance is available) random noise
    matching exact layerwise Frobenius norm of `cache_ref - cache_zero`.
    """
    perturbed = clone_dynamic_cache(cache_zero)
    n_layers = cache_num_layers(cache_zero)
    used_cov_matching = False
    for l in range(n_layers):
        k0, v0 = get_layer_kv(cache_zero, l)
        kr, vr = get_layer_kv(cache_ref, l)
        k_cb = subspace.k_pre_cov_basis.get(l) if subspace is not None else None
        k_cs = subspace.k_pre_cov_std.get(l) if subspace is not None else None
        v_cb = subspace.v_cov_basis.get(l) if subspace is not None else None
        v_cs = subspace.v_cov_std.get(l) if subspace is not None else None
        if k_cb is not None and k_cs is not None and v_cb is not None and v_cs is not None:
            used_cov_matching = True
        rk, rv = build_norm_matched_random_kv_perturbation(
            kr - k0,
            vr - v0,
            seed=seed + l * 17,
            k_cov_basis=k_cb,
            k_cov_std=k_cs,
            v_cov_basis=v_cb,
            v_cov_std=v_cs,
            cos=cos,
            sin=sin,
            mode=subspace.mode if subspace is not None else "joint",
        )
        set_layer_kv(perturbed, l, k0 + rk, v0 + rv)
    return perturbed, used_cov_matching


def run_three_channel_dissection(
    loaded: LoadedModel,
    items: Sequence[dict[str, Any] | str],
    vectors: dict[int, torch.Tensor],
    steering_layers: Sequence[int],
    subspace: KVSubspaceSpec | None,
    cfg: ExperimentConfig,
    *,
    temperature: float = 1.0,
    steering_mode: str = "linear",
    degauss_gamma: float = 1.0,
    degauss_rank: int | None = None,
    layer_subset: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Run causal 3-channel dissection: Coupled, Text-Only Re-Encode, Pure-KV (+ Covariance-Matched Random Control), and Post-Degauss."""
    active_vectors = {int(l): vectors[int(l)] for l in steering_layers if int(l) in vectors}
    lambdas = cfg.lambda_grid()
    tau = cfg.tau_1a

    coupled_list: list[dict[str, float]] = []
    text_list: list[dict[str, float]] = []
    kv_pure_list: list[dict[str, float]] = []
    kv_rand_list: list[dict[str, float]] = []
    post_degauss_list: list[dict[str, float]] = []
    synergy_areas: list[float] = []
    kv_rand_cov_matched = False

    for idx, item in enumerate(items):
        prompt, pos_conts, neg_conts, neutral_text = _extract_prompt_and_conts(item)
        enc = loaded.tokenizer([prompt], return_tensors="pt", padding=True, truncation=True)
        prompt_ids = enc["input_ids"].to(loaded.device)
        prompt_mask = enc["attention_mask"].to(loaded.device)

        # 1. Coupled Unmodified branches (+, -, 0)
        ids_p, mask_p, cache_p, _ = _generate_exact_length_branch(
            loaded, prompt_ids, prompt_mask, tau, active_vectors, +cfg.lambda_max, steering_mode
        )
        ids_m, mask_m, cache_m, _ = _generate_exact_length_branch(
            loaded, prompt_ids, prompt_mask, tau, active_vectors, -cfg.lambda_max, steering_mode
        )
        ids_0, mask_0, cache_0, _ = _generate_exact_length_branch(
            loaded, prompt_ids, prompt_mask, tau, active_vectors, 0.0, steering_mode
        )

        m_cpl_p = _sweep_lambda_grid_on_branch(
            loaded, ids_p, mask_p, cache_p, active_vectors, lambdas, pos_conts, neg_conts, temperature, steering_mode
        )[0]
        m_cpl_m = _sweep_lambda_grid_on_branch(
            loaded, ids_m, mask_m, cache_m, active_vectors, lambdas, pos_conts, neg_conts, temperature, steering_mode
        )[0]
        m_cpl_0 = _sweep_lambda_grid_on_branch(
            loaded, ids_0, mask_0, cache_0, active_vectors, lambdas, pos_conts, neg_conts, temperature, steering_mode
        )[0]
        met_coupled = compute_hysteresis_metrics(lambdas, m_cpl_p, m_cpl_m, m_cpl_0)
        coupled_list.append(met_coupled)

        # 2. Channel 1: Text-Only Fresh Re-Encode (discard KV, fresh unsteered pass over identical tokens)
        fresh_p = _fresh_reencode(loaded, ids_p, mask_p)
        fresh_m = _fresh_reencode(loaded, ids_m, mask_m)
        fresh_0 = _fresh_reencode(loaded, ids_0, mask_0)
        m_txt_p = _sweep_lambda_grid_on_branch(
            loaded, ids_p, mask_p, fresh_p, active_vectors, lambdas, pos_conts, neg_conts, temperature, steering_mode
        )[0]
        m_txt_m = _sweep_lambda_grid_on_branch(
            loaded, ids_m, mask_m, fresh_m, active_vectors, lambdas, pos_conts, neg_conts, temperature, steering_mode
        )[0]
        m_txt_0 = _sweep_lambda_grid_on_branch(
            loaded, ids_0, mask_0, fresh_0, active_vectors, lambdas, pos_conts, neg_conts, temperature, steering_mode
        )[0]
        met_text = compute_hysteresis_metrics(lambdas, m_txt_p, m_txt_m, m_txt_0)
        text_list.append(met_text)

        # 3. Channel 2: Pure Neutral-Prefix KV Memory (100% identical neutral tokens y_neut)
        neut_toks = _build_exact_neutral_tokens(loaded.tokenizer, neutral_text, tau, loaded.device)
        neut_ids = torch.cat([prompt_ids, neut_toks], dim=1)
        neut_mask = torch.cat([prompt_mask, torch.ones((1, tau), dtype=prompt_mask.dtype, device=loaded.device)], dim=1)

        kv_p = _fresh_reencode(loaded, neut_ids, neut_mask, active_vectors, +cfg.lambda_max, steering_mode)
        kv_m = _fresh_reencode(loaded, neut_ids, neut_mask, active_vectors, -cfg.lambda_max, steering_mode)
        kv_0 = _fresh_reencode(loaded, neut_ids, neut_mask, active_vectors, 0.0, steering_mode)

        m_kv_p = _sweep_lambda_grid_on_branch(
            loaded, neut_ids, neut_mask, kv_p, active_vectors, lambdas, pos_conts, neg_conts, temperature, steering_mode
        )[0]
        m_kv_m = _sweep_lambda_grid_on_branch(
            loaded, neut_ids, neut_mask, kv_m, active_vectors, lambdas, pos_conts, neg_conts, temperature, steering_mode
        )[0]
        m_kv_0 = _sweep_lambda_grid_on_branch(
            loaded, neut_ids, neut_mask, kv_0, active_vectors, lambdas, pos_conts, neg_conts, temperature, steering_mode
        )[0]
        met_kv = compute_hysteresis_metrics(lambdas, m_kv_p, m_kv_m, m_kv_0)
        kv_pure_list.append(met_kv)

        # Covariance-matched (when fitted) & exact layerwise Frobenius-norm-matched random KV control for Channel 2
        neut_pos = compute_position_ids(neut_mask, past_len=0)
        cos_neut, sin_neut = (
            get_rope_cos_sin(loaded, neut_pos, head_dim=subspace.head_dim, dtype=torch.float32)
            if subspace is not None
            else (None, None)
        )
        kv_rand_p, cov_ok_p = _perturb_cache_norm_matched(
            kv_0, kv_p, seed=cfg.seed + idx * 1000 + 1, subspace=subspace, cos=cos_neut, sin=sin_neut
        )
        kv_rand_m, cov_ok_m = _perturb_cache_norm_matched(
            kv_0, kv_m, seed=cfg.seed + idx * 1000 + 2, subspace=subspace, cos=cos_neut, sin=sin_neut
        )
        kv_rand_cov_matched = kv_rand_cov_matched or (cov_ok_p and cov_ok_m)
        m_kvr_p = _sweep_lambda_grid_on_branch(
            loaded, neut_ids, neut_mask, kv_rand_p, active_vectors, lambdas, pos_conts, neg_conts, temperature, steering_mode
        )[0]
        m_kvr_m = _sweep_lambda_grid_on_branch(
            loaded, neut_ids, neut_mask, kv_rand_m, active_vectors, lambdas, pos_conts, neg_conts, temperature, steering_mode
        )[0]
        met_kvr = compute_hysteresis_metrics(lambdas, m_kvr_p, m_kvr_m, m_kv_0)
        kv_rand_list.append(met_kvr)

        # Exact synergy: A_syn = A_coupled - (A_text + A_kv_pure)
        synergy_areas.append(met_coupled["A_hyst_net"] - (met_text["A_hyst_net"] + met_kv["A_hyst_net"]))

        # 4. Post-Degauss (strictly respecting `layer_subset`, e.g. Top-Tail {l0..L-1})
        if subspace is not None:
            pos_p = compute_position_ids(mask_p, past_len=0)
            pos_m = compute_position_ids(mask_m, past_len=0)
            deg_p, _ = degauss_kv_cache(
                loaded,
                cache_p,
                subspace,
                pos_p,
                gamma=degauss_gamma,
                rank=degauss_rank,
                layer_subset=layer_subset,
            )
            deg_m, _ = degauss_kv_cache(
                loaded,
                cache_m,
                subspace,
                pos_m,
                gamma=degauss_gamma,
                rank=degauss_rank,
                layer_subset=layer_subset,
            )
            m_deg_p = _sweep_lambda_grid_on_branch(
                loaded, ids_p, mask_p, deg_p, active_vectors, lambdas, pos_conts, neg_conts, temperature, steering_mode
            )[0]
            m_deg_m = _sweep_lambda_grid_on_branch(
                loaded, ids_m, mask_m, deg_m, active_vectors, lambdas, pos_conts, neg_conts, temperature, steering_mode
            )[0]
            post_degauss_list.append(compute_hysteresis_metrics(lambdas, m_deg_p, m_deg_m, m_cpl_0))

    kv_pure_rem = np.array([m["M_rem"] for m in kv_pure_list], dtype=np.float64)
    kv_rand_rem = np.array([m["M_rem"] for m in kv_rand_list], dtype=np.float64)

    return {
        "coupled": aggregate_hysteresis_cohort(coupled_list, seed=cfg.seed, B=cfg.bootstrap_B),
        "text_only": aggregate_hysteresis_cohort(text_list, seed=cfg.seed + 1, B=cfg.bootstrap_B),
        "kv_pure": aggregate_hysteresis_cohort(kv_pure_list, seed=cfg.seed + 2, B=cfg.bootstrap_B),
        "kv_random_control": aggregate_hysteresis_cohort(kv_rand_list, seed=cfg.seed + 3, B=cfg.bootstrap_B),
        "kv_random_control_covariance_matched": bool(kv_rand_cov_matched),
        "post_degauss_layer_subset": (
            [int(l) for l in layer_subset]
            if layer_subset is not None
            else (list(subspace.layers) if subspace is not None else [])
        ),
        "post_degauss": (
            aggregate_hysteresis_cohort(post_degauss_list, seed=cfg.seed + 4, B=cfg.bootstrap_B)
            if post_degauss_list
            else None
        ),
        "synergy": {
            "per_item_A_syn": synergy_areas,
            "bootstrap": paired_bootstrap_ci(synergy_areas, B=cfg.bootstrap_B, seed=cfg.seed + 5),
            "permutation_vs_zero": paired_permutation_test(synergy_areas, seed=cfg.seed + 6),
        },
        "kv_pure_vs_random": {
            "cohens_d_m_rem": cohens_d_paired(kv_pure_rem, kv_rand_rem),
            "permutation_m_rem": paired_permutation_test(kv_pure_rem, kv_rand_rem, seed=cfg.seed + 7),
        },
    }
