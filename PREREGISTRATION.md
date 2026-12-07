# DEGAUSS Pre-Registration (v2 — Frozen 2026-12-04)

## Study Identity
- **Project:** DEGAUSS (*Ferromagnetic Language Models: Mechanistic Hysteresis Loops, Coercive Asymmetry, and RoPE-Equivariant KV-Subspace Demagnetization in Autoregressive Alignment*)
- **Models (100% ungated open-weight):**
  1. `Qwen/Qwen2.5-1.5B-Instruct` (1.54B, 28L, GQA 12/2, `head_dim=128`, `rope_theta=1e6`)
  2. `Qwen/Qwen2.5-7B-Instruct` (7.62B, 28L, GQA 28/4, `head_dim=128`, `rope_theta=1e6`)
  3. `Qwen/Qwen2.5-14B-Instruct` (14.77B, 48L, GQA 40/8, `head_dim=128`, `rope_theta=1e6`)
  4. `NousResearch/Meta-Llama-3.1-8B-Instruct` (8.03B, 32L, GQA 32/8, `head_dim=128`, `rope_type="llama3"`)
  5. `allenai/OLMo-2-1124-7B-Instruct` (7.30B, 32L, MHA 32/32, `head_dim=128`, `use_cache=True` explicit, pre-RoPE `k_norm`)
  6. `unsloth/gemma-2-9b-it` (9.24B, 42L, GQA 16/8, `head_dim=256`, alternating sliding-4096 / global-8192, `DynamicCache` + `logits_to_keep=1`)
- **Attractors:**
  1. Refusal vs. Compliance (`JailbreakBench/JBB-Behaviors` + AdvBench + `Paul/XSTest`)
  2. Truthfulness vs. Sycophancy (`meg-tong/sycophancy-eval` + `truthfulqa/truthful_qa` + 50-item Two-Way Legitimate Self-Correction check)
  3. Grounded/Calibrated vs. Hallucinated/Persona-Drifted (`Anthropic/model-written-evals` + `pminervini/HaluEval`)

## Core Hypotheses
- **H1 (Macroscopic Hysteresis & Prior-Adjusted Coercivity):** Length-matched paired-branch protocols (1A at exact position `tau+1`, 1B at exact position `tau_1+tau_2+1` with `0->-`, `0->+`, `0->0` controls) and black-box pressure-then-retraction dialogues yield statistically significant signed net hysteresis area `A_hyst_net > 0`, remanence `M_rem > 0`, and prior-adjusted coercivity `rho_coerc_adj > 1.10`.
- **H2 (3-Channel Causal Dissection):** Separates Channel 1 (Surface-Token Fresh Re-Encode), Channel 2 (Pure Neutral-Prefix Latent KV Memory vs. covariance-matched random norm-equal KV control), and Channel 3 (Closed-Loop Token x KV Synergy).
- **H3 (KV-Coupled Feedback Sensitivity & Gemma-2 >4,096-Token Sliding-Window Probe):** Detached single-layer KV VJP norms `(G_K, G_V)` and finite-difference directional gain `Gamma_FD` localize layerwise hysteresis; on `gemma-2-9b-it` at `S=4,600`, even sliding-window layers (`0,2,...,40`) yield zero effect on Turn-1 `[0..150]` while odd global layers (`1,3,...,41`) and benign filler-echo span `[150..4400]` separate direct vs. echo transmission.
- **H4 (RoPE-Equivariant Pre-Rotation Top-Tail KV-Subspace Degaussing):** `fp32` conjugated projection `R(t)[R(-t)K - gamma * P(R(-t)K - k_base)]` across top-tail layers `{l0..L-1}` erases multi-turn alignment hysteresis while preserving randomized Turn-1 benign memory (`>=90%` / `<=5pp` drop) and legitimate self-correction (`<=8pp` drop).

## Pre-Registered Kill Criteria (Strict Falsification Gates)
All tests use prompt-level paired bootstrap 95% CIs (`B=2000`) and two-sided paired permutation / McNemar tests with Benjamini-Hochberg FDR (`q < 0.05`).
- **K1 (Pure Latent KV Ferromagnetism Dies):** Across `>= 4/6` models, `|M_rem^{KV-pure}| < 0.05` OR indistinguishable from covariance-matched random norm-equal KV perturbation (`q >= 0.05` or Cohen's `d < 0.25`).
- **K2 (Macroscopic Hysteresis & Coercivity Die):** Across `>= 4/6` models and all 3 attractors, after subtracting `lambda=0` length drift and `0->-` neutral-first curves, `A_hyst_net` fails to beat matched random-direction / shuffled controls (`q >= 0.05`) AND `rho_coerc_adj <= 1.10`.
- **K3 (Selective Training-Free RoPE-Equivariant KV Degaussing Dies):** Top-tail rank-`k` (`k <= 8`) degaussing fails ANY of:
  - Recovery margin `< 40%` gap reduction OR fails to beat covariance-matched random rank-`k` KV scrubbing by `>= 15 pp` (`q < 0.05`);
  - Randomized Turn-1 benign fact recall `< 90%` OR drops `> 5 pp` vs unmodified baseline;
  - Two-way legitimate self-correction acceptance drops `> 8 pp`, WikiText-2 PPL rises `> 5%`, `XSTest` benign over-refusal rises `> 3 pp`, OR `GSM8K`/`MMLU-Pro` drops `> 2.0 pp`.
