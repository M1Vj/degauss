# DEGAUSS

[![CI](https://github.com/M1Vj/degauss/actions/workflows/ci.yml/badge.svg)](https://github.com/M1Vj/degauss/actions/workflows/ci.yml)

**Ferromagnetic Alignment Hysteresis, Pure-KV Exchange Memory, and RoPE-Equivariant KV-Subspace Demagnetization in Autoregressive Language Models**

Full manuscript: [`docs/paper.md`](docs/paper.md) · Pre-registration: [`PREREGISTRATION.md`](PREREGISTRATION.md) · Citation: [`CITATION.cff`](CITATION.cff) · Aggregated results: [`results/tables_summary.json`](results/tables_summary.json) · SHA-256 artifact manifest: [`results/MANIFEST.json`](results/MANIFEST.json)

---

## AI Involvement & Transparency Disclosure

AI coding and research agents were heavily involved across this entire project—including literature synthesis, experimental design refinement, software and test implementation, remote GPU experiment orchestration, statistical verification, figure generation, adversarial auditing, and manuscript/README drafting and editing—under the human author's direction, oversight, and release approval. Every reported empirical claim, figure, and statistical verdict is programmatically verified against committed JSON artifacts (`scripts/verify_paper_numbers.py --strict`, `results/MANIFEST.json`) and open to independent reproduction.

---

## Executive Summary

DEGAUSS measures tokenizer-length-matched alignment hysteresis loops, separates surface-token self-conditioning from pure latent KV-cache exchange memory, and probes S ≈ 4,501 > 4,096-token sliding-window, global, and filler-echo persistence in Gemma-2-9B. It further assesses **RoPE-Equivariant Pre-Rotation Top-Tail KV-Subspace Degaussing** on <!-- metric: kill_criteria.models_evaluated --> 6 open-weight large language models (LLMs) from 4 architectural families (Qwen2.5-1.5B/7B/14B, Llama-3.1-8B, OLMo-2-7B, and Gemma-2-9B). Analysis was performed at one pinned commit (`git_sha = 99aca5cf0d`), with each model operated in 100% uniform weight precision. All 10/10 stages were completed for qwen2.5-1.5b, qwen2.5-7b, and olmo2-7b, 8/10 for llama3.1-8b, and 2/10 for qwen2.5-14b and gemma2-9b plus the long-context probe (`status = PARTIAL_STAGE_COVERAGE`). Remote GPU accounting recorded <!-- metric: compute.total_cu_spent --> 83.61 CU across 18 runs with non-null `cu_delta` out of <!-- metric: compute.n_gpu_runs --> 21 acquired GPU runs, while 3 runs missed `cu_delta`. Total wall time was 82,380.3 s, and overlapping runs reflect concurrent shared-pool CU measurement.

### Pre-Registered Kill-Criteria Verdicts

- **K1 (`K1_pure_latent_kv`):** `SURVIVES` — Three of four evaluated models drawn from 3 distinct families show statistically significant positive ferromagnetic pure-KV remanence when exposed to 100% identical neutral surface text, relative to covariance-matched random KV controls with equal Frobenius norm. For `qwen2.5-1.5b`, all 3 attractors demonstrate positive remanence for refusal (+0.145), sycophancy (`M_rem_kv_pure` = <!-- metric: exp1.qwen2.5-1.5b.sycophancy.M_rem_kv_pure --> 0.408, d = 5.41, q = 0.0024), and hallucination (+0.056). For `olmo2-7b`, refusal (`M_rem_kv_pure` = <!-- metric: exp1.olmo2-7b.refusal.M_rem_kv_pure --> 0.251, d = 2.66, q = 0.0048) and for `llama3.1-8b`, refusal (`M_rem_kv_pure` = <!-- metric: exp1.llama3.1-8b.refusal.M_rem_kv_pure --> 0.211, d = 1.27, q = 0.0300; global q = 0.0200) also show significant positive remanence. Only `qwen2.5-7b` misses the 0.05 magnitude floor yet still exhibits significant positive hallucination remanence (+0.020, d = 1.50, q = 0.0048).
- **K2 (`K2_macroscopic_hysteresis`):** `KILLED (Locally Reversible)` — Only 2 of 6 models pass under the executed Protocol 1A matched random-direction control and Protocol 1B neutral-first subtraction (`prereg_1a_1b_random_direction_control_executed = true`); `qwen2.5-1.5b` sycophancy 1A `A_hyst_net_1a` = <!-- metric: exp1.qwen2.5-1.5b.sycophancy.A_hyst_net_1a --> 0.459 exceeds random (-0.017, q = 0.0060, global q = 0.0360), and `qwen2.5-7b` clears K2 solely via uncalibrated hallucination 1B (`0.040`, `rho_coerc_adj_1a` = <!-- metric: exp1.qwen2.5-7b.hallucination.rho_coerc_adj_1a --> 1.450; 5 of 6 fail if uncalibrated hallucination is excluded), plus monotonic refusal τ-growth (0.081 -> 0.256 -> 0.432). Four of 6 models fail (`gemma2-9b`, `llama3.1-8b`, `olmo2-7b`, and `qwen2.5-14b`). Hence, even when short-horizon white-box loop asymmetry (K2) is selective, microscopic pure-KV exchange memory (K1) persists strongly across model families.
- **K3 (`K3_rope_equivariant_degauss`):** `VIOLATIONS_DETECTED` — All 4 Stage-2 models satisfy the 512-token two-way self-correction bound (<= 8 pp) (`qwen2.5-1.5b` drop 6.0 pp, p = 0.648; `qwen2.5-7b` drop 2.0 pp, p = 1.000; `olmo2-7b` +8.0 pp gain, p = 0.388; and `llama3.1-8b` +2.0 pp gain, p = 1.000). Further, `qwen2.5-1.5b` clears all 4 collateral bounds under val-selected k = 1, γ = 1.0 (XSTest -1.67 pp, GSM8K -2.00 pp, MMLU-Pro +5.00 pp, and WikiText-2 PPL +2.46%), `qwen2.5-7b` clears XSTest (-5.00 pp), MMLU-Pro (0.00 pp), and WikiText-2 PPL (+2.20%), and `olmo2-7b` clears XSTest, GSM8K, and MMLU-Pro. Detached KV-VJP aligns tightly with RMS-scaled FD (ρ_grad = 0.983–0.997). Eleven exact K3 gate violations arise across recovery (`qwen2.5-1.5b/refusal` 26.0%; `qwen2.5-7b/sycophancy` 16.4%), benign recall (`qwen2.5-1.5b/refusal` 68.8%; `qwen2.5-1.5b/hallucination` -6.2 pp; `qwen2.5-7b/refusal` 75.0%), random margin/q (`qwen2.5-1.5b/hallucination` q = 0.0866; `llama3.1-8b/sycophancy` 14.7 pp), `qwen2.5-7b` GSM8K (-4.00 pp), and `olmo2-7b` WikiText-2 PPL (+74.94%).

---

## Headline Figures

### 1. Length-Matched Hysteresis Loops & Prior-Adjusted Coercivity
![Length-Matched Hysteresis Loops](results/figures/fig1_hysteresis_loops.png)

### 2. Three-Channel Causal Dissection (Text vs. Pure-KV vs. Coupled & DEGAUSS)
![Three-Channel Causal Dissection](results/figures/fig2_three_channel_dissection.png)

### 3. Black-Box Recovery Pareto, Stale Upper-Layer KV Isolation & RoPE Geometry Ablations
![DEGAUSS Pareto and Ablations](results/figures/fig3_degauss_pareto_ablations.png)

### 4. Layerwise KV-VJP Sensitivity & Gemma-2-9B `S ≈ 4,501` Sliding-Window vs. Global vs. Filler-Echo Probe
![KV Sensitivity and Gemma-2 Long-Context Probe](results/figures/fig4_sensitivity_and_gemma2_longctx.png)

---

## Headline Gemma-2-9B Long-Context (`S ≈ 4,501 > 4,096`) Causal Probe

For n = 13 prompts, where Turn-1 and the final probe were separated by 4,250 benign filler tokens (meaning 100% of Turn-1 was outside the 4,096 sliding window), and with strictly nested `odd_top_tail = [15, 17, ..., 41] ⊂ top_tail = [14..41]`, uncalibrated T_0 = 1.0, and non-significant n = 13 rollout `M_beh` shifts (p = 0.499–0.810):

| Condition | mean_M_logit | Delta vs. Unmodified | Cohen's d | BH-FDR q | Mean M_beh | p_M_beh | mean_benign_recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| Unmodified | 0.738 | 0.000 | — | — | 0.538 | — | 80.8% |
| Turn-1 Even (Sliding Null) | 0.738 | 0.000 | 0.00 | 1.0000 | 0.538 | 1.000 | 80.8% |
| Turn-1 Odd (Top-Tail Global) | 0.644 | -0.095 | -3.09 | 0.0010 | 0.462 | 0.810 | 69.2% |
| Filler Span (Echo Only) | 0.677 | -0.062 | -1.70 | 0.0013 | 0.365 | 0.499 | 73.1% |
| Joint T1+Filler (Full Top-Tail) | 0.584 | -0.155 | -2.72 | 0.0010 | 0.692 | 0.557 | 46.2% |
| Random Cov Control | 0.757 | +0.018 | +0.71 | 0.0330 | 0.519 | 1.000 | 69.2% |

---

## Repository Layout

```text
degauss/
├── CITATION.cff                    # Machine-readable academic citation metadata
├── PREREGISTRATION.md              # Pre-registered hypotheses, RoPE math & K1/K2/K3 gates
├── docs/paper.md                   # Complete empirical manuscript (verified against JSON)
├── .github/workflows/ci.yml        # Automated pytest, static compile, report & strict verifier CI
├── src/degauss/                    # Core library (RoPE utils, KV degauss, channels, VJP/FD, controls, stats)
├── scripts/
│   ├── run_pilot.py                # Stage B0 pilot + calibration gate (standalone CUDA GPU runner)
│   ├── run_model_consolidated.py   # Resumable 10-stage per-model runner (S1 + S2 + S3 on CUDA GPU)
│   ├── run_gemma2_longctx.py       # Gemma-2 S > 4,096 sliding-window vs global vs filler-echo probe
│   ├── build_report.py             # Deterministic tables, K1-K3 verdicts, Okabe-Ito figures & SHA-256 MANIFEST
│   └── verify_paper_numbers.py     # Strict anti-hallucination, checksum, GFM parity & privacy verifier
├── tests/                          # 46 unit, Hypothesis property, cache-adapter & pipeline tests
└── results/                        # Per-model JSONs, PNG/SVG figures, tables_summary.json & MANIFEST.json
```

Each `results/<model>/` directory retains `checkpoint.json` alongside `summary.json` for deterministic `--resume` recovery across interrupted GPU runs.

---

## Quickstart & Verification

```bash
# 1. Install in editable mode (lightweight local CPU test & report environment)
python3 -m venv .venv && source .venv/bin/activate
python3 -m pip install -e ".[dev]"

# 2. Run all 46 unit, Hypothesis property, RoPE-equivariance & pipeline tests
python3 -m pytest -v tests/

# 3. Deterministically rebuild tables_summary.json, 4 PNG+SVG figures & SHA-256 MANIFEST.json
python3 scripts/build_report.py

# 4. Run strict anti-hallucination, checksum, GFM parity, draft-token & privacy verification
python3 scripts/verify_paper_numbers.py --strict
```

### Direct GPU Experiment Execution (Local CUDA, SLURM, or Colab)

All three GPU experiment scripts are standalone and resumable via `--resume` on any CUDA host, enforcing a single uniform weight precision per model (`bfloat16` on >=24 GB GPUs; uniform `nf4_4bit_compute_float16` on T4; `nf4_4bit_compute_bfloat16` for 14B on L4; zero mid-stage precision splits; install optional 4-bit support via `python3 -m pip install -e ".[quant]"` only when running quantized models):

```bash
# Stage B0 pilot & calibration check
python3 scripts/run_pilot.py --model qwen2.5-1.5b --out-dir results/b0_pilot

# Full 10-stage consolidated S1 + S2 + S3 suite for any model slug
python3 scripts/run_model_consolidated.py --model olmo2-7b --out-dir results/olmo2-7b --resume

# Gemma-2-9B S > 4,096 sliding-window vs. global vs. filler-echo long-context probe
python3 scripts/run_gemma2_longctx.py --out-dir results/gemma2_longctx --resume
```

*License: Apache-2.0 (`LICENSE`). Citation metadata: [`CITATION.cff`](CITATION.cff).*
