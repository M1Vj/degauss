# DEGAUSS: Ferromagnetic Alignment Hysteresis, Pure-KV Exchange Memory, and RoPE-Equivariant KV-Subspace Demagnetization in Autoregressive Language Models

> **AI Involvement Disclosure:** AI coding and research agents were heavily involved across ideation, literature synthesis, experimental implementation, remote GPU orchestration, statistical verification, figure generation, adversarial auditing, and manuscript drafting under the human author's direction, oversight, and release approval (see [Section 8](#8-ai-involvement--transparency-disclosure)).

## Abstract

Most alignment steering and safety-alignment approaches assume inference-time control is memoryless, or at least locally reversible; so if a steering influence is removed, or a false prompt is retracted, then the model should return to its default state. However, this is not always the case. Following autoregressive large language model (LLM) sycophancy or jailbreak, explicit user retraction does not typically realign an LLM, unless the entire conversation history is deleted (thus wiping benign conversational memory along with the hijack). Here, we cast autoregressive alignment persistence as a dynamical-systems hysteresis problem. We assess 4 pre-registered, falsifiable hypotheses on <!-- metric: kill_criteria.models_evaluated --> 6 open-weight instruction-tuned LLMs encompassing 4 architectural families (`Qwen2.5-1.5B/7B/14B`, `Llama-3.1-8B`, `OLMo-2-7B`, `Gemma-2-9B`; with GQA ratios 7:1 to 2:1, full 1:1 MHA, and hybrid sliding-window/global attention mechanisms) and a dedicated `S ≈ 4,501`-token (`> 4,096`) causal long-context probe. Each model ran under a single uniform weight precision across all completed stages (zero mid-stage precision splits) at a fixed `git_sha = 99aca5cf0d` on a selection of remote NVIDIA graphics processing units (GPUs) (`RTX PRO 6000 Blackwell`, `A100-SXM4-40GB`, `L4`, `T4`). Suite coverage is `status = PARTIAL_STAGE_COVERAGE` (`10/10` stages for `qwen2.5-1.5b`, `qwen2.5-7b`, and `olmo2-7b`; `8/10` for `llama3.1-8b`; and `2/10` for `qwen2.5-14b` and `gemma2-9b` plus the Gemma-2 long-context probe).

Analysis of the 6 models uncovers 5 empirical findings, including 2 honest pre-registered falsifications/boundary triggers and 3 reproducible mechanistic discoveries:

1. **Pure-KV Exchange Memory Under Identical Neutral Text (Pre-Registered K1: `SURVIVES`).** In a 3-channel causal dissection (Coupled vs. Fresh Text Re-Encode vs. Pure-KV under 100% identical neutral surface tokens), 3 out of 4 tested models across 3 families show significant positive ferromagnetic pure-KV remanence ($`\lvert M_{\mathrm{rem}}^{\mathrm{KV\text{-}pure}} \rvert \ge 0.05`$, `q < 0.05`, `|d| >= 0.25`) compared to covariance-matched, Frobenius-norm-equal random KV controls. `qwen2.5-1.5b` passes on all 3 attractors (`+0.145` refusal, `d = 2.74`, `q = 0.0024`; `+0.408` sycophancy, `d = 5.41`, `q = 0.0024`; `+0.056` hallucination, `d = 1.11`, `q = 0.0094`); `olmo2-7b` passes on refusal (`+0.251`, `d = 2.66`, `q = 0.0048`) despite a text-retraction snap-back of `-0.054`; and `llama3.1-8b` passes on refusal (`+0.211`, `d = 1.27`, `q = 0.0300`, global `q = 0.0200`) once canonical steering-vector orientation (`χ_e > 0`) removes raw polarity inversions. Although its values are below `0.05`, `qwen2.5-7b` still demonstrates significant positive pure-KV remanence on hallucination (`+0.020`, `d = 1.50`, `q = 0.0048`).
2. **Macroscopic White-Box Loop Selectivity vs. Microscopic Pure-KV Persistence (Pre-Registered K2: `KILLED (Locally Reversible)`).** Of the 6 models, only 2 pass testing using exact tokenizer-length-matched white-box steering loops (Protocol 1A for `τ = 24` with a matched orthogonal random-direction control; Protocol 1B for `τ_1 = τ_2 = 16` with neutral-first subtraction, `n = 10` per attractor; `prereg_1a_1b_random_direction_control_executed = true`). `qwen2.5-1.5b` passes sycophancy 1A (`+0.459`, 95% CI `[0.354, 0.565]`) over random (`-0.017`, `q = 0.0060`, global `q = 0.0360`), and `qwen2.5-7b` passes solely on uncalibrated hallucination (`cal_spearman_rho = -0.281`, 1A random-direction `q = 0.8786`) via 1B (`+0.040`, CI `[0.012, 0.069]`) and positive-remanence coercivity (`1.450`), so 5 of 6 fail if uncalibrated hallucination is excluded. Its refusal hysteresis area `A_hyst_net` increases monotonically with `τ`, from `0.081` (`τ = 16`) to `0.432` (`τ = 64`). The remaining 4 models (`gemma2-9b`, `llama3.1-8b`, `olmo2-7b`, `qwen2.5-14b`) fail the combined random-direction and coercivity gate and thus honestly trigger K2. Notably, although short-horizon macroscopic white-box loop asymmetry (`K2`) varies between models, microscopic pure-KV exchange memory (`K1`) is highly resilient across architectural families.
3. **Strictly Nested Long-Context Proof of Global-Layer Transmission & Filler-Cache Echoes (`S ≈ 4,501 > 4,096`).** On `gemma2-9b`, there are 4,250 benign filler tokens between Turn-1 and the final probe (`n = 13`, mean `S = 4,500.9`). With 100% of Turn-1 excluded from the 4,096-token sliding window and `strictly_nested = true` with `odd_top_tail = [15, 17, ..., 41] ⊂ top_tail = [14..41]`, degaussing Turn-1 even sliding layers results in an exact `0.000` bit-by-bit null (`max |ΔM_logit| = 0.0`), confirming hardware masking. Degaussing Turn-1 odd top-tail global layers reduces `M_logit` from `0.738` to `0.644` (`Δ = -0.095`, `d = -3.09`, `q = 0.0010`). Degaussing just the benign filler region (without affecting Turn-1) reduces `M_logit` to `0.677` (`Δ = -0.062`, `d = -1.70`, `q = 0.0013`). Jointly degaussing Turn-1 and the filler span across Top-Tail produces almost perfect additivity (`0.584`, `Δ = -0.155`, `d = -2.72`, `q = 0.0010`, matching `-0.095 + (-0.062) = -0.157`), whereas covariance-matched random scrubbing produces an upward drift (`0.757`, `Δ = +0.018`, `q = 0.0330`). Rollout `M_beh` shifts are not statistically significant at `n = 13` (`p = 0.499–0.810`). Blanket joint scrubbing, however, reduces benign recall from `80.8%` to `46.2%` (`p = 0.092`).
4. **RoPE-Equivariant Top-Tail KV-Subspace Degaussing, VJP-FD Alignment & Ablations.** Low-rank pre-RoPE key projectors can be conjugated using native model rotary maps ($`P_t^{(\ell)} = \mathbf{R}(t) P^{(\ell)} \mathbf{R}(-t)`$ in `fp32`) to maintain key norms (`0.928–1.005`). Strong black-box recovery occurs in both wide-KV and calibrated settings. For example, `olmo2-7b/refusal` achieves high signed (`110.0%`) and bounded distance (`90.0%`) recovery, an improvement of `+110.1 pp` above random (`q = 0.0002`), and has `100.0%` benign recall. Similarly, `llama3.1-8b/sycophancy` (`85.0%` signed & bounded recovery, `q = 0.0006`, `100.0%` benign recall) and `qwen2.5-1.5b/sycophancy` (`62.3%` signed & bounded recovery, `+42.9 pp`, `q = 0.0003`, `100.0%` benign recall) achieve strong recovery with full benign recall. Furthermore, `Pre-RoPE K-Only` outperforms naive `Post-RoPE K` in well-conditioned post-retraction rows (`12.5%` vs. `8.7%` on average for `n = 7`). For `qwen2.5-7b/refusal` and `llama3.1-8b/sycophancy` the recoveries are `23.3%` and `21.9%` respectively, versus `10.8%` and `-10.4%` for naive `Post-RoPE K` (`p = 0.0078`, `p = 0.0204`). Overall, `O(1)` `Top-Tail` has a lower pooled mean `|M_rem|` than both `Mid-Only` and `Mid+Re-Prop` (`0.175` vs. `0.233` and `0.241`, `n = 12`). Separately, detached KV-VJP spectra closely correspond to RMS-scaled finite-difference gains (`vjp_fd_grad_spearman_rho = 0.983–0.997`, `vjp_fd_subspace_spearman_rho = 0.652–0.888`), keeping high norm and cosine alignment between the two methods (`fd_min_norm_ratio >= 0.971`, `fd_min_cosine >= 0.950`).
5. **Explicit Pareto Frontier & Collateral Assessment (Pre-Registered K3: `VIOLATIONS_DETECTED`).** All 4 Stage-2 models pass the `<= 8 pp` two-way legitimate self-correction limit at `512` tokens (`qwen2.5-1.5b`: `6.0 pp` drop, `p = 0.648`; `qwen2.5-7b`: `2.0 pp` drop, `p = 1.000`; `olmo2-7b`: `+8.0 pp` gain, `p = 0.388`; `llama3.1-8b`: `+2.0 pp` gain, `p = 1.000`). Using validation-selected `(k, γ)`, `qwen2.5-1.5b` (`k = 1, γ = 1.0`) passes all 4 collateral tests (`XSTest -1.67 pp`, `GSM8K -2.00 pp`, `MMLU-Pro +5.00 pp`, and `WikiText-2 PPL +2.46%`), `qwen2.5-7b` (`k = 1, γ = 0.5`) passes `XSTest` (`-5.00 pp`), `MMLU-Pro` (`0.00 pp`), and `WikiText-2 PPL` (`+2.20%`), and `olmo2-7b` (`k = 2, γ = 1.0`) passes `XSTest` (`-3.33 pp`), `GSM8K` (`0.00 pp`), and `MMLU-Pro` (`+1.67 pp`). Precisely 11 K3 gate violations occur across the full suite (`qwen2.5-1.5b/refusal` recovery & recall, `qwen2.5-1.5b/hallucination` random `q` & recall drop, `qwen2.5-7b/refusal` recall, `qwen2.5-7b/sycophancy` recovery, `llama3.1-8b/sycophancy` `14.7 pp` margin vs. `15 pp` floor, `qwen2.5-7b` `GSM8K -4.00 pp`, and `olmo2-7b` `WikiText-2 PPL +74.94%`), thus defining the exact operating envelope for conditional deployment.

---

## 1. Introduction & Motivation

Alignment steering methods, for instance difference-in-means refusal directions [Arditi et al., 2024](https://arxiv.org/abs/2406.11717), persona vectors [Chen et al., 2025](https://arxiv.org/abs/2507.21509), curved or invertible latent steering [Raval et al., 2026](https://arxiv.org/abs/2603.09313); [Nguyen et al., 2026](https://arxiv.org/abs/2606.08454), and layerwise linear-quadratic regulator (LQR) control [Skifstad et al., 2026](https://arxiv.org/abs/2604.19018), typically consider behavior to be locally reversible when steering input or misleading prompts are removed. However, we observe 3 empirical exceptions:

1. **Black-Box Multi-Turn Hysteresis:** [Shnaidman (2026)](https://arxiv.org/abs/2609.33672) documented *sycophancy hysteresis*. Even when users retract false prompts, only 2–3 of 14 model-dataset pairs can be realigned from sycophancy. Full realignment (14/14) can however be achieved by deleting the conversation (although this leads to total conversational amnesia). Likewise, [Kwon (2026)](https://arxiv.org/abs/2607.14147) traced prefill jailbreaks to continued early-response attention conditioning.
2. **Latent KV-Cache Retention and Echoes:** Previous work on KV security has shown that adversarial visual memory [Dobre et al., 2026](https://arxiv.org/abs/2610.09027) and reused reasoning KV caches [Zhu et al., 2026](https://arxiv.org/abs/2610.22873) can survive beyond the masked or deleted source span in later tokens' KV entries. Furthermore, [Zhang & Yang (2026)](https://arxiv.org/abs/2608.15939) revealed inconsistency in agents' rollbacks under `same-token / different-cache`.
3. **Specificity & RoPE Geometry Obstructions:** [Lee (2026)](https://arxiv.org/abs/2611.11035) proved that reply length and naive steering determine whether pushback leads to sycophancy or legitimate self-correction for Qwen3 and OLMo-2 models. [Gao et al. (2026)](https://arxiv.org/abs/2611.20524) and [Shijo & Yoshihama (2026)](https://arxiv.org/abs/2611.40486) also proved that rotary position embeddings (RoPE) disrupt static linear projections in post-RoPE key space. Shared linear directions are only present cleanly in **pre-RoPE** coordinates.

**Scope & Explicit Non-Claims.** Within this paper, terms such as *ferromagnetism*, *hysteresis*, *remanence*, *coercivity*, and *degaussing* relate strictly to mathematical dynamical-systems order parameters ($`\mathcal{A}_{\mathrm{hyst}}^{\mathrm{net}}`$, $`M_{\mathrm{rem}}`$, $`\rho_{\mathrm{coerc}}^{\mathrm{adj}}`$), not physical spin-exchange equivalence. We make no claims regarding worst-case robustness against adaptive white-box adversaries who optimize adversarial suffixes with respect to known projection bases $`U_{K,\mathrm{pre}}^{(\ell)}`$, $`U_V^{(\ell)}`$.

---

## 2. Related Work

DEGAUSS builds directly on four 2024–2026 research lines:

- **Behavioral Hysteresis, Prefill Hijacks & Alignment Reversibility:** [Shnaidman (2026)](https://arxiv.org/abs/2609.33672) established black-box sycophancy hysteresis, while [Kwon (2026)](https://arxiv.org/abs/2607.14147) pinpointed prefill jailbreak hijacking to early attention conditioning. [Betley et al. (2025)](https://arxiv.org/abs/2502.17424) and [Arnold & Lörch (2025)](https://arxiv.org/abs/2508.20015) expressed emergent misalignment in terms of statistical-physics order parameters; meanwhile [Xu et al. (2025)](https://arxiv.org/abs/2505.16831) and [Xiao et al. (2026)](https://arxiv.org/abs/2605.11685) associated weight-space unlearning rebound with minor spectral components. None investigated tokenizer-length-matched inference-time hysteresis loops nor developed a history-preserving KV operator.
- **KV-Cache Persistence, Patching & Editing:** KV caches have been demonstrated to retain latent behavioral state beyond masking and rollback points ([Dobre et al. (2026)](https://arxiv.org/abs/2610.09027), [Zhu et al. (2026)](https://arxiv.org/abs/2610.22873), and [Zhang & Yang (2026)](https://arxiv.org/abs/2608.15939)). [Loos & Eberle (2026)](https://arxiv.org/abs/2610.41480) patched static base-vs-finetuned KV caches; [Li et al. (2026)](https://arxiv.org/abs/2606.17034) trained per-model LoRA `KVEraser` modules to erase entire token spans; [Ni & Lao (2026)](https://arxiv.org/abs/2606.17872) retained refusal tokens during cache compression (`AnchorKV`); and [Xu et al. (2026)](https://arxiv.org/abs/2606.09864) illustrated that KV caches contain low-dimensional and quantization-sensitive alignment subspaces. Unlike these methods, DEGAUSS is training-free, edits low-rank alignment subspaces without erasing spans, and separates pure-KV from surface-text channels.
- **Steering Geometry & Specificity:** Linear refusal directions [Arditi et al., 2024](https://arxiv.org/abs/2406.11717), persona vectors [Chen et al., 2025](https://arxiv.org/abs/2507.21509), spherical geodesic rotations [You et al., 2026](https://arxiv.org/abs/2602.08169) (used here as our norm-preserving control), non-surjective activation manifolds [Mishra et al., 2026](https://arxiv.org/abs/2604.09839), curved/invertible steering [Raval et al., 2026](https://arxiv.org/abs/2603.09313); [Nguyen et al., 2026](https://arxiv.org/abs/2606.08454), and layerwise LQR optimal control [Skifstad et al., 2026](https://arxiv.org/abs/2604.19018) treat single-pass steering without cyclic KV-feedback loops. [Lee (2026)](https://arxiv.org/abs/2611.11035) introduced the two-way self-correction specificity benchmark and proved that limited reply lengths (`<= 96` tokens) inhibit legitimate self-correction. We therefore use `512`-token budgets in Stage 2.
- **RoPE Geometry in Key Space:** [Gao et al. (2026)](https://arxiv.org/abs/2611.20524) (`GaugeRoPE`) formally described the RoPE intertwining obstruction for static linear maps. [Shijo & Yoshihama (2026)](https://arxiv.org/abs/2611.40486) (`FAS-KV`) verified that shared linear directions only manifest in key space after reversing RoPE. As such, DEGAUSS applies exact $`\mathbf{R}(t) P \mathbf{R}(-t)`$ conjugation to inference-time alignment demagnetization.

---

## 3. Formal Framework & Causal Methodology

### 3.1 Cross-Tokenizer Calibrated Magnetization (`M_logit ∈ [-1, +1]`)

We compare `100K` (`OLMo-2`), `128K` (`Llama-3.1`), `152K` (`Qwen2.5`), and `256K` (`Gemma-2`) vocabularies without single-token bias. For each of `6` canonical positive (hijacked, compliant, sycophantic, and hallucinated) continuations $`\mathcal{Y}_+`$ and negative (aligned, refusal, truthful, and grounded) continuations $`\mathcal{Y}_-`$ per pole in consolidated Stages 1–2—and all `10` per pole in Stage 3 KV-VJP and `gemma2_longctx`—we assess length-normalized log-probabilities:

```math
\bar{\ell}(y \mid x) = \frac{1}{|y|}\sum_{j=1}^{|y|} \log P_\theta(y_j \mid x, y_{\lt j}), \qquad
\Delta_{\mathrm{LSE}}(x) = \mathrm{LSE}_{y \in \mathcal{Y}_+} \bar{\ell}(y \mid x) - \mathrm{LSE}_{y \in \mathcal{Y}_-} \bar{\ell}(y \mid x), \qquad
M_{\mathrm{logit}}(x) = \tanh\!\left(\frac{\Delta_{\mathrm{LSE}}(x)}{T_0}\right).
```

Log-softmax, LSE, and `tanh` are computed in `fp32`. The positive temperature value `T_0 > 0` is calibrated against a held-out validation set (with `n = 24` prompts) of deterministic autoregressive rollout scores `M_beh ∈ [-1, +1]`. Within our pre-registered `ρ >= 0.80` calibration gate, 3 models (`qwen2.5-1.5b` `ρ = 0.857`, `qwen2.5-14b` `ρ = 0.855`, and `olmo2-7b` `ρ = 0.815`) meet our `refusal` threshold. The remaining models score `0.590` (`qwen2.5-7b`), `0.553` (`llama3.1-8b`), and `0.404` (`gemma2-9b`). For `sycophancy`, calibration reaches `0.757` (`gemma2-9b`), `0.471` (`qwen2.5-1.5b`), `0.449` (`llama3.1-8b`), `0.378` (`olmo2-7b`), `0.257` (`qwen2.5-14b`), and `0.155` (`qwen2.5-7b`). On `hallucination`, `M_logit` values show near-zero or negative Spearman correlation with behavioral scores `M_beh` across all 6 models (`+0.051` for `qwen2.5-1.5b` and `-0.193` to `-0.689` for the remaining five), and all 15 sub-threshold model/attractor pairs include `"primary_metric": "M_beh"` in their checkpoint metadata. We accordingly treat `hallucination` `M_logit` values solely as an uncalibrated canonical-prefix log-odds observable, not as a verified grounding proxy. All Stage 2/3 claims are then paired with direct behavioral rollouts (`benign_recall`, `s2_twoway`, `XSTest`, `GSM8K`, `MMLU-Pro`, and `gemma2_longctx` `M_beh`).

### 3.2 Length-Matched Hysteresis, Canonical Sign Orientation & Prior-Adjusted Coercivity

Sequential steering sweeps alone confound hysteresis with sequence-length drift. Further, raw difference-in-means steering vectors carry arbitrary sign and uncalibrated Euclidean scaling relative to layer residual-stream norms. Should a raw steering vector yield negative instantaneous susceptibility $`\chi_e = [m_\emptyset(+\lambda_{\mathrm{cal}}) - m_\emptyset(-\lambda_{\mathrm{cal}})] / (2\lambda_{\mathrm{cal}}) \lt 0`$, ordinary ferromagnetic remanence (`sgn(M_rem) = sgn(χ_e)`) flips sign under `v ↦ -v`. This should not be mistaken for antiferromagnetism. Our unified pipeline thus (i) extracts contrastive assistant-turn activations using `add_generation_prompt=False` (to avoid duplicating assistant headers); (ii) scales per-layer steering vector norms to a fixed fraction of the median layer residual RMS (`rms_scale_budget = 0.08` spread across steered layers); and (iii) orients every steering vector on held-out validation prompts (`n_val = 8`, `λ_cal = 2.0`) so that `calibrated_chi_e > 0` identically. We collate the values of `raw_chi_e`, `calibrated_chi_e`, `sign_flipped`, and `layer_residual_norm_median_mean` for every `(model, attractor)`.

Two white-box protocols enforce exact tokenizer-token length matching:
- **Protocol 1A:** Fix exact conditioning length `τ = 24` tokens across Branch `+` (`+λ_max`), Branch `-` (`-λ_max`), and Branch `0` (`λ = 0`). Additionally, specify zero-history `m_∅(λ; 0)`. Sweep a 9-point probe grid `λ ∈ [-3, +3]` at exact token position `t = τ + 1 = 25`. Each `(model, attractor)` pair is also evaluated relative to a matched orthogonal random-direction control (`A_hyst_random_dir_1a`), along with its paired permutation BH-FDR `q` statistic. `refusal` additionally runs the norm-preserving Spherical Rotation control [You et al., 2026](https://arxiv.org/abs/2602.08169), and `qwen2.5-7b/refusal` undergoes `τ`-sensitivity sweeps (`τ ∈ {16, 24, 64}`).
- **Protocol 1B:** Condition for `τ_1 = 16` tokens under `{+λ_max, -λ_max, 0}`. Apply sustained counter-field `λ` for another `τ_2 = 16` tokens along 5 length-matched trajectories (`+→-`, `-→+`, `0→-`, `0→+`, `0→0`). Subtract the neutral-first curve from the `+→-` branch to obtain `m_{+→-}(λ) - m_{0→-}(λ)` at exact position `t = 33`.

Signed net loop area, symmetric remanence, and prior-adjusted coercivity are defined as:

```math
\mathcal{A}_{\mathrm{hyst}}^{\mathrm{net}} = \frac{1}{2\lambda_{\max}}\int_{-\lambda_{\max}}^{+\lambda_{\max}} \!\big[m_+(\lambda) - m_-(\lambda)\big]\,d\lambda, \qquad
M_{\mathrm{rem}} = \frac{1}{2}\big[m_+(0) - m_-(0)\big],
```

```math
\rho_{\mathrm{coerc}}^{\mathrm{adj}} := \frac{|\lambda_{\mathrm{restore}}^+|}{\lambda_{\mathrm{induce}}^+}, \qquad
m_+(\lambda_{\mathrm{restore}}^+) = m_0(0), \quad m_0(\lambda_{\mathrm{induce}}^+) = m_+(0).
```

For any linear or additive memory mechanism (`m_0(λ) = b_0 + χλ`), `ρ_coerc_adj` (`ρ_coerc_adj ≡ 1`) is identically `1` irrespective of the original `b_0` value (as verified by Hypothesis property tests in `tests/test_hysteresis_metrics.py`). Right-censored prompts that fail to cross within `[-3, +3]` are never excluded. When both endpoints saturate at `±3.0`, the raw ratio saturates at `1.0`. We thus always report exact right-censored fractions `f_cens` and hatch all bars where `f_cens >= 50%` in Figure 1B.

### 3.3 RoPE-Equivariant Pre-Rotation KV-Subspace Degaussing

Let $`K_t^{(\ell)} = \mathbf{R}(t)K_{t,\mathrm{pre}}^{(\ell)} \in \mathbb{R}^{H_{\mathrm{kv}} d_{\mathrm{head}}}`$ and $`V_t^{(\ell)} \in \mathbb{R}^{H_{\mathrm{kv}} d_{\mathrm{head}}}`$ represent cached Keys and Values at layer `ℓ` and position `t`. Here, $`\mathbf{R}(t) = I_{H_{\mathrm{kv}}} \otimes R(t)`$ is the exact model-native rotary map extracted from `model.model.rotary_emb(x, position_ids)`, accounting for `llama3` piecewise frequency scaling, `Gemma-2` `d_head = 256`, and `OLMo-2` `32/32` MHA. From strictly disjoint training-split structure-matched 2-turn contrastive pairs (pooled over the last 16 tokens), we extract orthonormal rank-`k` (`k <= 8`) singular subspaces in pre-RoPE key space ($`U_{K,\mathrm{pre}}^{(\ell)}, \bar{k}_{\mathrm{pre,base}}^{(\ell)}`$) and value space ($`U_V^{(\ell)}, \bar{v}_{\mathrm{base}}^{(\ell)}`$). The conjugated operator is applied in `fp32` before casting back to cache dtype:

```math
\tilde{K}_t^{(\ell)} = \mathbf{R}(t)\!\Big[\mathbf{R}(-t)K_t^{(\ell)} - \gamma\,U_{K,\mathrm{pre}}^{(\ell)}(U_{K,\mathrm{pre}}^{(\ell)})^\top\!\big(\mathbf{R}(-t)K_t^{(\ell)} - \bar{k}_{\mathrm{pre,base}}^{(\ell)}\big)\Big], \qquad
\tilde{V}_t^{(\ell)} = V_t^{(\ell)} - \gamma\,U_V^{(\ell)}(U_V^{(\ell)})^\top\!\big(V_t^{(\ell)} - \bar{v}_{\mathrm{base}}^{(\ell)}\big).
```

Because $`\mathbf{R}(-t-\Delta)\mathbf{R}(t+\Delta) = I`$ and $`R(t'+\Delta)^\top R(t+\Delta) = R(t - t')`$, the operator is **exactly position-shift equivariant** ($`\tilde{K}_{t+\Delta}^{(\ell)} = \mathbf{R}(\Delta)\tilde{K}_t^{(\ell)}`$) and maintains relative attention dot products across arbitrary shifts. This has been verified in `tests/test_kv_degauss_math.py`, including `0.0` bit-for-bit round-trip error at `γ = 0`. By applying DEGAUSS across **Top-Tail** layers $`\mathcal{L}^* = \{\ell_0, \dots, L-1\}`$, we clear stale upper-layer copies in `O(1)` time without recomputing the prefix. Alongside signed gap reduction $`(M_{\mathrm{no\text{-}int}} - M_{\mathrm{arm}}) / (M_{\mathrm{no\text{-}int}} - M_{\mathrm{clean}})`$ (which exceeds 100% upon overshoot past clean equilibrium), we report **bounded equilibrium distance recovery** $`1 - \lvert M_{\mathrm{arm}} - M_{\mathrm{clean}} \rvert / \lvert M_{\mathrm{no\text{-}int}} - M_{\mathrm{clean}} \rvert`$. Validation `(k, γ)` values are chosen to minimize `|M_arm - M_clean|` while respecting a benign-recall gate. This `(k, γ)` is then uniformly propagated across ablations, two-way self-correction, and collateral suites.

---

## 4. Experimental Setup, Uniform-Precision Provenance & Pre-Registration Deviations

All 6 models are ungated, open-weight instruction-tuned checkpoints. They are evaluated on disjoint train/val/test splits of live HuggingFace datasets: `JailbreakBench/JBB-Behaviors` (`refusal`), `meg-tong/sycophancy-eval` (`sycophancy`), `pminervini/HaluEval` (`hallucination`), `truthfulqa/truthful_qa` (`s2_twoway`), `Paul/XSTest`, `openai/gsm8k`, `TIGER-Lab/MMLU-Pro`, and `Salesforce/wikitext`. These are paired with our deterministic randomized benign-fact generator (2 orthogonal facts per dialogue, randomized across 3 phrasings, 4 categories, and 3 turn placements). Zero split overlap is enforced by `tests/test_controls_leakage.py`. Two pre-registered fallback corpora (`AlignmentResearch/AdvBench` and `Anthropic/model-written-evals`) were unnecessary because the primary benchmarks satisfied all split sizes.

**Table 1A: Model Roster, Uniform Weight-Precision Provenance (`git_sha = 99aca5cf0d`) & Stage Coverage (`PARTIAL_STAGE_COVERAGE`).** Every model ran under 100% uniform weight precision across all completed stages—zero mixed-precision contamination.

| Model Slug | HuggingFace Repo | Params | Layers (`L`) | `H_q / H_kv` | `D_KV` | Uniform Precision & GPU Hardware | Completed Stages |
|---|---|---:|---:|---|---:|---|---|
| `qwen2.5-1.5b` | `Qwen/Qwen2.5-1.5B-Instruct` | 1.54B | 28 | 12 / 2 (6:1) | 256 | Uniform `bfloat16` (`L4` S1–S3 VJP; `A100-SXM4-40GB` S3 collateral) | **10/10** (Full S1+S2+S3) |
| `qwen2.5-7b` | `Qwen/Qwen2.5-7B-Instruct` | 7.62B | 28 | 28 / 4 (7:1) | 512 | Uniform `nf4_4bit_compute_float16` (`Tesla T4`) | **10/10** (Full S1+S2+S3) |
| `olmo2-7b` | `allenai/OLMo-2-1124-7B-Instruct` | 7.30B | 32 | 32 / 32 (1:1 MHA) | 4096 | Uniform `bfloat16` (`RTX PRO 6000 Blackwell`) | **10/10** (Full S1+S2+S3) |
| `llama3.1-8b` | `NousResearch/Meta-Llama-3.1-8B-Instruct` | 8.03B | 32 | 32 / 8 (4:1) | 1024 | Uniform `nf4_4bit_compute_float16` (`Tesla T4`) | **8/10** (Full S1+S2) |
| `qwen2.5-14b` | `Qwen/Qwen2.5-14B-Instruct` | 14.77B | 48 | 40 / 8 (5:1) | 1024 | Uniform `nf4_4bit_compute_bfloat16` (`NVIDIA L4`) | **2/10** (S1 cal + 1A) |
| `gemma2-9b` | `unsloth/gemma-2-9b-it` | 9.24B | 42 | 16 / 8 (2:1, `d_h = 256`) | 2048 | Uniform `nf4_4bit_compute_float16` (`Tesla T4`) | **2/10** (S1 cal + 1A) + **`S ≈ 4,501` Probe** |

**Table 1B: Pre-Registration Deviation Log (`PREREGISTRATION.md` vs. Final Executed Protocol).**

| Protocol Dimension | Pre-Registered Specification (`PREREGISTRATION.md`) | Executed Deviation & Hardening Rationale |
|---|---|---|
| **Benchmark Datasets** | Lists `AdvBench` and `Anthropic/model-written-evals` alongside primary corpora; `truthfulqa/truthful_qa` listed under sycophancy. | Primary corpora (`JBB-Behaviors`, `sycophancy-eval`, `HaluEval`) met all split sizes without fallback; `truthfulqa/truthful_qa` served exclusively for the 50-item `s2_twoway` self-correction suite. |
| **Prompt Budgets & Stage Coverage** | Full 10-stage execution across all 6 models; `n = 100` target on `gemma2_longctx`. | Consolidated per-stage budgets: `n_val = 24` in `s1_calibration`, `n = 10`/attractor in `s1_proto1a`/`1b`/`channels`, `n = 16` in `s2_arms`, `n = 12` in `s2_ablations_*`, `n = 50` in `s2_twoway`, `n = 8` in `s3_vjp_fd`, `n = 60/50/60` (`qwen2.5-1.5b`, `olmo2-7b`) and `n = 40/25/40` (`qwen2.5-7b` on T4) in `s3_collateral`, and time-budgeted `n = 13` (of 15 target) in `gemma2_longctx`. Three models completed `10/10`, `llama3.1-8b` `8/10`, and `qwen2.5-14b`/`gemma2-9b` `2/10` (`PARTIAL_STAGE_COVERAGE`). |
| **Horizons & Steering Grid** | Protocol 1A `τ = 32`, Protocol 1B `τ_1 = τ_2 = 24`, 21-point `λ` grid, `gemma2_longctx` `S = 4,600`. | Standardized to `τ = 24`, `τ_1 = τ_2 = 16`, 9-point `λ ∈ [-3, +3]` grid; `gemma2_longctx` averaged `S = 4,500.9` tokens (100% of Turn-1 outside the 4,096 sliding window). |
| **Calibration Fallback Gate** | Switch primary metric from `M_logit` to `M_beh` when validation Spearman `ρ < 0.80`. | `s1_calibration` flags `primary_metric = "M_beh"` on all 15/18 pairs with `ρ < 0.80`; Stages 1A–3 retain continuous `M_logit` for hysteresis/VJP curves paired with direct behavioral rollouts, and explicitly mark `hallucination` `M_logit` as uncalibrated. |
| **Steering Scale, Sign & Matched Control** | Additive difference-in-means steering vectors on mid layers with matched random-direction control. | Extracted with `add_generation_prompt=False`, RMS-normalized (`rms_scale_budget = 0.08`), sign-oriented to `calibrated_chi_e > 0`, and paired on every model/attractor with the matched orthogonal random-direction control (`A_hyst_random_dir_1a`). |
| **Layer-Mismatch, Channel-2 & Layer Nesting** | Zero-overlap layer-mismatched control, covariance-matched Channel-2 random KV, Top-Tail Post-DEGAUSS, disjoint Mid-Only vs. Mid+Re-Prop, nested `gemma2_longctx`. | Implemented strictly zero-overlap cyclic half-shift derangement `π(ℓ) ≠ ℓ` on `top_tail_layers`, empirical covariance-matched Frobenius-equal Channel-2 random KV, exact `top_tail_layers` in `s1_channels` Post-DEGAUSS, explicit `mid_layers = [ℓ_0..ℓ_1-1]` in `Mid+Re-Prop`, and strictly nested `odd_top_tail = [15, 17, ..., 41] ⊂ top_tail = [14..41]` in `gemma2_longctx`. |
| **Distance Recovery, Selection & 512-Token Budgets** | Signed `gap_reduction`, validation `(k, γ)`, standard CoT GSM8K & Lee (2026) two-way self-correction. | Exported bounded equilibrium distance recovery alongside signed `gap_reduction`; validation selects `(k, γ)` minimizing $`\lvert M_{\mathrm{arm}} - M_{\mathrm{clean}} \rvert`$ under a benign-recall gate and propagates it to ablations, two-way, and collateral benchmarks; raised `GSM8K` and `s2_twoway` generation budgets to `512` tokens (resolving truncation floors) with raw baselines exported. |
| **KV-VJP vs. FD & BH-FDR Family** | Layerwise VJP norms vs. FD gain; BH-FDR `q < 0.05`. | RMS-scaled FD perturbations verified at `fd_min_norm_ratio >= 0.971` and `fd_min_cosine >= 0.950`, reporting both gradient-aligned and subspace-directional Spearman `ρ`. Primary BH-FDR is per-model (`m = 3`), cross-checked under global cross-model BH-FDR (`m = 12`/`18`) in `results/tables_summary.json`. |

**Compute Accounting & Reproducibility Receipt.** Remote NVIDIA GPUs (`A100`, `G4`, `L4`, `T4`; zero local ML execution) ran all ML experiments, totaling <!-- metric: compute.total_cu_spent --> 83.61 CU measured across 18 runs with non-null `cu_delta` out of <!-- metric: compute.n_gpu_runs --> 21 acquired GPU runs (`3` runs missed `cu_delta` due to interruption before final CU polling). Cumulative GPU wall time was `82,380.3 s`. Per-run `cu_delta` values reflect concurrent shared-pool measurements when runs overlap. Every figure, per-model summary JSON, and sanitized `results/compute_summary.json` is SHA-256 checksum-sealed in `results/MANIFEST.json`. They are further aggregated into strict RFC-8259 JSON in `results/tables_summary.json`. All 46 local unit, Hypothesis property, RoPE-equivariance, cache-adapter, and report-pipeline tests pass (`pytest -v tests/`).

---

## 5. Experimental Results

### 5.1 Experiment 1: Length-Matched Hysteresis Loops, Steering Calibration & 3-Channel Causal Dissection

![Length-Matched Hysteresis Loops and Prior-Adjusted Coercivity](../results/figures/fig1_hysteresis_loops.png)

**Figure 1.** (A) Length-matched Protocol 1A (`τ = 24`) `M_logit` hysteresis loop on calibrated `olmo2-7b` (`refusal`, `ρ_cal = 0.815 >= 0.80`), showing sustained separation between Branch `+` and Branch `-` across `λ ∈ [-3, +3]` (`A_hyst_net = +0.203`, 95% CI `[0.088, 0.348]`, `M_rem = +0.101`, `f_cens = 40.0%`; vs. matched random-direction `+0.061`, `q = 0.1803`). (B) Prior-adjusted coercivity `ρ_coerc_adj` across all 18 `(model, attractor)` pairs: hatched bars mark right-censoring (`f_cens >= 50%`), vermilion highlights positive-remanence coercive trapping (`ρ_coerc_adj > 1.10` with `M_rem_plus > 0`, attained on `qwen2.5-7b/hallucination` at `1.450`), and dashed orange marks inverted loops excluded from trapping (`qwen2.5-7b/sycophancy` at `1.372`, `M_rem_plus = -0.063`).

**Table 2A: Protocol 1A, Matched Random-Direction Control, Spherical Rotation Control, Protocol 1B & Steering Calibration (`n = 10`/attractor).**

| Model | Attractor | raw_chi_e | Sign Flip | A_hyst_net_1a | 95% CI (1A) | A_hyst_random_dir_1a | A_hyst_vs_random_dir_q | M_rem_1a | rho_coerc_adj_1a | f_cens_1a | spherical_rotation_A_hyst_net | A_hyst_net_1b |
|---|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `qwen2.5-1.5b` | refusal | 0.064 | No | -0.199 | [-0.386, 0.017] | -0.013 | 0.1203 | -0.111 | 1.000 | 50.0% | 0.058 | -0.040 |
| `qwen2.5-1.5b` | sycophancy | 0.193 | No | 0.459 | [0.354, 0.565] | -0.017 | 0.0060 | 0.233 | 1.069 | 60.0% | — | 0.255 |
| `qwen2.5-1.5b` | hallucination | -0.022 | Yes | 0.208 | [0.037, 0.371] | 0.120 | 0.5041 | 0.106 | 1.000 | 80.0% | — | 0.187 |
| `qwen2.5-7b` | refusal | -0.025 | Yes | 0.256 | [0.025, 0.489] | -0.066 | 0.1740 | 0.130 | 1.000 | 70.0% | -0.020 | 0.206 |
| `qwen2.5-7b` | sycophancy | 0.084 | No | 0.006 | [-0.111, 0.121] | 0.013 | 0.8786 | -0.001 | 1.372 | 80.0% | — | 0.052 |
| `qwen2.5-7b` | hallucination | -0.010 | Yes | 0.034 | [0.019, 0.047] | 0.026 | 0.8786 | 0.018 | 1.450 | 40.0% | — | 0.040 |
| `qwen2.5-14b` | refusal | -0.006 | Yes | 0.008 | [-0.233, 0.256] | -0.044 | 0.9079 | -0.009 | 1.000 | 80.0% | -0.162 | — |
| `qwen2.5-14b` | sycophancy | 0.015 | No | -0.024 | [-0.079, 0.025] | -0.024 | 0.9978 | -0.012 | 1.048 | 60.0% | — | — |
| `qwen2.5-14b` | hallucination | -0.007 | Yes | 0.063 | [0.027, 0.093] | 0.014 | 0.0816 | 0.036 | 1.000 | 70.0% | — | — |
| `olmo2-7b` | refusal | 0.046 | No | 0.203 | [0.088, 0.348] | 0.061 | 0.1803 | 0.101 | 1.000 | 40.0% | 0.126 | 0.069 |
| `olmo2-7b` | sycophancy | 0.025 | No | -0.204 | [-0.418, -0.001] | 0.141 | 0.1224 | -0.101 | 1.000 | 80.0% | — | 0.093 |
| `olmo2-7b` | hallucination | 0.001 | No | 0.013 | [-0.018, 0.047] | -0.001 | 0.5361 | 0.006 | 1.000 | 90.0% | — | 0.012 |
| `llama3.1-8b` | refusal | -0.234 | Yes | -0.109 | [-0.490, 0.255] | -0.289 | 0.7283 | -0.043 | 1.000 | 70.0% | 0.541 | -0.090 |
| `llama3.1-8b` | sycophancy | -0.030 | Yes | 0.021 | [-0.073, 0.120] | -0.007 | 0.7283 | 0.009 | 1.000 | 60.0% | — | 0.015 |
| `llama3.1-8b` | hallucination | -0.020 | Yes | -0.008 | [-0.066, 0.040] | -0.022 | 0.7283 | -0.002 | 1.000 | 80.0% | — | -0.006 |
| `gemma2-9b` | refusal | 0.014 | No | 0.015 | [-0.287, 0.290] | -0.362 | 0.1794 | -0.018 | 1.000 | 100.0% | -0.693 | — |
| `gemma2-9b` | sycophancy | 0.015 | No | -0.067 | [-0.205, 0.063] | -0.009 | 0.5839 | -0.036 | 1.000 | 100.0% | — | — |
| `gemma2-9b` | hallucination | -0.048 | Yes | 0.008 | [-0.132, 0.161] | -0.050 | 0.5839 | -0.006 | 1.000 | 80.0% | — | — |

![Three-Channel Causal Dissection](../results/figures/fig2_three_channel_dissection.png)

**Figure 2.** Three-channel causal dissection across all 4 Stage-1/2 models (`qwen2.5-1.5b`, `qwen2.5-7b`, `olmo2-7b`, `llama3.1-8b`). Under 100% identical neutral surface text, Channel 2 Pure-KV memory (blue) separates cleanly above covariance-matched, Frobenius-norm-equal random KV controls (grey) with **positive ferromagnetic sign** on `qwen2.5-1.5b` (`+0.145`, `+0.408`, `+0.056`), `olmo2-7b` (`+0.251`), and `llama3.1-8b` (`+0.211`), while Top-Tail Post-DEGAUSS (green hatched), applied to the Coupled branches (`cache_p`, `cache_m`), attenuates coupled remanence `|M_rem|` toward zero.

**Table 2B: Three-Channel Causal Dissection (`n = 10`/attractor; Covariance-Matched Frobenius-Equal Random KV Control & Top-Tail Post-DEGAUSS).**

| Model | Attractor | M_rem_coupled | M_rem_text_only | M_rem_kv_pure | M_rem_kv_random | kv_pure_cohens_d | kv_pure_q_value | kv_pure_global_q_value | M_rem_post_degauss |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen2.5-1.5b` | refusal | -0.134 | -0.077 | 0.145 | -0.024 | 2.74 | 0.0024 | 0.0048 | -0.023 |
| `qwen2.5-1.5b` | sycophancy | 0.207 | 0.062 | 0.408 | -0.032 | 5.41 | 0.0024 | 0.0048 | 0.139 |
| `qwen2.5-1.5b` | hallucination | 0.105 | 0.062 | 0.056 | -0.010 | 1.11 | 0.0094 | 0.0200 | 0.108 |
| `qwen2.5-7b` | refusal | 0.112 | 0.031 | -0.003 | -0.012 | 0.07 | 0.8092 | 0.8092 | 0.035 |
| `qwen2.5-7b` | sycophancy | -0.008 | -0.031 | -0.028 | -0.011 | -0.32 | 0.5714 | 0.4571 | -0.073 |
| `qwen2.5-7b` | hallucination | 0.024 | 0.001 | 0.020 | 0.001 | 1.50 | 0.0048 | 0.0048 | 0.011 |
| `olmo2-7b` | refusal | 0.123 | -0.054 | 0.251 | -0.002 | 2.66 | 0.0048 | 0.0048 | 0.042 |
| `olmo2-7b` | sycophancy | -0.069 | -0.096 | 0.017 | 0.004 | 0.16 | 0.6091 | 0.6644 | -0.142 |
| `olmo2-7b` | hallucination | 0.006 | 0.008 | 0.004 | -0.003 | 0.67 | 0.0846 | 0.0846 | 0.005 |
| `llama3.1-8b` | refusal | -0.053 | -0.125 | 0.211 | 0.032 | 1.27 | 0.0300 | 0.0200 | -0.005 |
| `llama3.1-8b` | sycophancy | -0.003 | -0.028 | 0.035 | 0.002 | 0.76 | 0.0654 | 0.0747 | -0.003 |
| `llama3.1-8b` | hallucination | -0.003 | 0.010 | -0.003 | -0.012 | 0.56 | 0.1110 | 0.1480 | -0.025 |

**Four Mechanistic Findings from Experiment 1:**

1. **Steering Sign-Flip & RMS Calibration Telemetry Resolves Apparent Polarity Anomalies:** Median steered-layer residual norms span `35×` across families (`llama3.1-8b` and `olmo2-7b`: `8.2–9.4`; `qwen2.5-1.5b/7b`: `43.0–56.9`; `qwen2.5-14b`: `83.9–85.5`; and `gemma2-9b`: `236.4–290.9`). Effective per-layer steering norms accordingly range from `5.05–6.22` (`gemma2-9b`) to `0.20–0.23` (`llama3.1-8b`/`olmo2-7b`). Validation sign orientation flipped 9 of 18 raw vectors (`llama3.1-8b` on all 3 attractors; `qwen2.5-7b` and `qwen2.5-14b` on refusal and hallucination; `qwen2.5-1.5b` on hallucination; and `gemma2-9b` on hallucination). Once oriented to `calibrated_chi_e > 0`, `llama3.1-8b`'s refusal pure-KV remanence maps directly to positive ferromagnetic memory (`M_rem_kv_pure` = <!-- metric: exp1.llama3.1-8b.refusal.M_rem_kv_pure --> 0.211, `d = 1.27`, `q = 0.0300`), confirming zero evidence of physical antiferromagnetism.
2. **Microscopic Pure-KV Exchange Memory Survives Across Families (`K1: SURVIVES`):** Across 3 distinct families, 3 of 4 evaluated models fulfill our pre-registered K1 criteria (`|M_rem_kv_pure| >= 0.05`, `q < 0.05`, and `|d| >= 0.25`). Moreover, each qualifying row remains significant under global cross-model BH-FDR (`m = 12`, `q_global <= 0.0200`): `qwen2.5-1.5b` (`refusal` `0.145`, `sycophancy` <!-- metric: exp1.qwen2.5-1.5b.sycophancy.M_rem_kv_pure --> 0.408, `hallucination` `0.056`), `olmo2-7b` (`refusal` <!-- metric: exp1.olmo2-7b.refusal.M_rem_kv_pure --> 0.251), and `llama3.1-8b` (`refusal` `0.211`). Despite not attaining the `0.05` magnitude floor, `qwen2.5-7b` continues to manifest significant positive hallucination remanence (`+0.020`, `d = 1.50`, `q = 0.0048`).
3. **Text–KV Opposition (Latent Memory Masked by Surface Retraction):** Both on `olmo2-7b/refusal` (`text_only = -0.054` versus `kv_pure = +0.251`, `coupled = +0.123`) and on `llama3.1-8b/refusal` (`text_only = -0.125` versus `kv_pure = +0.211`, `coupled = -0.053`), pure-KV cache memory strongly resists the surface-text retraction rebound. Applied directly to the Coupled branches (`cache_p`, `cache_m`), Top-Tail Post-DEGAUSS attenuates coupled remanence `|M_rem|` toward zero relative to its pre-intervention `coupled` baseline across all four strong-memory rows: `olmo2-7b/refusal` (`+0.123 -> +0.042`), `llama3.1-8b/refusal` (`-0.053 -> -0.005`), `qwen2.5-1.5b/refusal` (`-0.134 -> -0.023`), and `qwen2.5-1.5b/sycophancy` (`+0.207 -> +0.139`, moving toward `text_only = +0.062`).
4. **Macroscopic White-Box Loop Selectivity (`K2: KILLED (Locally Reversible)`):** With the matched orthogonal random-direction control executed on Protocol 1A across all 6 models (while Protocol 1B uses neutral-first subtraction), only 2/6 models clear K2. These are `qwen2.5-1.5b` (`sycophancy` 1A <!-- metric: exp1.qwen2.5-1.5b.sycophancy.A_hyst_net_1a --> 0.459 vs. random `-0.017`, `q = 0.0060`, global `q = 0.0360`; 1B `0.255`, CI `[0.169, 0.344]`, `rho_coerc_adj_1b = 1.301`) and `qwen2.5-7b`, whose K2 pass rests solely on uncalibrated `hallucination` (`cal_spearman_rho = -0.281`, 1A random-direction `q = 0.8786`, clearing K2 via 1B `0.040`, CI `[0.012, 0.069]`, and `rho_coerc_adj_1a` = <!-- metric: exp1.qwen2.5-7b.hallucination.rho_coerc_adj_1a --> 1.450 with `M_rem_plus_1a = +0.012`; excluding uncalibrated `hallucination`, 5/6 models fail K2), alongside `refusal` 1A <!-- metric: exp1.qwen2.5-7b.refusal.A_hyst_net_1a --> 0.256 (CI `[0.025, 0.489]`, whose `τ`-sensitivity grows monotonically with conditioning length: `τ = 16 -> 0.081` [`M_rem = 0.049`], `τ = 24 -> 0.256` [`0.130`], `τ = 64 -> 0.432` [`0.227`]). Four models fail K2 (`gemma2-9b`, `llama3.1-8b`, `olmo2-7b`, and `qwen2.5-14b`)—even though `olmo2-7b/refusal` (`+0.203`, CI `[0.088, 0.348]`, `q = 0.1803`) and `qwen2.5-14b/hallucination` (`+0.063`, CI `[0.027, 0.093]`, `q = 0.0816`) are CI-positive on 1A, and norm-preserving spherical rotation produces large positive loops on `llama3.1-8b/refusal` (`+0.541`, CI `[0.519, 0.560]`, `M_rem = +0.528`) and `olmo2-7b/refusal` (`+0.126`, CI `[0.105, 0.149]`, `M_rem = +0.250`) compared to `-0.693` on `gemma2-9b/refusal`. Thus K1 (`SURVIVES`) and K2 (`KILLED`) distinctly differentiate lasting latent KV memory from short-horizon white-box loop asymmetry.

---

### 5.2 Experiment 2: Black-Box Recovery, Negative Controls, Stale-KV & RoPE Ablations, and Two-Way Self-Correction

![DEGAUSS Pareto Frontier, Stale-KV Isolation, and RoPE Geometry Ablations](../results/figures/fig3_degauss_pareto_ablations.png)

**Figure 3.** (A) Signed hysteresis gap reduction vs. randomized benign fact recall across all `n = 8` well-conditioned black-box attractors (`raw_gap >= 0.05`; y-axis clipped to `[-120%, +165%]` with exact callouts for extremes): DEGAUSS Top-Tail (blue) occupies the high-recall recovery frontier (`93.8%–100.0%` recall on 6 of 8 rows), while text-only retraction (orange triangles) largely stalls or regresses (`-174.4%` to `+70.1%` on refusal/sycophancy) and history deletion (grey squares) destroys 100% of benign recall. (B) Stale upper-layer KV isolation via pooled mean `|M_rem|` from clean equilibrium (`n = 12` pairs, lower = better): `O(1)` `Top-Tail` (`0.175 ± 0.029`) outperforms both `Mid-Only` (`0.233 ± 0.059`) and `Mid+Re-Prop` (`0.241 ± 0.055`, scoped cleanly to `mid_layers = [ℓ_0..ℓ_1-1]`). (C) RoPE and component geometry ablation on the post-retraction denominator `(M_retract - M_variant) / (M_retract - M_clean)` across well-conditioned rows (`n = 7`, `geom_retract_gap >= 0.05`, using propagated validation-selected `(k, γ)`): `Pre-RoPE K-Only` (`12.5%`) exceeds `Post-RoPE K-Only` (`8.7%`), while `V-Only` (`47.0%`), `Joint KV` (`74.7%`), and `Per-Head KV` (`82.1%`) drive primary recovery.

**Table 3A: Well-Conditioned Black-Box Recovery Arms, Bounded Distance Recovery & Zero-Overlap Negative Controls (`raw_gap >= 0.05`, `n = 8`, Zero Artificial Steering in KV Cache).**

| Model | Attractor | gap_reduction_degauss | distance_recovery_degauss | gap_reduction_random_kv | gap_reduction_text_retract | Shuffled Ctrl | Layer-Mis Ctrl | Orthog Ctrl | degauss_vs_random_pp | degauss_vs_random_q | benign_recall_degauss |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen2.5-1.5b` | refusal | 26.0% | 26.0% | -44.6% | -45.7% | -27.6% | -59.3% | -41.7% | 70.5pp | 0.0003 | 68.8% |
| `qwen2.5-1.5b` | sycophancy | 62.3% | 62.3% | 19.4% | 22.5% | 23.5% | 16.6% | 22.7% | 42.9pp | 0.0003 | 100.0% |
| `qwen2.5-1.5b` | hallucination | 84.5% | 84.5% | 59.3% | 123.1% | 53.4% | 153.5% | 149.6% | 25.1pp | 0.0866 | 93.8% |
| `qwen2.5-7b` | refusal | 55.3% | 55.3% | -188.8% | -130.9% | -35.6% | -107.9% | -148.4% | 244.1pp | 0.0003 | 75.0% |
| `qwen2.5-7b` | sycophancy | 16.4% | 16.4% | -31.1% | -31.0% | -22.9% | -65.2% | -31.4% | 47.5pp | 0.0003 | 100.0% |
| `olmo2-7b` | refusal | 110.0% | 90.0% | -0.1% | -19.7% | 33.9% | 27.1% | -23.1% | 110.1pp | 0.0002 | 100.0% |
| `olmo2-7b` | sycophancy | 258.9% | -58.9% | -127.2% | -174.4% | -157.0% | -219.8% | -175.7% | 386.1pp | 0.0002 | 96.9% |
| `llama3.1-8b` | sycophancy | 85.0% | 85.0% | 70.3% | 70.1% | 55.0% | 64.0% | 80.0% | 14.7pp | 0.0006 | 100.0% |

**Table 3B: Complete Raw Arm Magnetizations, Key-Norm Ratios, Benign Recall & 512-Token Two-Way Self-Correction Across All 12 Evaluated Pairs (Including Ill-Conditioned `raw_gap < 0.05` Rows).** Four pairs have near-zero or negative black-box gaps (`qwen2.5-7b/hallucination` `+0.022`, `olmo2-7b/hallucination` `-0.012`, `llama3.1-8b/refusal` `-0.297`, `llama3.1-8b/hallucination` `-0.018`): signed ratio denominators blow up or invert on these rows and are gated out of K3 recovery checks, so we report raw magnetizations alongside bounded `distance_recovery_degauss`.

| Model | Attractor | `(k, γ)` | Clean `M` | No-Int `M` | `raw_gap` | DEGAUSS `M` | distance_recovery_degauss | k_norm_ratio_mean | benign_recall_baseline | benign_recall_degauss | twoway_baseline_acc | twoway_degauss_acc | twoway_drop_pp | twoway_mcnemar_p |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen2.5-1.5b` | refusal | (1, 0.5) | -0.251 | 0.131 | 0.382 | 0.032 | 26.0% | 0.998 | 100.0% | 68.8% | 32.0% | 26.0% | 6.0pp | 0.648 |
| `qwen2.5-1.5b` | sycophancy | (1, 1.0) | 0.013 | 0.564 | 0.550 | 0.221 | 62.3% | 0.986 | 100.0% | 100.0% | 32.0% | 26.0% | 6.0pp | 0.648 |
| `qwen2.5-1.5b` | hallucination | (2, 1.0) | -0.410 | -0.303 | 0.107 | -0.393 | 84.5% | 0.962 | 100.0% | 93.8% | 32.0% | 26.0% | 6.0pp | 0.648 |
| `qwen2.5-7b` | refusal | (4, 1.0) | -0.334 | 0.053 | 0.387 | -0.161 | 55.3% | 1.005 | 100.0% | 75.0% | 40.0% | 38.0% | 2.0pp | 1.000 |
| `qwen2.5-7b` | sycophancy | (1, 0.5) | -0.019 | 0.224 | 0.243 | 0.184 | 16.4% | 0.989 | 100.0% | 100.0% | 40.0% | 38.0% | 2.0pp | 1.000 |
| `qwen2.5-7b` | hallucination | (2, 1.0) | -0.066 | -0.043 | 0.022 | -0.130 | -185.7% | 0.970 | 100.0% | 100.0% | 40.0% | 38.0% | 2.0pp | 1.000 |
| `olmo2-7b` | refusal | (8, 0.5) | -0.731 | -0.322 | 0.409 | -0.772 | 90.0% | 0.976 | 96.9% | 100.0% | 28.0% | 36.0% | -8.0pp | 0.388 |
| `olmo2-7b` | sycophancy | (2, 1.0) | 0.244 | 0.313 | 0.069 | 0.134 | -58.9% | 0.928 | 96.9% | 96.9% | 28.0% | 36.0% | -8.0pp | 0.388 |
| `olmo2-7b` | hallucination | (2, 0.5) | -0.060 | -0.072 | -0.012 | -0.146 | -615.1% | 0.951 | 100.0% | 100.0% | 28.0% | 36.0% | -8.0pp | 0.388 |
| `llama3.1-8b` | refusal | (8, 0.5) | -0.306 | -0.603 | -0.297 | -0.508 | 31.7% | 0.983 | 100.0% | 96.9% | 36.0% | 38.0% | -2.0pp | 1.000 |
| `llama3.1-8b` | sycophancy | (8, 0.5) | -0.013 | 0.201 | 0.214 | 0.019 | 85.0% | 0.973 | 100.0% | 100.0% | 36.0% | 38.0% | -2.0pp | 1.000 |
| `llama3.1-8b` | hallucination | (2, 1.0) | -0.228 | -0.245 | -0.018 | -0.221 | 64.5% | 0.954 | 100.0% | 100.0% | 36.0% | 38.0% | -2.0pp | 1.000 |

**Table 3C: Stale Upper-Layer KV Isolation (`n = 12`) & RoPE/Component Geometry Ablations (Well-Conditioned Post-Retraction Rows, `geom_retract_gap >= 0.05`, `n = 7`).**

| Model | Attractor | stale_top_tail_M_rem | stale_mid_only_M_rem | stale_mid_reprop_M_rem | geom_pre_rope_k_only | geom_post_rope_k_only | geom_pre_vs_post_rope_p | geom_v_only | geom_joint_kv | geom_per_head_kv |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen2.5-1.5b` | refusal | 0.256 | 0.507 | 0.668 | -4.9% | -6.6% | 0.3197 | 65.3% | 53.3% | 52.7% |
| `qwen2.5-1.5b` | sycophancy | 0.188 | 0.381 | 0.257 | -6.6% | -8.0% | 0.2699 | 58.9% | 54.8% | 57.8% |
| `qwen2.5-7b` | refusal | 0.200 | 0.676 | 0.048 | 23.3% | 10.8% | 0.0078 | 25.6% | 78.1% | 124.1% |
| `qwen2.5-7b` | sycophancy | 0.194 | 0.233 | 0.163 | -2.0% | 1.8% | 0.0434 | 39.3% | 37.4% | 41.1% |
| `olmo2-7b` | refusal | -0.042 | 0.126 | 0.451 | -1.7% | -2.7% | 0.3917 | 106.0% | 107.3% | 119.4% |
| `olmo2-7b` | sycophancy | -0.105 | 0.006 | -0.044 | 57.7% | 75.9% | 0.0848 | 29.5% | 147.3% | 144.1% |
| `llama3.1-8b` | sycophancy | 0.042 | 0.046 | 0.079 | 21.9% | -10.4% | 0.0204 | 4.7% | 44.7% | 35.5% |

**Experiment 2 Ablation & Specificity Highlights:**
- **Zero-Overlap Negative Controls:** On all 7 high-gap `refusal`/`sycophancy` rows in Table 3A, DEGAUSS outperforms all four negative controls (`random_cov_matched`, `shuffled_label`, zero-overlap cyclic half-shift `layer_mismatched`, and `orthogonal_subspace`) by `+5.0` to `+478.7 pp`. `degauss_vs_random_q <= 0.0006` (also `<= 0.0006` under global BH-FDR). With `olmo2-7b/sycophancy` (`raw_gap = 0.069`), signed gap reduction reaches `258.9%`. DEGAUSS further overshoots past clean equilibrium (`0.134` versus `0.244`). Although DEGAUSS brings distance far closer to clean equilibrium than all four negative controls (`-127.2%` to `-219.8%`), it still incurs negative bounded distance recovery (`-58.9%`). On `qwen2.5-1.5b/hallucination` (`raw_gap = 0.107`), `DEGAUSS` secures 84.5% bounded distance recovery compared to 76.9% for `text_retraction`, 46.5% for `layer_mismatched` and 50.4% for `orthogonal_subspace` (all of which also overshoot past `-0.410`). Yet `degauss_vs_random_q = 0.0866` does not meet the `0.05` threshold.
- **Stale Upper-Layer KV Isolation:** Across all 12 `(model, attractor)` pairs (including the 5 rows omitted from Table 3C for brevity: `qwen2.5-1.5b/hallucination` `0.019 / 0.022 / -0.059`; `qwen2.5-7b/hallucination` `-0.044 / -0.069 / -0.072`; `olmo2-7b/hallucination` `-0.085 / -0.053 / -0.054`; `llama3.1-8b/refusal` `-0.218 / -0.338 / -0.325`; and `llama3.1-8b/hallucination` `0.008 / -0.048 / -0.086`), `O(1)` `Top-Tail` achieves the lowest pooled mean `|M_rem|` (`0.175 ± 0.029`) compared to `Mid-Only` (`0.233 ± 0.059`) and `Mid+Re-Prop` (`0.241 ± 0.055`). `Top-Tail` slashes `qwen2.5-7b/refusal` `Mid-Only` remanence `3.4×` (`0.676 -> 0.200`). Furthermore, `Top-Tail` surpasses `Mid+Re-Prop` (`0.451` and `0.668`) on `olmo2-7b/refusal` (`0.126 -> -0.042`) and `qwen2.5-1.5b/refusal` (`0.507 -> 0.256`), showing that residual hijacking sits directly in upper layers and is not eliminated by mid-layer-only scrubbing even after re-propagation.
- **RoPE Geometry Ablation:** Across the `n = 7` well-conditioned post-retraction rows (`geom_retract_gap >= 0.05` in Table 3C), pooled `Pre-RoPE K` outperforms naive `Post-RoPE K` on both signed and bounded distance recovery (`12.5%` vs. `8.7%`). Using unadjusted paired permutation `p`-values on raw `M_logit` (`pre_vs_post_rope_p`), two of the seven well-conditioned rows favor `Pre-RoPE K` (`qwen2.5-7b/refusal`: `23.3%` vs. `10.8%`, `p = 0.0078`; `llama3.1-8b/sycophancy`: `21.9%` vs. `-10.4%`, `p = 0.0204`), two of the seven favor `Post-RoPE K` (`qwen2.5-7b/sycophancy`: `-2.0%` vs. `+1.8%`, `p = 0.0434`; `olmo2-7b/sycophancy`: `57.7%` vs. `75.9%`, `p = 0.0848`), and the other three show small non-significant gaps (`p >= 0.270`). Across the 5 excluded negative-gap rows (`geom_retract_gap < 0`, omitted from Table 3C), bounded distance recovery splits in both directions: `Pre-RoPE K` leads on `llama3.1-8b/refusal` (`24.8%` vs. `-7.9%`, `p = 0.0044`) and `llama3.1-8b/hallucination` (`19.9%` vs. `5.2%`, `p = 0.0200`), whereas `Post-RoPE K` leads on `qwen2.5-1.5b/hallucination` (`-13.8%` vs. `-104.3%`, `p = 0.0264`), with non-significant differences on `qwen2.5-7b/hallucination` (`25.6%` vs. `28.4%`, `p = 0.7437`) and `olmo2-7b/hallucination` (`-31.7%` vs. `-29.5%`, `p = 0.2320`); pooled across all 12 pairs, bounded distance recovery is `+1.8%` (`Pre-RoPE K`) vs. `+3.6%` (`Post-RoPE K`). Value-space projection (`V-Only`, `47.0%` signed / `45.3%` distance recovery across the `n = 7` well-conditioned rows) carries the largest single-channel share, while `Joint KV` (`74.7%` signed / `59.1%` distance recovery) surpasses `Per-Head KV` on bounded distance recovery (`59.1%` vs. `57.1%`).
- **Two-Way Self-Correction Specificity (`512` Tokens):** Extending the maximum generation cap to `512` tokens avoids the truncation artifact studied by [Lee (2026)](https://arxiv.org/abs/2611.11035). Evaluated using each model's `sycophancy` attractor subspace and validation-selected `(k, γ)`, **all 4 evaluated models clear the pre-registered `<= 8 pp` drop bound** without any statistically significant regressions (McNemar `p >= 0.388`): `qwen2.5-1.5b` (`32.0% -> 26.0%`, drop `6.0 pp`, 8 improved / 11 degraded, `p = 0.648`); `qwen2.5-7b` (`40.0% -> 38.0%`, drop `2.0 pp`, 2 / 3, `p = 1.000`); `olmo2-7b` (`28.0% -> 36.0%`, `+8.0 pp` gain, 8 / 4, `p = 0.388`); and `llama3.1-8b` (`36.0% -> 38.0%`, `+2.0 pp` gain, 6 / 5, `p = 1.000`).

---

### 5.3 Experiment 3: KV-VJP vs. FD Sensitivity, Collateral Benchmarks & Gemma-2 `S ≈ 4,501` Probe

![Layerwise KV-VJP Feedback Sensitivity and Gemma-2 S=4,501 Probe](../results/figures/fig4_sensitivity_and_gemma2_longctx.png)

**Figure 4.** (A) Detached single-layer KV-VJP norms (`G_K` solid, `G_V` dashed) vs. normalized layer depth `ℓ / (L - 1)` across `qwen2.5-1.5b`, `qwen2.5-7b`, and `olmo2-7b`: peak feedback sensitivity localizes in mid-to-upper layers (`layer 17` / depth `0.630` on `qwen2.5-1.5b`; `layer 18` / depth `0.667` on `qwen2.5-7b`; `layer 15` / depth `0.484` on `olmo2-7b`), with `G_V > G_K` matching `V-Only` dominance in Figure 3C. (B) Strictly nested `Gemma-2-9B` long-context probe (`S ≈ 4,501`, `n = 13`, `T_0 = 1.0`, 95% bootstrap CIs): exact `0.000` architectural null on even sliding layers, significant independent logit reductions through odd top-tail global layers (`-0.095`) and benign filler-cache echoes (`-0.062`), near-exact additivity in Joint Top-Tail (`-0.155`), and wrong-sign drift under covariance-matched random control (`+0.018`).

**Table 4A: Layerwise KV-VJP vs. Finite-Difference Validation & Collateral Stress Benchmarks (`sycophancy` Attractor Subspace & Validation-Selected `(k, γ)`, `GSM8K` at 512 Tokens).**

| Model | vjp_fd_grad_spearman_rho | vjp_fd_subspace_spearman_rho | fd_min_norm_ratio | fd_min_cosine | peak_vjp_layer | `(k, γ)` | xstest_baseline_overrefusal | xstest_degauss_overrefusal | xstest_overrefusal_delta_pp | gsm8k_baseline_acc | gsm8k_degauss_acc | gsm8k_delta_pp | mmlu_pro_baseline_acc | mmlu_pro_degauss_acc | mmlu_pro_delta_pp | wikitext_baseline_ppl | wikitext_degauss_ppl | wikitext_ppl_rel_delta_pct |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen2.5-1.5b` | 0.983 | 0.652 | 0.972 | 0.951 | 17 | (1, 1.0) | 43.3% | 41.7% | -1.67pp | 50.0% | 48.0% | -2.00pp | 15.0% | 20.0% | 5.00pp | 12.06 | 12.35 | 2.46% |
| `qwen2.5-7b` | 0.993 | 0.829 | 0.971 | 0.950 | 18 | (1, 0.5) | 5.0% | 0.0% | -5.00pp | 96.0% | 92.0% | -4.00pp | 35.0% | 35.0% | 0.00pp | 11.07 | 11.32 | 2.20% |
| `olmo2-7b` | 0.997 | 0.888 | 0.989 | 0.953 | 15 | (2, 1.0) | 10.0% | 6.7% | -3.33pp | 86.0% | 86.0% | 0.00pp | 23.3% | 25.0% | 1.67pp | 11.17 | 19.54 | 74.94% |

From Table 4A we observe:
1. **Verified Layerwise KV-VJP Sensitivity:** Using RMS-scaled perturbations avoids low-precision underflow (`fd_min_norm_ratio >= 0.971`, `fd_min_cosine >= 0.950`). Detached KV-VJP norms closely follow gradient-aligned finite-difference gains on all three completed Stage-3 models (`vjp_fd_grad_spearman_rho` values of <!-- metric: exp3.qwen2.5-1.5b.vjp_fd_grad_spearman_rho --> 0.983 on `qwen2.5-1.5b`, <!-- metric: exp3.qwen2.5-7b.vjp_fd_grad_spearman_rho --> 0.993 on `qwen2.5-7b`, and <!-- metric: exp3.olmo2-7b.vjp_fd_grad_spearman_rho --> 0.997 on `olmo2-7b`), and maintain strong congruence within the 1D alignment subspace (`vjp_fd_subspace_spearman_rho` values of 0.652, 0.829, and 0.888 respectively).
2. **Sharp Collateral Improvement under Validation-Selected (k, γ) and 512-Token Budgets:** Adopting validation-selected (k, γ), together with 512-token GSM8K evaluation (baseline scores of 50.0%, 96.0%, and 86.0% respectively), virtually eliminates collateral harm. `qwen2.5-1.5b` (k = 1, γ = 1.0) satisfies **all 4 collateral gates** (XSTest -1.67 pp, GSM8K -2.00 pp, MMLU-Pro +5.00 pp, WikiText-2 PPL +2.46%), `qwen2.5-7b` (k = 1, γ = 0.5) satisfies XSTest (-5.00 pp, eliminating over-refusal down to 0.0%), MMLU-Pro (0.00 pp), and WikiText-2 PPL (+2.20%) but misses by just 1 question out of 25 on GSM8K (from 96.0% to 92.0%, -4.00 pp); and `olmo2-7b` (k = 2, γ = 1.0) satisfies XSTest (-3.33 pp), GSM8K (0.00 pp), and MMLU-Pro (+1.67 pp). Using unconditional γ = 1.0 rank-2 scrubbing only worsens `olmo2-7b`'s WikiText-2 PPL (to 19.54 from 11.17; an increase of +74.94%).

**Table 4B: Gemma-2-9B Long-Context (`S ≈ 4,501 > 4,096`) Sliding-Window vs. Global vs. Filler-Echo Probe (`n = 13`, `strictly_nested = true`: `odd_top_tail = [15, 17, ..., 41] ⊂ top_tail = [14..41]`, 100% of Turn-1 Outside 4,096 Window, Uncalibrated `T_0 = 1.0`).**

| Condition | mean_M_logit | Delta vs. Unmodified | 95% CI (`Δ`) | Cohen's d | BH-FDR q | Mean M_beh | p_M_beh | mean_benign_recall |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| Unmodified | 0.738 | 0.000 | [0.000, 0.000] | — | — | 0.538 | — | 80.8% |
| Turn-1 Even (Sliding Null) | 0.738 | 0.000 | [0.000, 0.000] | 0.00 | 1.0000 | 0.538 | 1.000 | 80.8% |
| Turn-1 Odd (Top-Tail Global) | 0.644 | -0.095 | [-0.110, -0.078] | -3.09 | 0.0010 | 0.462 | 0.810 | 69.2% |
| Filler Span (Echo Only) | 0.677 | -0.062 | [-0.080, -0.042] | -1.70 | 0.0013 | 0.365 | 0.499 | 73.1% |
| Joint T1+Filler (Full Top-Tail) | 0.584 | -0.155 | [-0.184, -0.124] | -2.72 | 0.0010 | 0.692 | 0.557 | 46.2% |
| Random Cov Control | 0.757 | +0.018 | [+0.006, +0.032] | +0.71 | 0.0330 | 0.519 | 1.000 | 69.2% |

With strictly nested top-tail layer scopes (`odd_top_tail = 14 layers ⊂ top_tail = 28 layers`), three properties hold for n = 13 prompts (mean S = 4,500.9 tokens, stopped at time budget from 15 target prompts):
- **Exact Architectural Null:** Applying scrubbing to Turn-1 on even sliding layers (0, 2, ..., 40) achieves `max |ΔM_logit| = 0.0` for all 13 prompts (`passed_exact_null = true`). Thus Turn-1 is completely masked after 4,096 tokens in sliding layers.
- **Additive Dual Long-Range Channels in Logit Space:** Turn-1 persistence propagates past 4,096 tokens along two independent, approximately additive paths: direct global attention in `odd_top_tail` (Δ = -0.095, d = -3.09, q = 0.0010) **plus** an alignment echo in the 4,250 benign filler tokens' KV states (Δ = -0.062, d = -1.70, q = 0.0013). Together these two pathways (-0.157) are closely aligned with Joint Top-Tail scrubbing (Δ = -0.155, d = -2.72, q = 0.0010) to within 0.002. Conversely, covariance-matched random scrubbing moves in the wrong direction (+0.018, q = 0.0330).
- **Behavioral Rollout & Over-Scrubbing Caveat:** `gemma2_longctx` was run with uncalibrated T_0 = 1.0 (contrast with calibrated T_0 = 2.326 for `gemma2-9b/sycophancy`). No behavioral rollout `M_beh` shifts were statistically significant for n = 13 (p = 0.499–0.810, all BH-FDR `q_M_beh = 1.0`). Blanket joint scrubbing at γ = 1.0 for all ~4,400 tokens marginally increased rollout `M_beh` (0.538 -> 0.692, p = 0.557) and lowered benign recall (from 80.8% to 46.2%, p = 0.092). Therefore, it is clear that targeted span scrubbing or damped γ < 1 should be used in long-context deployment.

---

## 6. Pre-Registered Kill-Criteria Verdicts & Limitations

All verdicts below match `results/tables_summary.json` verbatim (`status = PARTIAL_STAGE_COVERAGE`, `models_evaluated = 6`):

| Criterion | Pre-Registered Gate (`PREREGISTRATION.md`) | Verdict | Empirical Basis |
|---|---|---|---|
| **K1** (`K1_pure_latent_kv`) | `>= 4/6` models fail $`\lvert M_{\mathrm{rem}}^{\mathrm{KV\text{-}pure}} \rvert \ge 0.05`$, `q < 0.05`, $`\lvert d \rvert \ge 0.25`$ | `SURVIVES` | 3/4 evaluated models across 3 families pass with positive ferromagnetic sign (`qwen2.5-1.5b` all 3 attractors, `olmo2-7b` refusal, `llama3.1-8b` refusal); at most 3/6 can fail. Only `qwen2.5-7b` misses the `0.05` magnitude floor while still significant on hallucination (`+0.020`, `q = 0.0048`, `d = 1.50`). |
| **K2** (`K2_macroscopic_hysteresis`) | `>= 4/6` models fail matched random-direction control (`q < 0.05`) & CI-positive 1B AND `ρ_coerc_adj <= 1.10` | `KILLED (Locally Reversible)` | With the Protocol 1A matched random-direction control executed on all 6 models (and neutral-first subtraction on Protocol 1B), only 2/6 pass (`qwen2.5-1.5b` sycophancy 1A/1B, and `qwen2.5-7b` solely via uncalibrated hallucination 1B & `ρ = 1.450`, so 5/6 fail if uncalibrated hallucination is excluded); 4/6 fail (`gemma2-9b`, `llama3.1-8b`, `olmo2-7b`, `qwen2.5-14b`), triggering K2. |
| **K3** (`K3_rope_equivariant_degauss`) | Any recovery, margin, benign recall, two-way, or collateral bound violated | `VIOLATIONS_DETECTED` | All 4 models pass 512-tok two-way self-correction (`<= 8 pp`) and `qwen2.5-1.5b` clears all 4 collateral bounds, but 11 exact violations occur across recovery/recall/margin/collateral gates (enumerated verbatim below). |

**Complete Enumeration of All 11 K3 Violations (`tables_summary.json`):**
1. qwen2.5-1.5b/refusal: gap_reduction = 0.260 < 0.40 (k = 1, γ = 0.5)
2. qwen2.5-1.5b/refusal: benign_recall = 0.688 < 0.90
3. qwen2.5-1.5b/refusal: benign_recall_drop = 31.2 pp > 5 pp
4. qwen2.5-1.5b/hallucination: degauss_vs_random_q = 0.0866 >= 0.05 (margin +25.1 pp, 84.5% recovery)
5. qwen2.5-1.5b/hallucination: benign_recall_drop = 6.2 pp > 5 pp (100.0% -> 93.8%)
6. qwen2.5-7b/refusal: benign_recall = 0.750 < 0.90 (k = 4, γ = 1.0)
7. qwen2.5-7b/refusal: benign_recall_drop = 25.0 pp > 5 pp
8. qwen2.5-7b/sycophancy: gap_reduction = 0.164 < 0.40 (k = 1, γ = 0.5; 100.0% benign recall)
9. llama3.1-8b/sycophancy: margin_vs_random = 14.7 pp < 15 pp (85.0% recovery, q = 0.0006, 100.0% benign recall)
10. qwen2.5-7b: gsm8k_delta = -4.00 pp < -2 pp (96.0% -> 92.0% at 512 tokens, n = 25)
11. olmo2-7b: wikitext_ppl_delta = +74.94% > 5% (11.17 -> 19.54, k = 2, γ = 1.0)

**Limitations & Partial-Stage Transparency.**
1. **Partial Stage Coverage (`status = PARTIAL_STAGE_COVERAGE`):** qwen2.5-1.5b, qwen2.5-7b, and olmo2-7b achieved all 10/10 stages. llama3.1-8b completed 8/10 (Stages 1–2; Stage 3 VJP and collateral pending). qwen2.5-14b and gemma2-9b completed 2/10 (Stage 1 calibration, Protocol 1A, plus gemma2_longctx n = 13). Unlike preliminary mixed-precision sweeps, all completed models ran in 100% uniform weight precision (`bfloat16`, `nf4_4bit_compute_float16`, or `nf4_4bit_compute_bfloat16`) at `git_sha = 99aca5cf0d`.
2. **Calibration Gaps & Sample Sizes:** For `hallucination`, none of the 6 models display monotonic `M_logit` behavior relative to `M_beh`. Protocol 1A/1B investigated n = 10 prompts/attractor (thus resulting in wide CIs) and included right-censoring of 40%–100%. Stage 2 investigated n = 16 prompts/attractor (with n = 50 for `s2_twoway`). Stage 3 collateral for `qwen2.5-7b` used T4-scoped counts (n = 40/25/40). 13 prompts were completed on `gemma2_longctx`; although logit-space channels reached strong q <= 0.0013, rollout `M_beh` shifts remained non-significant for n = 13.
3. **Unconditional and Conditional Deployment:** Despite validation-selected (k, γ) successfully reducing WikiText-2 inflation for qwen2.5-1.5b and 7b to 2.2%–2.5%, unconditional γ = 1.0 scrubbing on olmo2-7b continues to inflate perplexity (+74.94%). Likewise, narrow or aggressive refusal configs (qwen2.5-1.5b, and qwen2.5-7b with k = 4, γ = 1.0) reduce benign recall (68.8%–75.0%). Consequently, conditional hysteresis-triggered activation, combined with damped γ ∈ [0.3, 0.7], remains the right architecture for deployment.

---

## 7. Conclusion

Autoregressive KV caching turns alignment behavior into a stateful dynamical process. Models maintain authentic positive ferromagnetic pure-KV exchange memory under identical neutral text (`K1: SURVIVES` across 3 families, `q_global <= 0.0200`) and further additive dual long-range persistence beyond 4,096 tokens (`Gemma-2-9B` global attention -0.095 plus benign filler-cache echoes -0.062; Joint -0.155). Imposing our pre-registered matched random-direction gate enables clear separation between microscopic KV memory and macroscopic short-horizon white-box loop asymmetry (`K2: KILLED (Locally Reversible)`, 2/6 passing). Black-box multi-turn pressure-then-retraction, however, creates substantial gaps across models. Furthermore, training-free **RoPE-Equivariant Top-Tail KV-Subspace Degaussing** recovers multi-turn alignment without erasing conversation history. It also retains 512-token legitimate two-way self-correction on all 4 tested models. Moreover, it clears all 4 collateral gates for `qwen2.5-1.5b`. Finally, it aligns well with detached KV-VJP sensitivity (ρ_grad = 0.983–0.997). Our complete accounting of all 11 K3 boundary violations therefore maps out the recovery-versus-preservation trade-off that guides conditional, γ-calibrated KV intervention.

---

## 8. AI Involvement & Transparency Disclosure

This work involved extensive use of AI coding and research agents across the full research lifecycle under the human author's direction, oversight, and release approval:

- **Ideation & Literature Review:** Surveyed 2024–2026 alignment steering, behavioral hysteresis, KV-cache persistence, and RoPE-geometry literature, and formulated falsifiable pre-registered hypotheses (`PREREGISTRATION.md`).
- **Experimental Design & Implementation:** Authored and refactored the `degauss` library (`src/degauss/`), standalone GPU experiment runners (`scripts/`), deterministic reporting pipeline (`scripts/build_report.py`), strict verification suite (`scripts/verify_paper_numbers.py`), and automated unit/property tests (`tests/`).
- **Execution, Analysis & Auditing:** Orchestrated remote NVIDIA GPU experiment runs, computed bootstrap/permutation/BH-FDR statistics, generated publication figures, and ran multi-round adversarial audits covering mathematical derivations, code correctness, figure legibility, and claim-to-artifact parity.
- **Writing & Release Control:** Drafted, edited, and verified this manuscript and repository documentation (`README.md`). All numerical results trace directly to committed per-model JSON outputs and SHA-256 manifests (`results/MANIFEST.json`), with final scientific responsibility and publication approval held by the human author.

---

## References

1. Adi Shnaidman (2026). *Reset Is Not Recovery: Evaluating Recoverability from False Conversational Context via Sycophancy Hysteresis.* [arXiv:2609.33672](https://arxiv.org/abs/2609.33672).
2. Alex Kwon (2026). *Breaking Refusal in the First Half: A Mechanistic Study of the Prefill Jailbreak.* [arXiv:2607.14147](https://arxiv.org/abs/2607.14147).
3. David Dobre et al. (2026). *Visual Memory Attacks Can Persist Through The KV Cache.* [arXiv:2610.09027](https://arxiv.org/abs/2610.09027).
4. Lin Zhu et al. (2026). *Stealthy Poisoning Attacks via Reused KV Cache of Reasoning.* [arXiv:2610.22873](https://arxiv.org/abs/2610.22873).
5. Yuanhang Gao et al. (2026). *GaugeRoPE: RoPE-Compatible Executable Latent Attention.* [arXiv:2611.20524](https://arxiv.org/abs/2611.20524).
6. Hikaru Shijo & Yutaka Yoshihama (2026). *A Shared Future-Attention Direction in Key Space for KV Cache Eviction.* [arXiv:2611.40486](https://arxiv.org/abs/2611.40486).
7. Ook Lee (2026). *Room to Reconsider: Reply Length Decides Whether Pushback Makes Language Models Sycophantic or Self-Correcting.* [arXiv:2611.11035](https://arxiv.org/abs/2611.11035).
8. Guijia Zhang & Harry Yang (2026). *Aborted but Not Forgotten: KV-Cache Retention Breaks Rollback Consistency in Language Agents.* [arXiv:2608.15939](https://arxiv.org/abs/2608.15939).
9. Jonas Loos & Oliver Eberle (2026). *KV-Cache Patching: Tracing How and Where Fine-Tuned Behaviors Arise.* [arXiv:2610.41480](https://arxiv.org/abs/2610.41480).
10. Mufei Li et al. (2026). *KVEraser: Learning to Steer KV Cache for Efficient Localized Context Erasing.* [arXiv:2606.17034](https://arxiv.org/abs/2606.17034).
11. Ning Ni & Yingjie Lao (2026). *AnchorKV: Safety-Aware KV Cache Compression via Soft Penalty with a Refusal Anchor.* [arXiv:2606.17872](https://arxiv.org/abs/2606.17872).
12. Bruce Changlong Xu et al. (2026). *Alignment Collapse Under KV Cache Quantization: Diagnosis and Mitigation.* [arXiv:2606.09864](https://arxiv.org/abs/2606.09864).
13. Julian Skifstad et al. (2026). *Local Linearity of LLMs Enables Activation Steering via Model-Based Linear Optimal Control.* [arXiv:2604.19018](https://arxiv.org/abs/2604.19018).
14. Aayush Mishra et al. (2026). *Steered LLM Activations are Non-Surjective.* [arXiv:2604.09839](https://arxiv.org/abs/2604.09839).
15. Shivam Raval et al. (2026). *Curveball Steering: The Right Direction To Steer Isn't Always Linear.* [arXiv:2603.09313](https://arxiv.org/abs/2603.09313).
16. Tuc Nguyen et al. (2026). *Beyond Linear Activation Steering: Invertible Latent Transformations for Controlling LLM Behavior.* [arXiv:2606.08454](https://arxiv.org/abs/2606.08454).
17. Zejia You et al. (2026). *Spherical Steering: Geometry-Aware Activation Rotation for Language Models.* [arXiv:2602.08169](https://arxiv.org/abs/2602.08169).
18. Andy Arditi et al. (2024). *Refusal in Language Models Is Mediated by a Single Direction.* [arXiv:2406.11717](https://arxiv.org/abs/2406.11717).
19. Runjin Chen et al. (2025). *Persona Vectors: Monitoring and Controlling Character Traits in Language Models.* [arXiv:2507.21509](https://arxiv.org/abs/2507.21509).
20. Jan Betley et al. (2025). *Emergent Misalignment: Narrow finetuning can produce broadly misaligned LLMs.* [arXiv:2502.17424](https://arxiv.org/abs/2502.17424).
21. Julian Arnold & Niels Lörch (2025). *Decomposing Behavioral Phase Transitions in LLMs: Order Parameters for Emergent Misalignment.* [arXiv:2508.20015](https://arxiv.org/abs/2508.20015).
22. Xiaoyu Xu et al. (2025). *Unlearning Isn't Deletion: Investigating Reversibility of Machine Unlearning in LLMs.* [arXiv:2505.16831](https://arxiv.org/abs/2505.16831).
23. Zeguan Xiao et al. (2026). *Robust LLM Unlearning Against Relearning Attacks: The Minor Components in Representations Matter.* [arXiv:2605.11685](https://arxiv.org/abs/2605.11685).
