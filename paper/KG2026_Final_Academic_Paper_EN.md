# Risk-Constrained Macro-Speculative Inference for Chest Radiology Report Factual Verification
### From Lightweight Distributional Drafting to Conflict-Aware Selective Large-Model Verification

**Course Project**: *Knowledge Graphs and Cognitive Intelligence (Fall 2026)* — Open Research Track  
**Compute Platform**: Single NVIDIA Tesla V100-SXM2-16GB · Unified Native `libllama.so` / `libmtmd.so` & PyTorch Framework  
**Code & Reproducibility Repository**: https://github.com/Mrapple051108/cxr-macro-speculative-verification  

---

## Abstract

Large language models (LLMs) can perform fine-grained factual error verification for chest X-ray (CXR) reports, yet exhaustive per-report verification incurs high computational cost, and comparative advantages shift across distributions and modalities. We propose **Task-Level Macro-Speculative Verification (`Draft–Gate–Sparse–Verify`)**, letting a lightweight predictor handle routine reports while escalating high-risk cases to conflict-aware LLM verification under an explicit positive-excess-loss budget.

First, on `11,307` strictly patient-disjoint MIMIC-CXR-derived subjects, we upgrade a `110M` biomedical encoder into a single-forward multi-task **distributional drafter** trained with anti-shortcut proxy supervision and dual-teacher distillation (`Gemma4:E4B` and `MedGemma2:E4B` raw digit logits), deriving median counts, ranking expectations, and 83.3rd-percentile omission counts from one distribution. Second, we lock report-level acceptance thresholds on `600` independent calibration patients via tie-safe finite-grid Conformal Risk Control (CRC, $B_L=5.0, \epsilon=0.015$). Third, only escalated reports trigger on-demand `RadGraph` 7-attribute assertion graphs with separated Hungarian alignment (`G3`), verified in-process via native `libllama.so` batched template injection blended with an online original-`CREPE` anchor ($\lambda=0.8$). Finally, we independently extend the framework to reference-free frontal CXR verification.

We evaluate quality and single-V100 runtime through **one unified `bs=1` executable `G3` end-to-end pipeline** across **100% of all three full queues** (`locked_test_1200` `n=1,200`, `MIMIC-300` `n=300`, `RadEvalX` `n=100`, saving `2,200` auditable per-sample records including calibration). On `1,200` held-out in-distribution patients, isolated standalone drafting achieves `MAE = 0.0635` (`4.66 ms`, `214.19 pairs/s`, `1,313 MiB` / `1.28 GiB` polled peak VRAM); risk gating escalates `45` reports (`96.25%` acceptance), significantly cutting error to `MAE = 0.0600` (`p_boot = 0.0070`, Holm-adjusted `0.0070`; `Micro-F1@0.5 = 0.8909`, `Macro-AP = 0.9203`, `Brier = 0.0338`) with `R+ = 0.0066 ≤ 0.015`, outperforming same-budget naive entropy/risk-head gates (`p_boot = 0.0001`) and 1,000-draw random escalation (`100%` win rate, `p_mc = 0.001`), and remaining robust after removing all duplicates and label noise (`n = 1,167, p = 0.0102`); stratified analysis reveals that net gains concentrate on unseen lexical Rule Set B zero-error false-alarm suppression (`Bank B +0.0089, p = 0.0002`, with all 21 zero-error escalations from Bank B vs. `Bank A −0.0019`) and single-error correction while multi-error mixtures slightly trail drafting. Live full-queue execution at the exact `45`-escalation operating point cuts mean latency from `185.42 ms` to `10.77 ms` (`5.39 → 92.77 pairs/s`, **`17.21×`**, `7,217 MiB` peak VRAM; conservative same-session Stage 6 46-esc baseline `12.32 ms / 81.11 pairs/s / 15.04×`; **`23.23×`** on `MIMIC-300`; **`4.04×`** on `RadEvalX`). In knowledge-graph ablations, full `G3` significantly beats no-graph verification on full `locked_test_1200` (`0.2094 → 0.2015, p = 0.0008`) and real radiologist `RadEvalX` (without prior `0.3098 → 0.2725, p = 0.0090`; with A0 prior `0.2664 → 0.2396, p = 0.0280`), where unmatched positive entities drive count-MAE gains (`0.2531`) while full `G3`'s `Macro-AP` lift over `G3b` (`0.6100 → 0.7830`) stems mainly from rare `LOC (n=2)` and `SEV (n=1)` (`0.7400 → 0.7370` across the 4 non-rare classes; `G3+A0` lifts 4-class AP to `0.8060`). Under OOD `RadEvalX`, frozen thresholds overshoot (`R+ = 0.0512`) and omission cost trails always-verify; in the independent 1,000-patient reference-free CXR task, medical fusion lifts `AP` (`0.8735 → 0.8911`, `OM +14.04` pts) whereas zero-shot 4B VLMs show no consistent review gain. Licensing provenance and clinical external validity of the third-party MIMIC-CXR derivative require verification prior to clinical use.

**Keywords**: Chest Radiology Report Verification; Task-Level Macro-Speculative Inference; Risk-Controlled Model Cascades; Assertion-Conflict Knowledge Graph; Structured LLM Inference; Reference-Free Image–Text Verification

---

## 1. Introduction

### 1.1 The Accuracy–Compute Dilemma in Clinical Report Verification

Automated chest X-ray (CXR) report generation is increasingly integrated into clinical drafting workflows, yet candidate reports commonly exhibit six categories of factual clinical errors: false prediction (`FP`), omission (`OM`), location/laterality error (`LOC`), severity error (`SEV`), false prior comparison (`FC`), and omitted prior comparison (`OC`) [1, 2]. Surface n-gram metrics (BLEU, ROUGE) miss polarity inversions and anatomical mismatches, whereas invoking an LLM for exhaustive structured verification on every report requires `2.5–3.6 s/pair` on a single V100-16GB GPU, blocking high-throughput hospital quality assurance.

By contrast, lightweight biomedical encoders such as 110M original `CREPE-BiomedBERT` [3] run in under `5 ms` per forward pass, yet degrade noticeably in count accuracy and category detection on longer reports, institutional shifts, and omission-heavy radiologist benchmarks (`RadEvalX`). The central deployment challenge is therefore: **can a lightweight predictor verify the vast majority of routine reports at millisecond speed while escalating only high-risk cases to an LLM verifier under an explicit risk constraint?**

### 1.2 Core Idea, Architecture Overview, and Reader Quick-Guide

Classical token-level speculative decoding [4] drafts tokens with a small model and verifies them in parallel with a target model to preserve exact token distributions. In structured radiology verification, however, the primary bottleneck is not long free-text decoding, but **repeating expensive entity-graph extraction, prompt prefill, and multi-category judgment on every report**. Appendix B confirms in a 2×2 factorial experiment that token-level speculative decoding degrades latency when paired with concise structured outputs.

We therefore lift speculation to the report level via **Task-Level Macro-Speculative Verification (`Draft–Gate–Sparse–Verify`)**:

> **Core Definition**: We define macro-speculation as report-level selective computation at the intersection of selective prediction, risk-controlled model cascades, and learning to defer. A lightweight predictor outputs full structured error count distributions and uncertainty signals; an independently calibrated gate decides whether to accept the draft directly or escalate to an LLM verifier. Two boundaries are explicit: (1) **"acceptance"** solely means adopting the lightweight predictor and skipping LLM verification—**it never indicates clinical sign-off or approval for patient release**; (2) our statistical objective controls excess task risk relative to a fixed verification baseline—**we make no claim of exact output-distribution equivalence with the target LLM or lossless token-level rejection sampling**.

**Quick-Guide: How Does This System Verify a Report?**

- **1. Lightweight Error Predictor (`Draft`)**: A 110M biomedical encoder predicts discrete count distributions and uncertainty across six clinical error categories (`~4.5–4.9 ms/pair` live stage timing).
- **2. Report-Level Risk Gate (`Gate`)**: Using an independently calibrated threshold, the gate decides whether to accept the draft or escalate the report.
- **3. On-Demand Knowledge Conflict Extraction (`Sparse`)**: **Only for escalated reports**, `RadGraph` extracts clinical entities and relations to build an assertion-level conflict subgraph.
- **4. Heterogeneous LLM Verifier (`Verify`)**: An in-process native batched-template engine re-evaluates all six categories on escalated reports.

Throughout the paper, we compare three execution modes: **drafter only**, **always verify all six categories**, and **risk-controlled selective verification (cascade)**. When reading plots and tables: lower is better (`↓`) for count `MAE`, omission `Cost(5)`, and latency; higher is better (`↑`) for `AP`, `F1`, `AUROC`, `Kendall τ_b`, and effective throughput.

#### Table 1: Quick Reference for the Six Chest Radiology Clinical Error Categories

| Code | Category Name | Concrete Clinical Example |
| :---: | :--- | :--- |
| **`FP`** | False Prediction / Finding | Candidate reports "right pleural effusion" when reference evidence shows none |
| **`OM`** | Omission | Reference documents "pneumothorax", omitted by candidate |
| **`LOC`** | Location / Laterality Error | Pathology is in the left lower lobe, misreported as right lung |
| **`SEV`** | Severity Error | Mild cardiomegaly misreported as severe |
| **`FC`** | False Prior Comparison | Candidate claims "improved compared to prior" without supporting evidence |
| **`OC`** | Omitted Prior Comparison | Reference notes "decreased effusion since prior", omitted by candidate |

Figure 1 illustrates the four-stage text verification workflow and visually separates the independent reference-free frontal CXR extension below.

```mermaid
flowchart TB
    subgraph TEXT["Primary Task: Reference-Based Text Verification (with Independent CRC Risk Calibration)"]
        direction LR
        IN["Reference + Candidate Report"] --> D["1. Lightweight Predictor (~4.5–4.9 ms)"]
        D --> G{"2. Report Risk Gate"}
        G -->|"Fast Accept 96.25% (1,155/1,200)"| OUT["Final Error Counts & Categories"]
        G -->|"Escalate 3.75% (45/1,200)"| S["3. On-Demand Conflict Graph"]
        S --> V["4. LLM 6-Category Verification"]
        V --> OUT
    end
    subgraph CXR["Independent Multimodal Extension: Reference-Free Frontal CXR (Does NOT Share Text CRC)"]
        direction LR
        I1["Frontal CXR + Candidate Report"] --> I2["Medical Vision–Text Fusion (10.6 ms)"] --> I3["4 Observable Errors + Prior Unknown"] --> I4["Independent Visual Gain & VLM Audit"]
    end
```

*Figure 1: Report-level selective verification framework and independent CXR extension. The primary path verifies reference-based text reports by predicting 6-category error distributions upfront and invoking conflict-graph extraction plus LLM verification solely on escalated reports (acceptance proportions from the 1,200-case quality split; stage timing from live runtime tests); the bottom dashed block shows the independent reference-free frontal CXR task.*

### 1.3 Research Questions and Main Contributions

This study answers three focused research questions along one unified spine:
- **RQ1 (Drafter Quality & Cross-Domain Transfer)**: Can large-scale anti-shortcut proxy supervision and reliability-weighted dual-teacher distillation strengthen a 110M lightweight predictor without training or fine-tuning on target radiologist labels (while disclosing that `RadEvalX` participated in earlier exploratory model screening)?
- **RQ2 (Risk-Controlled Cascades, Conflict Graphs & Single-GPU Efficiency)**: When integrating finite-sample CRC gating, on-demand `RadGraph` assertion-conflict graphs, and native batched template verification on a single GPU, what accuracy, risk, and throughput profiles arise across in-distribution and distribution-shifted regimes?
- **RQ3 (Reference-Free CXR Extension & Relative Capability Reversal)**: When extending the same paradigm to frontal CXR image–report verification without reference reports, which error categories gain from medical visual evidence, and how effectively do zero-shot VLMs serve as verifiers?

Our three core contributions are:
1. **Large-Scale Distributional Drafting & Unconfounded 5-Rung Distillation Attribution (Draft)**: Using 11,307 strictly patient-disjoint clinical subjects, our 110M distributional drafter cuts in-distribution count `MAE` from `0.2581` to `0.0635` (`Macro-AP = 0.9226`, `Micro-F1 = 0.8805`) and improves zero-target-training transfer on `RadEvalX` (`Mean/Median MAE = 0.2785 / 0.2550`); adding an **unfiltered single-teacher control** completes an unconfounded 5-rung causal ladder revealing that `RadEvalX` expected-MAE gains stem from dense soft-logit distillation (`p = 0.0001`) and avoiding aggressive teacher error filtering (`p = 0.0004`), whereas adding the second medical teacher significantly improves `IU dev_500` (`p = 0.0001`) and reliability weighting recovers `locked_test` Mean MAE (`p = 0.0130`) with lowest `Brier (0.06706)`.
2. **Unified Executable Risk Cascade, KG Mechanism Dissection & Exact Full-Queue Efficiency (Gate + Sparse + Verify)**: With a complete finite-grid proof and tie-safe CRC implementation ($B_L=5.0$) on 600 independent patients, **one unified `bs=1` executable `G3` pipeline at the exact 45-escalation (`96.25%`) operating point** jointly delivers quality and full-queue V100 timing (`1,200 / 300 / 100` items, polled peak VRAM, and `2,200 + 600` auditable per-sample records with count, rank, probability, `G0`, and per-sample KG signals): `MAE = 0.0600` (`p_boot = 0.0070`, Holm `0.0070`; `Micro-F1 = 0.8909`, `Brier = 0.0338`; deduplicated/denoised `n = 1,167, p = 0.0102`), cutting exact 45-esc live latency `185.42 → 10.77 ms` (`92.77 pairs/s`, **`17.21×`**; same-session Stage 6 46-esc baseline `15.04×`); on knowledge graphs, capacity-parity (`[:6]`) 2×2 factorial, greedy/entity-only ablations, and zero-LLM intrinsic audits (`RadEvalX` omission `ρ = 0.745, AUROC = 0.890`, total `AUROC = 0.926`) scope unmatched positive entities as the primary count-MAE driver and rare-class hits / `G3+A0` (`AP4 = 0.8060`) as the attribute-edge regime.
3. **Reference-Free Frontal CXR Extension & Capability Boundary (Multimodal Extension)**: Restricting visual prediction to four image-observable categories `{FP, OM, LOC, SEV}` plus an explicit `Prior Comparison Not Assessable` state, we demonstrate on 1,000 unseen patients that 15k `BiomedCLIP` fusion yields significant visual gains (`ΔAP = +0.0175`, $p=0.0020$; `OM +14.04` pts, `FP +4.04` pts) and strong image-shuffle sensitivity (`ΔAP = +0.0365`, $p=0.0002$), whereas zero-shot 4B VLMs on a 120-case slice (`AP 0.731–0.734`) fail to establish a reliable verification advantage over the fine-tuned drafter.

---

## 2. Related Work

### 2.1 Radiology Report Factual Verification and Structured Error Counting
Chest report verification has moved from surface n-gram overlap to clinical entity–relation extraction (`RadGraph` [5]), clinical error taxonomies (`ReXVal` [1]), and fine-grained medical LLM auditing (`RadEval` [2]). `CREPE` [3] regresses six error counts with BiomedBERT at millisecond speed but exhibits limited calibration and ranking on longer or omission-dense reports. Domain-adapted medical LLMs (`MedGemma` [6]) provide stronger reasoning at multi-second single-GPU latency.

### 2.2 Knowledge Conflict Modeling and Medical Image–Text Consistency
Assertion-level extraction (concept–anatomy–polarity–laterality–severity) offers interpretable symbolic evidence [5, 7], and dummy-node Hungarian alignment surfaces explicit polarity and attribute discrepancies. In reference-free settings, biomedical vision–language encoders (`BiomedCLIP` [8], `MedSigLIP` [9]) enable direct radiograph–report verification, yet proxy benchmarks often retain text shortcuts and seldom isolate visually unobservable prior comparisons.

### 2.3 Model Cascades, Selective Prediction, and Risk Control
Selective prediction [10], learning to defer [11], and model cascades [12] optimize cost–quality trade-offs across heterogeneous models. Conformal Risk Control (CRC) [13] and Learn-then-Test [14] furnish finite-sample expected risk bounds for bounded monotone losses under exchangeability. How risk-controlled cascades behave when large-scale fine-tuning lets lightweight drafters surpass zero-shot verifiers in-distribution—while capability reverses again under OOD clinical annotation shifts—remains under-characterized in radiology verification.

### 2.4 Speculative Decoding and Efficient Structured LLM Inference
Token-level speculative decoding [4] accelerates long free-form generation while preserving output distributions. For fixed-schema JSON extraction, constrained decoders (GBNF [15], XGrammar [16]) mask vocabularies token by token. Batched template prefill with direct raw-digit logit extraction inside `libllama.so` provides an engine-level optimization complementary to report-level selective computation.

---

## 3. Methodology: Task-Level Macro-Speculative Verification

### 3.1 Problem Formulation, Output Space, and Exact Risk Decomposition

Given input $x_i = (E_i, C_i)$ pairing clinical evidence $E_i$ (reference report $R_i$ in text verification, or frontal radiograph $I_i$ in reference-free verification) with candidate report $C_i$, the lightweight predictor $D_\theta$ outputs structured count distributions, presence probabilities, and uncertainty features $D_\theta(x_i) = (\hat{\mathbf{y}}_i^D, \mathbf{p}_i^D, \mathbf{r}_i^D)$. Using scalar risk score $s(x_i)$ and threshold $\tau$, the gate outputs binary acceptance $A_\tau(x_i) = \mathbf{1}[s(x_i) \le \tau] \in \{0, 1\}$, triggering conflict graph construction $G_i$ and verifier $V_\phi(x_i, G_i, \mathcal{S}_i)$ strictly when $A_\tau(x_i) = 0$:
$$\hat{\mathbf{y}}_i^{\pi} = \begin{cases} \hat{\mathbf{y}}_i^D, & A_\tau(x_i) = 1 \text{ (accept draft)} \\ \hat{\mathbf{y}}_i^V, & A_\tau(x_i) = 0 \text{ (escalate to verifier)} \end{cases}$$

Our system objective minimizes expected end-to-end latency subject to an excess risk budget $\epsilon$ relative to fixed verifier baseline $V$:
$$\min_{\theta,\phi,\pi}\ \mathbb{E}\!\Big[T_D(X) + T_{\text{gate}}(X) + \big(1 - A_\tau(X)\big)\big(T_G(X) + T_V(X, \mathcal{S})\big)\Big] \quad \text{s.t.}\quad R_{\text{task}}(\pi) - R_{\text{task}}(V) \le \epsilon$$

**Risk Decomposition and Escalated Review Value**: Defining per-report loss difference $d_i = \ell(D_i, Y_i) - \ell(V_i, Y_i)$ and acceptance rate $C_\tau = P(A_\tau=1)$, net excess risk over always-verify decomposes identically as:
$$R_\pi - R_V = \mathbb{E}[A_\tau d_i] = \underbrace{\mathbb{E}\!\big[A_\tau (d_i)_+\big]}_{R_+\ \text{positive excess loss from acceptance}} - \underbrace{\mathbb{E}\!\big[A_\tau (-d_i)_+\big]}_{R_-\ \text{error reduction from better drafts}}$$
Relative to deploying the standalone drafter $D$, the overall error reduction contributed by verification equals:
$$\Delta_{\text{review}} = R_D - R_\pi = (1 - C_\tau)\,G_{\text{review}}, \qquad G_{\text{review}} = \mathbb{E}[\ell_D - \ell_V \mid A_\tau = 0]$$
where $G_{\text{review}}$ is the **mean correction gain per escalated report**. Verification therefore improves upon standalone drafting if and only if $G_{\text{review}} > 0$ on escalated cases.

### 3.2 Lightweight Distributional Drafter and Reliability Dual-Teacher Distillation (Draft)

We upgrade `gihuncho/crepe-biomedbert` (110M) into a single-forward multi-task **distributional drafter** exposing three parallel heads from shared encoder vector $\mathbf{h}_i \in \mathbb{R}^{768}$:
1. **6×6 Discrete Count Distribution Head**: outputs per-category count probabilities $p_{i,c}^S(k)$ over $k \in \{0,\dots,5\}$ and cumulative distributions $F_{i,c}^S(k) = \sum_{j=0}^k p_{i,c}^S(j)$;
2. **6-D Presence Head**: predicts binary error presence $p_{i,c}^{\text{exist}}$ regularized for consistency with $1 - p_{i,c}^S(0)$;
3. **6-D Residual Risk Head**: regresses $|\mathbb{E}[Y_{i,c}^S] - y_{i,c}|$ via `SmoothL1` loss to provide native uncertainty features.

**Decoupled Triple Decisions**: Under asymmetric omission cost $C_w(\hat{y}, y) = (\hat{y}-y)_+ + w(y-\hat{y})_+$ ($w \ge 1$), the Bayes-optimal count is the conditional quantile $\hat{y}_w^\star = F^{-1}\!\big(\frac{w}{1+w}\big)$ (`50%` median for $w=1$; `83.3%` quantile for $w=5$). One `4.5 ms` forward pass yields:
- **Median Count (Primary MAE Estimator)**: $\min\{k \in \{0,\dots,5\} : F_{i,c}^S(k) \ge 0.5\}$; throughout this paper, **median-count MAE** denotes taking the median of each category's predicted distribution and then averaging absolute errors across all reports and categories;
- **Expected Count (Ranking & Secondary MAE)**: $\mu_{i,c}^S = \sum_{k=0}^{5} k\,p_{i,c}^S(k)$, summed across six categories for report-level total-error ranking (`Kendall τ_b`);
- **83.3rd Percentile Omission Count**: $\min\{k \in \{0,\dots,5\} : F_{i,\text{OM}}^S(k) \ge 5/6\}$, targeting fivefold underestimation cost `Cost(5)`.

**Reliability-Weighted Dual-Teacher Distillation**: Across the `21,500` mixed-source training pairs (`20,000` MIMIC-derived + `1,500` IU-Xray), we cache **raw `6×6` digit logits** from `Gemma4:E4B` and `MedGemma2:E4B` (without student shrinkage) on **`4,000` MIMIC pairs plus all `1,500` IU-Xray pairs (`5,500` teacher-cached pairs total)**. Letting $\mu_{i,c,t}^T = \sum_{k=0}^{5} k\,p_{i,c,t}^T(k)$ denote teacher $t$'s expected count on slot $(i, c)$, its reliability weight is:
$$\omega_{i,c,t} = \mathbf{1}\!\big[|\mu_{i,c,t}^T - y_{i,c}| \le 1.25\big] \cdot \exp(-2.0\,\hat{R}_{c,t}) \cdot \exp\!\big(-1.5\,\mathrm{JSD}(p_{i,c,\text{G4}}^T, p_{i,c,\text{MG2}}^T)\big)$$
where $\hat{R}_{c,t}$ is teacher $t$'s prior category MAE computed strictly on the `5,500` teacher-cached **training** pairs (`4,000` MIMIC + `1,500` IU-Xray, zero dev/test exposure) against proxy labels, and $\mathrm{JSD}$ is inter-teacher divergence; teachers contradicting controlled ground truth beyond `1.25` receive zero weight, and whenever $\omega_{i,c,\text{G4}} + \omega_{i,c,\text{MG2}} > 1$ on a slot, weights are normalized by their sum so total dual-teacher weight never exceeds `1`. To eliminate confounding between teacher count and error-filtering policy, §5.2 includes both an **unfiltered single-teacher control** ($\omega_{i,c,\text{G4}}=1.0, \omega_{i,c,\text{MG2}}=0$ across all 5,500 pairs) and an **equal-weight dual-teacher control** ($\omega_{i,c,\text{G4}}=\omega_{i,c,\text{MG2}}=0.5$). The composite loss combines discrete cross-entropy, ordinal CDF loss, presence BCE, consistency regularization, risk regression, reliability-weighted KL distillation ($T_d=1.8,\ \gamma_{\text{KD}}=0.30$), and source-domain retention regularization ($\zeta=0.12$):
$$\mathcal{L} = \mathcal{L}_{\text{count}} + 0.3\mathcal{L}_{\text{ord}} + 0.5\mathcal{L}_{\text{exist}} + 0.1\mathcal{L}_{\text{consist}} + 0.2\mathcal{L}_{\text{risk}} + \gamma_{\text{KD}}\mathcal{L}_{\text{KD}}^{\text{rel}} + \zeta\mathcal{L}_{\text{retain}}$$

### 3.3 Independently Calibrated Finite-Sample Conformal Risk Control (Gate)

Because raw loss differences $\ell_D - \ell_V$ are not monotone, we define bounded monotone **positive excess loss**:
$$L_i(\tau) = \mathbf{1}[s(x_i) \le \tau]\cdot \min\!\big(B_L,\ (\ell(D_i, Y_i) - \ell(V_i, Y_i))_+\big)$$
The scalar risk score $s(x_i)$ uses solely 36 drafter-only features (per-category means, risk-head outputs, entropies, presence probabilities, summary statistics, and log lengths—**zero `RadGraph` dependency**), fitted via Ridge regression to predict $(\ell_D - \ell_V)_+$ on the development and risk-fitting splits (`1,200 + 600` cases). Distributional drafter and discrete verifier predictions have bounded support $[0, 5]$ (scalar original `CREPE` uses non-negative truncation $\ge 0$), and positive excess loss is explicitly truncated via $\min(B_L, \cdot)$ with $B_L = 5.0$ so $L_i(\tau) \in [0, B_L]$ holds unconditionally. On the strictly patient-disjoint calibration split (`cal_risk_600`, $n=600$), our tie-safe implementation (`crc_tie_safe_threshold`) evaluates feasibility atomically at each unique sorted score in $\mathcal{T}_{\text{cal}} = \{-\infty\} \cup \mathrm{unique}(\{s(x_i)\}_{i=1}^n)$ (accepting all ties $\le u$ together, falling back to $\tau^\star = -\infty$ if infeasible) to lock:
$$\tau^\star = \max\left\{\tau \in \mathcal{T}_{\text{cal}}:\ \frac{1}{n+1}\left(\sum_{i=1}^n L_i(\tau) + B_L\right) \le \epsilon\right\}$$
At $n=600, B_L=5.0, \epsilon=0.015$, finite-sample correction $B_L/(n+1) \approx 0.00832$ (`55.5%` of budget) constrains empirical calibration positive excess risk to $\hat{R}_+ \le (601\times 0.015 - 5.0)/600 \approx 0.00669$.

**Complete Finite-Grid Exchangeability Proof**: Because $L_i(\tau) = \mathbf{1}[s(x_i)\le \tau]\cdot a_i$ ($a_i \in [0, B_L]$) is non-decreasing in $\tau$ (avoiding any left-continuity ambiguity from negating $\tau$), hold the drafter, fixed verifier, and risk scorer $s(\cdot)$ fixed and assume $\{(X_i, Y_i)\}_{i=1}^{n+1}$ are exchangeable. On the augmented finite grid $\mathcal{T}_{n+1} = \{-\infty\} \cup \{s(X_i)\}_{i=1}^{n+1}$, define the permutation-symmetric auxiliary threshold
$$\widetilde{\tau} = \max\left\{\tau \in \mathcal{T}_{n+1}:\ \sum_{i=1}^{n+1} L_i(\tau) \le (n+1)\epsilon\right\}$$
Since $L_{n+1}(\tau^\star) \le B_L$, the definition of $\tau^\star$ implies $\sum_{i=1}^{n+1} L_i(\tau^\star) \le \sum_{i=1}^n L_i(\tau^\star) + B_L \le (n+1)\epsilon$ with $\tau^\star \in \mathcal{T}_{\text{cal}} \subseteq \mathcal{T}_{n+1}$, hence $\tau^\star \le \widetilde{\tau}$. By monotonicity of $L_{n+1}(\cdot)$ and permutation symmetry of $\widetilde{\tau}$ across the $n+1$ exchangeable points:
$$\mathbb{E}\!\big[L_{n+1}(\tau^\star)\big] \le \mathbb{E}\!\big[L_{n+1}(\widetilde{\tau})\big] = \mathbb{E}\!\left[\frac{1}{n+1}\sum_{i=1}^{n+1} L_i(\widetilde{\tau})\right] \le \epsilon$$
This guarantee holds strictly in **marginal expectation** over the joint exchangeable draw of calibration and one test point—it does **not** cover per-report worst-case error, accepted-subset conditional risk ($R_+/C_\tau$), distribution-shifted OOD cohorts, or asymmetric omission `Cost(5)`. Escalation gating is strictly decoupled from clinical significant-omission alerting.

### 3.4 On-Demand Assertion-Level Knowledge Conflict Graphs (Sparse)

Running `RadGraph` unconditionally (`14.6–22.4 ms`) creates an Amdahl bottleneck at high acceptance rates. We defer graph extraction to the conditional branch: **strictly when $A_\tau(x_i)=0$ escalates a report**, `RadGraph` merges modifier chains onto observation heads with sentence-local scoping to form 7-attribute clinical assertions $a = (\text{concept}, \text{anatomy}, \text{laterality}, \text{polarity}, \text{severity}, \text{uncertainty}, \text{temporal})$ (`concept` canonicalized across core CXR synonyms; `uncertainty` combining `OBS-U` labels and hedging patterns; `temporal` scoped to `{current, improved, worsened, unchanged}`).

**Separated Hungarian Alignment & Edge Cost**: To align opposing-polarity or mismatched-laterality assertions for the same finding, the bipartite cost matrix uses **concept and anatomy exclusively** (omitting polarity, laterality, severity, uncertainty, and temporal attributes):
$$c(r, c) = 0.80\,d_{\text{con}}(r, c) + 0.20\,d_{\text{anat}}(r, c)$$
where $d_{\text{con}} = 0$ if canonical concepts match else $1 - \text{Jaccard}$, and $d_{\text{anat}} = 0.35$ if either anatomy is `unspecified` else $1 - \text{Jaccard}$, padded with dummy rejection cost $\tau_{\text{match}}=0.65$ (engineering heuristic, not grid-tuned). Matched pairs are then scored across five conflict types (false/omitted/polarity-flip, laterality/location mismatch, severity mismatch, uncertainty mismatch, and temporal comparison discrepancy) and serialized as compact conflict context injected into the verifier prompt.

- **Clinical Example**: When reference text states *"Small left pleural effusion"* and candidate text states *"No pleural effusion"*, an escalated report triggers on-demand `RadGraph`, aligning both assertions on `pleural effusion` and injecting explicit edge `POLARITY_FLIP(pleural effusion, left)` into the verifier prompt.
- **Verifier Blending & Intra-Verification Category Selection**: For verified category $c$, the fixed-reference verifier computes $\hat{y}_{i,c}^V = \lambda\,\hat{y}_{i,c}^{\text{LLM}} + (1-\lambda)\,\hat{y}_{i,c}^{\text{A0}}$ ($\lambda=0.8$ primary; $\lambda=1.0$ verifier-only) with Poisson-derived presence probability $1 - \exp(-\hat{y}_{i,c}^V)$. Our primary mode verifies all six categories (`Full6`), compared in §5.7 (Table 10c) against rule-based gating `E3a` ($m_{i,c}=\mathbf{1}[\hat{y}_{i,c}^{\text{A0}}>0.08 \lor G_{i,c}>0]$, falling back to $\hat{y}_{i,c}^{\text{A0}}$ when unselected) and learned 49-feature gating (`NativeL5`).

### 3.5 In-Process Native Batched Template Verification (Verify)

Linking `libllama.so` directly in C++, our batched template injection engine (`L3`) eliminates token-by-token JSON syntax decoding:
1. Static system prefixes reuse KV states via warm prefix caching;
2. Each category's deterministic JSON key plus a **canonical post-colon single space** (preventing zero-space first-slot digit probability collapse; Appendix C) is batch-prefilled into `llama_batch` in one forward pass to read untruncated `'0'..'5'` digit logits;
3. Discrete count tokens are appended sequentially to preserve cross-category autoregressive conditioning (Appendix C confirms parallel history removal degrades MAE), deriving count medians, ranking expectations, and 83.3rd percentile omission counts in `~29 μs` CPU post-processing.

### 3.6 Reference-Free Frontal CXR Multimodal Extension

When reference reports are unavailable ($E_i = I_i$, single current frontal radiograph + candidate report $C_i$):
1. **Four Observable Categories + Explicit `Not Assessable` State**: Because a single frontal radiograph cannot independently verify prior comparisons (`FC / OC`), the visual predictor covers strictly `{FP, OM, LOC, SEV}` plus overall error presence, paired with an explicit `Prior Comparison Not Assessable` binary head.
2. **Lightweight Vision–Text Fusion Drafter**: Frozen `BiomedCLIP` (ViT-B/16, 224×224; compared against generic `ConvNeXt-Tiny-384`) embeddings $\mathbf{h}_V$ and fine-tuned `BiomedBERT` text embeddings $\mathbf{h}_T$ project into a shared 384-D LayerNorm space with symmetric fusion $[\mathbf{h}_V', \mathbf{h}_T', \mathbf{h}_V' \odot \mathbf{h}_T', |\mathbf{h}_V' - \mathbf{h}_T'|]$ and a residual MLP. Single-study component latency sums to **`10.56 ms`** (`6.40 ms` vision + `3.86 ms` text + `0.30 ms` fusion; cost ratio `0.0246` vs. `429.5 ms` zero-shot `MedGemma2` VLM). **Importantly, the multimodal branch independently evaluates visual gains and VLM boundaries and does not share the text `cal_risk_600` CRC pipeline.**

---

## 4. Datasets, Protocol, and Control-Variable Design

### 4.1 Data Provenance, Patient-Disjoint Splitting, and Evidence Tiers

Official PhysioNet restricted access to `ReXVal` and official `MIMIC-CXR` remained pending during this study. Large-scale proxy experiments were constructed from a third-party public Kaggle derivative of MIMIC-CXR (15,000 patients, 52,434 reports, 86,565 paired radiographs). Excluding 312 patients from historical `MIMIC-300` (300 patients) and the longitudinal graph cohort (12 patients), filtering for complete `FINDINGS` and `IMPRESSION` sections (28–165 words, $\le 3$ `___` tokens) yielded **11,307 clean patients**, split strictly patient-disjoint (`seed=2026`) into `train=7,707`, `dev=1,200`, `cal_prob=600`, `cal_risk=600`, and `locked_test=1,200`.

**Exact Cross-Task Patient Pool Mapping**: Reference-based text and reference-free CXR splits draw from the same 11,307 clean patients with programmatically asserted zero overlap between any two distinct splits or with the 312 excluded historical patients. Specifically, the CXR calibration split (`b_cal_1000`) samples 1,000 frontal-CXR patients from the union `cal_prob_600 ∪ cal_risk_600` (`497` from `cal_prob_600` + `503` from `cal_risk_600`), maintaining zero overlap with train, dev, and locked test. Tables 2a and 2b summarize all splits and exact cross-task patient mapping.

#### Table 2a: Dataset Splits, Patient Isolation, and Evidence Tiers

| Task | Split Name | Unique Patients / Groups | Pairs / Studies | Supervision / Labeling | Training / Selection? | Primary Role & Validity Scope |
| :--- | :--- | :---: | :---: | :--- | :---: | :--- |
| Text | Text Train *(nested 2k/8k/20k)* | 7,707 pts | 20,000 pairs | Proxy Rule Set A (+4,000 dual-teacher logits) | Yes (Train) | Drafter scaling & distillation |
| Text | IU-Xray Mixed Train | 1,500 report grps | 1,500 pairs | Proxy + 1,500 dual-teacher logits | Yes (Train) | Cross-source hybrid (`21.5k`; grouped by report) |
| Text | Text Dev (`dev_1200`) | 1,200 pts | 1,200 pairs | 50% Rule Set A + 50% Held-Out Set B | Yes (Select/Fit) | Early stopping, anti-shortcut & risk fitting |
| Text | Risk Fitting (`cal_prob_600`) | 600 pts | 600 pairs | 50% Rule Set A + 50% Held-Out Set B | Yes (Fit) | Risk-score Ridge regression fitting |
| Text | Risk Calibration (`cal_risk_600`) | 600 pts | 600 pairs | 50% Rule Set A + 50% Held-Out Set B | Threshold $\tau^\star$ only | Independent finite-sample CRC calibration |
| Text | **Locked In-Dist. Test (`locked_test_1200`)** | 1,200 pts | 1,200 pairs | 50% Rule Set A + 50% Held-Out Set B | **No (Frozen)** | Full ID quality, risk & full-queue `1,200` live timing |
| Text | Historical Proxy (`MIMIC-300`) | 300 *(isolated)* | 300 pairs | Independent multi-error rule proxy (74w) | No (Frozen) | Cross-config proxy & full-queue `300` live timing |
| Text | **Radiologist Consensus (`RadEvalX 100`)** | 100 studies *(IU-Xray)* | 100 pairs | **2-radiologist consensus** [19] (2.58 err, 1.71 OM) | Zero train *(screened)* | **OOD radiologist exploratory test** |
| CXR | Image Train *(nested 2k/5k/15k)* | 7,281 pts | 15,000 studies | 4-cat proxy (clean/random/hard/counterfactual) | Yes (Train) | Reference-free fusion drafter training |
| CXR | Image Dev / Cal / **Frozen Test** | 1,000 pts each | 1,000 each | 40% clean, 40% minimal CF, 12% hard, 8% rand | Test frozen | Visual gain & shuffle (+120-case dev slice for VLM) |

#### Table 2b: Exact Cross-Task Patient Pool Mapping Audit (Zero Cross-Split Leakage)

| CXR Split | Corresponding Text Patient Pool | Sampled Unique Patients | Overlap with Disjoint Splits (incl. 312 Excluded) |
| :--- | :--- | :---: | :---: |
| `b_train_15k` (15,000 studies) | `train` pool (7,707 pts) | `7,281` | `0` (programmatically asserted) |
| `b_dev_1000` (1,000 studies) | `dev` pool (1,200 pts) | `1,000` | `0` (programmatically asserted) |
| `b_cal_1000` (1,000 studies) | `cal_prob_600` (497) $\cup$ `cal_risk_600` (503) | `1,000` | `0` (programmatically asserted) |
| `b_locked_test_1000` (1,000 studies) | `locked_test` pool (1,200 pts) | `1,000` | `0` (programmatically asserted) |

*(Note: In the frozen CXR test set, `75.7%` of exams originally included lateral views absent from single-view frontal inputs. Because the third-party Kaggle derivative's license provenance and alignment with official PhysioNet releases remain unaudited, all MIMIC-derived findings are strictly exploratory proxy evidence.)*

**Forensic End-to-End Leakage Audit & Dedup/Denoise Sensitivity**: Programmatic cross-split verification confirms strictly **`0`** overlap in `subject_id`, `study_id`, and frontal `dicom_id` across distinct split roles. Due to hospital reuse of standard normal dictation macros across distinct patients, normalized exact `(ref, cand)` text pairs overlap on **`2.00%` (`24/1,200`, of which 8 carry non-zero synthetic error counts)** between `train_20k` and `locked_test_1200` (`0` candidate overlap with `MIMIC-300`), and exact candidate texts overlap on `4.40%` (`44/1,000`) between `b_train_15k` and `b_locked_test_1000` (`0` DICOM overlap). Multi-error synthesis also exhibits `0.79%–1.08%` (`13/1,200` cases, 30 total error counts) cancel-out label noise. Section 5.4 directly tests sensitivity across all four exclusion subsets (removing both duplicates and cancel-out noise increases net cascade gain from `+0.00351` to `+0.00361, p_boot = 0.0102`). Note also that within-split sentence-pool sharing makes proxy pairs patient-disjoint rather than strictly i.i.d., which is an inherent boundary when transferring synthetic-proxy CRC guarantees to clinical settings.

### 4.2 Anti-Shortcut Proxy Protocol and Negative Controls
We enforce five anti-shortcut controls: (1) within-split real clinical sentence pools generating fixed text regimes (**`25%` clean paraphrase, `35%` single error, `25%` multi-error `2–4`, `15%` hard counterfactual**); (2) length-matched omission substitution replacing pathology sentences with normal sentences in ~50% of omissions; (3) two disjoint lexical rule sets (Rule Set A for training; 50% Rule Set B in dev/cal/test separating paraphrase, laterality/anatomy, and severity lexicons while sharing the sentence-edit structure—unseen strictly during **drafter gradient training**, present in dev/cal splits); (4) candidate-only and reference-shuffled text controls; and (5) three CXR mismatch difficulty tiers plus cross-patient image-shuffle controls.

### 4.3 Unified Metrics, Staged Data-Source Traceability, and Statistical Protocol
We establish **one canonical unified `bs=1` executable `G3` end-to-end protocol** (`v2_stage6p2_p1_closure.json` with `2,200` auditable per-sample records in `stage6p2_per_sample_full.jsonl` [explicitly saving `cnt_med`, `cnt_mean`, `prob_exist`, `cnt_q833`, entropy/risk sums, 10-decimal `rscore`, acceptance flags, per-policy losses, `locked_test` per-sample `G0` losses, duplicate/noise/rule-bank/gen-regime/error-count masks, `RadEvalX` `gt_sig_om`, per-sample symbolic `kg_signals`, and live latencies] and `600` RadEvalX KG-arm records with `cnt_mean` in `stage6p2_kg_arms_radevalx_per_sample.jsonl`; always-verify, standalone, `MIMIC-300`/`RadEvalX` timing, and concurrency trace to `v2_stage6_part1.json`): fixing `KD_Dual_Rel_21.5k`, on-demand `RadGraph` 7-attribute Hungarian conflict graphs (`G3`, no prior draft-count leak), native `libllama.so` `MedGemma2:E4B Full6`, and online `A0_OrigCREPE` anchor blending ($\lambda=0.8$) under unified `bs=1` calibration and exact 45-escalation live execution across `locked_test_1200 (1,200)`, `MIMIC-300 (300)`, and `RadEvalX (100)`. The unfiltered single-teacher control traces to `v2_stage6_part2.json`; secondary multi-config baselines (`A0` / `Sup_20k` cascades, `G1/G2`, scaling, CXR fusion, historical backend stages) trace to Stages 0–5 (full file-verified map in Appendix Table A5). All paired differences are computed on unrounded values:
1. **Fixed Estimator Roles**: Distributional drafters use **median-count MAE** as primary (original `CREPE` is scalar regression), reported alongside **expected-count MAE**; category presence reports step-function `Macro-AP`, `Micro-AP`, `Micro-F1@0.5`, and 6-category binary-presence `Brier` score ($\frac{1}{6N}\sum_{i=1}^N\sum_{c=1}^6 (p_{i,c}^{\text{exist}} - \mathbf{1}[y_{i,c}>0])^2$); report ranking uses `Kendall τ_b`; high-risk omission computes `OM MAE`, `OM Bias`, and `Cost(5)` from the identical prediction so $\text{Cost}(5) = 3\,\text{MAE} - 2\,\text{Bias}$ holds identically.
2. **Fixed Verifier Reference**: Primary cascades pair against student-independent `MedGemma2:E4B Full6` blended online with fixed original `CREPE` ($\lambda=0.8$), alongside a pure-LLM ($\lambda=1.0$) control.
3. **Primary Confirmatory Family, Multiple-Testing Control & Random-Gate Distinction**: Text paired bootstrap uses $B=10,000$ resamples (`seed=42`, floor `0.0001`); CXR uses $B=5,000$. We pre-specify a 4-test Primary Confirmatory Family on `locked_test_1200` (`H1` cascade vs. draft, `H2/H3` cascade vs. naive entropy/risk-head gates, `H4` cascade vs. always-verify) and report **Holm-Bonferroni adjusted p-values**; same-budget 1,000-draw random escalation reports empirical win rate and $p_{\text{mc}} = (k+1)/1001$ separately from paired bootstrap.
4. **Full-Queue Zero-Subsampling Timing & Background Peak VRAM**: Stage 6 runs **100% of every item** in `locked_test_1200 (1,200)`, `MIMIC-300 (300)`, and `RadEvalX (100)` across all three policies (standalone draft, unified `G3` cascade, and always-verify `G3` including online `RadGraph + A0 + libllama + decode`), polling `nvidia-smi` via a background thread (`50 ms` target interval; `~63–64 ms` effective cadence across the shared 120-sample standalone window).

### 4.4 Control Variables and Full-Paper Ablation Overview

We distinguish three evidence types: **Single-Factor Control** (varying one target component while holding all else fixed), **Combined-System Comparison** (comparing multi-component pipelines), and **Boundary Evaluation** (varying test distribution, modality, or verifier regime). Table 3 summarizes all 15 controlled comparisons across the paper.

#### Table 3: Full-Paper Ablation and Boundary Evaluation Control-Variable Matrix

| Sec. | Research Question | Type | Held Constant | Primary Manipulated Factor | Control vs. Treatment | Key Metrics |
| :---: | :--- | :---: | :--- | :--- | :--- | :--- |
| §5.1 | Is selective verification worthwhile overall? | Combined | Full 1,200-case queue (matched quality & live) | Execution policy | Standalone Draft / Always-Verify / Cascade | MAE, AP, F1, Latency, Q, VRAM |
| §5.2 | Does more proxy training data help? | Single* | 110M encoder, MIMIC rules, heads | Nested training size | 2k → 8k → 20k pairs | Dev MAE, AP |
| §5.2 | Does the drafter truly compare both reports? | Single | 8k scale; or frozen trained 20k weights | Reference presence / pairing | Cand-Only vs. Pair; Normal vs. Shuffled | ΔMacro-AP |
| §5.2 | Does adding IU-Xray mixed data help? | Combined | Student architecture, eval protocol | Training data source & size | 20k MIMIC → 21.5k Mixed | RadEvalX Mean/Med MAE |
| §5.2 | What do filtering, 2nd teacher & weighting add? | Single-Factor | 21.5k pool, 5,500 cached logits, seed=42 | Filter / Teachers / Weights | No KD → 1T-Unfilt → 1T-Filt → Dual-Eq → Dual-Rel | RadEvalX / Locked / IU MAE, Brier |
| §5.3 | How does verifier anchor blending affect metrics? | Single | Same verifier, samples, 6 categories | Fusion weight $\lambda$ | Fixed Orig-CREPE ($\lambda=0.8$) vs. Pure ($\lambda=1.0$) | MAE, Macro-AP |
| §5.4 | Does CRC gating beat draft & competing gates? | Single | Same drafter, fixed verifier, same `n_esc` | Gating rule | Draft / Random / Entropy / RiskHead vs. CRC | $\Delta_{\text{review}}$, $p_{\text{boot}}$, $R_+$ |
| §5.4 | Does a proxy CRC threshold transfer to OOD? | Boundary | Same model & frozen threshold $\tau^\star$ | Evaluation distribution | In-Dist. 1,200 vs. RadEvalX 100 | Excess Loss $R_+$, U95 |
| §5.5 | Does the 83.3% quantile reduce omission cost? | Single | Identical predicted distribution, RadEvalX | Decision quantile | 50% Median vs. 83.3% Quantile | `Cost(5)`, Alert Rate |
| §5.6 | How much net speedup does batch injection add? | Single | Same model, skeleton, category order | Template injection granularity | Token-by-Token (`C4`) vs. Batched (`C5`) | Latency, Replay Agreement |
| §5.6 | Does client concurrency scale throughput? | Single | Single GPU, 2 workers, fixed workload | Concurrent clients `np` | `np = 1 → 2 → 4 → 8` | Throughput, P95/P99 |
| §5.7 | What do KG components & 2×2 prior contribute? | Single + 2×2 | Same `MedGemma2` Full6 engine & anchor | Context / Matcher / Prior | `G0–G3`, Greedy vs. Hung., EntityOnly, 2×2, 0-LLM | MAE, `p_boot`, 0-LLM AUROC/ρ |
| §5.7 | Is intra-verify category selection worthwhile? | Single | Same engine, model, post-processing | Verified category set | All-6 (`Full6`) vs. Rule Gate (`E3a`) | ΔMAE, Latency |
| §6.1 | Does frontal CXR vision improve detection? | Combined | 15k proxy task, frozen 1,000-patient test | Input modality & encoder | Text / Image / Generic / Medical Fusion | Overall AP, F1, Cat AP |
| §6.2 | Does the fusion model rely on matched images? | Single | Same trained fusion weights & text | Test image–text pairing | Matched vs. Randomly Shuffled CXR | $\Delta_{\text{shuffle}}$ |
| §6.3 | Are zero-shot 4B VLMs effective verifiers? | Boundary | Same stratified 120-case dev slice | Verifier & ensemble rate | Tuned Drafter vs. 0-Shot VLM vs. Ensemble | AP, F1, Measured/Est. ms |

*(Note: \*Under fixed epochs, increasing data size from 2k to 20k jointly increases optimization steps.)*

---

## 5. Text Verification Experiments

### 5.1 Headline Quality and Single-GPU Efficiency Overview

Using **one canonical executable `G3` end-to-end pipeline** (online `RadGraph` 7-attribute Hungarian graph + `A0_OrigCREPE` anchor + native `MedGemma2:E4B Full6`, no prior draft-count leak), we compare **standalone drafting**, **unified `G3` always-verify**, and **unified `G3` risk-controlled cascading** on count error (`MAE` ↓), category detection (`Macro-AP` ↑, `Micro-F1@0.5` ↑), and exact full-queue single-V100 runtime. Figure 2 and Tables 4a–4b report unified quality (with Stage 4 `G0` 20k supervised cascade reference) and 100%-queue live runtime across all three datasets.

![Figure 2: Headline Quality and Full-Queue Single-GPU Efficiency Overview for Text Verification](figures/en/fig02_headline_overview_en.png)

*(Figure 2 Note: (a–c) Count MAE, 6-category Macro-AP, and Micro-F1@0.5 on 1,200 held-out patients; unified `G3` always-verify, standalone dual-teacher draft, and unified `G3` dual-teacher cascade all come from the identical `bs=1` executable path (20k supervised cascade from Stage 4 `G0`). (d–e) Live single-V100 latency and throughput measured on **100% of all 1,200 locked-test pairs** for always-verify `G3`, unified `G3` cascade, and isolated standalone drafting (`1,313 MiB ≈ 1.28 GiB` background-polled peak VRAM). Asterisk marks the primary unified `G3` cascade.)*

#### Table 4a: Primary Quality Results on In-Distribution Locked Test (1,200 Patients) and OOD `RadEvalX` (100 Studies) — Unified `bs=1` Executable `G3` Protocol & Controls

| Split & Execution Strategy | Accept Rate | Primary `MAE` ↓ | `Macro-AP` ↑ | `Micro-AP` ↑ | `Micro-F1@0.5` ↑ | `Kendall τ_b` ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **In-Distribution Locked Test (1,200 pts)** | | | | | | |
| ├ Original Frozen `CREPE` | 100.0% | 0.2581 | 0.5833 | 0.5794 | 0.5441 | 0.4680 |
| ├ Unified `G3` Always-Verify Full6 (NoPrior, Online A0) | 0.0% | 0.2015 | 0.6661 | 0.6064 | 0.4928 | 0.5555 |
| ├ Standalone 20k Supervised Drafter (Stage 4 Median) | 100.0% | 0.0611 | **0.9268** | 0.9313 | 0.8806 | 0.6509 |
| ├ Standalone Dual-Teacher Drafter (`bs=1` Median) | 100.0% | 0.0635 | 0.9226 | 0.9310 | 0.8805 | 0.6555 |
| ├ **20k Supervised Risk Cascade** (Stage 4 `G0` Control) | 95.50% | **0.0574** | 0.9238 | **0.9367** | 0.8890 | 0.6709 |
| └ **Unified `G3` Dual-Teacher Cascade (Primary, Same `bs=1` Path)** | **96.25%** | `0.0600` | 0.9203 | 0.9333 | **0.8909** | **0.6825** |
| **OOD Radiologist Consensus (`RadEvalX 100`)** | | | | | | |
| ├ Original Frozen `CREPE` | 100.0% | 0.3286 | 0.6618 | 0.8544 | 0.7791 | 0.6038 |
| ├ Unified `G3` Always-Verify Full6 (NoPrior, Online A0) | 0.0% | 0.2725 | 0.7830 | 0.8251 | 0.6473 | 0.6492 |
| ├ `G3 + A0Prior` Always-Verify (2×2 Best Control, §5.7) | 0.0% | **0.2396** | 0.8290 | 0.8628 | 0.7050 | **0.6954** |
| ├ Standalone 20k Supervised Drafter (Stage 4 Median) | 100.0% | 0.2500 | 0.6617 | 0.8209 | 0.8127 | 0.6276 |
| ├ Standalone Dual-Teacher Drafter (`bs=1` Median) | 100.0% | 0.2550 | 0.8198 | 0.8967 | 0.7961 | 0.6258 |
| ├ 20k Supervised Risk Cascade (Stage 4 Frozen Threshold) | 99.00% | 0.2487 | 0.6620 | 0.8234 | **0.8153** | 0.6280 |
| └ Unified `G3` Dual-Teacher Cascade (Frozen Threshold) | 78.00% | 0.2587 | **0.8704** | **0.9128** | 0.7986 | 0.6012 |

*(Note: Unified `G3` always-verify, standalone dual-KD draft, and unified `G3` cascade come directly from the exact same `bs=1` calibration and evaluation path in `v2_stage6p2_p1_closure.json` with `2,200` per-sample records [including `cnt_mean`, `prob_exist`, `cnt_q833`, `G0`, and `kg_signals`]. On `RadEvalX`, the cascade's 6-class `Macro-AP` lift over drafting [`0.8198 → 0.8704`] is driven by sparse `LOC` [`n=2, 0.500 → 0.833`]; excluding `LOC/SEV`, the 4 non-rare classes move `0.8547 → 0.8472`. Original `CREPE` and 20k controls are from Stage 4.)*

#### Table 4b: Unified Executable `G3` 100% Full-Queue Single-V100 Live Runtime Benchmark (`bs=1`, Stages 6 & 6.2)

| Full Live Queue *(All 3 Policies 100% Measured)* | Execution Policy *(Unified `bs=1` `G3` E2E Protocol)* | Accept Rate *(Esc.)* | Mean Latency (`P50 / P95 / P99`) | Throughput (`Q_LLM`) | Full-Queue Speedup | Polled Peak VRAM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Locked Test (`n=1,200`)** | Standalone Dual-KD Draft *(Isolated, no RG/A0/LLM)* | `100.0%` (`0`) | **`4.66 ms`** (`4.49 / 5.59 / 6.03`) | **`214.19 pairs/s`** (`0`) | `39.74×` | **`1,313 MiB`** *(1.28 GiB)* |
| | **Unified `G3` Risk Cascade** *(Stage 6.2 Exact 45-Esc Live)* | **`96.25%`** (`45`) | **`10.77 ms`** (`4.73 / 6.19 / 164.20`) | **`92.77 pairs/s`** (`3.48`) | **`17.21×`**\* | `7,217 MiB` *(205 smpl)* |
| | Unified `G3` Always-Verify *(`n=1,200` ALL items)* | `0.0%` (`1,200`) | `185.42 ms` (`181.1 / 223.5 / 272.0`) | `5.39 pairs/s` (`5.39`) | `1.00×` | `7,603 MiB` *(3,469 smpl)* |
| **Historical `MIMIC-300` (`n=300`)** | Standalone Dual-KD Draft *(Isolated)* | `100.0%` (`0`) | **`4.77 ms`** (`4.60 / 5.67 / 6.01`) | **`209.60 pairs/s`** (`0`) | `41.10×` | **`1,313 MiB`** |
| | **Unified `G3` Risk Cascade** | **`98.33%`** (`5`) | **`8.43 ms`** (`4.96 / 6.28 / 185.94`) | **`118.51 pairs/s`** (`1.98`) | **`23.23×`** | `7,603 MiB` *(41 smpl)* |
| | Unified `G3` Always-Verify *(`n=300` ALL items)* | `0.0%` (`300`) | `196.00 ms` (`189.7 / 246.1 / 278.4`) | `5.10 pairs/s` (`5.10`) | `1.00×` | `7,603 MiB` *(914 smpl)* |
| **Radiologist `RadEvalX` (`n=100`)** | Standalone Dual-KD Draft *(Isolated)* | `100.0%` (`0`) | **`4.30 ms`** (`4.29 / 4.52 / 4.60`) | **`232.29 pairs/s`** (`0`) | `39.51×` | **`1,313 MiB`** |
| | **Unified `G3` Risk Cascade** | **`78.00%`** (`22`) | **`42.02 ms`** (`5.03 / 180.11 / 201.93`) | **`23.79 pairs/s`** (`5.23`) | **`4.04×`** | `7,603 MiB` *(67 smpl)* |
| | Unified `G3` Always-Verify *(`n=100` ALL items)* | `0.0%` (`100`) | `169.95 ms` (`169.6 / 184.7 / 193.4`) | `5.88 pairs/s` (`5.88`) | `1.00×` | `7,603 MiB` *(267 smpl)* |

*(Note: Every single item across all three queues [1,600 pairs total] is timed live for all three policies with zero subsampling; Always-Verify measures strictly `RadGraph + A0_OrigCREPE + libllama + decode` without charging `S1` latency. \*Locked-test cascade runtime uses Stage 6.2's full 1,200-item live execution at the exact locked threshold $\tau^\star_{\text{G3}}=0.068395$ [`45` escalations; `idx=845` fast-accepted live in `4.604 ms`], eliminating any operating-point gap; cross-session speedup vs. Stage 6 Always-Verify [`185.42 ms`] is `17.21×`, alongside the conservative same-session Stage 6 46-esc baseline [`12.32 ms / 81.11 pairs/s / 15.04× / 7,603 MiB`]. Standalone peak VRAM `1,313 MiB` [`1.28 GiB`] spans a shared 120-sample polling window [effective interval `~63–64 ms`].)*

**Headline Takeaway**: Under the unified `bs=1` executable `G3` pipeline on `locked_test_1200`, selective verification significantly improves count `MAE` over standalone drafting (`0.0635 → 0.0600`, `p_boot = 0.0070`, Holm `0.0070`), lifting `Micro-AP (0.9310 → 0.9333)`, `Micro-F1@0.5 (0.8805 → 0.8909)`, `Brier (0.0363 → 0.0338)`, and `Kendall τ_b (0.6555 → 0.6825)` while delivering `10.77 ms` mean latency and `92.77 pairs/s` at the exact 45-escalation operating point (**`17.21×`** vs. Always-Verify; conservative same-session 46-esc **`15.04×`**). Relative to isolated standalone drafting (`4.66 ms`, `214.19 pairs/s`, `1,313 MiB`), the cascade trades `+6.11 ms` mean latency, `P99 = 164.20 ms`, and `+5,904 MiB` co-resident VRAM for finite-sample risk control and targeted error correction. On OOD `RadEvalX`, frozen NoPrior `G3` cascading trails standalone drafting in count MAE (`0.2587` vs. `0.2550`, `p = 0.6222`), with 6-class `Macro-AP` (`0.8704`) driven by rare `LOC` (4 non-rare classes `0.8547 → 0.8472`), whereas `G3 + A0Prior` always-verify achieves the lowest count error (`0.2396`).

### 5.2 Ablation 1: Drafter Data Scale, Paired Inputs, and Distillation (RQ1)

Figure 3 and Tables 5a–5b isolate training data scale, paired-input anti-shortcut validity, and cross-source distillation.

![Figure 3: Lightweight Drafter Scaling, Anti-Shortcut Pairing Controls, Cross-Domain Distillation, and RadEvalX Per-Class AP](figures/en/fig03_draft_ablation_en.png)

#### Table 5a: Training Scale and Anti-Shortcut Input Pairing Ablation (Fixed 110M Encoder & MIMIC Proxy Rules)

| Group & Configuration | Manipulated Factor | Dev `dev_1200` `Median MAE` ↓ | Dev `Mean MAE` ↓ | Held-Out Rule Set B `Mean MAE` ↓ | Dev `Macro-AP` ↑ | Historical `MIMIC-300` `Med / Mean MAE` ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline**: Original Frozen `CREPE` | None | 0.2494 | 0.2494 | 0.2586 | 0.6131 | `0.2790 / 0.2790` |
| **Scale 1**: 2k MIMIC Supervised | Training pairs = 2,000 | 0.1118 | 0.2200 | 0.2342 | 0.7448 | `0.1506 / 0.2587` |
| **Scale 2**: 8k MIMIC Supervised | Training pairs = 8,000 | 0.0660 | 0.1128 | 0.1375 | 0.8849 | `0.1089 / 0.1459` |
| **Scale 3**: 20k MIMIC Supervised | Training pairs = 20,000 | **0.0610** | **0.0912** | **0.1185** | **0.8993** | **`0.0744 / 0.1034`** |
| **Control A**: 8k Candidate-Only | Remove reference report | 0.1453 | 0.2133 | 0.2179 | 0.5745 *(−0.3104)* | `0.2878 / 0.3285` |
| **Control B**: 20k Shuffled Reference | Permute test references | 0.5665 | 0.8084 | — | 0.2892 *(−0.6101)* | — |

*(Note: Control A retrains and evaluates without reference reports; Control B holds trained 20k weights frozen and permutes test references only.)*

1. **Training Scale (Figure 3a)**: *Question*: Does scaling proxy supervision improve in-distribution verification? *Controls*: Identical 110M encoder, multi-task heads, and Rule Set A. *Intervention*: Nested 2k → 8k → 20k training pairs for 3 epochs. *Result*: Dev `Median MAE` falls `0.1118 → 0.0660 → 0.0610` and `Macro-AP` rises `0.7448 → 0.8993`, with matching reductions on unseen Rule Set B (`0.2342 → 0.1185`). *Scope*: Fixed epochs link larger datasets with more gradient steps, capturing their joint effect.
2. **Anti-Shortcut Input Pairing (Figure 3b)**: *Question*: Does the drafter genuinely compare reference and candidate reports? *Controls*: Matched 8k scale/evaluation set; or frozen trained 20k weights and candidate text. *Intervention*: Removing reference reports or permuting references at test time. *Result*: Paired input beats candidate-only by `+0.3104` `Macro-AP` at 8k (`0.5745 → 0.8849`), while shuffling test references collapses 20k `Macro-AP` by `−0.6101` (`0.8993 → 0.2892`). *Scope*: Both negative controls support paired reference utilization without ruling out all subtler proxy distribution cues.

#### Table 5b: Cross-Source Mixed Training and Unconfounded 5-Rung Distillation Causal Matrix (All Values Verified Against JSON)

| Configuration | Teachers & Filtering | Locked 1,200 `Med / Mean MAE` ↓ | `RadEvalX` `Mean MAE` ↓ | `RadEvalX` `Median MAE` ↓ | `RadEvalX` `Macro / Micro-AP` ↑ | `RadEvalX` `Brier` ↓ | `IU dev_500` `Med / Mean MAE` ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Original Frozen `CREPE` | — | `0.2581 / 0.2581` | 0.3286 | 0.3286 | `0.6618 / 0.8544` | 0.08535 | `0.2610 / 0.2610` |
| 20k MIMIC-Only Supervised | — | **`0.0611`** / `0.0907` | 0.3539 | `0.2500` | `0.6617 / 0.8209` | 0.09235 | `0.1533 / 0.1928` |
| 21.5k Mixed-Source (No KD) | None | `0.0663 / 0.0919` | 0.3281 | 0.2550 | `0.6866 / 0.8907` | `0.08966` | **`0.0367 / 0.0743`** |
| **21.5k Single-Teacher Unfiltered (`Gemma4`)** | **G4 · Unfilt 1.0** | `0.0613 / 0.0905` | `0.2773` | **`0.2450`** | `0.7953 / 0.8920` | `0.06937` | `0.0933 / 0.1192` |
| 21.5k Single-Teacher Filtered (`Gemma4`) | G4 · Error-Filt | `0.0617 /` **`0.0891`** | 0.2843 | 0.2550 | `0.6860 / 0.8855` | `0.07225` | `0.0960 / 0.1204` |
| **21.5k Dual-Teacher Equal *(Unfiltered)*** | **G4+MG2 · 0.5/0.5** | `0.0639 / 0.0925` | **`0.2770`** | 0.2550 | `0.6824 / 0.8927` | `0.06867` | `0.0903 / 0.1144` |
| **21.5k Dual-Teacher Reliability KD** | G4+MG2 · Rel+JSD | `0.0633 / 0.0915` | `0.2785` | 0.2550 | **`0.8197 / 0.8967`** | **`0.06706`** | `0.0947 / 0.1161` |

*(Note: All four KD rows share the identical 21.5k training pool, 5,500 teacher-cached report pairs [`33,000` category slots], hyperparameters, and `seed=42`. Adding `Single-Teacher Unfiltered` decouples teacher count from error filtering; `Dual-Equal → Dual-Rel` jointly introduces error filtering, prior category scaling, and JSD down-weighting, capturing the overall conditional effect of the reliability mechanism.)*

3. **Unconfounded 5-Rung Distillation Attribution & Selection Trade-Off (Figure 3c–d)**: Including the unfiltered single-teacher control cleanly separates four mechanisms: (a) **Dense soft-logit distillation drives `RadEvalX` transfer**: `Mixed (No KD) → Single-Unfiltered` cuts `RadEvalX` Mean MAE by `+0.0508` (`0.3281 → 0.2773, p = 0.0001`), reduces `Brier` (`0.08966 → 0.06937`), and improves `locked_test` Median MAE (`0.0663 → 0.0613, p = 0.0026`); (b) **Error filtering trades ID vs. OOD**: filtering `Gemma4` improves `locked_test` Mean MAE (`0.0905 → 0.0891, p = 0.0004`) but hurts `RadEvalX` Mean MAE (`0.2773 → 0.2843, p = 0.0004`) and `Brier` (`p = 0.0296`); (c) **Pure 2nd-teacher effect is domain-dependent**: under identical unfiltered 5,500 teacher-cached report pairs (`33,000` category slots) (`Single-Unfiltered → Dual-Equal`), `RadEvalX` Mean MAE (`0.2773` vs. `0.2770`, `p = 0.8526`) and `Brier` (`p = 0.6514`) show no significant gap, whereas adding `MedGemma2` significantly improves `IU dev_500` Mean MAE (`0.1192 → 0.1144, p = 0.0001`) and `Brier` (`p = 0.0010`) while slightly trailing on `locked_test` (`0.0613 → 0.0639, p = 0.0046`); (d) **Reliability weighting scope**: `Dual-Equal → Dual-Rel` significantly recovers `locked_test` Mean MAE (`0.0925 → 0.0915, p = 0.0130`) and attains the lowest `RadEvalX Brier` point estimate (`0.06706`, `p = 0.1522` vs. equal), with non-significant `RadEvalX` Mean MAE difference (`p = 0.2588`). As Figure 3d shows, `~96.5%` of the `+0.1337` Macro-AP gap over filtered single-teacher KD comes from rare `LOC` ($n=2$) and `SEV` ($n=1$) (the other four classes average `+0.0071`). Under a strict ID median-MAE or proxy `Cost(5)` criterion, the 20k supervised cascade (`0.0574` / `1.9515`) is co-recommended; we feature `Dual-Rel` for its best `RadEvalX Brier (0.06706)`, highest ID ranking, and avoidance of 20k's OOD expected-MAE overfitting (`0.3539`) and `99%` blind pass-through.

### 5.3 Ablation 2: In-Distribution vs. OOD Capability Reversal & Verifier Anchor Control

Figure 4 compares matched count MAE across identical strategies on the 1,200-patient in-distribution test set versus OOD `RadEvalX 100`; Table 6 isolates the verifier fusion weight ($\lambda=0.8$ vs. $\lambda=1.0$).

![Figure 4: Relative Capability Reversal Between In-Distribution Held-Out Patients and OOD Radiologist Consensus](figures/en/fig04_id_vs_ood_reversal_en.png)

#### Table 6: Verifier Reference-Anchor Control (Fixed `MedGemma2:E4B`, All Six Categories)

| Always-Verify Configuration | In-Dist. 1,200 `MAE` ↓ | In-Dist. `Macro-AP` ↑ | Historical `MIMIC-300` `MAE` ↓ | `RadEvalX` `MAE` ↓ | `RadEvalX` `Macro / Micro-AP` ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Fixed Original-`CREPE` Reference ($\lambda=0.8$, Primary) | 0.2094 | **0.6308** | 0.2269 | 0.2383 | **`0.8318 / 0.8640`** |
| Verifier-Only Counts ($\lambda=1.0$, No Blending) | **0.2013** | 0.3461 *(discrete)* | **0.2217** | **0.2250** | `0.4397 / 0.6619` *(discrete)* |

*(Note: Fixed original-`CREPE` reference ($\lambda=0.8$) keeps the verifier baseline independent of the evaluated student while preserving continuous presence ranking; pure integer counts ($\lambda=1.0$) lower step-function AP via ties but achieve slightly lower MAE.)*

Figure 4 demonstrates the **relative capability reversal** governing selective verification: in-distribution, fine-tuned 110M drafters (`0.0611 / 0.0635`) strongly outperform zero-shot always-verify (unified `G3` `0.2015`; `G0` `0.2094`), whereas on shifted `RadEvalX` radiologist consensus, `G3 + A0Prior` always-verify (`0.2396`; historical fixed-ref `0.2383`) regains the lowest count error.

### 5.4 Ablation 3: Risk-Controlled Acceptance, Escalated-Slice Gain, and OOD Overshoot (RQ2)

Figure 5 decouples realized positive excess loss $R_+$ from escalated-subset correction gain $G_{\text{review}}$; Tables 7a and 7b report calibration parameters and escalated-slice audits.

![Figure 5: Finite-Sample CRC Positive Excess Loss vs. Risk Budget and Escalated-Subset Mean Correction Gain](figures/en/fig05_crc_risk_and_review_gain_en.png)

#### Table 7a: Independent Calibration (`cal_risk_600`) Locked Thresholds and Realized Test Risk ($B_L=5.0, \epsilon=0.015$)

| Calibration Setup (`cal_risk_600`, $n=600$) | Threshold $\tau^\star$ | Cal Accept Rate | Empirical $R_+$ | Finite-Sample LHS (`≤0.015`) |
| :--- | :---: | :---: | :---: | :---: |
| Original `CREPE` Cascade | `0.04270` | `25.17%` | `0.00663` | `0.01493` |
| 20k Supervised Median Cascade | `0.08250` | `94.50%` | `0.00658` | `0.01489` |
| **Unified `G3` Dual-Teacher Cascade (Primary, `bs=1` Tie-Safe CRC)** | `0.06840` | `94.83%` | `0.00662` | `0.01493` |

| Test Risk Verification | Eval Split | Accept Rate | Realized $R_+$ ↓ | Drafter Gain $R_-$ | Net Diff (`Cas−Ver`) | One-Sided Non-Inf `U95` (`≤0.010`?) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Original `CREPE` Cascade *(Stage 4 `G0`)* | Locked 1,200 | `27.00%` | **`0.00953`** | `0.00784` | `+0.0017` | `+0.0040` (Meets) |
| | `MIMIC-300` | `14.33%` | **`0.00406`** | `0.00564` | `-0.0016` | `+0.0016` (Meets) |
| | `RadEvalX` | `4.00%` | **`0.00535`** | `0.00000` | `+0.0054` | `+0.0107` (Fails) |
| 20k Supervised Cascade *(Stage 4 `G0`)* | Locked 1,200 | `95.50%` | **`0.00640`** | `0.15845` | `-0.1521` | `-0.1441` (Meets) |
| | `MIMIC-300` | `96.33%` | **`0.00935`** | `0.15573` | `-0.1464` | `-0.1316` (Meets) |
| | `RadEvalX` | `99.00%` | `0.08228` *(Overshoot)* | `0.07189` | `+0.0104` | `+0.0418` (Fails) |
| **Unified `G3` Dual-Teacher Cascade (Primary, Stage 6.1)** | **Locked 1,200** | **`96.25%`** | **`0.00662`** | `0.14816` | **`-0.1415`** | **`-0.1338` (Meets)** |
| | `MIMIC-300` | `98.33%` | `0.01721` *(Mild Over.)* | `0.13001` | `-0.1128` | `-0.0974` (Meets) |
| | `RadEvalX` | `78.00%` | `0.05118` *(Overshoot)* | `0.06507` | `-0.0139` | **`+0.0141` (Fails)** |

#### Table 7b: Escalated-Subset Audit, Primary Confirmatory Family (Holm-Adjusted), and Competing Gates (Stage 6.1 Unified `bs=1` `G3` + Stage 4 20k)

| Cascade Pairing & Split *(Fixed `n_esc`)* | Standalone Draft `MAE` *(All-Accept $R_+$)* | Same-Budget Random *(1,000 MC · `p_mc`)* | Naive Entropy / RiskHead Gate *(Same `n_esc`)* | **CRC Cascade `MAE`** | Overall Gain $\Delta_{\text{review}}$ *(`p_boot`)* | Escalated Imp/Deg & $G_{\text{review}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Unified `G3` Dual-KD · Locked 1,200** (`n_esc=45`) | `0.06347` (`0.01256`) | `0.06862 ± 0.00094` (`100%`, `p_mc=0.001`) | `0.07619 / 0.07742` | **`0.05997`** | **`+0.00351` (`p=0.0070`, Holm `0.0070`)** | `30 / 15` · **`+0.09350` (`p=0.0068`)** |
| **20k Sup. (`G0`) · Locked 1,200** (`n_esc=54`) | `0.06111` (`0.01388`) | `0.06783 ± 0.00109` (`100%`, `p_mc=0.001`) | `0.07614 / 0.07611` | **`0.05735`** | **`+0.00376` (`p=0.0198`)** | `35 / 19` · **`+0.08366` (`p=0.0188`)** |
| Unified `G3` Dual-KD · `MIMIC-300` (`n_esc=5`) | **`0.09667`** (`0.01721`) | `0.09858 ± 0.00122` (`4.7%`, `p_mc=0.953`) | `0.10096 / 0.09891` | `0.10067` | `-0.00401` (`p=0.0158`) | `0 / 5` · `-0.24037` *(sign `p=0.0625`)* |
| Unified `G3` Dual-KD · `RadEvalX 100` (`n_esc=22`) | `0.25500` (`0.06442`) | `0.25870 ± 0.00783` (`50.4%`, `p_mc=0.497`) | `0.24481 / 0.24962` | `0.25865` | `-0.00365` (`p=0.6222`) | `10 / 12` · `-0.01660` (`p=0.6318`) |
| Orig. `CREPE` (`G0`) · Locked 1,200 (`n_esc=876`) | `0.25806` | `~0.22253` *(analytical)* | — | `0.21108` | `+0.04698` | `597 / 279` · `+0.06436` |

*(Note: Calibration has 599 unique scores across 600 items with zero ties at $\tau^\star$ [`n_tied_at_tau=1`]. All four pre-specified Primary Confirmatory Family hypotheses pass Holm-Bonferroni at `α=0.01`: `H1` cascade vs. draft `p_holm=0.0070`, `H2` vs. entropy `0.0004`, `H3` vs. risk-head `0.0004`, `H4` vs. always-verify `0.0004`. For `MIMIC-300` [`n_esc=5`], exact two-sided sign test is `0.0625`, cautioning against over-interpreting bootstrap floor `0.0001` at $n=5$.)*

**Attribution, Dedup/Denoise Sensitivity, Error-Regime & Rule-Bank Stratification, and OOD Boundaries**:
1. **Direct Significance vs. Standalone Draft & Competing Gates**: On `locked_test_1200` under unified `bs=1` `G3`, selective verification significantly lowers MAE over standalone drafting (`+0.00351`, 95% CI `[+0.00092, +0.00628], p_boot = 0.0070, p_holm = 0.0070`; `30/15` escalated, $G_{\text{review}} = +0.09350, p = 0.0068$; exact identity $R_\pi - R_V = 0.00662 - 0.14816 = -0.14153$). At identical `n_esc=45`, **naive Entropy (`0.07619`) and RiskHead (`0.07742`) gates degrade far below random escalation (`0.06862`) and standalone drafting (`0.06347`)**, whereas the Ridge scorer beats both by `+0.01622` and `+0.01745` (`p_boot = 0.0001, p_holm = 0.0004`) and beats `100%` of 1,000 random draws (`p_mc = 0.001`). We distinguish two roles: **same-budget competing gates validate the learned Ridge scorer's ranking advantage, while CRC independently locks the threshold to bound finite-sample positive excess loss**. Candidly, standalone drafting already achieves empirical all-accept $R_+ = 0.01256 \le 0.015$ post-hoc (CRC escalates 45 cases due to finite-sample margin `0.00832`); halving $R_+$ to `0.00662` costs `+6.11 ms` mean latency and `+5,904 MiB` co-resident VRAM (`+7.66 ms / +6,290 MiB` in the Stage 6 same-session baseline).
2. **Dedup/Denoise Sensitivity, Error-Count Stratification & Rule-Bank Divergence**: (a) Excluding the 13 identical-text noisy labels (`n=1,187`: `+0.00354, p=0.0102`), the 24 exact train–test duplicates (`n=1,176`: `+0.00358, p=0.0090`), or **both (`n=1,167`: Draft `0.06070 → Cas 0.05709`, `+0.00361`, 95% CI `[+0.00090, +0.00645], p_boot = 0.0102, R+ = 0.00680`)** preserves robust significance; (b) **Generation-Mode vs. Exact-Error-Count Stratification**: By generation mode (`gen_regime`), `clean` (`n = 300, esc = 21`: `0.02833 → 0.00987`, **`+0.01846, p = 0.0001`**) and `single` (`n = 420, esc = 8`: `0.03175 → 0.02928`, **`+0.00246, p = 0.0074`**) improve, `hard_cf` is flat (`n = 180, esc = 3, +0.00048, p = 0.7894`), and `multi` degrades (`n = 300, esc = 13`: `0.15667 → 0.16484`, **`−0.00817, p = 0.0002`**); re-stratifying strictly by **exact ground-truth total error count** yields `=1 error` (`n = 504, esc = 9: +0.00221, p = 0.0038`) and `≥2 errors` (`n = 396, esc = 15: −0.00617, p = 0.0054`; by non-zero categories: `=1 cat n=534: +0.00208`, `≥2 cats n=366: −0.00668`), giving `−0.00148 (p = 0.2168)` across all 900 error-bearing cases; (c) **Key Post-Hoc Rule-Bank Discovery (`Bank A vs. Bank B`)**: Splitting by lexical rule bank shows `Bank A` (seen during drafter training, `n = 600, esc = 6`) degrades slightly (`0.04222 → 0.04413`, `−0.00191, p = 0.0044`), whereas **`Bank B` (unseen lexical rule set, `n = 600, esc = 39`) improves substantially (`0.08472 → 0.07580`, `+0.00892, p = 0.0002`)**; notably, **all 21 zero-error escalations come from unseen `Bank B` clean paraphrases** (`bank_B_zero_err, n = 144, esc = 21`: `0.05903 → 0.02056, +0.03846, p = 0.0001`, whereas `bank_A_zero_err, n = 156` already has `0.00000` draft error). Thus, over a strong domain-tuned drafter, the zero-shot cascade acts primarily as a **lexical-shift false-alarm filter** rather than outperforming fine-tuned drafting on complex multi-error mixtures.
3. **Cross-Distribution Overshoot & OOD Point-Estimate Observation**: Under unified `G3`, `MIMIC-300` exhibits mild overshoot (`R+ = 0.01721 > 0.015`) and significant degradation (`−0.00401, p = 0.0158`), while OOD `RadEvalX 100` overshoots to `R+ = 0.05118` and fails one-sided non-inferiority (`U95 = +0.0141 > 0.010`). At `n_esc=22` on `RadEvalX`, naive Entropy (`0.24481`, `p = 0.2172` vs. CRC) and RiskHead (`0.24962`, `p = 0.4226`) show lower point estimates, but **neither difference is statistically significant**, remaining an exploratory observation. Historical Stage 4 CRC sensitivity and Oracle optima appear in Appendix Figure A1.

### 5.5 Ablation 4: High-Penalty Omission Cost and Clinical Alert Fatigue

Figure 6 and Tables 8a–8b evaluate asymmetric omission cost `Cost(5)` and report-level significant-omission alerting on `RadEvalX 100`. Note two distinct ground-truth definitions: Figure 3d evaluates *any* omission (`OM ≥ 1`, 78 positives), whereas report-level significant-omission alerting evaluates the clinically significant omission subset (56 positives / 44 negatives, triggered when predicted `OM ≥ 0.5`).

![Figure 6: Asymmetric Omission Cost(5) and Report-Level Alert-Fatigue Trade-Off on RadEvalX](figures/en/fig06_omission_cost_and_alerts_en.png)

#### Table 8a: `RadEvalX 100` Omission Error, Bias, Asymmetric Cost(5), and Brier Score (Unified Stage 4 Accounting)

| Configuration (Each Under Own Standard Count) | Count Estimator | `OM MAE` ↓ | `OM Bias` | Std `Cost(5)` ↓ | 83.3% Quantile `Cost(5)` ↓ | `Brier` ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Original Frozen `CREPE` | Scalar Regression | 0.9551 | `+0.5955` | 1.6744 | 1.6744 *(same)* | 0.08535 |
| 20k Supervised Drafter | Median Count | 0.9400 | `+0.0200` | 2.7800 | 1.9600 | 0.09235 |
| 20k Supervised Risk Cascade | Median Cascade | 0.9315 | `+0.0115` | 2.7715 | 1.9515 | 0.09036 |
| Dual-Teacher Distilled Drafter | Median Count | 0.9500 | `-0.5500` | 3.9500 | 3.2000 | **0.06706** |
| Dual-Teacher Median Cascade *(Stage 4 / Stage 6.1 `G3`)* | Median Cascade | `0.8815 / 0.9158` | `-0.5772 / -0.5630` | `3.7989 / 3.8734` | `3.1449 / 3.1681` | `0.06723 / 0.06423` |
| `MedGemma2` Unified `G3` Always-Verify *(NoPrior, Stage 6.1)* | Fixed-Ref Blend | `0.6221` | `+0.1991` | **`1.4681`** | `1.2989` | `0.10619` |
| `MedGemma2` Fixed-Ref Always-Verify *(Stage 4 Historical)* | Fixed-Ref Blend | 0.5869 | `+0.0871` | `1.5864` | 1.3326 | 0.09300 |
| `MedGemma2` Pure LLM ($\lambda=1.0$) | Discrete Verifier | **0.5200** | `-0.0400` | 1.6400 | **1.2600** | 0.11799 |

#### Table 8b: `RadEvalX 100` Report-Level Significant-Omission Binary Alerting (Threshold `Predicted ≥ 0.5`, 56 Pos / 44 Neg; Stage 6.2 Unified `G3` + Stage 4 Historical Controls)

| Configuration *(Protocol Annotated)* | Std Confusion `TP/FP/TN/FN` | Recall `[CP 95%]` | Specificity (`Std → 83.3%`) ↑ | Alert Rate (`Std → 83.3%`) |
| :--- | :---: | :---: | :---: | :---: |
| Always-Positive Baseline (Uninformative) | `56 / 44 / 0 / 0` | `1.000 [0.9362, 1.0000]` | `0.0% → 0.0%` | `100% → 100%` |
| **Standalone Dual-KD Drafter** *(Stage 6.2 `bs=1`)* | `55 / 41 / 3 / 1` | `0.982 [0.9045, 0.9995]` | `6.8% → 0.0%` | `96% → 100%` |
| **Unified `G3` Dual-KD Cascade** *(Stage 6.2 Primary)* | `55 / 32 / 12 / 1` | `0.982 [0.9045, 0.9995]` | `27.3% → 11.4%` | `87% → 95%` |
| **Unified `G3` Always-Verify** *(Stage 6.2 NoPrior)* | `55 / 31 / 13 / 1` | `0.982 [0.9045, 0.9995]` | `29.5% → 11.4%` | `86% → 95%` |
| Original Frozen `CREPE` *(Stage 4 Scalar)* | `56 / 39 / 5 / 0` | `1.000 [0.9362, 1.0000]` | `11.4% → 11.4%` | `95% → 95%` |
| 20k Supervised Drafter *(Stage 4)* | `56 / 43 / 1 / 0` | `1.000 [0.9362, 1.0000]` | `2.3% → 0.0%` | `99% → 100%` |
| 20k Supervised Risk Cascade *(Stage 4)* | `56 / 42 / 2 / 0` | `1.000 [0.9362, 1.0000]` | `4.5% → 2.3%` | `98% → 99%` |
| Dual-Teacher Median Cascade *(Stage 4 Hist. Prior Cache)* | `56 / 33 / 11 / 0` | `1.000 [0.9362, 1.0000]` | `25.0% → 9.1%` | `89% → 96%` |
| `MedGemma2` Fixed-Ref Always-Verify *(Stage 4 Hist.)* | `56 / 29 / 15 / 0` | `1.000 [0.9362, 1.0000]` | `34.1% → 15.9%` | `85% → 93%` |
| `MedGemma2` Pure LLM ($\lambda=1.0$, Stage 4) | **`56 / 27 / 17 / 0`** | **`1.000 [0.9362, 1.0000]`** | **`38.6% → 15.9%`** | **`83% → 93%`** |

*(Note: Standard `OM MAE`, `OM Bias`, and `Cost(5)` in Table 8a derive from the identical prediction and satisfy $\text{Cost}(5) = 3\cdot\text{OM MAE} - 2\cdot\text{OM Bias}$ identically; Table 8b reports both Stage 6.2 unified `G3` and historical Stage 4 binary confusion matrices [under Stage 6.2, switching to 83.3% reaches `100%` recall for all three rows while pushing alert rates to `95%–100%`].)*

**Finding**: Switching to the 83.3% quantile on the identical distribution consistently cuts `Cost(5)` (`3.9500 → 3.2000`, `−19.0%` for dual-teacher; `1.6400 → 1.2600` for pure LLM), yet drives alert rates to **`93%–100%`** and compresses specificity (dual-teacher specificity drops `6.8% → 0.0%`, matching the always-positive baseline). Systematic omission under-prediction (`OM Bias = -0.5500`)—potentially linked to omission-density differences between proxy training and `RadEvalX`—leaves dual-teacher omission cost far behind original `CREPE` (`1.6744`) and always-verify (`1.26–1.33`).

### 5.6 Ablation 5: System Execution Efficiency and Concurrency Analysis

Figure 7 and Tables 9a–9b separate single-call backend speedup, single-GPU co-resident time breakdown, and multi-client concurrency without multiplying incompatible ratios.

![Figure 7: Single-Call Verifier Breakdown, Co-Resident Single-GPU Latency, and Multi-Client Concurrency](figures/en/fig07_system_efficiency_layers_en.png)

#### Table 9a: Six-Stage Single-Call Verifier Latency Breakdown (`RadEvalX 100`, `MedGemma2:E4B`, Cold Prefix)

| Stage | Primary Change from Previous Stage | Mean Latency (ms) | Step Speedup | Fixed-History Fidelity & Role |
| :---: | :--- | :---: | :---: | :--- |
| `C0` | Full structured audit output (with free-text explanation) | 2,631.0 | 1.00× | Original full-output baseline |
| `C1` | Truncate free-text explanation field | 1,661.9 | 1.58× | Eliminates narrative decoding |
| `C2` | Compact conflict subgraph text & short JSON keys | 1,100.2 | 1.51× | Reduces input/output tokens |
| `C3` | Selective category verification (triggered categories only) | 720.4 | 1.53× | Fewer decoded slots |
| `C4` | In-process fixed-skeleton token-by-token injection (no GBNF) | 222.2 | 3.24× | Removes HTTP & grammar masking |
| **`C5`** | **In-process fixed-skeleton batched injection (`L3`)** | **140.4** | **`1.58×`** *(decode `2.31×`)* | **Single-factor control: `350/351` (`99.72%`) fixed-history match** |

*(Note: Chain ratio $2631.0 / 140.4 = 18.74\times$. `C4 → C5` is a strict single-factor control; on `MIMIC-300` [1,192 slots], `C4 → C5` similarly achieves `1.57×` speedup [`289.7 → 184.6 ms`] with `99.66%` [`1188/1192`] Top-1 agreement.)*

#### Table 9b: Single-GPU Multi-Client Concurrency Across 100%, Primary `4.33%` Unified `G3`, and High-Accept `0.33%` Regimes

| Workload & Execution Regime | Clients `np` | Measured `Q_reports` | Actual `Q_LLM` | Mean Latency (ms) | `P50 / P95 / P99` (ms) | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **100%-Call Native Always-Verify** *(2 Workers)* | `1` | **`7.10 pairs/s`** | `7.10 calls/s` | `140.7` | `136.9 / 165.5 / 205.7` | `9,457 MiB` |
| *(Warm Prefix, `MIMIC-120`, 100% call rate)* | `2` | `6.93 pairs/s` | `6.93 calls/s` | `288.5` | `285.8 / 343.8 / 420.0` | `9,457 MiB` |
| | `4` | `6.60 pairs/s` | `6.60 calls/s` | `600.4` | `298.1 / 398.4 / 14,788.8` | `9,457 MiB` |
| | `8` | `6.40 pairs/s` | `6.40 calls/s` | `1,218.1` | `307.1 / 1,343.0 / 18,678.7` | `9,457 MiB` |
| **Primary-Op Unified `G3` Cascade** *(Stage 6 Serialized GPU Lock)* | `1` | **`76.38 pairs/s`** | `3.31 calls/s` | `13.08` | `4.78 / 7.15 / 212.65` | `7,603 MiB`* |
| *(First 300 of `locked_test`, `13/300 = 4.33%` escalated)* | `2` | `73.79 pairs/s` | `3.20 calls/s` | `27.06` | `4.95 / 8.91 / 214.98` | `7,603 MiB`* |
| | `4` | `75.34 pairs/s` | `3.26 calls/s` | `52.91` | `4.88 / 161.72 / 283.81` | `7,603 MiB`* |
| | `8` | `76.12 pairs/s` | `3.30 calls/s` | `104.33` | `4.97 / 171.16 / 3,920.12` | `7,603 MiB`* |
| **High-Accept Historical Cascade** *(2 Workers)* | `1` | **`178.25 pairs/s`** | `0.59 calls/s` | `5.60` | `4.70 / 5.83 / 6.34` | `11,749 MiB` |
| *(Lazy Graph, `MIMIC-300`, 0.33% call rate)* | `2` | `168.10 pairs/s` | `0.56 calls/s` | `11.87` | `4.75 / 12.78 / 22.86` | `11,749 MiB` |
| | `4` | `170.46 pairs/s` | `0.57 calls/s` | `23.32` | `4.83 / 17.92 / 337.67` | `11,749 MiB` |
| | `8` | `166.67 pairs/s` | `0.56 calls/s` | `47.26` | `5.03 / 21.55 / 1,754.26` | `11,749 MiB` |

*(Note: The three regimes span 100%, primary 4.33%, and 0.33% escalation loads and are evaluated internally across `np = 1/2/4/8`; \*primary-op concurrency is a single-mutex multithreaded contention benchmark in one resident process [timing starts when a worker acquires a task; VRAM carries the resident single-stream value `7,603 MiB`] and is not a full open-arrival queueing server; legacy HTTP GBNF 8-way ceiling was `4.50 pairs/s`.)*

**Efficiency & Tail-Latency Attribution**: Under 100% call rate, the single-V100 two-worker workload peaks at `7.10 pairs/s` (`np=1`) and declines to `6.40 pairs/s` (`np=8`, `P99 18.7 s`). At the **primary `4.33%` unified `G3` operating point**, throughput holds steady at `73.8–76.4 pairs/s` with `P50` anchored at `4.78–4.97 ms`, while serialized single-GPU locking produces head-of-line blocking at `np=4/8` (`P95 161.7–171.2 ms`, `P99 3.92 s` at `np=8`), indicating that production deployments should decouple drafter and verifier onto separate GPUs or asynchronous queues. On the full 1,200-case single-stream unified `G3` queue at the exact 45-escalation operating point, mean latency (`10.77 ms`) decomposes into `4.90 ms` drafter + `0.73 ms` amortized graph + `0.19 ms` amortized A0 anchor + `4.94 ms` amortized LLM & decode (`P50 4.73 ms`, `P95 6.19 ms`, `P99 164.20 ms`; same-session Stage 6 46-esc baseline `12.32 ms`, `P50/95/99 = 4.91 / 6.92 / 201.32 ms`; Figure 7(b2) and Appendix Figure A3a).

### 5.7 Ablation 6: KG Mechanism Dissection, 2×2 Factorial, Zero-LLM Intrinsic Audit, and Category Selection

To dissect **algorithmic component roles, prior-interaction effects, and intrinsic zero-LLM graph quality**, Table 10a presents the capacity-parity (`[:6]` conflict cap; empty-side branch fixed and verified to affect `0` pairs in both splits) 6-arm KG mechanism ablation (reporting both 6-class `Macro-AP` and 4-class non-rare `AP4` excluding sparse `LOC/SEV`), the `Graph {G0, G3} × Prior {NoPrior, WithA0Prior}` 2×2 factorial, and direct paired `G0 vs. G3` tests on both full `locked_test_1200` and unified `bs=1` cascades; Table 10b reports **intrinsic KG-to-error linkage** with zero verifier LLM calls (with per-sample `kg_signals` saved in JSONL); Table 10c summarizes intra-verification category selection (plotted in Appendix Figure A2).

#### Table 10a: Knowledge Graph Mechanism Ablation & 2×2 Factorial (`MedGemma2:E4B Full6`, Fixed Anchor $\lambda=0.8$, Parity `[:6]`, Stages 5 & 6.2)

| Context / Mechanism Variant | `RadEvalX` `MAE` ↓ | 6-Cat `Macro-AP` ↑ | 4-Cat Non-Rare `AP4` ↑ *(excl. `LOC/SEV`)* | `RadEvalX` `Brier` ↓ | `OM Cost(5)` *(Std / Q833)* ↓ | Paired Bootstrap (`Control − G3`, `p_boot`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`G1`: Cheap Lexicon + Negation** *(CPU 0.36 ms, NoPrior)* | `0.3294` | — | — | — | — | `G1 − G3 = +0.0569` (`p=0.0001`, worse) |
| **`G0`: No Graph Context** *(2×2 Base, NoPrior)* | `0.3098` | `0.6797` | `0.7196` | `0.1147` | `3.126 / 1.918` | `G0 − G3 = +0.0373` (`[0.0090, 0.0665], p=0.0090`) |
| **`G2`: Cheap Sentence Diff** (`difflib` 0.03 ms, NoPrior) | `0.3084` | — | — | — | — | `G2 − G3 = +0.0359` (`[0.0062, 0.0675], p=0.0152`) |
| **`G3a`: Greedy Match** *(Parity `[:6]`, NoPrior)* | `0.2739` | `0.7819` | `0.7353` | `0.1067` | `1.468 / 1.291` | `G3a − G3 = +0.0013` (`p=0.7310`, n.s.) |
| **`G3`: Full `RadGraph` + 7-Attr + Hungarian** *(NoPrior)* | `0.2725` | **`0.7830`** | `0.7370` | `0.1062` | `1.468 / 1.299` | NoPrior `G3` ref (`LOC/SEV` = `+0.1750` AP) |
| **`G3b`: Unmatched Pos. Entities Only** *(No 5-dim Attr)* | **`0.2531`** | `0.6100` | **`0.7400`** | **`0.1013`** | **`1.381 / 1.120`** | `G3b − G3 = −0.0195` (`p=0.0074`, lower MAE) |
| **2×2 Control: `G0 + A0 Prior Counts`** | `0.2664` | `0.5960` | `0.7939` | `0.1040` | `3.046 / 1.978` | Improves over NoPrior `G0` by `+0.0434` (`p=0.0002`) |
| **2×2 Best: `G3 + A0 Prior Counts`** | **`0.2396`** | **`0.8290`** | **`0.8060`** | **`0.0939`** | `1.586 / 1.333` | `G0+A0 − G3+A0 = +0.0268` (`p=0.0280`), `AP4 +0.0121` |
| **Full Test Always-Verify: `locked_test_1200` (`n=1,200`)** | `G0 0.2094 →` **`G3 0.2015`** | `G3 0.6661` | — | `G3 0.1199` | `0.844 / 0.823` | `G0 − G3 = +0.00790` (`p=0.0008`, sig.) |
| **Unified `bs=1` E2E Cascade: `locked_test_1200` (`n=1,200`)** | `G0 0.0604` vs `G3 0.0600` | `G3 0.9203` | — | `G3 0.0338` | `0.491 / 0.401` | `G0 − G3 = +0.00042` (`p=0.5614`, n.s.) |
| **Cross-Set Control: `MIMIC-300` (`n=300`)** | `G0 0.2366 / G1 0.2377` | `G2` **`0.1980`** | `G3 0.2135` | — | — | `G3` beats `G0/G1` (`p=0.0001`), trails `G2` (`p=0.0162`) |

*(Note: Paired differences follow `Control MAE − G3 MAE` [positive = `G3` lower error]; 2×2 interaction `(G0_NoP − G3_NoP) − (G0_WithP − G3_WithP) = +0.01043` [95% CI `[-0.01625, +0.03632], p_boot = 0.4428`], showing no significant interaction. On the fixed Stage 5 `esc46` slice `G0 vs. G3` is `0.06038 vs. 0.06061 (p=0.327)`, and on matched `bs=1` recalibrated cascades `G0 vs. G3` is `0.06038 vs. 0.05997 (p=0.5614)`, showing that when 96.25% of reports bypass verification, incremental KG impact on aggregate cascade MAE is not statistically significant.)*

#### Table 10b: Intrinsic Knowledge Graph Quality & Clinical Error Linkage Audit (Zero Verifier LLM Calls, Stage 6.1)

| Split & Extraction Stats *(Mean / Pair)* | Raw Symbolic KG Signal $\rightarrow$ Ground-Truth Error | Prev. | Spearman $\rho$ | Intrinsic `AUROC` ↑ | Intrinsic `AP` ↑ *(Lift)* |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`locked_test_1200` (`n=1,200`)** | Unmatched cand pos + polarity $\rightarrow$ `FP` | `37.67%` | **`0.5504`** | **`0.8077`** | **`0.6726`** *(1.79×)* |
| Assertions `9.18 / 9.99` | Unmatched ref pos + polarity $\rightarrow$ `OM` | `25.17%` | **`0.4653`** | **`0.7605`** | **`0.5411`** *(2.15×)* |
| Anatomy-linked `69.31%` | Laterality/anatomy edges $\rightarrow$ `LOC` | `13.08%` | **`0.4319`** | **`0.7692`** | **`0.3858`** *(2.95×)* |
| Unmatched pos `0.49 / 1.09` | Severity conflict edges $\rightarrow$ `SEV` | `7.58%` | **`0.7234`** | **`0.7997`** | **`0.5896`** *(7.78×)* |
| Total signals `2.11` | Total graph conflict signals $\rightarrow$ Total errors | `75.00%` | **`0.6240`** | **`0.8961`** | **`0.9491`** *(1.27×)* |
| **`RadEvalX 100` (`n=100`)** | Unmatched cand pos + polarity $\rightarrow$ `FP` | `33.00%` | `0.2741` | `0.6608` | `0.4441` *(1.35×)* |
| Assertions `5.98 / 5.17` | Unmatched ref pos + polarity $\rightarrow$ `OM` | `78.00%` | **`0.7452`** | **`0.8899`** | **`0.9515`** *(1.22×)* |
| Anatomy-linked `71.15%` | Laterality/anatomy edges $\rightarrow$ `LOC` *(2 pos)* | `2.00%` | `0.3001` | `0.9898*` | `0.5000*` *(25.0×)* |
| Unmatched pos `2.66 / 1.80` | Severity conflict edges $\rightarrow$ `SEV` *(1 pos)* | `1.00%` | `0.5715` | `0.9899*` | `0.3333*` *(33.3×)* |
| Total signals `4.94` | Total graph conflict signals $\rightarrow$ Total errors | `90.00%` | **`0.7173`** | **`0.9261`** | **`0.9873`** *(1.10×)* |

*(Note: Evaluates raw symbolic conflict counts produced by `RadGraph` neural entity–relation extraction + 7-attribute rule merging + Hungarian alignment with zero verifier LLM calls; `*` flags sparse `RadEvalX` `LOC (n=2)` and `SEV (n=1)` where high AUROC reflects exact hits on 1–2 cases without large-sample extrapolation. Earlier 6-arm ablations confirm conflict text injection drives graph gains [`B1→B4`: `MIMIC-300 +0.0172, p=0.0001`], whereas graph-only category gating adds no significant gain [`B4→B5: p=0.770`].)*

#### Table 10c: All-Six-Category (`Full6`) vs. Rule Gate (`E3a`) and Learned Gate (`NativeL5`) Across Six Pairs (Stage 0 Audit)

| Verifier Backbone | Dataset | All-6 `Full6` `MAE` ↓ | Rule Gate `E3a` `MAE` ↓ | Diff (`E3a − Full6`) | Learned Gate `NativeL5` ↓ *(Hist. Protocol)* |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `MedGemma2:E4B` | `RadEvalX 100` | **0.23826** | 0.24705 | `+0.00879` | 0.25923 |
| `Gemma4:E4B` | `RadEvalX 100` | 0.26923 | **0.25297** | **`-0.01626`** *(sole gain)* | 0.26680 |
| `Ministral-3:14B` | `RadEvalX 100` | **0.28326** | 0.28888 | `+0.00562` | **0.27765** |
| `MedGemma2:E4B` | `MIMIC-300` | 0.22776 | 0.23424 | `+0.00648` | **0.22577** |
| `Gemma4:E4B` | `MIMIC-300` | **0.21105** | 0.21753 | `+0.00648` | 0.21934 |
| `Ministral-3:14B` | `MIMIC-300` | **0.22194** | 0.22698 | `+0.00504` | 0.24385 |

*(Note: `Full6` and `E3a` correspond to Stage 0 `Full6_L3_D1_Cold` and `D1_Dual_Cold`; `NativeL5` is `NativeL5_g030_Cold`.)*

**Takeaway**: (1) **Scoped Attribution of Unmatched Entities vs. Attribute Conflict Edges (with Non-Rare AP Sensitivity)**: Under unified empty-side schemas and capacity parity (`[:6]`), Table 10a shows: (a) **Unmatched positive entities drive count-MAE and omission reduction**—`G3b` lowers `RadEvalX` MAE from `G0 (0.3098)` to **`0.2531` (`p = 0.0002`)** and cuts `OM Cost(5)` to `1.381 / 1.120`; (b) **Narrowed attribution for `G3b → G3` `Macro-AP` lift**: the `+0.1730` 6-class `Macro-AP` jump (`0.6100 → 0.7830`) comes almost entirely from sparse `LOC (n=2, 0.20 → 0.75)` and `SEV (n=1, 0.50 → 1.00)` (combined `+0.1750`), while the 4 non-rare classes move `0.7400 → 0.7370` (with count MAE `+0.0195` higher, `p = 0.0074`). Thus attribute conflict edges provide targeted rare-class location/severity signals rather than uniform 4-class AP superiority; paired with A0 prior, `G3 + A0` achieves the best MAE (`0.2396`), `Brier` (`0.0939`), and 4-class non-rare `AP4` (`0.8060` vs. `G0+A0 0.7939`, `p = 0.0280`); (c) **Hungarian vs. greedy matching under parity `[:6]` shows no significant difference on short reports** (`+0.0013, p = 0.7310`). (2) **Intrinsic Validity & Regime Boundary**: Table 10b confirms strong zero-verifier-LLM alignment on `RadEvalX` (`OM ρ = 0.7452, AUROC = 0.8899, AP = 0.9515`; total `AUROC = 0.9261`) and across all five `locked_test_1200` targets (`AUROC 0.76–0.90`). Full-dataset `G3` beats `G0` (`p = 0.0008`), whereas at the 96%-accept cascade level `G0 vs. G3` is non-significant (`p = 0.5614`), and synthetic sentence-edit `MIMIC-300` favors cheap sentence diff `G2` (`0.1980, p = 0.0162`). Table 10c confirms `Full6` beats `E3a` on 5/6 pairs.

---

## 6. Reference-Free Frontal CXR Multimodal Extension (RQ3)

Figure 8 and Tables 11a–11b evaluate visual evidence gains, image-pairing dependency, and zero-shot VLM verifier boundaries without reference reports.

![Figure 8: Reference-Free Frontal CXR Extension — Overall Detection, Visual Gain & Shuffle Control, and Zero-Shot 4B VLM Boundary](figures/en/fig08_multimodal_cxr_en.png)

### 6.1 Overall Detection and Per-Category Visual Gain

#### Table 11a: Reference-Free Frontal CXR Drafter Comparison (Frozen Locked Test, 1,000 Unseen Patients)

| Model (Reference-Free Inference) | Overall `AP` ↑ | Overall `AUROC` ↑ | Overall `F1@0.5` ↑ | 4-Cat `Macro-AP` (`FP / OM / LOC / SEV`) | Prior `Unknown AUROC` | Component Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Image-Only (`BiomedCLIP` 15k) | 0.6117 | 0.5235 | 0.7500 | `0.2423` (`0.559 / 0.325 / 0.060 / 0.026`) | 0.7334 | `6.40 ms` |
| Text-Only (`BiomedBERT` 15k) | 0.8735 | 0.8046 | 0.7723 | `0.6322` (`0.777 / 0.403 / 0.690 / 0.659`) | 0.9230 | `3.86 ms` |
| Generic Vision Fusion (`ConvNeXt-384` 15k) | 0.8777 | 0.8094 | 0.7631 | `0.5805` (`0.785 / 0.498 / 0.690 / 0.349`) | 0.9420 | `10.49 ms` |
| **Medical Vision Fusion (`BiomedCLIP` 15k)** | **`0.8911`** | **`0.8290`** | **`0.7841`** | **`0.6386` (`0.817 / 0.544 / 0.668 / 0.525`)** | **`0.9478`** | **`10.56 ms`** |

*(Note: Overall metrics evaluate binary detection of any observable error; 4-category Macro-AP averages per-category AP across `FP`, `OM`, `LOC`, and `SEV`.)*

**Combined-System Comparison**: On 1,000 frozen patients (60% positive; uninformative constant `AP = 0.600`, `AUROC = 0.500`, always-positive `F1 = 0.7500`), 15k medical vision–text fusion improves overall `AP` by `+0.0175` over text-only (95% CI `[+0.0064, +0.0297], p_boot = 0.0020`), lifting `AUROC` to `0.8290` and `F1@0.5` to `0.7841`. Crucially, Figure 8b shows strong category divergence: visual fusion delivers large gains on **omission `OM AP` (`+14.04` pts**, `[+0.0802, +0.1914], p = 0.0002`) and **false prediction `FP AP` (`+4.04` pts**, `[+0.0202, +0.0605], p = 0.0002`), while **trailing text-only on `LOC` (`−0.0211`) and `SEV` (`−0.1342`)**. Although `BiomedCLIP-224` outperforms `ConvNeXt-384` overall, they differ in pretraining corpus, architecture, and resolution simultaneously, precluding isolation of pretraining alone; moreover, image-only `F1@0.5 (0.7500)` matches the always-positive baseline, text-only attains `0.897` AUROC on minimal counterfactuals, and `Unknown AUROC = 0.9478` mainly reflects lexical temporal cues.

### 6.2 Strict Image-Shuffle Input Dependency Control

*Question*: Does the trained fusion drafter truly rely on matched test radiographs? *Controls*: Identical trained 15k `BiomedCLIP` fusion weights, candidate reports, and labels. *Intervention*: Randomly permuting radiographs across test patients. *Result*: Overall `AP` drops by $\Delta_{\text{shuffle}} = +0.0365$ (`0.8911 → 0.8546`, 95% CI `[+0.0243, +0.0498], p_boot = 0.0002`), `OM AP` plunges `0.1442` (`0.5436 → 0.3993`, $p=0.0002$), random mismatch `AUROC` drops `0.1554` ($p=0.0002$), and same-view hard mismatch `AUROC` drops `0.0572` (`0.6526 → 0.5954`, $p=0.0344$). Across `2k → 5k → 15k` training studies, matched `AP` rises `0.7890 → 0.8369 → 0.8911` and shuffle drop grows `0.0089 → 0.0087 → 0.0365`. *Scope*: Because shuffled `AP` (`0.8546`) falls below text-only (`0.8735`), `0.0365` combines helpful visual signal and mismatched-image interference; with three scale points and one seed, we report stronger visual grounding at larger scale without claiming a sharp phase transition.

### 6.3 Zero-Shot Multimodal Verifier Boundary

#### Table 11b: Fine-Tuned Fusion Drafter vs. Zero-Shot 4B VLMs on Stratified Development Slice (`dev_120`, 120 Cases)

| Model / Strategy (Same 120-Case Dev Slice) | Valid JSON | Latency (ms) | Latency Source | Overall `AP` ↑ | Overall `AUROC` ↑ | Overall `F1@0.5` ↑ | Peak VRAM |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| `MedGemma2:E4B` Zero-Shot VLM (GBNF) | `100.0%` | `429.48` | Live Measured | `0.7306` | `0.5813` | `0.2222` | `5.06 GiB` *(5,179 MiB)* |
| `Gemma4:E4B` Zero-Shot VLM (GBNF) | `100.0%` | `441.13` | Live Measured | `0.7337` | `0.6112` | `0.2609` | `4.91 GiB` *(5,031 MiB)* |
| **15k Medical Vision Fusion Drafter** | — | **`10.56`** | Component Timing | `0.9046` | `0.8067` | **`0.7895`** | — |
| 50%-Accept Soft Ensemble (+ `MedGemma2` VLM) | — | `225.30` | Expected Estimate | **`0.9067`** | **`0.8139`** | `0.6400` | — |

*(Note: Restricted strictly to the 120-case stratified dev slice, separate from Table 11a's 1,000-case frozen test set. Soft-ensemble latency is linearly estimated by call rate; full 0%–100% sweep appears in Appendix Figure A3b.)*

**Boundary Conclusion**: On this stratified 120-case slice (`80` positives / `40` negatives; constant `AP = 0.6667`, always-positive `F1 = 0.8000`), both zero-shot 4B VLMs achieve `100%` valid JSON yet emit only **`10/120`** (`TP=10, FP=0, FN=70`) and **`12/120`** (`TP=12, FP=0, FN=68`) positive predictions at threshold `0.5`, displaying severe low recall (`AP 0.731–0.734, F1 0.222–0.261`). Soft ensembling escalates cases with smallest $|p_{\text{draft}} - 0.5|$, averaging probabilities equally ($0.5\,p_{\text{draft}} + 0.5\,p_{\text{VLM}}$) at threshold `0.5`: a 50% ensemble raises `AP` by only `+0.0021` while dropping fixed-threshold `F1` by `−0.1495` (and even the fine-tuned drafter's `F1 = 0.7895` trails the `0.8000` always-positive baseline on this slice, underscoring that ranking and fixed-threshold classification must be evaluated separately). Under the current 120-case dev slice, two zero-shot 4B VLMs, fixed prompts, and current escalation/soft-ensemble strategy, **no stable, cost-effective multimodal verification gain is observed** (targeted VLM adaptation or specialized subset routing remains for future work).

---

## 7. Discussion, Limitations, and Data Governance

1. **Operating Conditions for Task-Level Macro-Speculation**: Across text and vision, three empirical boundaries emerge: (a) large-scale distributional supervision and dual-teacher KD substantially elevate lightweight drafters; (b) in-distribution, selective escalation yields conditional improvement across 45 escalated locked-test cases, whereas low-escalation (`MIMIC-300`, 5 cases) or weak-verifier (zero-shot 4B VLM) regimes produce no positive net gain; (c) under severe clinical annotation shifts (`RadEvalX`), large-model verifiers regain superiority and frozen proxy CRC thresholds fail.
2. **Clinical Omission Risk and Alert Fatigue**: On `RadEvalX`, report-level alert rates reach `83%–99%` under standard counts (`93%–100%` under the 83.3% quantile) with low specificity (`2.3%–38.6%`), establishing report-level presence recall rather than event-level zero miss. Clinical deployment requires dedicated recalibration on an independent clinical cohort containing sufficient positive and negative cases to jointly bound recall and specificity.
3. **Data Governance and External Validity**: (a) All large-scale MIMIC proxy experiments rely on a public third-party Kaggle derivative whose redistribution provenance and alignment with official PhysioNet releases remain unverified; until authorized access is completed, all MIMIC results represent exploratory technical analysis rather than clinical validation; (b) `RadEvalX 100` participated in earlier model screening and contains sparse `LOC=2, SEV=1` positives; (c) proxy labels in the reference-free frontal CXR task lack independent radiologist adjudication and omit lateral views present in `75.7%` of exams.

---

## 8. Conclusion and Future Work

Anchored on **Task-Level Macro-Speculative Verification (`Draft–Gate–Sparse–Verify`)**, this work integrates distributional drafting, unconfounded distillation, tie-safe finite-sample CRC gating, on-demand assertion-conflict graphs, native batched template verification, and reference-free frontal CXR evaluation on a single V100-16GB GPU. Three conclusions summarize our findings:
1. Under **one unified `bs=1` executable `G3` end-to-end protocol**, selective verification (`3.75%` escalation, `45` cases) significantly reduces count `MAE` over standalone drafting (`0.0635 → 0.0600, p_boot = 0.0070, p_holm = 0.0070`; `Micro-F1 0.8805 → 0.8909, Brier 0.0363 → 0.0338`; deduplicated/denoised `n = 1,167, p = 0.0102`) on 1,200 unseen patients, beats same-budget naive uncertainty gates (`p_boot = 0.0001, p_holm = 0.0004`) and 1,000-draw random escalation (`100%` win rate, `p_mc = 0.001`), and keeps positive excess loss (`0.0066`) below `0.015`, while stratified analysis shows gains concentrate on unseen lexical `Bank B` zero-error false-alarm suppression (`+0.0385`) and single-error correction rather than multi-error mixtures;
2. Across **100% of all three full queues** live on a single V100, the unified `G3` cascade at the exact 45-escalation operating point cuts locked-test mean latency from `185.42 ms` to `10.77 ms` (`5.39 → 92.77 pairs/s`, **`17.21×`**, `7,217 MiB` peak VRAM; conservative same-session Stage 6 46-esc baseline `12.32 ms / 81.11 pairs/s / 15.04×`; isolated standalone draft `4.66 ms / 214.19 pairs/s / 1,313 MiB`), with exact full-queue speedups of **`23.23×`** on `MIMIC-300` and **`4.04×`** on `RadEvalX 100`, sustaining `73.8–76.4 pairs/s` under primary `4.33%` single-lock concurrency;
3. Assertion-conflict knowledge graphs align strongly with clinical omissions (`RadEvalX AUROC = 0.890`) and total errors (`0.926`) with zero verifier LLM calls and yield statistically significant gains on full `locked_test_1200` (`p = 0.0008`) and real radiologist `RadEvalX 100` (without prior `p = 0.0090`; with prior `p = 0.0280`), with unmatched positive entities driving count-MAE reduction and attribute-edge lifts concentrated on rare classes and `G3+A0` (`AP4 = 0.8060`) while 96.25%-accept cascade `G0 vs. G3` is non-significant (`p = 0.5614`); distribution shifts, asymmetric omission costs, and reference-free visual evidence alter relative advantages and require target-regime verification.

Future priorities include (1) official PhysioNet-authorized `MIMIC-CXR` and `ReXVal` blind clinical validation, (2) online OOD detection, adaptive risk recalibration, and LoRA fine-tuning of multimodal VLM verifiers on hard escalated cases, and (3) multi-view (frontal + lateral) and longitudinal radiograph verification covering prior comparisons natively.

---

## References

[1] F. Yu, M. Endo, R. Krishnan, et al., "Evaluating progress in automatic chest X-ray radiology report generation (ReXVal)," *Patterns*, vol. 4, no. 9, 2023.  
[2] J. Xu, et al., "RadEval: A unified framework for radiology text evaluation," *arXiv:2509.18030*, 2025.  
[3] G. Cho, et al., "CREPE: Category-level radiology error prediction with BiomedBERT," *HuggingFace Hub: gihuncho/crepe-biomedbert*, 2025.  
[4] Y. Leviathan, M. Kalman, and Y. Matias, "Fast inference from transformers via speculative decoding," in *Proc. ICML*, PMLR vol. 202, pp. 19274–19286, 2023.  
[5] S. Jain, A. Agrawal, A. Saporta, et al., "RadGraph: Extracting clinical entities and relations from radiology reports," in *Proc. NeurIPS Datasets and Benchmarks*, 2021.  
[6] Google Health AI Developer Foundations, "MedGemma 2 Technical Model Card," 2026.  
[7] D. Demner-Fushman, M. D. Kohli, M. B. Rosenman, et al., "Preparing a collection of radiology examinations for distribution and retrieval (IU-Xray)," *JAMIA*, vol. 23, no. 2, pp. 304–310, 2016.  
[8] S. Zhang, Y. Xu, N. Usuyama, et al., "A multimodal biomedical foundation model trained from fifteen million image–text pairs (BiomedCLIP)," *NEJM AI*, 2025.  
[9] Google Health AI Developer Foundations, "MedSigLIP Model Card," 2025.  
[10] Y. Geifman and R. El-Yaniv, "Selective classification for deep neural networks," in *Proc. NeurIPS*, 2017.  
[11] H. Mozannar and D. Sontag, "Consistent estimators for learning to defer to an expert," in *Proc. ICML*, 2020.  
[12] N. Gupta, H. Narasimhan, W. Jitkrittum, et al., "Language model cascades: Token-level uncertainty and beyond," in *Proc. ICLR*, 2024.  
[13] A. N. Angelopoulos, S. Bates, A. Fisch, L. Lei, and T. Schuster, "Conformal risk control," in *Proc. ICLR*, 2024.  
[14] A. N. Angelopoulos, S. Bates, E. J. Candès, M. I. Jordan, and L. Lei, "Learn then test: Calibrating predictive algorithms to achieve risk control," *Journal of the American Statistical Association*, 2025.  
[15] G. Gerganov et al., "llama.cpp: LLM inference in C/C++ (libllama & libmtmd)," *GitHub*, 2023–2026.  
[16] Y. Dong, C. F. Ruan, Y. Cai, et al., "XGrammar: Flexible and efficient structured generation engine for large language models," in *Proc. MLSys*, 2025.  
[17] A. E. W. Johnson, T. J. Pollard, S. J. Berkowitz, et al., "MIMIC-CXR, a de-identified publicly available database of chest radiographs with free-text reports," *Scientific Data*, vol. 6, no. 317, 2019.  
[18] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On calibration of modern neural networks," in *Proc. ICML*, 2017.  
[19] A. Ostmeier, J. Xu, Z. Chen, et al., "RadEvalX: Expert-annotated radiology report evaluation benchmark (v1.0.0)," *PhysioNet*, 2025.

---

## Appendix

### Appendix A: Nine-Model Exploratory Screening and Internal Code Glossary

#### Table A1: Exploratory Screening of 9 Open-Weight Models (`RadEvalX 100`, Measured in `ext_v100_all9_unified_radevalx.json`)

| Model (Main / Appendix Role) | Architecture & VRAM | Full Output (ms / MAE / `τ_b` / Valid) | Selective Output (ms / MAE / `τ_b` / `ECE_cat`) | Selection Role |
| :--- | :---: | :---: | :---: | :--- |
| **`Ministral-3:14B` (Main)** | Dense 14B / 8.6G | 3569.8 / 0.2743 / 0.6065 / 100% | 861.3 / 0.2614 / 0.6386 / 0.0810 | 14B general dense control |
| **`Gemma4:E4B` (Main)** | Edge E4B / 6.6G | 1041.4 / 0.2617 / 0.6496 / 100% | 331.3 / 0.2798 / 0.5946 / 0.0829 | Iso-arch general control |
| **`MedGemma2:E4B` (Main)** | Medical E4B / 6.6G | 1621.8 / 0.2609 / 0.6228 / 98% | 523.8 / 0.2894 / 0.5518 / 0.1038 | **Primary medical verifier** |
| `Gemma4:12B` | Dense 12B / 8.0G | 3093.3 / 0.3029 / 0.5994 / 100% | 1015.7 / 0.2779 / 0.6553 / 0.0448 | 12B mid-size dense |
| `Qwen2.5-Coder:7B` (App. B) | Dense 7B / 4.7G | 1732.4 / 0.2870 / 0.5378 / 100% | 489.4 / 0.2696 / 0.5631 / 0.0560 | Token-SD 2×2 target |
| `Qwen3.5:9B` | Dense 9B / 6.6G | 2206.9 / 0.2810 / 0.5527 / 99% | 680.4 / 0.2839 / 0.5902 / 0.0754 | 9B general dense control |
| `MedGemma1.5:4B` | Medical 4B / 3.3G | 1695.1 / 0.3263 / 0.3946 / 72% | 395.3 / 0.3484 / 0.4056 / 0.1283 | Earlier light med LLM (low JSON) |
| `LFM2.5:8B` | Hybrid MoE / 5.3G | 717.1 / 0.2837 / 0.4713 / 100% | 281.7 / 0.3042 / 0.4940 / 0.0769 | Exploratory light MoE |
| `GPT-OSS:20B` | Reasoning MoE / 12.0G | 3651.0 / 0.4067 / 0.4047 / 100% | 2424.0 / 0.3039 / 0.5223 / 0.0509 | Large MoE; VRAM-bound |

*(Note: Historical `llama-server` 8-client HTTP throughput reference was `2.54 pairs/s` for `Ministral` and `4.50 pairs/s` for `MedGemma2`, reported separately from native in-process results.)*

#### Table A2: Internal Experiment Codes to Plain-Language Terminology Map

| Internal Code | Plain-Language Term in Main Text | Exact Definition |
| :---: | :--- | :--- |
| `A0` / `A1` / `A5` / `A8` | Orig. CREPE / Full Audit / Selective Native / Random Mask | Early evaluation arms (re-audited: `Gemma4 A5 vs A1` $p_{\text{boot}}=0.0258$; `Ministral A5 vs A8` $p_{\text{boot}}=0.0132, p_{\text{holm}}=0.0136$) |
| `B0–B5` | Six-Arm Conflict Graph Matrix | Isolates draft gate, graph gate, and conflict text injection (Table 10b) |
| `C0–C5` | Six-Stage Backend Speedup Chain | Full → Truncate → Compact → Select → Token Inject → Batch Inject (Table 9a) |
| `E3a` / `NativeL5` | Rule-Based / Learned Category Gate | Intra-verification category subset selection strategies |
| `L2` / `L3` / `L4` *(engine)* | Calibrated Count / Batched Template / Parallel No-History | Text inference engine only; CXR tiers use descriptive names to avoid collision |
| `D1` / `q833` | Decoupled Count–Rank / 83.3rd Percentile Omission | Distinct decisions extracted from the same logits or count distribution |

### Appendix B: Classical Token-Level Speculative Decoding 2×2 Factorial Benchmark

#### Table A3: 2×2 Factorial Comparison of Output Format and Token-Level Speculative Decoding (`Qwen2.5-Coder 1.5B + 7B`, `RadEvalX 100`, `ext_v100_M2_sd_vs_e3a.json`)

| Output Format | Token-Level Speculative Decoding | Mean Latency (ms) | Speedup vs. Base | 6-Cat `MAE` ↓ | `Kendall τ_b` ↑ | Observation |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Full Long JSON Output | Off | 1,732.4 | 1.00× | 0.2870 | 0.5378 | Long-decode baseline |
| Full Long JSON Output | On | 1,596.6 | 1.085× | 0.2870 | 0.5378 | Modest speedup on long outputs |
| Concise Selective Output | Off | **489.4** | **3.540×** | **0.2696** | 0.5631 | Short output removes decode bottleneck |
| Concise Selective Output | On | 507.3 | 3.415× *(Negative)* | 0.2706 | **0.5649** | Draft/verify overhead penalizes short JSON |

*(Note: Draft model, target model, single V100 GPU, and test reports are held constant while crossing output format and token-level speculative decoding.)*

### Appendix C: Supplementary Mechanism Figures, Negative Boundaries, and Data Source Index

![Figure A1: Standalone Draft, Realized CRC, and Post-Hoc Oracle Optima (Distinct Coverages) and Pure Positive Excess Loss R+ Sensitivity vs. Config-Specific Budgets](figures/en/figA1_oracle_and_crc_sensitivity_en.png)

*(Figure A1 Note: (a) Oracle uses ground-truth labels post-hoc at its minimum-MAE coverage, which differs from realized CRC acceptance; gaps reflect both ranking and budget differences. (b) `B=1.5` is a truncated-loss sensitivity control whose test `R+` is still measured under full count error.)*

![Figure A2: RadEvalX 100 KG Mechanism Dissection & 2×2 Factorial (+Full Locked-Test G0→G3) and Rule Category Gate minus Full-6 Paired MAE Differences](figures/en/figA2_graph_and_category_ablation_en.png)

![Figure A3: Unified G3 Full-Queue Cascade Quantile Latencies vs. Full-Queue Always-Verify Mean (Log Scale) and Multimodal Soft-Ensemble Acceptance Sweep (0% = All-VLM Soft Ensemble, Not Standalone VLM)](figures/en/figA3_tail_latency_and_vlm_curve_en.png)

#### Table A4: Additional Engineering Mechanisms and Negative Control Boundaries

| Topic | Controls & Intervention | Key Measured Outcome | Attribution & Scope Boundary |
| :--- | :--- | :--- | :--- |
| **Parallel History Removal (`L4`)** | Native batch engine without cross-category history | `RadEvalX` MAE degrades `+0.018` to `+0.032` | Sequential cross-category conditioning is essential |
| **Post-Colon Single Space & Slot `j=0`** | Zero-space standard / reversed / 1-shot (3 models × 2 sets) | Zero-space first-slot legal digit mass collapses to `0.019%–0.484%`; single space sustains `99.69%–99.97%` | Engineering rule mandates post-colon single space; 1-shot alters position & punctuation jointly |
| **Early Sample Routers & `HG2` GNN** | Fixed 20%/30% budget; real vs. shuffled/no edges (15 seeds) | Heavy routers overfit in-domain and trail linear routing on OOD `RadEvalX`; `HG2` shows no edge gain ($p>0.30$) | Generalization is limited by drafter quality & calibration rather than heavier routers or GNN topology |
| **Longitudinal Graph Hotspot Pruning** | 12 multi-visit patients (22→1,029 nodes, keep 16 nodes) | Single-patient (290 nodes) `1.20×`; concatenated 1,029-node pure tensor forward `9.60×` (`−72.1%` inc. VRAM) | Hardware tensor-forward microbenchmark only; no downstream accuracy measured |

#### Table A5: Full-Paper Table and Figure Data-Source Index (Verified Against Local Filenames)

| Tables & Figures | Primary Data Source File | Protocol / Notes |
| :--- | :--- | :--- |
| Tables 4a, 4b (45-esc locked), 7a/7b, 8a/8b (`G3`), 10a/10b; Figs 2, 4, 5, 7b, A2a, A3a | `v2_stage6p2_p1_closure.json`, `stage6p2_per_sample_full.jsonl`, `stage6p2_kg_arms_radevalx_per_sample.jsonl` | **Stage 6.2 Full P1/P2 Closure Core**: unified `bs=1` calibration & exact 45-esc full-queue live timing, capacity-parity `[:6]` KG arms + `AP4` sensitivity, `Bank A/B` & exact-error-count stratification, Stage 6.2 Table 8b alerting, and 2,200+600 enriched per-sample records (`cnt_mean / G0 / dup / noise / kg_signals`) |
| Tables 4b (Always-Verify/Draft/MIMIC/RadEvalX), 9b (Primary Concurrency); Fig 7c | `v2_stage6_part1.json`, `stage6_per_sample_records.jsonl` | 100% full-queue always-verify & standalone live V100 timing, polled peak VRAM & primary-op concurrency |
| Table 5b (5-Rung KD); Fig 3c | `v2_stage6_part2.json`, `v2_stage5_part2.json` | 21.5k unfiltered single-teacher & dual-equal single-factor controls |
| Tables 4a/6/7a/8a/8b (Stage 4 Multi-Config Refs); Figs 6, A1 | `v2_stage4_f1_f10.json` | Stage 4 historical multi-config controls & asymmetric omission audit |
| Table 10a (`G1`/`G2` & `MIMIC-300` controls) | `v2_stage5_part1.json` | Stage 5 lexicon/diff controls |
| Tables 5a, 5b (20k IU); Fig 3a–b/d | `v2_stage1_scaling.json`, `v2_stage2_kd.json` | Scaling, anti-shortcut controls & per-class AP |
| Table 9b (0.33% & 100% concurrency); Fig 7c | `v2_stage2c_cascade.json`, `v2_stage4_f1_f10.json` | Historical two-worker concurrency (`n=300` & `n=120`) |
| Table 10c; Fig A2b | `v2_stage0_audit.json` | Stage 0 unified `Full6` vs. `E3a` / `NativeL5` audit |
| Tables 11a, 11b; Figs 8, A3b | `v2_stage3_routeB.json`, `v2_stage4_f1_f10.json` | Reference-free CXR fusion, shuffle & VLM boundary |
| Tables 9a, A1, A3, A4; Fig 7a | `unified_v2_master_summary.json`, `unified_v2_p1_kg_and_c3.json`, `ext_v100_all9_unified_radevalx.json`, `ext_v100_M2_sd_vs_e3a.json`, `p3_radevalx_upgrades.json`, `unified_v2_p1_routers_and_hg2.json` | Historical 6-stage backend, 6-arm graph, 9-model screen, 2×2 SD & routers/GNN |

### Appendix D: Reproducibility Checklist and Hyperparameter Specification

- **Code & Reproducibility Repository**: https://github.com/Mrapple051108/cxr-macro-speculative-verification (includes all Python/C++ source code, 20 bilingual 300-DPI figures, anonymized `2,200 + 600` Stage 6.2 numeric verification records, and zero-GPU verification script `scripts/verify_reproducibility.py`; excludes all raw MIMIC clinical text, chest radiographs, and model weights).
- **Hardware & Software**: Single NVIDIA Tesla V100-SXM2-16GB (CUDA 11.8), Python 3.11, PyTorch `2.7.1+cu118`, Transformers `4.57.6`, RadGraph, custom-built `llama.cpp` (`libllama.so.1.2.0` + `libmtmd.so.1.2.0`; `unified_eval` with `-fa off -c 4096 --prefix-cache`; `llama-server` with `--mmproj --reasoning-budget 0` and strict GBNF).
- **Model Weights**: `gihuncho/crepe-biomedbert` (110M); `MedGemma2:E4B` (GGUF `5.26 GiB`, `mmproj 991.6 MB`); `Gemma4:E4B` (GGUF `5.12 GiB`, `mmproj 991.6 MB`); `Ministral-3:14B` (GGUF `8.46 GiB`); `BiomedCLIP` (ViT-B/16, `748 MB`, 150 tensors offline); `ConvNeXt-Tiny-384` (`110 MB`, 180 tensors offline).
- **Training & Calibration Hyperparameters**:
  - **Text Distributional Drafter**: `max_length=384`, `eff_batch_size=32` (16×2), FP16 mixed precision + FP32 loss, `AdamW` (encoder lr `2e-5`, heads lr `1e-4`, weight decay `0.01`, warmup `8%`, cosine decay, 3 epochs, grad clip `1.0`, `seed=42`), loss weights $\alpha_{\text{ord}}=0.3, \beta_{\text{exist}}=0.5, \gamma_{\text{KD}}=0.30, T_d=1.8$ (retention weight $\zeta_{\text{retain}}$: `0.10` for Stage 1 supervised, `0.0` for candidate-only control, `0.12` for Stage 2 21.5k hybrid/KD runs).
  - **Reference-Free Fusion Drafter**: frozen L2-normalized FP16 visual features (`512 / 768`-D) + `BiomedBERT` (`max_length=256`, lr `2e-5`) + 384-D symmetric fusion head (lr `3e-4`), `batch_size=32`, 4 epochs, loss `BCE(any) + 0.7·BCE(4-cat) + 0.2·BCE(unknown)`.
  - **CRC Risk Gate**: 36 standardized drafter-only features + Ridge regression ($\alpha=50.0$) fitted on `dev_1200 + cal_prob_600`; $\tau^\star$ locked strictly on independent `cal_risk_600` ($n=600$) at $B_L=5.0, \epsilon=0.015$.
