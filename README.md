# Risk-Constrained Macro-Speculative Inference for Chest Radiology Report Factual Verification

> **From Lightweight Distributional Drafting to Conflict-Aware Selective Large-Model Verification (`Draft–Gate–Sparse–Verify`)**  
> Single NVIDIA Tesla V100-SXM2-16GB · Native `libllama.so` / `libmtmd.so` + PyTorch + `RadGraph`

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB.svg)](requirements.txt)
[![Paper EN PDF](https://img.shields.io/badge/Paper-English%20PDF-008578.svg)](paper/KG2026_Final_Academic_Paper_EN.pdf)
[![Paper ZH PDF](https://img.shields.io/badge/Paper-中文终稿%20PDF-1F4E79.svg)](paper/KG2026_完整学术论文_终稿_中文版.pdf)

---

## Overview

Exhaustive per-report LLM factual verification for chest X-ray (CXR) reports incurs heavy single-GPU latency (`2.5–3.6 s/pair` for full structured outputs), while lightweight biomedical encoders run in `<5 ms` yet degrade under domain and omission shifts. We study **Task-Level Macro-Speculative Verification (`Draft–Gate–Sparse–Verify`)**, a report-level selective verification cascade combining:

1. **Distributional Drafting (`Draft`)**: Upgrading 110M `CREPE-BiomedBERT` into a single-forward multi-task predictor trained with anti-shortcut proxy supervision and dual-teacher distillation (`Gemma4:E4B` + `MedGemma2:E4B`), jointly deriving median counts, ranking expectations, and 83.3rd-percentile omission counts.
2. **Tie-Safe Finite-Sample Conformal Risk Control (`Gate`)**: Locking report-level acceptance thresholds on `600` strictly patient-disjoint calibration patients ($B_L=5.0, \epsilon=0.015$) using drafter-only features.
3. **On-Demand Assertion-Conflict Knowledge Graphs (`Sparse`)**: Triggering `RadGraph` 7-attribute assertion extraction and separated concept–anatomy Hungarian alignment (`G3`) strictly on escalated reports.
4. **In-Process Native Batched Template Verification (`Verify`)**: Linking `libllama.so` directly in C++ (`cpp/unified_eval.cpp`) to inject deterministic JSON keys with a canonical post-colon single space and read untruncated `'0'..'5'` digit logits, blended online with a student-independent original-`CREPE` anchor ($\lambda=0.8$).
5. **Independent Reference-Free Frontal CXR Extension**: Restricting visual prediction to four image-observable error categories `{FP, OM, LOC, SEV}` plus an explicit `Prior Comparison Not Assessable` head (`BiomedCLIP` + `BiomedBERT` fusion) and characterizing zero-shot 4B VLM verifier boundaries.

![Headline Quality and Full-Queue Efficiency Overview](paper/figures/en/fig02_headline_overview_en.png)

---

## Key Verified Results (Stage 6.2 Unified `bs=1` Protocol)

All core headline numbers below are directly reproducible from the anonymized per-sample records in `results/` via `python scripts/verify_reproducibility.py`:

| Evaluation Split & Policy | Accept Rate (Esc.) | Count `MAE` ↓ | `Macro-AP` ↑ | `Micro-F1@0.5` ↑ | `Kendall τ_b` ↑ | Live Mean Latency (`P50 / P95 / P99`) | Throughput (Speedup) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **In-Distribution Locked Test (`n=1,200`)** | | | | | | | |
| ├ Standalone Dual-Teacher Drafter (Isolated) | `100.0%` (`0`) | `0.0635` | `0.9226` | `0.8805` | `0.6555` | `4.66 ms` (`4.49 / 5.59 / 6.03`) | `214.19 p/s` (`39.74×`) |
| ├ **Unified `G3` Risk Cascade (Primary)** | **`96.25%`** (`45`) | **`0.0600`** | `0.9203` | **`0.8909`** | **`0.6825`** | **`10.77 ms`** (`4.73 / 6.19 / 164.20`) | **`92.77 p/s`** (**`17.21×`**\* / `15.04×`) |
| └ Unified `G3` Always-Verify (`n=1,200` live) | `0.0%` (`1,200`) | `0.2015` | `0.6661` | `0.4928` | `0.5555` | `185.42 ms` (`181.1 / 223.5 / 272.0`) | `5.39 p/s` (`1.00×`) |
| **Historical Proxy (`MIMIC-300`, `n=300`)** | `98.33%` (`5`) | `0.0967 → 0.1007` | `0.8915` | `0.8897` | `0.8016` | `8.43 ms` vs. `196.00 ms` | `118.51 p/s` (**`23.23×`**) |
| **OOD Radiologist Consensus (`RadEvalX 100`)** | `78.00%` (`22`) | `0.2550 → 0.2587` | `0.8704` *(4-cat `0.8472`)* | `0.7986` | `0.6012` | `42.02 ms` vs. `169.95 ms` | `23.79 p/s` (**`4.04×`**) |

*\*`17.21×` compares the Stage 6.2 exact 45-escalation live run (`10.77 ms`, `7,217 MiB` peak VRAM) against Stage 6 full-queue always-verify (`185.42 ms`); conservative same-session Stage 6 46-esc baseline is `12.32 ms / 81.11 p/s / 15.04×`.*

### Highlights & Honest Failure Boundaries
- **In-Distribution Gain & Competing Gates**: `ΔMAE = +0.00351` (`p_boot = 0.0070`, Holm-adjusted `0.0070`), `R+ = 0.00662 ≤ 0.015`, outperforming same-budget naive entropy (`0.07619`) and risk-head (`0.07742`) gates (`p_holm = 0.0004`) and `100%` of 1,000 random draws (`p_mc = 0.001`), robust after deduplication & denoising (`n=1,167, p=0.0102`).
- **Lexical-Shift False-Alarm Mechanism**: Post-hoc stratification reveals that net cascade gains concentrate on unseen lexical `Bank B` zero-error false-alarm suppression (`Bank B +0.00892, p=0.0002`; all 21 zero-error escalations come from `Bank B`, `0.05903 → 0.02056`), while multi-error mixtures (`≥2` errors) slightly favor the fine-tuned drafter (`-0.00617`).
- **Knowledge Graph Mechanism Dissection**: Full `G3` significantly beats no-graph verification on full `locked_test_1200` (`0.2094 → 0.2015, p=0.0008`) and `RadEvalX 100` (without prior `0.3098 → 0.2725, p=0.0090`; with A0 prior `0.2664 → 0.2396, p=0.0280`), while unmatched positive entities (`G3b`, `0.2531`) drive count-MAE reduction, rare `LOC/SEV` dominate `G3b → G3` `Macro-AP`, and at `96.25%` acceptance cascade `G0 vs. G3` is non-significant (`p=0.5614`).
- **OOD & Multimodal Boundaries**: Frozen proxy CRC thresholds overshoot on `RadEvalX` (`R+ = 0.0512 > 0.015`) with high report-level alert fatigue (`86%–100%`); in reference-free frontal CXR (`n=1,000`), `BiomedCLIP` fusion lifts overall `AP` (`0.8735 → 0.8911, p=0.0020`, `OM +14.04` pts) with strong image-shuffle sensitivity (`ΔAP = +0.0365, p=0.0002`), whereas zero-shot 4B VLMs show no consistent review gain.

---

## Repository Structure

```text
cxr-macro-speculative-verification/
├── course_submission/
│   ├── ieee_main_paper.tex                         # Concise English IEEE two-column LaTeX source (7 pages, <= 10-page limit)
│   ├── ieee_main_paper.pdf                         # Compiled English IEEE two-column main paper PDF (7 pages)
│   ├── supplementary_material.tex                  # English companion supplement LaTeX source
│   ├── supplementary_material.pdf                  # Compiled English companion supplement PDF (6 pages)
│   ├── ieee_main_paper_zh.tex                      # Concise Chinese IEEE two-column XeLaTeX source (6 pages, <= 10-page limit)
│   ├── ieee_main_paper_zh.pdf                      # Compiled Chinese IEEE two-column main paper PDF (6 pages)
│   ├── supplementary_material_zh.tex               # Chinese companion supplement XeLaTeX source
│   ├── supplementary_material_zh.pdf               # Compiled Chinese companion supplement PDF (6 pages)
│   └── figures_zh/                                 # 11 crisp 300-DPI Chinese figures (incl. Fig 1 architecture PNG)
├── arxiv/
│   ├── main.tex                                    # Pure-ASCII pdflatex arXiv preprint source
│   ├── main_preview.pdf                            # Compiled 25-page arXiv preview PDF
│   ├── ARXIV_SUBMISSION_METADATA.md                # Ready-to-paste arXiv metadata & 1,890-char abstract
│   └── figures/                                    # 11 crisp 300-DPI English figures (incl. Fig 1 architecture PNG)
├── paper/
│   ├── KG2026_Final_Academic_Paper_EN.md           # Full English manuscript
│   ├── KG2026_Final_Academic_Paper_EN.pdf          # Compiled English PDF (30 pages)
│   ├── KG2026_完整学术论文_终稿_答辩修订版.md         # Full Chinese manuscript
│   ├── KG2026_完整学术论文_终稿_中文版.pdf            # Compiled Chinese PDF (29 pages)
│   └── figures/
│       ├── en/                                     # 10 publication-grade 300-DPI English PNGs
│       └── zh/                                     # 10 publication-grade 300-DPI Chinese PNGs
├── cpp/
│   ├── unified_eval.cpp                            # Native libllama.so batched-template verifier
│   └── e3a_probe.cpp                               # Native logit-probe utility
├── src/
│   ├── graph_engine.py                             # RadGraph 7-attribute assertion & Hungarian aligner
│   ├── graph_models.py                             # Graph neural baseline models
│   ├── data_builder.py                             # Dataset construction utilities
│   ├── exp_e1_e2_e3_dev60_pilot.py                 # Compact subgraph formatting & short-key protocol
│   └── run_unified_3models_suite.py                # Unified 3-backbone prompt wrapper & evaluation
├── scripts/
│   ├── verify_reproducibility.py                   # Zero-GPU forensic verifier for all Stage 6.2 tables
│   ├── build_large_scale_mimic_splits.py           # Patient-disjoint split & anti-shortcut generator
│   ├── stage0_complete_audit.py                    # Stage 0 Full6 vs E3a/NativeL5 audit
│   ├── stage1_routeA_distributional_crepe.py       # Distributional drafter scaling & anti-shortcut
│   ├── stage2_routeA_teacher_kd.py                 # Dual-teacher logit caching & reliability KD
│   ├── stage2c_cascade_and_concurrency.py          # Tie-safe CRC & concurrency benchmarks
│   ├── stage3_routeB_multimodal.py                 # Reference-free frontal CXR vision–text fusion
│   ├── stage4_final_f1_f10_audit.py                # Multi-config controls & asymmetric Cost(5) audit
│   ├── stage5_part1_unified_and_kg.py              # Lexicon/diff KG controls
│   ├── stage5_part2_equal_kd.py                    # Dual-equal KD control
│   ├── stage6_part1_unified_e2e_v100.py            # 100% full-queue live single-V100 benchmark
│   ├── stage6_part2_kg_deep_and_unfiltered_kd.py   # Unfiltered single-teacher KD & full G0 vs G3
│   ├── stage6_patch_p1_closure.py                  # Stage 6.2 full P1/P2 closure & 45-esc live run
│   ├── audit_data_leakage_forensic.py              # Cross-split patient/study/DICOM leakage auditor
│   ├── plot_v6_clear_figures.py                    # Bilingual 300-DPI figure generator
│   └── md_to_academic_pdf.py                       # Pandoc + Edge headless PDF compiler & margin auditor
├── results/
│   ├── v2_stage6p2_p1_closure.json                 # Canonical Stage 6.2 summary
│   ├── stage6p2_per_sample_full.jsonl              # 2,200 anonymized per-sample records (incl. cal_risk_600)
│   ├── stage6p2_kg_arms_radevalx_per_sample.jsonl  # 600 anonymized RadEvalX 6-arm KG records
│   └── *.json                                      # Stages 0–6 & appendix historical JSON logs
├── requirements.txt
└── LICENSE
```

---

## Quick Verification (Zero GPU Required)

Recompute the Stage 6.2 CRC calibration, 3-queue quality (`MAE`, `Macro-AP`, `Micro-F1`, `Kendall τ_b`, `Brier`), risk decomposition, competing gates, Holm-adjusted p-values, 45-esc live runtime, Bank A/B stratification, 6-arm KG ablation, 2×2 interaction (`p=0.4428`), 30 zero-LLM intrinsic KG metrics, and Table 8b alerting directly from `results/`:

```bash
pip install numpy scipy scikit-learn
python scripts/verify_reproducibility.py
```

---

## Data Governance & Privacy Notice

- **Zero Clinical Data Redistributed**: This repository contains **only** source code, manuscripts, figures, aggregate JSON summaries, and **anonymized numeric prediction logs** (`sample_id` replaced with sequential split indices such as `locked_0000`). No MIMIC-CXR clinical report text, chest radiographs, PhysioNet credentials, or model weights are included.
- **Exploratory Proxy Status**: Large-scale MIMIC-derived experiments used a third-party public Kaggle derivative while official PhysioNet `MIMIC-CXR` and `ReXVal` access remained pending. Researchers intending clinical deployment must obtain authorized PhysioNet access and perform independent clinical validation before use.
