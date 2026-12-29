# arXiv Submission Metadata Sheet (Ready to Copy-Paste)

- **Upload Bundle**: `arxiv_submission.tar.gz` (contains `main.tex` + 11 PNGs in `figures/`; does **NOT** contain compiled `main.pdf`, per arXiv AutoTeX requirements)
- **Local Preview PDF**: `main_preview.pdf` (compiled via `pdflatex` with TeX Live 2025)

---

## 1. Title
```text
Risk-Constrained Macro-Speculative Inference for Chest Radiology Report Factual Verification
```

## 2. Authors
```text
Junjie Zeng
```
*(Affiliation: Zhejiang Sci-Tech University)*

## 3. Abstract (1890 / 1,920 characters — strictly within arXiv limit)
```text
Large language models (LLMs) enable fine-grained factual verification of chest X-ray (CXR) reports, yet exhaustive verification is costly and relative advantages shift across distributions and modalities. We propose Task-Level Macro-Speculative Verification (Draft-Gate-Sparse-Verify), letting a lightweight predictor handle routine reports while escalating high-risk cases to conflict-aware LLM verification under a positive-excess-loss budget. On 11,307 patient-disjoint MIMIC-CXR-derived subjects, we upgrade a 110M biomedical encoder into a single-forward distributional drafter via anti-shortcut proxy supervision and dual-teacher distillation (Gemma4:E4B, MedGemma2:E4B), lock thresholds on 600 independent patients with tie-safe finite-grid Conformal Risk Control ($B_L=5.0, \epsilon=0.015$), and invoke on-demand RadGraph 7-attribute Hungarian conflict graphs (G3) plus native libllama.so batched-template verification ($\lambda=0.8$) strictly on escalated cases. Across 100% of three queues on one V100-16GB GPU, the unified G3 cascade escalates 45/1,200 held-out patients (96.25% accept), cutting MAE from 0.0635 to 0.0600 ($p=0.0070$, Holm 0.0070; Micro-F1 0.8909, $R^+=0.0066 \le 0.015$) and mean latency from 185.42 to 10.77 ms (92.77 pairs/s, 17.21x vs. always-verify; same-session 46-case baseline 15.04x). Gains concentrate on unseen lexical Rule Set B zero-error false-alarm suppression while multi-error mixtures trail drafting. Full G3 beats no-graph verification on locked_test ($p=0.0008$) and radiologist RadEvalX ($p=0.0090$; with A0 prior $p=0.0280$), whereas frozen proxy thresholds overshoot OOD ($R^+=0.0512$). In an independent 1,000-patient reference-free frontal CXR task, medical fusion lifts AP (0.8735 to 0.8911, OM +14.04 pts) while zero-shot 4B VLMs show no consistent review gain. Code: https://github.com/Mrapple051108/cxr-macro-speculative-verification
```

## 4. Categories
- **Primary Category**: `cs.CV` (Computer Vision and Pattern Recognition) — or `cs.CL` (Computation and Language) if emphasizing text verification
- **Cross-list Categories**: `cs.CL` (Computation and Language), `cs.LG` (Machine Learning), `cs.AI` (Artificial Intelligence)

## 5. Comments
```text
Single-GPU V100-16GB end-to-end study with 2,800 anonymized per-sample verification records. Code and reproduction scripts: https://github.com/Mrapple051108/cxr-macro-speculative-verification
```

## 6. License Recommendation
- **Recommended**: `arXiv.org perpetual, non-exclusive license` (standard default for conference/journal submissions, e.g., MICCAI / ICML / NeurIPS) or `CC BY 4.0` (if preferring maximally open reuse).

## 7. First-Time Submission Note (Endorsement)
- For a brand-new account submitting to `cs.CV` / `cs.CL`, arXiv may request an **Endorsement** from an established arXiv author in `cs.CV` / `cs.CL` (for example, your faculty advisor or a senior lab colleague with >= 3 papers in `cs.CV`/`cs.CL`). Your submission will show an endorsement link/code automatically on the arXiv submission screen if required.
