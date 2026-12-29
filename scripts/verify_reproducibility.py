#!/usr/bin/env python3
"""
Standalone zero-GPU forensic verifier for `cxr-macro-speculative-verification`.
Recomputes all core Stage 6.2 tables directly from the anonymized per-sample JSONLs in `results/`.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def crc_tie_safe(scores: np.ndarray, losses: np.ndarray, eps: float = 0.015, b_max: float = 5.0):
    n = len(scores)
    capped = np.minimum(b_max, np.maximum(0.0, losses))
    uniq = np.unique(scores)
    best_tau = -float("inf")
    best_emp = 0.0
    best_lhs = b_max / (n + 1)
    for u in uniq:
        acc = scores <= u
        s = float(capped[acc].sum())
        lhs = (s + b_max) / (n + 1)
        if lhs <= eps + 1e-12:
            best_tau = float(u)
            best_emp = s / n
            best_lhs = lhs
    return best_tau, best_emp, best_lhs, len(uniq)


def paired_boot(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 42):
    rng = np.random.default_rng(seed)
    diff = a - b
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    bs = diff[idx].mean(axis=1)
    p = max(2.0 * min(float((bs <= 0).mean()), float((bs >= 0).mean())), 1.0 / n_boot)
    return float(diff.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), p


def summarize(rows: list[dict], prefix: str):
    gt = np.array([r["gt"] for r in rows], dtype=np.float64)
    cnt = np.array([r[f"{prefix}_cnt_med"] for r in rows], dtype=np.float64)
    rnk = np.array([r[f"{prefix}_cnt_mean"] for r in rows], dtype=np.float64)
    prob = np.array([r[f"{prefix}_prob_exist"] for r in rows], dtype=np.float64)
    yb = (gt > 0).astype(int)
    mae = float(np.abs(cnt - gt).mean())
    aps = [average_precision_score(yb[:, c], prob[:, c]) for c in range(6) if 0 < yb[:, c].sum() < len(yb)]
    map6 = float(np.mean(aps))
    mic_ap = float(average_precision_score(yb.ravel(), prob.ravel()))
    mic_f1 = float(f1_score(yb.ravel(), (prob.ravel() >= 0.5).astype(int)))
    tau_b = float(kendalltau(gt.sum(axis=1), rnk.sum(axis=1)).statistic)
    brier = float(np.mean((prob - yb) ** 2))
    return mae, map6, mic_ap, mic_f1, tau_b, brier


def main():
    rows = load_jsonl(RES / "stage6p2_per_sample_full.jsonl")
    kg_rows = load_jsonl(RES / "stage6p2_kg_arms_radevalx_per_sample.jsonl")
    print(f"Loaded {len(rows)} primary per-sample rows + {len(kg_rows)} KG-arm rows.")

    # 1. CRC Calibration
    cal = [r for r in rows if r["split"] == "cal_risk_600"]
    sc_c = np.array([r["rscore"] for r in cal])
    ls_c = np.maximum(0.0, np.array([r["loss_draft"] for r in cal]) - np.array([r["loss_full_g3"] for r in cal]))
    tau, emp, lhs, n_uniq = crc_tie_safe(sc_c, ls_c)
    n_acc_cal = int((sc_c <= tau).sum())
    print(f"\n[1] CRC cal_risk_600 (n={len(cal)}, n_unique={n_uniq}): tau*={tau:.10f}, accept={n_acc_cal}/{len(cal)} ({n_acc_cal/len(cal):.4%}), emp_R+={emp:.6f}, LHS={lhs:.6f} <= 0.015")
    assert n_acc_cal == 569 and lhs <= 0.015

    # 2. Three-queue quality & risk
    print("\n[2] Three-Queue Quality & Risk Decomposition:")
    for sp in ("locked_test_1200", "mimic_300", "radevalx_100"):
        sub = [r for r in rows if r["split"] == sp]
        acc = np.array([r["accepted"] for r in sub], dtype=bool)
        ld = np.array([r["loss_draft"] for r in sub])
        lc = np.array([r["loss_cascade"] for r in sub])
        lv = np.array([r["loss_full_g3"] for r in sub])
        rp = float(np.mean(acc * np.maximum(0.0, ld - lv)))
        rm = float(np.mean(acc * np.maximum(0.0, lv - ld)))
        d_m = summarize(sub, "s1")
        c_m = summarize(sub, "cas")
        print(f"  {sp:18s} esc={(~acc).sum():2d}/{len(sub)} | Draft MAE={d_m[0]:.5f} -> Cas MAE={c_m[0]:.5f} (AP={c_m[1]:.4f}, F1={c_m[3]:.4f}, tau_b={c_m[4]:.4f}, Brier={c_m[5]:.5f}) | R+={rp:.5f} R-={rm:.5f}")

    # 3. Locked test significance, live 45-esc timing, Bank A/B & Dedup/Denoise
    lck = [r for r in rows if r["split"] == "locked_test_1200"]
    ld = np.array([r["loss_draft"] for r in lck])
    lc = np.array([r["loss_cascade"] for r in lck])
    acc = np.array([r["accepted"] for r in lck], dtype=bool)
    lats = np.array([r["lat_cascade_ms"] for r in lck])
    diff, lo, hi, p = paired_boot(ld, lc)
    print(f"\n[3] locked_test_1200 Primary H1: Draft-Cas = {diff:+.5f} CI=[{lo:+.5f}, {hi:+.5f}] p_boot={p:.4f}")
    print(f"    Live 45-esc timing: mean={lats.mean():.2f} ms, P50={np.percentile(lats,50):.2f}, P95={np.percentile(lats,95):.2f}, P99={np.percentile(lats,99):.2f}, idx845={lats[845]:.3f} ms (acc={acc[845]})")
    for name, mask in [
        ("clean_dedup_1167", np.array([not r["is_exact_dup"] and not r["is_cancel_noise"] for r in lck])),
        ("bank_A", np.array([r["rule_bank"] == "bank_A" for r in lck])),
        ("bank_B", np.array([r["rule_bank"] == "bank_B" for r in lck])),
        ("bank_B_zero_err", np.array([r["rule_bank"] == "bank_B" and r["true_error_total"] == 0 for r in lck])),
    ]:
        df, _, _, pv = paired_boot(ld[mask], lc[mask])
        print(f"    {name:18s} n={mask.sum():4d} esc={(~acc[mask]).sum():2d} diff={df:+.5f} p={pv:.4f}")

    # 4. 6-Arm KG Mechanism & 2x2 interaction
    print("\n[4] RadEvalX 100 6-Arm KG Mechanism & 2x2 Interaction:")
    by_arm = {}
    for r in kg_rows:
        by_arm.setdefault(r["arm"], []).append(r)
    for arm, arows in by_arm.items():
        gt = np.array([r["gt"] for r in arows], dtype=np.float64)
        prob = np.array([r["prob_exist"] for r in arows], dtype=np.float64)
        yb = (gt > 0).astype(int)
        ap6 = float(np.mean([average_precision_score(yb[:, c], prob[:, c]) for c in range(6)]))
        ap4 = float(np.mean([average_precision_score(yb[:, c], prob[:, c]) for c in (0, 1, 4, 5)]))
        mae = float(np.mean([r["loss"] for r in arows]))
        print(f"  {arm:40s} MAE={mae:.5f} AP6={ap6:.4f} AP4_nonrare={ap4:.4f}")
    l_g0 = np.array([r["loss"] for r in by_arm["F00_G0_NoPrior"]])
    l_g3 = np.array([r["loss"] for r in by_arm["F10_G3_NoPrior"]])
    l_g0a = np.array([r["loss"] for r in by_arm["F01_G0_WithA0Prior"]])
    l_g3a = np.array([r["loss"] for r in by_arm["F11_G3_WithA0Prior"]])
    idiff, ilo, ihi, ip = paired_boot(l_g0 - l_g3, l_g0a - l_g3a)
    print(f"  2x2 Interaction: diff={idiff:+.5f} CI=[{ilo:+.5f}, {ihi:+.5f}] p_boot={ip:.4f}")

    # 5. Intrinsic zero-LLM KG audit
    print("\n[5] Intrinsic Zero-Verifier-LLM KG Linkage (Total Errors):")
    for sp in ("locked_test_1200", "radevalx_100"):
        sub = [r for r in rows if r["split"] == sp]
        gt_tot = np.array([sum(r["gt"]) for r in sub])
        sig_tot = np.array([r["kg_signals"]["tot_sig"] for r in sub])
        auc = roc_auc_score((gt_tot > 0).astype(int), sig_tot)
        rho = spearmanr(sig_tot, gt_tot).statistic
        ap = average_precision_score((gt_tot > 0).astype(int), sig_tot)
        print(f"  {sp:18s} Total-Error AUROC={auc:.4f} Spearman={rho:.4f} AP={ap:.4f}")

    print("\n[ALL CHECKS PASSED]")


if __name__ == "__main__":
    main()
