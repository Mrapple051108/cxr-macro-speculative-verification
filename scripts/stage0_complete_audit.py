#!/usr/bin/env python3
"""
Stage 0 Complete Baseline Audit (Zero LLM Re-runs, Pure CPU on V100 Host):
  1. Computes 6-category AP (Average Precision), Macro-AP, Micro-AP (Poisson & Softmax)
     with exact positive support counts per category across dev_500, RadEvalX 100, and MIMIC-CXR 300.
  2. Computes 6-category F1, Macro-F1, Micro-F1 at BOTH fixed 0.5 and cal_300-locked per-class thresholds.
  3. Computes Brier Score and NLL.
  4. Computes CREPE + Full6 Oracle Risk-Coverage curve & AURC (P0-5 theoretical deferral ceiling).
  5. Re-audits historical Table 7 & Table 8 p-values under unified B=10,000 (seed=42) cluster bootstrap
     & sign-flip permutation test, saving exact n_tail_left, n_tail_right, p_boot, p_perm, p_holm.

Output: results/v2_stage0/stage0_complete_audit.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

PROJ = Path("/home/mrapple/KG_FinalProject")
sys.path.insert(0, str(PROJ / "src"))
sys.path.insert(0, str(PROJ / "scripts"))

from run_unified_3models_suite import (
    CACHE_DIR,
    load_cal_300,
    load_dev_500_all,
    load_rad_100,
    parse_generate_preds,
)
from p2_round3_final_audit import decode_dual_and_probs

MIMIC_CACHE = PROJ / "data" / "cache" / "mimic_ext"
P1_CACHE = PROJ / "data" / "cache" / "unified_v2_p1"
OUT_DIR = PROJ / "results" / "v2_stage0"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CATS = ["FP", "OM", "LOC", "SEV", "FC", "OC"]
T_STAR = {"medgemma2_e4b": 2.0, "gemma4_e4b": 1.0, "ministral3_14b": 1.5}
A5_CFG = {
    "medgemma2_e4b": ("B2_MedianCont", 2.0, 0.8),
    "gemma4_e4b": ("B2_MedianCont", 1.0, 0.8),
    "ministral3_14b": ("B2_MedianDisc", 1.5, 0.8),
}


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def full_paired_audit(vals_a: np.ndarray, vals_b: np.ndarray, groups: list, n_boot: int = 10000, seed: int = 42) -> dict:
    """Auditable paired cluster bootstrap + cluster sign-flip permutation test (B=10,000, seed=42)."""
    rng = np.random.default_rng(seed)
    uniq_g = sorted(set(groups))
    g2idx = {g: [] for g in uniq_g}
    for i, g in enumerate(groups):
        g2idx[g].append(i)
    g_diffs = np.array([float(np.mean(vals_a[g2idx[g]] - vals_b[g2idx[g]])) for g in uniq_g], dtype=np.float64)
    g_weights = np.array([len(g2idx[g]) for g in uniq_g], dtype=np.float64)
    obs = float(np.mean(vals_a - vals_b))
    n_g = len(uniq_g)

    idx = rng.integers(0, n_g, size=(n_boot, n_g))
    w_s = g_weights[idx]
    d_s = (g_diffs[idx] * w_s).sum(axis=1) / w_s.sum(axis=1)
    ci_lo, ci_hi = float(np.percentile(d_s, 2.5)), float(np.percentile(d_s, 97.5))
    n_left = int((d_s <= 0.0).sum())
    n_right = int((d_s >= 0.0).sum())
    p_boot = min(1.0, max(1.0 / (n_boot + 1), 2.0 * min(n_left, n_right) / n_boot))

    signs = rng.choice([-1.0, 1.0], size=(n_boot, n_g))
    perm_stats = (signs * g_diffs[None, :] * g_weights[None, :]).sum(axis=1) / g_weights.sum()
    n_perm_ext = int((np.abs(perm_stats) >= abs(obs) - 1e-12).sum())
    p_perm = max(1.0 / (n_boot + 1), n_perm_ext / n_boot)
    return {
        "delta": round(obs, 5),
        "ci95": [round(ci_lo, 5), round(ci_hi, 5)],
        "n_clusters": n_g,
        "n_boot": n_boot,
        "n_tail_left": n_left,
        "n_tail_right": n_right,
        "p_boot": round(p_boot, 5),
        "n_perm_extreme": n_perm_ext,
        "p_perm": round(p_perm, 5),
    }


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [round(float(x), 5) for x in adj]


def fit_cal_thresholds(gt_cal: np.ndarray, probs_cal: np.ndarray) -> list[float]:
    """Lock per-category F1-maximizing thresholds strictly on cal_300."""
    y_bin = (gt_cal > 0).astype(int)
    grid = np.linspace(0.05, 0.90, 86)
    ths = []
    for c in range(6):
        yc = y_bin[:, c]
        pc = probs_cal[:, c]
        if yc.sum() == 0:
            ths.append(0.5)
            continue
        best_t, best_f1 = 0.5, -1.0
        for t in grid:
            f1 = f1_score(yc, (pc >= t).astype(int), zero_division=0)
            if f1 > best_f1:
                best_f1, best_t = f1, float(t)
        ths.append(round(best_t, 3))
    return ths


def compute_classification_metrics(gt: np.ndarray, probs: np.ndarray, cal_ths: list[float] | None = None) -> dict:
    y_bin = (gt > 0).astype(int)
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)

    per_cat_ap = {}
    per_cat_f1_05 = {}
    per_cat_f1_cal = {}
    support = {}
    valid_aps = []
    for c, name in enumerate(CATS):
        yc = y_bin[:, c]
        pc = p[:, c]
        n_pos = int(yc.sum())
        support[name] = n_pos
        if 0 < n_pos < len(yc):
            ap = float(average_precision_score(yc, pc))
            per_cat_ap[name] = round(ap, 4)
            valid_aps.append(ap)
        else:
            per_cat_ap[name] = None
        per_cat_f1_05[name] = round(float(f1_score(yc, (pc >= 0.5).astype(int), zero_division=0)), 4)
        if cal_ths is not None:
            per_cat_f1_cal[name] = round(float(f1_score(yc, (pc >= cal_ths[c]).astype(int), zero_division=0)), 4)

    micro_ap = float(average_precision_score(y_bin.ravel(), p.ravel()))
    macro_ap = float(np.mean(valid_aps)) if valid_aps else 0.0
    micro_auroc = float(roc_auc_score(y_bin.ravel(), p.ravel()))

    pred_05 = (p >= 0.5).astype(int)
    micro_f1_05 = float(f1_score(y_bin.ravel(), pred_05.ravel(), zero_division=0))
    macro_f1_05 = float(np.mean(list(per_cat_f1_05.values())))

    brier = float(np.mean((p - y_bin) ** 2))
    nll = float(-np.mean(y_bin * np.log(p) + (1 - y_bin) * np.log(1 - p)))

    out = {
        "n_samples": int(len(gt)),
        "support_pos": support,
        "macro_ap": round(macro_ap, 4),
        "micro_ap": round(micro_ap, 4),
        "micro_auroc": round(micro_auroc, 4),
        "per_cat_ap": per_cat_ap,
        "macro_f1_t05": round(macro_f1_05, 4),
        "micro_f1_t05": round(micro_f1_05, 4),
        "per_cat_f1_t05": per_cat_f1_05,
        "brier": round(brier, 5),
        "nll": round(nll, 5),
    }
    if cal_ths is not None:
        pred_cal = np.column_stack([(p[:, c] >= cal_ths[c]).astype(int) for c in range(6)])
        out["cal_thresholds"] = cal_ths
        out["macro_f1_tcal"] = round(float(np.mean(list(per_cat_f1_cal.values()))), 4)
        out["micro_f1_tcal"] = round(float(f1_score(y_bin.ravel(), pred_cal.ravel(), zero_division=0)), 4)
        out["per_cat_f1_tcal"] = per_cat_f1_cal
    return out


def oracle_risk_coverage(loss_small: np.ndarray, loss_large: np.ndarray) -> dict:
    """Compute exact empirical Oracle Risk-Coverage curve when deferring (1-C) to large model."""
    n = len(loss_small)
    r_large = float(np.mean(loss_large))
    r_small = float(np.mean(loss_small))
    diff = loss_small - loss_large  # negative means small beats large
    order = np.argsort(diff)
    sorted_diff = diff[order]
    cum_diff = np.concatenate([[0.0], np.cumsum(sorted_diff)]) / n

    grid = {}
    all_risks = r_large + cum_diff
    for pct in [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]:
        k = int(round(n * pct / 100.0))
        r_sys = float(all_risks[k])
        grid[f"C_{pct:03d}"] = {
            "accepted_n": k,
            "sys_mae": round(r_sys, 5),
            "delta_vs_full": round(r_sys - r_large, 5),
        }
    aurc = float(np.mean(all_risks))
    # Max acceptance rate keeping sys_mae <= r_large + 0.010 and +0.015
    max_c_010 = max([k / n for k in range(n + 1) if all_risks[k] <= r_large + 0.010])
    max_c_015 = max([k / n for k in range(n + 1) if all_risks[k] <= r_large + 0.015])
    return {
        "r_small_mae": round(r_small, 5),
        "r_large_mae": round(r_large, 5),
        "oracle_aurc": round(aurc, 5),
        "oracle_max_accept_delta_le_0010": round(max_c_010, 4),
        "oracle_max_accept_delta_le_0015": round(max_c_015, 4),
        "grid": grid,
    }


def decode_arm(recs, fast, model_key, arm_type):
    t_star = T_STAR[model_key]
    if arm_type == "A1_Orig":
        preds, _ = parse_generate_preds(recs, fast, expected_keys_all=True)
        p_pois = 1.0 - np.exp(-np.clip(preds, 0.0, 10.0))
        return preds, p_pois, None
    elif arm_type == "A3_Argmax":
        p_cnt, _, p_pois, p_soft = decode_dual_and_probs(
            recs, fast, count_meth="B0_Argmax", T_cnt=1.0, lam_cnt=0.8,
            rank_meth="B0_Argmax", T_rnk=1.0, lam_rnk=0.8, T_prob=1.0
        )
        return p_cnt, p_pois, p_soft
    elif arm_type == "A5_L2":
        cm, tc, lc = A5_CFG[model_key]
        p_cnt, _, p_pois, p_soft = decode_dual_and_probs(
            recs, fast, count_meth=cm, T_cnt=tc, lam_cnt=lc,
            rank_meth=cm, T_rnk=tc, lam_rnk=lc, T_prob=t_star
        )
        return p_cnt, p_pois, p_soft
    elif arm_type == "D1_Dual":
        p_cnt, _, p_pois, p_soft = decode_dual_and_probs(
            recs, fast, count_meth="B2_MedianDisc", T_cnt=1.0, lam_cnt=0.8,
            rank_meth="B1_Mean", T_rnk=t_star, lam_rnk=0.8, T_prob=t_star
        )
        return p_cnt, p_pois, p_soft
    else:
        raise ValueError(arm_type)


def main():
    out = {"datasets": {}, "oracle_deferral": {}, "statistical_audit": {}}

    # Load cal_300, dev_500, rad_100, mimic_300
    cal_rows, _, _ = load_cal_300()
    cal_gt = np.array([r["gt_err6"] for r in cal_rows], dtype=np.float64)
    cal_fast = np.array([r["fast_err6"] for r in cal_rows], dtype=np.float64)

    dev_rows, _, _ = load_dev_500_all()
    dev_gt = np.array([r["gt_err6"] for r in dev_rows], dtype=np.float64)
    dev_fast = np.array([r["fast_err6"] for r in dev_rows], dtype=np.float64)
    dev_groups = [str(r["source_group_id"]) for r in dev_rows]

    rad_rows, _, _ = load_rad_100()
    rad_gt = np.array([r["gt_err6"] for r in rad_rows], dtype=np.float64)
    rad_fast = np.array([r["fast_err6"] for r in rad_rows], dtype=np.float64)
    rad_groups = [str(r["source_group_id"]) for r in rad_rows]

    mimic_prep = json.loads((MIMIC_CACHE / "mimic_ext_300_prepped.json").read_text(encoding="utf-8"))
    mimic_gt = np.array([r["gt_err6"] for r in mimic_prep], dtype=np.float64)
    mimic_fast = np.array([r["fast_err6"] for r in mimic_prep], dtype=np.float64)
    mimic_groups = [str(r.get("source_group_id", r.get("subject_id", i))) for i, r in enumerate(mimic_prep)]

    # Calibrate CREPE thresholds on cal_300
    crepe_cal_p = 1.0 - np.exp(-np.clip(cal_fast, 0.0, 10.0))
    crepe_cal_ths = fit_cal_thresholds(cal_gt, crepe_cal_p)

    splits = {
        "dev_500": (dev_gt, dev_fast, dev_groups),
        "radevalx_100": (rad_gt, rad_fast, rad_groups),
        "mimic_300": (mimic_gt, mimic_fast, mimic_groups),
    }

    for sp_name, (gt, fast, groups) in splits.items():
        sp_res = {}
        crepe_p = 1.0 - np.exp(-np.clip(fast, 0.0, 10.0))
        sp_res["A0_CREPE_poisson"] = {
            "mae": round(float(np.mean(np.abs(fast - gt))), 5),
            **compute_classification_metrics(gt, crepe_p, crepe_cal_ths),
        }

        for mk in ["medgemma2_e4b", "gemma4_e4b", "ministral3_14b"]:
            # Lock model thresholds on cal_300 if cal_300 Full6 or E3a cache exists
            cal_cands = [
                CACHE_DIR / f"{mk}_cal300_A3_E3a_Inject_cold.jsonl",
                CACHE_DIR / f"{mk}_cal300_E3a_L3_cold.jsonl",
            ]
            cal_rec_p = next((p for p in cal_cands if p.exists()), None)
            if cal_rec_p:
                _, cal_p_pois, cal_p_soft = decode_arm(load_jsonl(cal_rec_p), cal_fast, mk, "D1_Dual")
                ths_pois = fit_cal_thresholds(cal_gt, cal_p_pois)
                ths_soft = fit_cal_thresholds(cal_gt, cal_p_soft) if cal_p_soft is not None else crepe_cal_ths
            else:
                ths_pois, ths_soft = crepe_cal_ths, crepe_cal_ths

            arms = []
            if sp_name == "dev_500":
                arms = [
                    ("A1_Orig_Cold", CACHE_DIR / f"{mk}_dev500_A1_Orig_cold.jsonl", "A1_Orig"),
                    ("A5_E3a_L3_L2_Cold", CACHE_DIR / f"{mk}_dev500_A3_E3a_Inject_cold.jsonl", "A5_L2"),
                    ("D1_Dual_Cold", CACHE_DIR / f"{mk}_dev500_A3_E3a_Inject_cold.jsonl", "D1_Dual"),
                    ("Full6_L3_D1_Cold", MIMIC_CACHE / f"{mk}_dev500_Full6_L3_cold.jsonl", "D1_Dual"),
                    ("NativeL5_g030_Cold", CACHE_DIR / f"{mk}_dev500_NativeL5_g030_cold.jsonl", "A5_L2"),
                ]
            elif sp_name == "radevalx_100":
                arms = [
                    ("A1_Orig_Cold", CACHE_DIR / f"{mk}_radevalx100_A1_Orig_cold.jsonl", "A1_Orig"),
                    ("A3_E3a_L3_Cold", CACHE_DIR / f"{mk}_radevalx100_A3_E3a_Inject_cold.jsonl", "A3_Argmax"),
                    ("A5_E3a_L3_L2_Cold", CACHE_DIR / f"{mk}_radevalx100_A3_E3a_Inject_cold.jsonl", "A5_L2"),
                    ("D1_Dual_Cold", CACHE_DIR / f"{mk}_radevalx100_A3_E3a_Inject_cold.jsonl", "D1_Dual"),
                    ("Full6_L3_D1_Cold", MIMIC_CACHE / f"{mk}_radevalx100_Full6_L3_cold.jsonl", "D1_Dual"),
                    ("NativeL5_g030_Cold", CACHE_DIR / f"{mk}_radevalx100_NativeL5_g030_cold.jsonl", "A5_L2"),
                ]
            elif sp_name == "mimic_300":
                arms = [
                    ("A1_Orig_Cold", MIMIC_CACHE / f"{mk}_mimic300_A1_Orig_cold.jsonl", "A1_Orig"),
                    ("A3_E3a_L3_Cold", MIMIC_CACHE / f"{mk}_mimic300_E3a_L3_cold.jsonl", "A3_Argmax"),
                    ("A5_E3a_L3_L2_Cold", MIMIC_CACHE / f"{mk}_mimic300_E3a_L3_cold.jsonl", "A5_L2"),
                    ("D1_Dual_Cold", MIMIC_CACHE / f"{mk}_mimic300_E3a_L3_cold.jsonl", "D1_Dual"),
                    ("Full6_L3_D1_Cold", MIMIC_CACHE / f"{mk}_mimic300_Full6_L3_cold.jsonl", "D1_Dual"),
                    ("NativeL5_g030_Cold", MIMIC_CACHE / f"{mk}_mimic300_NativeL5_g030_cold.jsonl", "A5_L2"),
                ]

            mk_res = {}
            for arm_name, path, atype in arms:
                if not path.exists():
                    continue
                recs = load_jsonl(path)
                p_cnt, p_pois, p_soft = decode_arm(recs, fast, mk, atype)
                entry = {
                    "mae": round(float(np.mean(np.abs(p_cnt - gt))), 5),
                    "poisson": compute_classification_metrics(gt, p_pois, ths_pois),
                }
                if p_soft is not None:
                    entry["softmax"] = compute_classification_metrics(gt, p_soft, ths_soft)
                mk_res[arm_name] = entry

                # Oracle Risk-Coverage against Full6_L3_D1_Cold
                if arm_name == "Full6_L3_D1_Cold":
                    loss_s = np.mean(np.abs(fast - gt), axis=1)
                    loss_l = np.mean(np.abs(p_cnt - gt), axis=1)
                    out["oracle_deferral"][f"{sp_name}__{mk}_Full6_D1"] = oracle_risk_coverage(loss_s, loss_l)
            sp_res[mk] = mk_res
        out["datasets"][sp_name] = sp_res

    # === 5. Forensic Re-Audit of Historical Table 7 & Table 8 p-values (B=10,000, seed=42) ===
    audit = {}
    # Table 7 flagged cells: Gemma4 A5 vs A1, Gemma4 A1 vs CREPE, Ministral A5 vs A8
    # Reconstruct full 18-test vs CREPE family and 6-test vs A8 family on RadEvalX
    crepe_loss_rad = np.mean(np.abs(rad_fast - rad_gt), axis=1)

    vs_crepe_keys = []
    vs_crepe_res = {}
    for mk in ["ministral3_14b", "gemma4_e4b", "medgemma2_e4b"]:
        for label, fname, atype in [
            ("A1_Orig_Cold", f"{mk}_radevalx100_A1_Orig_cold.jsonl", "A1_Orig"),
            ("A5_E3a_L3_L2_Cold", f"{mk}_radevalx100_A3_E3a_Inject_cold.jsonl", "A5_L2"),
            ("A6_Balanced_Cold", f"{mk}_radevalx100_A6_Balanced_cold.jsonl", "A5_L2"),
            ("A7_Fast_Cold", f"{mk}_radevalx100_A7_Fast_cold.jsonl", "A5_L2"),
            ("NativeL5_g030_Cold", f"{mk}_radevalx100_NativeL5_g030_cold.jsonl", "A5_L2"),
            ("NativeL5_g045_Cold", f"{mk}_radevalx100_NativeL5_g045_cold.jsonl", "A5_L2"),
        ]:
            p = CACHE_DIR / fname
            if p.exists():
                pred, _, _ = decode_arm(load_jsonl(p), rad_fast, mk, atype)
                loss = np.mean(np.abs(pred - rad_gt), axis=1)
                k = f"{mk}__{label}__vs_CREPE"
                vs_crepe_keys.append(k)
                vs_crepe_res[k] = full_paired_audit(crepe_loss_rad, loss, rad_groups, n_boot=10000, seed=42)

    p_raw_list = [vs_crepe_res[k]["p_boot"] for k in vs_crepe_keys]
    p_holm_list = holm_adjust(p_raw_list)
    for k, ph in zip(vs_crepe_keys, p_holm_list):
        vs_crepe_res[k]["p_holm_m18"] = ph
    audit["table7_vs_CREPE_m18"] = vs_crepe_res

    # 6-test vs A8_RandMask_Cold family
    vs_a8_keys = []
    vs_a8_res = {}
    for mk in ["ministral3_14b", "gemma4_e4b", "medgemma2_e4b"]:
        p_a8 = CACHE_DIR / f"{mk}_radevalx100_A8_RandMask_cold.jsonl"
        if not p_a8.exists():
            continue
        pred_a8, _, _ = decode_arm(load_jsonl(p_a8), rad_fast, mk, "A5_L2")
        loss_a8 = np.mean(np.abs(pred_a8 - rad_gt), axis=1)
        for label, fname in [
            ("A5_E3a_L3_L2_Cold", f"{mk}_radevalx100_A3_E3a_Inject_cold.jsonl"),
            ("A6_Balanced_Cold", f"{mk}_radevalx100_A6_Balanced_cold.jsonl"),
        ]:
            p = CACHE_DIR / fname
            if p.exists():
                pred, _, _ = decode_arm(load_jsonl(p), rad_fast, mk, "A5_L2")
                loss = np.mean(np.abs(pred - rad_gt), axis=1)
                k = f"{mk}__{label}__vs_A8"
                vs_a8_keys.append(k)
                vs_a8_res[k] = full_paired_audit(loss_a8, loss, rad_groups, n_boot=10000, seed=42)
    p_a8_holm = holm_adjust([vs_a8_res[k]["p_boot"] for k in vs_a8_keys])
    for k, ph in zip(vs_a8_keys, p_a8_holm):
        vs_a8_res[k]["p_holm_m6"] = ph
    audit["table7_vs_A8_m6"] = vs_a8_res

    # Specific flagged exploratory cells: Gemma4 A5 vs A1, and MedGemma2 dev_500 B4/B5 vs B1
    p_g4_a1 = CACHE_DIR / "gemma4_e4b_radevalx100_A1_Orig_cold.jsonl"
    p_g4_a5 = CACHE_DIR / "gemma4_e4b_radevalx100_A3_E3a_Inject_cold.jsonl"
    if p_g4_a1.exists() and p_g4_a5.exists():
        l1 = np.mean(np.abs(decode_arm(load_jsonl(p_g4_a1), rad_fast, "gemma4_e4b", "A1_Orig")[0] - rad_gt), axis=1)
        l5 = np.mean(np.abs(decode_arm(load_jsonl(p_g4_a5), rad_fast, "gemma4_e4b", "A5_L2")[0] - rad_gt), axis=1)
        audit["gemma4_A5_vs_A1_rad100"] = full_paired_audit(l1, l5, rad_groups, n_boot=10000, seed=42)

    # Check P1_CACHE for B1/B4/B5 on dev_500
    b_files = sorted(P1_CACHE.glob("medgemma2_e4b_dev500_B*.jsonl")) if P1_CACHE.exists() else []
    audit["p1_cache_medgemma2_dev500_B_files"] = [f.name for f in b_files]
    b1_p = P1_CACHE / "medgemma2_e4b_dev500_B1_CREPE_NoGraph.jsonl"
    b4_p = P1_CACHE / "medgemma2_e4b_dev500_B4_CREPE_WithGraph.jsonl"
    b5_p = CACHE_DIR / "medgemma2_e4b_dev500_A3_E3a_Inject_cold.jsonl"
    if b1_p.exists() and b4_p.exists() and b5_p.exists():
        for mode_label, atype in [("Argmax", "A3_Argmax"), ("L2", "A5_L2")]:
            lb1 = np.mean(np.abs(decode_arm(load_jsonl(b1_p), dev_fast, "medgemma2_e4b", atype)[0] - dev_gt), axis=1)
            lb4 = np.mean(np.abs(decode_arm(load_jsonl(b4_p), dev_fast, "medgemma2_e4b", atype)[0] - dev_gt), axis=1)
            lb5 = np.mean(np.abs(decode_arm(load_jsonl(b5_p), dev_fast, "medgemma2_e4b", atype)[0] - dev_gt), axis=1)
            audit[f"table8_medgemma2_dev500_{mode_label}_B4_vs_B1"] = full_paired_audit(lb1, lb4, dev_groups, 10000, 42)
            audit[f"table8_medgemma2_dev500_{mode_label}_B5_vs_B1"] = full_paired_audit(lb1, lb5, dev_groups, 10000, 42)

    out["statistical_audit"] = audit

    out_path = OUT_DIR / "stage0_complete_audit.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"SAVED {out_path}")

    # Compact console summary
    for sp in ["dev_500", "radevalx_100", "mimic_300"]:
        print(f"\n=== {sp.upper()} ===")
        c = out["datasets"][sp]["A0_CREPE_poisson"]
        print(f"  CREPE: MAE={c['mae']:.4f} | MacroAP={c['macro_ap']:.4f} MicroAP={c['micro_ap']:.4f} | MacroF1(.5/cal)={c['macro_f1_t05']:.4f}/{c.get('macro_f1_tcal',0):.4f} | MicroF1(.5/cal)={c['micro_f1_t05']:.4f}/{c.get('micro_f1_tcal',0):.4f} | Brier={c['brier']:.4f}")
        for mk in ["medgemma2_e4b", "gemma4_e4b", "ministral3_14b"]:
            for arm in ["Full6_L3_D1_Cold", "D1_Dual_Cold", "NativeL5_g030_Cold"]:
                if arm in out["datasets"][sp][mk]:
                    e = out["datasets"][sp][mk][arm]
                    p = e["poisson"]
                    s = e.get("softmax", {})
                    print(f"  {mk:14s} {arm:18s}: MAE={e['mae']:.4f} | Pois MacroAP={p['macro_ap']:.4f} MicroAP={p['micro_ap']:.4f} MacroF1={p['macro_f1_t05']:.4f}/{p.get('macro_f1_tcal',0):.4f} | Soft MacroAP={s.get('macro_ap',0):.4f} MicroAP={s.get('micro_ap',0):.4f}")

    print("\n=== ORACLE DEFERRAL CEILING (CREPE + Full6_L3_D1) ===")
    for k, v in out["oracle_deferral"].items():
        print(f"  {k:36s}: small={v['r_small_mae']:.4f} large={v['r_large_mae']:.4f} AURC={v['oracle_aurc']:.4f} | maxC(<=+0.010)={v['oracle_max_accept_delta_le_0010']*100:.1f}% maxC(<=+0.015)={v['oracle_max_accept_delta_le_0015']*100:.1f}%")

    print("\n=== FLAGGED STATISTICAL AUDIT (B=10000, seed=42) ===")
    for k in ["gemma4_A5_vs_A1_rad100", "table8_medgemma2_dev500_Argmax_B4_vs_B1", "table8_medgemma2_dev500_Argmax_B5_vs_B1", "table8_medgemma2_dev500_L2_B4_vs_B1", "table8_medgemma2_dev500_L2_B5_vs_B1"]:
        if k in audit:
            v = audit[k]
            print(f"  {k}: delta={v['delta']} ci={v['ci95']} tails=({v['n_tail_left']},{v['n_tail_right']}) p_boot={v['p_boot']} p_perm={v['p_perm']}")
    for fam in ["table7_vs_CREPE_m18", "table7_vs_A8_m6"]:
        for k, v in audit.get(fam, {}).items():
            if any(t in k for t in ["gemma4_e4b__A1_Orig", "ministral3_14b__A5"]):
                print(f"  {fam} {k}: delta={v['delta']} tails=({v['n_tail_left']},{v['n_tail_right']}) p_boot={v['p_boot']} p_holm={v.get('p_holm_m18', v.get('p_holm_m6'))}")


if __name__ == "__main__":
    main()
