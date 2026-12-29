#!/usr/bin/env python3
"""
Stage 5 Part 2: Single-Factor Dual-Teacher Equal-Weight vs Reliability-Weighted KD Ablation.
Trains ONE strictly controlled model (`KD_Dual_Equal_21.5k`) identical in every hyperparameter,
seed (42), data order (21,500 pairs), cached 5,500 dual-teacher raw logits, and optimizer to
`KD_Dual_Rel_21.5k`, EXCEPT removing error gating, prior-error weighting, and JSD weighting
(uniform 0.5 / 0.5 weight across both teachers on all 5,500 cached pairs).

Evaluates under EXACT Stage 4 unified protocol + paired Bootstrap (B=10,000, seed=42) isolating:
  1. Single-Teacher -> Dual-Teacher Equal-Weight  (pure 2nd-teacher effect)
  2. Dual-Teacher Equal-Weight -> Dual-Teacher Reliability-Weighted (pure reliability/JSD weighting effect!)

Output: results/v2_final_audit/stage5_part2_equal_kd.json
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

PROJ = Path("/home/mrapple/KG_FinalProject")
os.environ["HF_HOME"] = str(PROJ / "models" / "hf_cache")
os.environ["HUGGINGFACE_HUB_CACHE"] = str(PROJ / "models" / "hf_cache" / "hub")
os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer

sys.path.insert(0, str(PROJ / "repos" / "crepe"))
sys.path.insert(0, str(PROJ / "src"))
sys.path.insert(0, str(PROJ / "scripts"))

from crepe.models import BertForCategoryErrorRegression
from ext_v100_L5_cat_gain_gate import load_train_1500_with_text
from run_unified_3models_suite import CACHE_DIR, load_dev_500_all, load_rad_100
from stage1_routeA_distributional_crepe import (
    eval_metrics,
    infer_dist_crepe,
    infer_orig_crepe,
    load_jsonl,
)
from stage2_routeA_teacher_kd import HybridKDDataset, extract_teacher_logits, train_kd_model
from stage2c_cascade_and_concurrency import crc_positive_excess_loss_threshold, extract_deferral_features
from stage4_final_f1_f10_audit import decode_full6_anchored, paired_boot_diff, summarize_predictions

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_A = PROJ / "data" / "v2_large_scale" / "routeA"
MIMIC_CACHE = PROJ / "data" / "cache" / "mimic_ext"
TEACHER_CACHE = PROJ / "data" / "cache" / "v2_routeA_teachers"
OUT_RES = PROJ / "results" / "v2_routeA"
OUT_AUDIT = PROJ / "results" / "v2_final_audit"
OUT_AUDIT.mkdir(parents=True, exist_ok=True)


def main():
    t0 = time.time()
    print("=== Stage 5 Part 2: Single-Factor Equal-Weight Dual-Teacher KD Ablation ===", flush=True)

    train_20k = load_jsonl(DATA_A / "train_20k.jsonl")
    dev_1200 = load_jsonl(DATA_A / "dev_1200.jsonl")
    cal_prob_600 = load_jsonl(DATA_A / "cal_prob_600.jsonl")
    cal_risk_600 = load_jsonl(DATA_A / "cal_risk_600.jsonl")
    locked_1200 = load_jsonl(DATA_A / "locked_test_1200.jsonl")

    iu_train_1500 = load_train_1500_with_text()
    for r in iu_train_1500:
        if "reference_report" not in r:
            r["reference_report"] = r.get("ref_report", r.get("gt_report", r.get("reference", "")))
        if "candidate_report" not in r:
            r["candidate_report"] = r.get("cand_report", r.get("pred_report", r.get("candidate", "")))

    g4_iu = extract_teacher_logits(load_jsonl(CACHE_DIR / "gemma4_e4b_train1500_Full6_Inject_hot.jsonl"))
    mg2_iu = extract_teacher_logits(load_jsonl(CACHE_DIR / "medgemma2_e4b_train1500_Full6_Inject_hot.jsonl"))
    g4_m4k = extract_teacher_logits(load_jsonl(TEACHER_CACHE / "gemma4_e4b_train4k_Full6_hot.jsonl"))
    mg2_m4k = extract_teacher_logits(load_jsonl(TEACHER_CACHE / "medgemma2_e4b_train4k_Full6_hot.jsonl"))

    all_train = train_20k + iu_train_1500
    n_tot = len(all_train)
    lg_g4 = np.zeros((n_tot, 6, 6), dtype=np.float32)
    lg_mg2 = np.zeros((n_tot, 6, 6), dtype=np.float32)
    valid_kd = np.zeros(n_tot, dtype=bool)
    lg_g4[:4000] = g4_m4k
    lg_mg2[:4000] = mg2_m4k
    valid_kd[:4000] = True
    lg_g4[20000:] = g4_iu
    lg_mg2[20000:] = mg2_iu
    valid_kd[20000:] = True

    # STRICT SINGLE-FACTOR INTERVENTION: uniform 0.5 / 0.5 weights (NO error gate, NO prior-error weight, NO JSD!)
    w_g4_eq = np.repeat((0.5 * valid_kd.astype(np.float32))[:, None], 6, axis=1)
    w_mg2_eq = np.repeat((0.5 * valid_kd.astype(np.float32))[:, None], 6, axis=1)

    tok = AutoTokenizer.from_pretrained("gihuncho/crepe-biomedbert", local_files_only=True)
    orig_crepe = BertForCategoryErrorRegression.from_pretrained("gihuncho/crepe-biomedbert", local_files_only=True).to(DEVICE).eval()
    orig_preds = infer_orig_crepe(orig_crepe, tok, all_train, batch_size=64, max_len=384)["cnt_mean"].astype(np.float32)
    del orig_crepe
    gc.collect()
    torch.cuda.empty_cache()

    ds_eq = HybridKDDataset(all_train, orig_preds, lg_g4, lg_mg2, w_g4_eq, w_mg2_eq)
    dev1200_gt = np.array([r["gt_counts"] for r in dev_1200], dtype=np.float64)

    tag = "KD_Dual_Equal_21.5k"
    print(f"\n[Training {tag} (uniform 0.5/0.5 dual-teacher KD, seed=42)]...", flush=True)
    model, hist, elap = train_kd_model(tag, ds_eq, dev_1200, dev1200_gt, tok, kd_mode="dual_rel", gamma_kd=0.30, T_d=1.8, epochs=3, seed=42)

    # Infer across ALL splits
    dev500_rows, _, _ = load_dev_500_all()
    rad_rows, _, _ = load_rad_100()
    mimic300_rows = json.loads((MIMIC_CACHE / "mimic_ext_300_prepped.json").read_text(encoding="utf-8"))
    for r in dev500_rows + rad_rows:
        if "reference_report" not in r:
            r["reference_report"] = r.get("ref_report", r.get("gt_report", r.get("reference", "")))
        if "candidate_report" not in r:
            r["candidate_report"] = r.get("cand_report", r.get("pred_report", r.get("candidate", "")))

    outs = {
        "dev_1200": infer_dist_crepe(model, tok, dev_1200, batch_size=32),
        "cal_prob_600": infer_dist_crepe(model, tok, cal_prob_600, batch_size=32),
        "cal_risk_600": infer_dist_crepe(model, tok, cal_risk_600, batch_size=32),
        "locked_test_1200": infer_dist_crepe(model, tok, locked_1200, batch_size=32),
        "radevalx_100": infer_dist_crepe(model, tok, rad_rows, batch_size=32),
        "mimic_300": infer_dist_crepe(model, tok, mimic300_rows, batch_size=32),
        "dev_500": infer_dist_crepe(model, tok, dev500_rows, batch_size=32),
    }

    pack_eq = {}
    for sp_k, sp_o in outs.items():
        for ak in ("cnt_med", "cnt_mean", "cnt_q833", "prob_exist", "risk_pred", "probs", "entropy"):
            if ak in sp_o and isinstance(sp_o[ak], np.ndarray):
                pack_eq[f"{sp_k}__{ak}"] = sp_o[ak].astype(np.float32)
    np.savez_compressed(OUT_RES / f"preds_{tag}.npz", **pack_eq)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    # Exact Stage 4 unified evaluation & paired bootstrap vs Sup_Hybrid, KD_Single_G4, KD_Dual_Rel!
    splits = {
        "dev_1200": (dev_1200, dev1200_gt, None),
        "cal_prob_600": (cal_prob_600, np.array([r["gt_counts"] for r in cal_prob_600], dtype=np.float64), None),
        "cal_risk_600": (cal_risk_600, np.array([r["gt_counts"] for r in cal_risk_600], dtype=np.float64), None),
        "locked_test_1200": (locked_1200, np.array([r["gt_counts"] for r in locked_1200], dtype=np.float64), None),
        "mimic_300": (mimic300_rows, np.array([r["gt_err6"] for r in mimic300_rows], dtype=np.float64), None),
        "radevalx_100": (rad_rows, np.array([r["gt_err6"] for r in rad_rows], dtype=np.float64), np.array([r["gt_err6_sig"] for r in rad_rows], dtype=np.float64)),
        "dev_500": (dev500_rows, np.array([r["gt_err6"] for r in dev500_rows], dtype=np.float64), None),
    }

    p_hyb = dict(np.load(OUT_RES / "preds_Sup_Hybrid_21.5k.npz"))
    p_kd1 = dict(np.load(OUT_RES / "preds_KD_Single_G4_21.5k.npz"))
    p_kd2 = dict(np.load(OUT_RES / "preds_KD_Dual_Rel_21.5k.npz"))
    p_a0 = dict(np.load(OUT_RES / "preds_A0_OrigCREPE.npz"))

    res = {
        "train_sec": round(elap, 1),
        "history": hist,
        "KD_Dual_Equal_21.5k_stage4_metrics": {"med": {}, "mean": {}},
        "KD_Dual_Equal_21.5k_per_cat_ap_radevalx": eval_metrics(splits["radevalx_100"][1], outs["radevalx_100"])["per_cat_ap"],
        "paired_bootstrap": {},
        "stage4_crc_cascade_equal_kd": {},
    }

    for sp in ("dev_1200", "locked_test_1200", "mimic_300", "radevalx_100", "dev_500"):
        _, gt, gt_sig = splits[sp]
        for est in ("med", "mean"):
            cnt = pack_eq[f"{sp}__cnt_{est}"]
            res["KD_Dual_Equal_21.5k_stage4_metrics"][est][sp] = summarize_predictions(
                gt, cnt, pack_eq[f"{sp}__cnt_mean"], pack_eq[f"{sp}__prob_exist"], pack_eq[f"{sp}__cnt_q833"], gt_sig
            )

    for sp in ("locked_test_1200", "mimic_300", "radevalx_100"):
        _, gt, _ = splits[sp]
        res["paired_bootstrap"][sp] = {}
        for est in ("mean", "med"):
            l_hyb = np.mean(np.abs(p_hyb[f"{sp}__cnt_{est}"] - gt), axis=1)
            l_kd1 = np.mean(np.abs(p_kd1[f"{sp}__cnt_{est}"] - gt), axis=1)
            l_eq  = np.mean(np.abs(pack_eq[f"{sp}__cnt_{est}"] - gt), axis=1)
            l_rel = np.mean(np.abs(p_kd2[f"{sp}__cnt_{est}"] - gt), axis=1)
            res["paired_bootstrap"][sp][f"{est}__Single_minus_DualEqual"] = paired_boot_diff(l_kd1, l_eq, n_boot=10000, seed=42)
            res["paired_bootstrap"][sp][f"{est}__DualEqual_minus_DualRel"] = paired_boot_diff(l_eq, l_rel, n_boot=10000, seed=42)
            res["paired_bootstrap"][sp][f"{est}__Hybrid_minus_DualEqual"] = paired_boot_diff(l_hyb, l_eq, n_boot=10000, seed=42)
        # Also Brier paired bootstrap on RadEvalX & locked_test!
        yb = (gt > 0).astype(np.float64)
        b_kd1 = np.mean((np.clip(p_kd1[f"{sp}__prob_exist"], 1e-6, 1 - 1e-6) - yb) ** 2, axis=1)
        b_eq  = np.mean((np.clip(pack_eq[f"{sp}__prob_exist"], 1e-6, 1 - 1e-6) - yb) ** 2, axis=1)
        b_rel = np.mean((np.clip(p_kd2[f"{sp}__prob_exist"], 1e-6, 1 - 1e-6) - yb) ** 2, axis=1)
        res["paired_bootstrap"][sp]["brier__Single_minus_DualEqual"] = paired_boot_diff(b_kd1, b_eq, n_boot=10000, seed=42)
        res["paired_bootstrap"][sp]["brier__DualEqual_minus_DualRel"] = paired_boot_diff(b_eq, b_rel, n_boot=10000, seed=42)

    # Exact Stage 4 CRC cascade for KD_Dual_Equal_21.5k (B_L=5.0, eps=0.015, median)
    mk = "medgemma2_e4b"
    wls = {sp: np.array([len(r["reference_report"].split()) + len(r["candidate_report"].split()) for r in rs], dtype=np.float64)
           for sp, (rs, _, _) in splits.items()}
    t_recs = {
        "dev_1200": load_jsonl(TEACHER_CACHE / f"{mk}_dev1200_Full6_hot.jsonl"),
        "cal_prob_600": load_jsonl(TEACHER_CACHE / f"{mk}_cal_prob600_Full6_hot.jsonl"),
        "cal_risk_600": load_jsonl(TEACHER_CACHE / f"{mk}_cal_risk600_Full6_hot.jsonl"),
        "locked_test_1200": load_jsonl(TEACHER_CACHE / f"{mk}_locked1200_Full6_hot.jsonl"),
        "mimic_300": load_jsonl(MIMIC_CACHE / f"{mk}_mimic300_Full6_L3_hot.jsonl"),
        "radevalx_100": load_jsonl(MIMIC_CACHE / f"{mk}_radevalx100_Full6_L3_hot.jsonl"),
    }
    t_dec = {sp: decode_full6_anchored(recs, p_a0[f"{sp}__cnt_mean"], mk, lam=0.8) for sp, recs in t_recs.items()}

    X_fit = np.vstack([extract_deferral_features(pack_eq, "dev_1200", wls["dev_1200"]),
                       extract_deferral_features(pack_eq, "cal_prob_600", wls["cal_prob_600"])])
    ls_fit = np.concatenate([
        np.mean(np.abs(pack_eq["dev_1200__cnt_med"] - splits["dev_1200"][1]), axis=1),
        np.mean(np.abs(pack_eq["cal_prob_600__cnt_med"] - splits["cal_prob_600"][1]), axis=1),
    ])
    lv_fit = np.concatenate([
        np.mean(np.abs(t_dec["dev_1200"][0] - splits["dev_1200"][1]), axis=1),
        np.mean(np.abs(t_dec["cal_prob_600"][0] - splits["cal_prob_600"][1]), axis=1),
    ])
    sc = StandardScaler().fit(X_fit)
    reg = Ridge(alpha=50.0).fit(sc.transform(X_fit), np.maximum(0.0, ls_fit - lv_fit))
    sc_cr = reg.predict(sc.transform(extract_deferral_features(pack_eq, "cal_risk_600", wls["cal_risk_600"])))
    ls_cr = np.mean(np.abs(pack_eq["cal_risk_600__cnt_med"] - splits["cal_risk_600"][1]), axis=1)
    lv_cr = np.mean(np.abs(t_dec["cal_risk_600"][0] - splits["cal_risk_600"][1]), axis=1)
    tau_eq = crc_positive_excess_loss_threshold(sc_cr, np.maximum(0.0, ls_cr - lv_cr), eps=0.015, b_max=5.0)
    res["stage4_crc_cascade_equal_kd"]["tau"] = round(tau_eq, 5)
    for sp in ("locked_test_1200", "mimic_300", "radevalx_100"):
        _, gt, gt_sig = splits[sp]
        sc_ev = reg.predict(sc.transform(extract_deferral_features(pack_eq, sp, wls[sp])))
        acc = (sc_ev <= tau_eq)
        s_cnt = pack_eq[f"{sp}__cnt_med"]
        v_cnt, v_rnk, v_prb, v_q83 = t_dec[sp]
        m2 = acc[:, None]
        c_sys = np.where(m2, s_cnt, v_cnt)
        r_sys = np.where(m2, pack_eq[f"{sp}__cnt_mean"], v_rnk)
        p_sys = np.where(m2, pack_eq[f"{sp}__prob_exist"], v_prb)
        q_sys = np.where(m2, pack_eq[f"{sp}__cnt_q833"], v_q83)
        loss_d = np.mean(np.abs(s_cnt - gt), axis=1)
        loss_v = np.mean(np.abs(v_cnt - gt), axis=1)
        res["stage4_crc_cascade_equal_kd"][sp] = {
            "accept_rate": round(float(acc.mean()), 4),
            "R_plus": round(float(np.mean(acc * np.maximum(0.0, loss_d - loss_v))), 5),
            "metrics": summarize_predictions(gt, c_sys, r_sys, p_sys, q_sys, gt_sig),
        }

    res["total_elapsed_sec"] = round(time.time() - t0, 1)
    out_p = OUT_AUDIT / "stage5_part2_equal_kd.json"
    out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== STAGE 5 PART 2 COMPLETE in {res['total_elapsed_sec']}s -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
