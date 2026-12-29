#!/usr/bin/env python3
"""
Stage 4 (Pre-Rewrite Forensic Audit F1-F10 + Pure Native L3 100%-LLM Concurrency Benchmark):
  - F1 + F4: Unifies Median (count MAE), Mean (ranking + secondary MAE), q833 (OM Cost5),
             and Presence (AP/F1/Brier) across ALL models, fixing Full6 to a student-independent
             anchor (both pure LLM lambda=1.0 AND fixed A0_CREPE lambda=0.8)!
  - F2 + F3 + F5: Exact Standalone Draft vs Cascade vs Always-Full6 vs Oracle Cascade under the
             EXACT same estimator, with exact finite-sample CRC bound verification (B_L=5.0 and
             clipped B_L=1.5), positive/negative excess loss split (R_+, R_-), and escalated-subset
             correction audit (n_escalated, G_review, improved/unchanged/degraded counts)!
  - F7 + F8: Paired Bootstrap (B=10,000, seed=42) CIs & p-values for Route A KD ablations AND
             Route B (BiomedCLIP_15k vs CandOnly_15k & Image-Shuffled across AP, OM AP, L1/L2)!
  - F9: Complete report-level significant OM confusion matrices (TP/FP/TN/FN, Recall+CP95, Prec, F1,
        Specificity, Alert Rate) for all new & old systems on RadEvalX 100!
  - F6: Live 100%-LLM-call Native L3 Concurrency Benchmark (2 persistent MedGemma2:E4B unified_eval
        workers, np=1, 2, 4, 8) on MIMIC-300 isolating pure L3 backend scaling from cascade skipping!

Output: results/v2_final_audit/stage4_f1_f10_complete.json
"""
from __future__ import annotations

import concurrent.futures
import gc
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

PROJ = Path("/home/mrapple/KG_FinalProject")
os.environ["HF_HOME"] = str(PROJ / "models" / "hf_cache")
os.environ["HUGGINGFACE_HUB_CACHE"] = str(PROJ / "models" / "hf_cache" / "hub")
os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import torch
from scipy.stats import kendalltau, spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(PROJ / "repos" / "crepe"))
sys.path.insert(0, str(PROJ / "src"))
sys.path.insert(0, str(PROJ / "scripts"))

from exp_e1_e2_e3_dev60_pilot import SHORT_DESC, SHORT_KEYS, compact_subgraph_text
from p2_round3_final_audit import decode_dual_and_probs, report_level_om_detection, softmax_np
from run_unified_3models_suite import MODELS, SYS_E3A, load_dev_500_all, load_rad_100, wrap_prompt
from stage1_routeA_distributional_crepe import load_jsonl
from stage2c_cascade_and_concurrency import (
    crc_positive_excess_loss_threshold,
    extract_deferral_features,
    paired_noninferiority_upper_bound,
    query_vram_mib,
)

BIN = "/home/mrapple/KG_FinalProject/cpp/unified_eval"
DATA_A = PROJ / "data" / "v2_large_scale" / "routeA"
DATA_B = PROJ / "data" / "v2_large_scale" / "routeB"
MIMIC_CACHE = PROJ / "data" / "cache" / "mimic_ext"
TEACHER_CACHE = PROJ / "data" / "cache" / "v2_routeA_teachers"
ROUTE_A_RES = PROJ / "results" / "v2_routeA"
ROUTE_B_RES = PROJ / "results" / "v2_routeB"
OUT_DIR = PROJ / "results" / "v2_final_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CATS = ["FP", "OM", "LOC", "SEV", "FC", "OC"]


def paired_boot_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 42) -> dict:
    """Two-sided paired bootstrap for mean(a - b) with exact tail counts."""
    rng = np.random.default_rng(seed)
    d = np.asarray(a - b, dtype=np.float64)
    n = len(d)
    obs = float(d.mean())
    idx = rng.integers(0, n, size=(n_boot, n))
    bs = d[idx].mean(axis=1)
    lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
    nl = int((bs <= 0.0).sum())
    nr = int((bs >= 0.0).sum())
    p = min(1.0, max(1.0 / (n_boot + 1), 2.0 * min(nl, nr) / n_boot))
    return {
        "diff": round(obs, 5),
        "ci95": [round(lo, 5), round(hi, 5)],
        "n_tail_left": nl,
        "n_tail_right": nr,
        "p_boot": round(p, 5),
    }


def paired_boot_ap_diff(y_true: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, n_boot: int = 5000, seed: int = 42) -> dict:
    """Paired bootstrap for AP(p_a) - AP(p_b) on binary labels (B=5000 for speed & precision)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y_true, dtype=int)
    pa = np.asarray(p_a, dtype=np.float64)
    pb = np.asarray(p_b, dtype=np.float64)
    n = len(y)
    obs_a = float(average_precision_score(y, pa))
    obs_b = float(average_precision_score(y, pb))
    obs = obs_a - obs_b
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        ix = rng.integers(0, n, size=n)
        ys = y[ix]
        if ys.sum() == 0 or ys.sum() == n:
            diffs[b] = 0.0
        else:
            diffs[b] = average_precision_score(ys, pa[ix]) - average_precision_score(ys, pb[ix])
    lo, hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
    nl = int((diffs <= 0.0).sum())
    nr = int((diffs >= 0.0).sum())
    p = min(1.0, max(1.0 / (n_boot + 1), 2.0 * min(nl, nr) / n_boot))
    return {
        "ap_a": round(obs_a, 4), "ap_b": round(obs_b, 4),
        "diff": round(obs, 4), "ci95": [round(lo, 4), round(hi, 4)],
        "n_boot": n_boot, "n_tail_left": nl, "n_tail_right": nr, "p_boot": round(p, 5),
    }


def decode_full6_anchored(recs: list[dict], anchor_fast: np.ndarray, model_key: str, lam: float = 0.8):
    """Decode Full6 D1 strictly with a FIXED student-independent anchor (A0_CREPE or pure lam=1.0)."""
    t_star = 2.0 if model_key == "medgemma2_e4b" else 1.0
    p_cnt, p_rnk, p_pois, p_soft = decode_dual_and_probs(
        recs, anchor_fast, count_meth="B2_MedianDisc", T_cnt=1.0, lam_cnt=lam,
        rank_meth="B1_Mean", T_rnk=t_star, lam_rnk=lam, T_prob=t_star,
    )
    p_q833 = anchor_fast.copy().astype(np.float64)
    for i, rec in enumerate(recs):
        sel_idx = rec.get("sel_idx", [0, 1, 2, 3, 4, 5])
        ll = rec.get("digit_logits", [])
        for li, c in enumerate(sel_idx):
            u = np.asarray(ll[li][:6], dtype=np.float64)
            pc = softmax_np(u, 1.0)
            q_val = float(int(np.searchsorted(np.cumsum(pc), 5.0 / 6.0)))
            p_q833[i, c] = float(anchor_fast[i, c]) + lam * (q_val - float(anchor_fast[i, c]))
    return p_cnt, p_rnk, p_pois, p_q833


def summarize_predictions(gt: np.ndarray, cnt: np.ndarray, rnk: np.ndarray, prob: np.ndarray, q833: np.ndarray, gt_sig: np.ndarray | None = None) -> dict:
    loss_i = np.mean(np.abs(cnt - gt), axis=1)
    y_bin = (gt > 0).astype(int)
    p = np.clip(prob, 1e-6, 1.0 - 1e-6)
    aps, f1s = [], []
    for c in range(6):
        if 0 < y_bin[:, c].sum() < len(y_bin):
            aps.append(float(average_precision_score(y_bin[:, c], p[:, c])))
        f1s.append(float(f1_score(y_bin[:, c], (p[:, c] >= 0.5).astype(int), zero_division=0)))
    gt_tot, rnk_tot = gt.sum(axis=1), rnk.sum(axis=1)
    tau = float(kendalltau(rnk_tot, gt_tot).statistic) if np.std(rnk_tot) > 1e-9 else 0.0
    rho = float(spearmanr(rnk_tot, gt_tot).statistic) if np.std(rnk_tot) > 1e-9 else 0.0
    cost5_std = float(np.mean(np.maximum(0.0, cnt[:, 1] - gt[:, 1])) + 5.0 * np.mean(np.maximum(0.0, gt[:, 1] - cnt[:, 1])))
    cost5_q = float(np.mean(np.maximum(0.0, q833[:, 1] - gt[:, 1])) + 5.0 * np.mean(np.maximum(0.0, gt[:, 1] - q833[:, 1])))
    out = {
        "mae": round(float(loss_i.mean()), 5),
        "om_mae": round(float(np.mean(np.abs(cnt[:, 1] - gt[:, 1]))), 5),
        "om_bias": round(float(np.mean(cnt[:, 1] - gt[:, 1])), 4),
        "om_cost5_std": round(cost5_std, 4),
        "om_cost5_q833": round(cost5_q, 4),
        "tau_b": round(tau, 4),
        "rho": round(rho, 4),
        "macro_ap": round(float(np.mean(aps)) if aps else 0.0, 4),
        "micro_ap": round(float(average_precision_score(y_bin.ravel(), p.ravel())), 4),
        "macro_f1_05": round(float(np.mean(f1s)), 4),
        "micro_f1_05": round(float(f1_score(y_bin.ravel(), (p >= 0.5).astype(int).ravel(), zero_division=0)), 4),
        "brier": round(float(np.mean((p - y_bin) ** 2)), 5),
    }
    if gt_sig is not None:
        out["sig_om_cnt05"] = report_level_om_detection(gt_sig[:, 1], cnt[:, 1], thresh=0.5)
        out["sig_om_q833_05"] = report_level_om_detection(gt_sig[:, 1], q833[:, 1], thresh=0.5)
        out["sig_om_prob05"] = report_level_om_detection(gt_sig[:, 1], p[:, 1], thresh=0.5)
    return out


def oracle_exact_same_pair(loss_d: np.ndarray, loss_v: np.ndarray) -> dict:
    n = len(loss_d)
    r_v = float(loss_v.mean())
    diff = loss_d - loss_v
    order = np.argsort(diff)
    all_r = r_v + np.concatenate([[0.0], np.cumsum(diff[order])]) / n
    max_c_010 = max([k / n for k in range(n + 1) if all_r[k] <= r_v + 0.010])
    max_c_015 = max([k / n for k in range(n + 1) if all_r[k] <= r_v + 0.015])
    best_idx = int(np.argmin(all_r))
    return {
        "r_draft": round(float(loss_d.mean()), 5),
        "r_verifier": round(r_v, 5),
        "oracle_aurc": round(float(np.mean(all_r)), 5),
        "oracle_min_mae": round(float(all_r[best_idx]), 5),
        "oracle_min_mae_coverage": round(best_idx / n, 4),
        "oracle_max_cov_le_0010": round(max_c_010, 4),
        "oracle_max_cov_le_0015": round(max_c_015, 4),
    }


def run_f8_routeB_bootstrap() -> dict:
    """Re-run inference on saved Route B checkpoints on b_locked_test_1000 to get exact paired bootstrap CIs!"""
    from transformers import AutoTokenizer
    from crepe.models import BertForCategoryErrorRegression
    from stage3_routeB_multimodal import CrossModalVerifier, eval_routeB

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    FEAT_DIR = PROJ / "data" / "cache" / "v2_routeB_feats"
    CKPT_B = PROJ / "models" / "checkpoints" / "v2_routeB"
    lk_1000 = load_jsonl(DATA_B / "b_locked_test_1000.jsonl")
    y_any = np.array([r["any_error"] for r in lk_1000])
    y4 = np.array([r["labels4"] for r in lk_1000])

    idx_bc = json.loads((FEAT_DIR / "biomedclip_index.json").read_text(encoding="utf-8"))
    feat_bc = np.load(FEAT_DIR / "biomedclip_feats.npy")
    tok = AutoTokenizer.from_pretrained("gihuncho/crepe-biomedbert", local_files_only=True)

    def get_preds(tag, mode, shuffle_img=False):
        base = BertForCategoryErrorRegression.from_pretrained("gihuncho/crepe-biomedbert", local_files_only=True)
        m = CrossModalVerifier(base.bert, vis_dim=feat_bc.shape[1], mode=mode).to(DEVICE)
        del base
        m.load_state_dict(torch.load(CKPT_B / f"{tag}.pt", map_location=DEVICE))
        _, p_any, p4 = eval_routeB(m, tok, lk_1000, idx_bc, feat_bc, shuffle_img=shuffle_img)
        del m
        gc.collect()
        torch.cuda.empty_cache()
        return p_any, p4

    pa_bc, p4_bc = get_preds("Fusion_BiomedCLIP_15k", "fusion", shuffle_img=False)
    pa_sh, p4_sh = get_preds("Fusion_BiomedCLIP_15k", "fusion", shuffle_img=True)
    pa_co, p4_co = get_preds("Ctrl_CandOnly_15k", "cand_only", shuffle_img=False)

    res = {
        "biomedclip15k_vs_candonly15k_overall_ap": paired_boot_ap_diff(y_any, pa_bc, pa_co, n_boot=5000, seed=42),
        "biomedclip15k_vs_candonly15k_om_ap": paired_boot_ap_diff(y4[:, 1], p4_bc[:, 1], p4_co[:, 1], n_boot=5000, seed=42),
        "biomedclip15k_vs_candonly15k_fp_ap": paired_boot_ap_diff(y4[:, 0], p4_bc[:, 0], p4_co[:, 0], n_boot=5000, seed=42),
        "biomedclip15k_normal_vs_shuffled_overall_ap": paired_boot_ap_diff(y_any, pa_bc, pa_sh, n_boot=5000, seed=42),
        "biomedclip15k_normal_vs_shuffled_om_ap": paired_boot_ap_diff(y4[:, 1], p4_bc[:, 1], p4_sh[:, 1], n_boot=5000, seed=42),
    }
    # L1 and L2 AUROC bootstrap diff
    rng = np.random.default_rng(42)
    for lv in ["L1_random_mismatch", "L2_hard_view_mismatch"]:
        ix_lv = [i for i, r in enumerate(lk_1000) if r["level"] in ("L0_clean", lv)]
        yl = y_any[ix_lv]
        for cmp_name, pb in [("vs_candonly", pa_co[ix_lv]), ("vs_shuffled", pa_sh[ix_lv])]:
            pa = pa_bc[ix_lv]
            oa, ob = roc_auc_score(yl, pa), roc_auc_score(yl, pb)
            diffs = []
            for _ in range(5000):
                bix = rng.integers(0, len(yl), size=len(yl))
                yb = yl[bix]
                if 0 < yb.sum() < len(yb):
                    diffs.append(roc_auc_score(yb, pa[bix]) - roc_auc_score(yb, pb[bix]))
            diffs = np.array(diffs)
            nl, nr = int((diffs <= 0).sum()), int((diffs >= 0).sum())
            p = min(1.0, max(1.0 / (len(diffs) + 1), 2.0 * min(nl, nr) / len(diffs)))
            res[f"{lv}_{cmp_name}_auroc"] = {
                "auroc_a": round(float(oa), 4), "auroc_b": round(float(ob), 4),
                "diff": round(float(oa - ob), 4),
                "ci95": [round(float(np.percentile(diffs, 2.5)), 4), round(float(np.percentile(diffs, 97.5)), 4)],
                "p_boot": round(float(p), 5),
            }
    return res


def run_f6_pure_l3_concurrency(m300_rows: list[dict]) -> dict:
    """
    F6: 100%-LLM-Call Native L3 Full6 Concurrency Benchmark (2 persistent MedGemma2:E4B workers,
    np=1, 2, 4, 8 on MIMIC-300[:120] Hot) isolating pure L3 backend scaling from cascade skipping!
    """
    mk = "medgemma2_e4b"
    tmpl = MODELS[mk]["template"]
    all_keys = [SHORT_KEYS[c] for c in range(6)]
    key_desc = ", ".join(f"{k}={SHORT_DESC[k]}" for k in all_keys)
    inject_prefixes = [f'{{"{k}": ' if c == 0 else f', "{k}": ' for c, k in enumerate(all_keys)]

    # Pre-build all 120 Full6 prompts so we measure PURE native L3 engine concurrency (no Python CPU bottleneck!)
    reqs = []
    for i, r in enumerate(m300_rows[:120]):
        subg_txt = compact_subgraph_text(r["subg"])
        user = (
            f"Verify ONLY these categories: {key_desc}.\n\nFull reports:\nReference:\n{r['reference_report']}\n\n"
            f"Candidate:\n{r['candidate_report']}\n\nGraph Conflicts:\n{subg_txt}\n\n"
            f"Output verified integer counts ONLY for [{','.join(all_keys)}] and a 1-sentence audit in JSON."
        )
        sp, up = wrap_prompt(tmpl, SYS_E3A, user)
        reqs.append({
            "sample_id": f"l3c_{i}", "static_prefix": sp, "user_prompt": up,
            "keys": all_keys, "inject_prefixes": inject_prefixes, "skip_if_empty": False,
        })

    cmd = [
        BIN, "--model", MODELS[mk]["gguf"],
        "--input", "-", "--output", "-",
        "--mode", "inject", "--fa", "off", "--ctx", "4096", "--max-digit", "5", "--prefix-cache",
    ]
    p1 = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
    p2 = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
    try:
        # Warmup both workers
        for p in (p1, p2):
            for w in reqs[:2]:
                p.stdin.write(json.dumps(w, ensure_ascii=False) + "\n")
                p.stdin.flush()
                _ = p.stdout.readline()
        vram_2w = query_vram_mib()
        res = {"model": mk, "n_workers": 2, "llm_call_rate": 1.0, "vram_mib": vram_2w, "mimic_120_hot": {}}

        pool = queue.Queue()
        pool.put(p1)
        pool.put(p2)

        for np_c in [1, 2, 4, 8]:
            t_w0 = time.perf_counter()

            def call_one(idx: int):
                t0 = time.perf_counter()
                w = pool.get()
                try:
                    w.stdin.write(json.dumps(reqs[idx], ensure_ascii=False) + "\n")
                    w.stdin.flush()
                    _ = w.stdout.readline()
                finally:
                    pool.put(w)
                return (time.perf_counter() - t0) * 1000.0

            with concurrent.futures.ThreadPoolExecutor(max_workers=np_c) as ex:
                lats = list(ex.map(call_one, range(len(reqs))))
            wall = time.perf_counter() - t_w0
            arr = np.array(lats)
            res["mimic_120_hot"][f"np_{np_c}"] = {
                "completed": len(reqs),
                "wall_sec": round(wall, 2),
                "q_llm_per_sec": round(len(reqs) / wall, 2),
                "resp_mean_ms": round(float(arr.mean()), 2),
                "resp_p50_ms": round(float(np.percentile(arr, 50)), 2),
                "resp_p95_ms": round(float(np.percentile(arr, 95)), 2),
                "resp_p99_ms": round(float(np.percentile(arr, 99)), 2),
            }
            print(f"  [Pure 100% Native L3 Full6 np={np_c}] Q_llm={len(reqs)/wall:.2f} p/s | mean={arr.mean():.1f}ms P50={np.percentile(arr,50):.1f}ms P95={np.percentile(arr,95):.1f}ms", flush=True)
        return res
    finally:
        for p in (p1, p2):
            p.terminate()
            try:
                p.wait(timeout=5)
            except Exception:
                p.kill()


def main():
    t0 = time.time()
    print("=== Stage 4: Forensic Audit F1-F10 & Pure 100% Native L3 Concurrency ===", flush=True)

    dev_1200 = load_jsonl(DATA_A / "dev_1200.jsonl")
    cal_prob_600 = load_jsonl(DATA_A / "cal_prob_600.jsonl")
    cal_risk_600 = load_jsonl(DATA_A / "cal_risk_600.jsonl")
    locked_1200 = load_jsonl(DATA_A / "locked_test_1200.jsonl")
    rad_rows, _, _ = load_rad_100()
    for r in rad_rows:
        if "reference_report" not in r:
            r["reference_report"] = r.get("ref_report", r.get("gt_report", r.get("reference", "")))
        if "candidate_report" not in r:
            r["candidate_report"] = r.get("cand_report", r.get("pred_report", r.get("candidate", "")))
    m300_rows = json.loads((MIMIC_CACHE / "mimic_ext_300_prepped.json").read_text(encoding="utf-8"))

    splits = {
        "dev_1200": (dev_1200, np.array([r["gt_counts"] for r in dev_1200], dtype=np.float64), None),
        "cal_prob_600": (cal_prob_600, np.array([r["gt_counts"] for r in cal_prob_600], dtype=np.float64), None),
        "cal_risk_600": (cal_risk_600, np.array([r["gt_counts"] for r in cal_risk_600], dtype=np.float64), None),
        "locked_test_1200": (locked_1200, np.array([r["gt_counts"] for r in locked_1200], dtype=np.float64), None),
        "mimic_300": (m300_rows, np.array([r["gt_err6"] for r in m300_rows], dtype=np.float64), None),
        "radevalx_100": (rad_rows, np.array([r["gt_err6"] for r in rad_rows], dtype=np.float64), np.array([r["gt_err6_sig"] for r in rad_rows], dtype=np.float64)),
    }
    wls = {
        sp: np.array([len(r["reference_report"].split()) + len(r["candidate_report"].split()) for r in rs], dtype=np.float64)
        for sp, (rs, _, _) in splits.items()
    }

    # Load frozen A0_OrigCREPE anchor (fixed student-independent anchor for Full6!)
    p_a0 = dict(np.load(ROUTE_A_RES / "preds_A0_OrigCREPE.npz"))
    p_s20 = dict(np.load(ROUTE_A_RES / "preds_Sup_20k.npz"))
    p_hyb = dict(np.load(ROUTE_A_RES / "preds_Sup_Hybrid_21.5k.npz"))
    p_kd1 = dict(np.load(ROUTE_A_RES / "preds_KD_Single_G4_21.5k.npz"))
    p_kd2 = dict(np.load(ROUTE_A_RES / "preds_KD_Dual_Rel_21.5k.npz"))
    packs = {
        "A0_OrigCREPE": p_a0,
        "Sup_20k": p_s20,
        "Sup_Hybrid_21.5k": p_hyb,
        "KD_Single_G4_21.5k": p_kd1,
        "KD_Dual_Rel_21.5k": p_kd2,
    }

    out = {"f1_f4_unified_models": {}, "f2_f3_f5_cascades": {}, "f7_routeA_bootstrap": {}, "f8_routeB_bootstrap": {}, "f6_pure_l3_concurrency": {}}

    # 1. Fixed Student-Independent Full6 Verifier (BOTH fixed A0_CREPE lam=0.8 AND pure LLM lam=1.0!)
    t_dec_fixed = {}  # (mk, anchor_mode, sp) -> (cnt, rnk, pois, q833)
    for mk in ["medgemma2_e4b", "gemma4_e4b"]:
        t_recs = {
            "dev_1200": load_jsonl(TEACHER_CACHE / f"{mk}_dev1200_Full6_hot.jsonl"),
            "cal_prob_600": load_jsonl(TEACHER_CACHE / f"{mk}_cal_prob600_Full6_hot.jsonl"),
            "cal_risk_600": load_jsonl(TEACHER_CACHE / f"{mk}_cal_risk600_Full6_hot.jsonl"),
            "locked_test_1200": load_jsonl(TEACHER_CACHE / f"{mk}_locked1200_Full6_hot.jsonl"),
            "mimic_300": load_jsonl(MIMIC_CACHE / f"{mk}_mimic300_Full6_L3_hot.jsonl"),
            "radevalx_100": load_jsonl(MIMIC_CACHE / f"{mk}_radevalx100_Full6_L3_hot.jsonl"),
        }
        for amode, lam in [("fixed_A0_lam08", 0.8), ("pure_LLM_lam10", 1.0)]:
            key_m = f"Full6_{mk}_{amode}"
            out["f1_f4_unified_models"][key_m] = {}
            for sp, recs in t_recs.items():
                _, gt, gt_sig = splits[sp]
                dec = decode_full6_anchored(recs, p_a0[f"{sp}__cnt_mean"], mk, lam=lam)
                t_dec_fixed[(mk, amode, sp)] = dec
                if sp in ("dev_1200", "locked_test_1200", "mimic_300", "radevalx_100"):
                    out["f1_f4_unified_models"][key_m][sp] = summarize_predictions(gt, dec[0], dec[1], dec[2], dec[3], gt_sig)

    # 2. Standalone Draft Models under STRICTLY SEPARATED Median vs Mean count estimators (F1 + F9!)
    for tag, pk in packs.items():
        for est in ("med", "mean"):
            out["f1_f4_unified_models"][f"{tag}__{est}"] = {}
            for sp in ("dev_1200", "locked_test_1200", "mimic_300", "radevalx_100"):
                _, gt, gt_sig = splits[sp]
                cnt = pk[f"{sp}__cnt_med"] if est == "med" else pk[f"{sp}__cnt_mean"]
                rnk = pk[f"{sp}__cnt_mean"]
                prb = pk[f"{sp}__prob_exist"]
                q83 = pk[f"{sp}__cnt_q833"] if f"{sp}__cnt_q833" in pk else cnt
                out["f1_f4_unified_models"][f"{tag}__{est}"][sp] = summarize_predictions(gt, cnt, rnk, prb, q83, gt_sig)

    # 3. F2 + F3 + F5: Exact Standalone vs Cascade vs Always-Full6 (Fixed A0 anchor!) + Escalated Subset Audit + Exact CRC Bound
    for s1_tag in ["A0_OrigCREPE", "Sup_20k", "KD_Dual_Rel_21.5k"]:
        pk = packs[s1_tag]
        for est in ("mean", "med"):
            if s1_tag == "A0_OrigCREPE" and est == "med":
                continue
            for mk in ["medgemma2_e4b", "gemma4_e4b"]:
                # Fit risk score on dev_1200 + cal_prob_600 against FIXED A0-anchored Full6!
                X_fit = np.vstack([extract_deferral_features(pk, "dev_1200", wls["dev_1200"]),
                                   extract_deferral_features(pk, "cal_prob_600", wls["cal_prob_600"])])
                ck = f"cnt_{est}"
                ls_fit = np.concatenate([
                    np.mean(np.abs(pk[f"dev_1200__{ck}"] - splits["dev_1200"][1]), axis=1),
                    np.mean(np.abs(pk[f"cal_prob_600__{ck}"] - splits["cal_prob_600"][1]), axis=1),
                ])
                lv_fit = np.concatenate([
                    np.mean(np.abs(t_dec_fixed[(mk, "fixed_A0_lam08", "dev_1200")][0] - splits["dev_1200"][1]), axis=1),
                    np.mean(np.abs(t_dec_fixed[(mk, "fixed_A0_lam08", "cal_prob_600")][0] - splits["cal_prob_600"][1]), axis=1),
                ])
                scaler = StandardScaler().fit(X_fit)
                reg = Ridge(alpha=50.0).fit(scaler.transform(X_fit), np.maximum(0.0, ls_fit - lv_fit))

                # Calibrate strictly on cal_risk_600 (n=600) under BOTH b_max=5.0 (exact theoretical bound) and b_max=1.5
                sc_cr = reg.predict(scaler.transform(extract_deferral_features(pk, "cal_risk_600", wls["cal_risk_600"])))
                ls_cr = np.mean(np.abs(pk[f"cal_risk_600__{ck}"] - splits["cal_risk_600"][1]), axis=1)
                lv_cr = np.mean(np.abs(t_dec_fixed[(mk, "fixed_A0_lam08", "cal_risk_600")][0] - splits["cal_risk_600"][1]), axis=1)
                pos_cr = np.maximum(0.0, ls_cr - lv_cr)

                combo = f"{s1_tag}_{est}__to__{mk}_fixedA0"
                out["f2_f3_f5_cascades"][combo] = {}
                for b_max, eps in [(5.0, 0.015), (1.5, 0.015), (5.0, 0.025)]:
                    tau = crc_positive_excess_loss_threshold(sc_cr, pos_cr, eps=eps, b_max=b_max)
                    acc_cr = (sc_cr <= tau)
                    emp_rplus_cr = float(np.mean(acc_cr * np.minimum(b_max, pos_cr)))
                    crc_finite_lhs = (len(sc_cr) * emp_rplus_cr + b_max) / (len(sc_cr) + 1.0)
                    cfg_key = f"B{b_max}_eps{eps:.3f}"
                    cfg_res = {
                        "tau": round(tau, 5),
                        "cal_risk600_accept": round(float(acc_cr.mean()), 4),
                        "cal_risk600_emp_R_plus": round(emp_rplus_cr, 5),
                        "cal_risk600_crc_finite_lhs": round(crc_finite_lhs, 5),
                        "splits": {},
                    }
                    for sp in ["locked_test_1200", "mimic_300", "radevalx_100"]:
                        _, gt, gt_sig = splits[sp]
                        sc_ev = reg.predict(scaler.transform(extract_deferral_features(pk, sp, wls[sp])))
                        acc = (sc_ev <= tau)
                        esc = ~acc
                        s_cnt = pk[f"{sp}__{ck}"]
                        s_rnk = pk[f"{sp}__cnt_mean"]
                        s_prb = pk[f"{sp}__prob_exist"]
                        s_q83 = pk[f"{sp}__cnt_q833"] if f"{sp}__cnt_q833" in pk else s_cnt
                        v_cnt, v_rnk, v_prb, v_q83 = t_dec_fixed[(mk, "fixed_A0_lam08", sp)]

                        m2 = acc[:, None]
                        c_sys = np.where(m2, s_cnt, v_cnt)
                        r_sys = np.where(m2, s_rnk, v_rnk)
                        p_sys = np.where(m2, s_prb, v_prb)
                        q_sys = np.where(m2, s_q83, v_q83)

                        loss_d = np.mean(np.abs(s_cnt - gt), axis=1)
                        loss_v = np.mean(np.abs(v_cnt - gt), axis=1)
                        loss_sys = np.mean(np.abs(c_sys - gt), axis=1)

                        # F2 + F3 + F5 exact decompositions!
                        r_plus_test = float(np.mean(acc * np.maximum(0.0, loss_d - loss_v)))
                        r_minus_test = float(np.mean(acc * np.maximum(0.0, loss_v - loss_d)))
                        n_esc = int(esc.sum())
                        if n_esc > 0:
                            g_esc = loss_d[esc] - loss_v[esc]  # positive means verifier improved over draft!
                            esc_audit = {
                                "n_escalated": n_esc,
                                "mean_gain_G_review": round(float(g_esc.mean()), 5),
                                "n_improved": int((g_esc > 1e-6).sum()),
                                "n_unchanged": int((np.abs(g_esc) <= 1e-6).sum()),
                                "n_degraded": int((g_esc < -1e-6).sum()),
                            }
                        else:
                            esc_audit = {"n_escalated": 0, "mean_gain_G_review": 0.0, "n_improved": 0, "n_unchanged": 0, "n_degraded": 0}

                        cfg_res["splits"][sp] = {
                            "accept_rate": round(float(acc.mean()), 4),
                            "standalone_draft_mae": round(float(loss_d.mean()), 5),
                            "cascade_mae": round(float(loss_sys.mean()), 5),
                            "full6_fixedA0_mae": round(float(loss_v.mean()), 5),
                            "delta_review_draft_minus_cascade": round(float(loss_d.mean() - loss_sys.mean()), 5),
                            "test_R_plus": round(r_plus_test, 5),
                            "test_R_minus": round(r_minus_test, 5),
                            "non_inferiority_vs_full6": paired_noninferiority_upper_bound(loss_sys, loss_v),
                            "escalated_subset": esc_audit,
                            "oracle_same_pair": oracle_exact_same_pair(loss_d, loss_v),
                            "metrics": summarize_predictions(gt, c_sys, r_sys, p_sys, q_sys, gt_sig),
                        }
                    out["f2_f3_f5_cascades"][combo][cfg_key] = cfg_res

    # 4. F7: Route A Paired Bootstrap (B=10,000, seed=42) on RadEvalX 100, MIMIC-300, locked_test_1200
    for sp in ("radevalx_100", "mimic_300", "locked_test_1200"):
        _, gt, _ = splits[sp]
        l_a0 = np.mean(np.abs(p_a0[f"{sp}__cnt_mean"] - gt), axis=1)
        l_s20_m = np.mean(np.abs(p_s20[f"{sp}__cnt_mean"] - gt), axis=1)
        l_kd1_m = np.mean(np.abs(p_kd1[f"{sp}__cnt_mean"] - gt), axis=1)
        l_kd2_m = np.mean(np.abs(p_kd2[f"{sp}__cnt_mean"] - gt), axis=1)
        l_kd2_med = np.mean(np.abs(p_kd2[f"{sp}__cnt_med"] - gt), axis=1)
        out["f7_routeA_bootstrap"][sp] = {
            "A0_minus_KD_Dual_mean": paired_boot_diff(l_a0, l_kd2_m),
            "A0_minus_KD_Dual_med": paired_boot_diff(l_a0, l_kd2_med),
            "Sup20k_minus_KD_Dual_mean": paired_boot_diff(l_s20_m, l_kd2_m),
            "KD_Single_minus_KD_Dual_mean": paired_boot_diff(l_kd1_m, l_kd2_m),
        }

    # 5. F8: Route B Paired Bootstrap CIs on b_locked_test_1000
    print("\n[F8] Running Route B paired bootstrap on b_locked_test_1000...", flush=True)
    out["f8_routeB_bootstrap"] = run_f8_routeB_bootstrap()

    # 6. F6: Pure 100%-LLM-Call Native L3 Full6 Concurrency Benchmark on V100!
    print("\n[F6] Running 100%-LLM-Call Native L3 Full6 Concurrency (2 workers, np=1/2/4/8)...", flush=True)
    out["f6_pure_l3_concurrency"] = run_f6_pure_l3_concurrency(m300_rows)

    out["elapsed_sec"] = round(time.time() - t0, 1)
    out_p = OUT_DIR / "stage4_f1_f10_complete.json"
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== STAGE 4 (F1-F10 + PURE L3 CONCURRENCY) COMPLETE in {out['elapsed_sec']}s -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
