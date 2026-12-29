#!/usr/bin/env python3
"""
Stage 6.2 Complete P1/P2 Closure Script (~2.5 min on V100):
  Closes EVERY P1 and P2 empirical/code item from the independent blind forensic audit:
    - P1-1: Fixed `graph_engine.py` empty-side branch (`unmatched_ref_positive` / `unmatched_cand_positive`),
            with comprehensive unit tests + exact count of empty-side pairs on locked_test_1200 & RadEvalX 100.
    - P1-2: Unified conflict-list truncation cap `[:6]` in BOTH `align_greedy_ablation_fixed` and
            `graph_engine.py`, re-running all 6 RadEvalX 100 KG arms under exact capacity parity.
    - P1-3: Enriched `stage6p2_per_sample_full.jsonl` (2,200 rows) & `stage6p2_kg_arms_radevalx_per_sample.jsonl`
            (600 rows) with ALL missing forensic fields:
            * `s1_cnt_mean`, `cas_cnt_mean`, `full_g3_cnt_mean` (enabling exact Kendall tau_b recomputation)
            * `full_g0_cnt_med`, `loss_full_g0`, `cas_g0_accepted`, `loss_cas_g0` on locked_test_1200
            * `is_exact_dup`, `is_cancel_noise`, `rule_bank`, `gen_regime`, `true_error_total`, `true_error_cats`
            * `gt_sig_om` (56/44 clinically significant omission label on RadEvalX 100 -> Stage 6.2 Table 8b)
            * `kg_signals` per-sample dict on locked_test_1200 & RadEvalX 100 (exact 0-LLM AUROC/Spearman/AP)
            * 10-decimal `rscore` so `n_unique = 599` reproduces cleanly from JSONL.
    - P1-4: 100% live full-queue `bs=1` unified G3 cascade timing on locked_test_1200 (n=1,200) at the
            EXACT frozen 45-escalation threshold (96.25%, idx=845 fast-accepted live!), eliminating
            any 46 vs 45 split operating point between quality and runtime!
    - P1-5 & P1-6: Explicit 4-class non-rare AP sensitivity (excluding LOC/SEV) for KG arms and RadEvalX
            cascade, Bank A vs Bank B stratification, exact error-count stratification (0, =1, >=2),
            and exact Stage 6.2 Table 8b alert confusion matrices.

Outputs:
  - results/v2_final_audit/stage6p2_p1_closure.json
  - results/v2_final_audit/stage6p2_per_sample_full.jsonl
  - results/v2_final_audit/stage6p2_kg_arms_radevalx_per_sample.jsonl
"""
from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PROJ = Path("/home/mrapple/KG_FinalProject")
os.environ["HF_HOME"] = str(PROJ / "models" / "hf_cache")
os.environ["HUGGINGFACE_HUB_CACHE"] = str(PROJ / "models" / "hf_cache" / "hub")
os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer

sys.path.insert(0, str(PROJ / "repos" / "crepe"))
sys.path.insert(0, str(PROJ / "src"))
sys.path.insert(0, str(PROJ / "scripts"))

from crepe.models import BertForCategoryErrorRegression
from exp_e1_e2_e3_dev60_pilot import SHORT_DESC, SHORT_KEYS, compact_subgraph_text
from graph_engine import (
    MedicalAssertion,
    align_and_extract_features,
    extract_merged_assertions,
    token_jaccard,
)
from radgraph import RadGraph
from run_unified_3models_suite import MODELS, SYS_E3A, load_rad_100, wrap_prompt
from stage1_routeA_distributional_crepe import DistributionalCREPE, load_jsonl
from stage2c_cascade_and_concurrency import paired_noninferiority_upper_bound
from stage4_final_f1_f10_audit import decode_full6_anchored, paired_boot_diff, summarize_predictions
from stage6_part1_unified_e2e_v100 import PeakVRAMMonitor, crc_tie_safe_threshold, holm_bonferroni, norm_txt

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BIN = "/home/mrapple/KG_FinalProject/cpp/unified_eval"
DATA_A = PROJ / "data" / "v2_large_scale" / "routeA"
MIMIC_CACHE = PROJ / "data" / "cache" / "mimic_ext"
TEACHER_CACHE = PROJ / "data" / "cache" / "v2_routeA_teachers"
CKPT_DIR = PROJ / "models" / "checkpoints" / "v2_routeA"
OUT_DIR = PROJ / "results" / "v2_final_audit"
G3_CACHE_DIR = OUT_DIR / "unified_g3_cache"


# ==================== P1-2: EXACT CAPACITY PARITY (conflicts[:6], unmatched[:5]) ====================
def align_greedy_ablation_parity(ref_asserts, cand_asserts, match_thresh: float = 0.65) -> dict:
    """Identical 7-attr assertions, cost matrix, `_positive` keys & `[:6]` conflict cap; GREEDY matcher."""
    n_r, n_c = len(ref_asserts), len(cand_asserts)
    if n_r == 0 or n_c == 0:
        ur_pos = [
            {"concept": a.concept, "polarity": a.polarity, "anatomy": a.anatomy,
             "laterality": a.laterality, "temporal": a.temporal, "sentence": a.sentence}
            for a in ref_asserts if a.polarity != "absent"
        ]
        uc_pos = [
            {"concept": a.concept, "polarity": a.polarity, "anatomy": a.anatomy,
             "laterality": a.laterality, "temporal": a.temporal, "sentence": a.sentence}
            for a in cand_asserts if a.polarity != "absent"
        ]
        return {"conflicts": [], "unmatched_ref_positive": ur_pos[:5], "unmatched_cand_positive": uc_pos[:5]}

    cost = np.ones((n_r, n_c), dtype=np.float32)
    for i, r in enumerate(ref_asserts):
        for j, c in enumerate(cand_asserts):
            d_con = 0.0 if r.concept == c.concept else (1.0 - token_jaccard(r.concept, c.concept))
            d_anat = 0.35 if (r.anatomy == "unspecified" or c.anatomy == "unspecified") else (
                0.0 if r.anatomy == c.anatomy else (1.0 - token_jaccard(r.anatomy, c.anatomy))
            )
            cost[i, j] = 0.80 * d_con + 0.20 * d_anat

    matched_r, matched_c = set(), set()
    conflicts = []
    for i in range(n_r):
        best_j, best_v = -1, match_thresh
        for j in range(n_c):
            if j in matched_c:
                continue
            if cost[i, j] < best_v:
                best_v = float(cost[i, j])
                best_j = j
        if best_j >= 0:
            matched_r.add(i)
            matched_c.add(best_j)
            ra, ca = ref_asserts[i], cand_asserts[best_j]
            both_absent = (ra.polarity == "absent" and ca.polarity == "absent")
            p_err = int(ra.polarity != ca.polarity)
            l_err = 0 if both_absent else int(ra.laterality != ca.laterality and (ra.laterality != "none" or ca.laterality != "none"))
            t_err = int(ra.temporal != ca.temporal)
            u_err = int(ra.uncertainty != ca.uncertainty)
            s_err = 0 if both_absent else int(ra.severity != ca.severity and ra.severity != "none" and ca.severity != "none")
            a_err = 0 if both_absent else int(ra.anatomy != ca.anatomy and ra.anatomy != "unspecified" and ca.anatomy != "unspecified")
            n_flags = p_err + l_err + t_err + u_err + s_err + a_err
            if n_flags > 0:
                event = "Conflict" if (p_err or l_err or u_err or s_err or a_err) else "TemporalTransition"
                conflicts.append({
                    "concept": ra.concept,
                    "ref_fact_key": ra.fact_key,
                    "cand_fact_key": ca.fact_key,
                    "ref_polarity": ra.polarity,
                    "cand_polarity": ca.polarity,
                    "ref_laterality": ra.laterality,
                    "cand_laterality": ca.laterality,
                    "ref_severity": ra.severity,
                    "cand_severity": ca.severity,
                    "ref_temporal": ra.temporal,
                    "cand_temporal": ca.temporal,
                    "cost": round(best_v, 3),
                    "event": event,
                    "flags": {"pol": p_err, "lat": l_err, "temp": t_err, "unc": u_err, "sev": s_err, "anat": a_err},
                    "ref_sentence": ra.sentence,
                    "cand_sentence": ca.sentence,
                })

    ur_pos = [
        {"concept": ref_asserts[i].concept, "polarity": ref_asserts[i].polarity, "anatomy": ref_asserts[i].anatomy,
         "laterality": ref_asserts[i].laterality, "temporal": ref_asserts[i].temporal, "sentence": ref_asserts[i].sentence}
        for i in range(n_r) if i not in matched_r and ref_asserts[i].polarity != "absent"
    ]
    uc_pos = [
        {"concept": cand_asserts[j].concept, "polarity": cand_asserts[j].polarity, "anatomy": cand_asserts[j].anatomy,
         "laterality": cand_asserts[j].laterality, "temporal": cand_asserts[j].temporal, "sentence": cand_asserts[j].sentence}
        for j in range(n_c) if j not in matched_c and cand_asserts[j].polarity != "absent"
    ]
    return {
        "conflicts": conflicts[:6],  # EXACT parity with graph_engine.py [:6]!
        "unmatched_ref_positive": ur_pos[:5],
        "unmatched_cand_positive": uc_pos[:5],
    }


def build_entity_only_context_fixed(subg_full: dict) -> str:
    stripped = {
        "conflicts": [],
        "unmatched_ref_positive": subg_full.get("unmatched_ref_positive", []),
        "unmatched_cand_positive": subg_full.get("unmatched_cand_positive", []),
    }
    return compact_subgraph_text(stripped)


def self_test_p1_1_and_p1_2():
    """Unit-test ALL empty-side and non-empty branches of graph_engine.py + greedy parity."""
    def mk_a(txt, pol="present"):
        return MedicalAssertion("1", txt, txt, "unspecified", "none", pol, "none", 0, "current", [], txt, txt)

    # 1. Both empty
    _, _, s00 = align_and_extract_features([], [])
    assert set(s00.keys()) >= {"conflicts", "unmatched_ref_positive", "unmatched_cand_positive"}
    assert "unmatched_ref" not in s00 and "unmatched_cand" not in s00

    # 2. Empty candidate, ref has present + absent
    _, _, s10 = align_and_extract_features([mk_a("effusion", "present"), mk_a("pneumothorax", "absent")], [])
    assert "unmatched_ref_positive" in s10 and "unmatched_ref" not in s10
    assert len(s10["unmatched_ref_positive"]) == 1 and s10["unmatched_ref_positive"][0]["concept"] == "effusion"
    assert "effusion" in compact_subgraph_text(s10)

    # 3. Empty reference, cand has present
    _, _, s01 = align_and_extract_features([], [mk_a("consolidation", "present")])
    assert "unmatched_cand_positive" in s01 and "unmatched_cand" not in s01
    assert len(s01["unmatched_cand_positive"]) == 1 and s01["unmatched_cand_positive"][0]["concept"] == "consolidation"
    assert "consolidation" in compact_subgraph_text(s01)

    # 4. Non-empty effusion+edema across all 3 arms
    R = [mk_a("effusion"), mk_a("edema")]
    C = [mk_a("effusion")]
    _, _, sf = align_and_extract_features(R, C)
    assert "edema" in compact_subgraph_text(sf)
    assert "edema" in compact_subgraph_text(align_greedy_ablation_parity(R, C))
    assert "edema" in build_entity_only_context_fixed(sf)
    print("[SELF-TEST PASSED] P1-1 empty-side branches + P1-2 capacity parity verified!", flush=True)


def run_full6_arm(proc, mk: str, rows: list[dict], ctx_texts: list[str] | None, prior_preds: np.ndarray | None, tag: str) -> list[dict]:
    tmpl = MODELS[mk]["template"]
    all_keys = [SHORT_KEYS[c] for c in range(6)]
    key_desc = ", ".join(f"{k}={SHORT_DESC[k]}" for k in all_keys)
    inject_prefixes = [f'{{"{k}": ' if c == 0 else f', "{k}": ' for c, k in enumerate(all_keys)]
    recs = []
    for i, r in enumerate(rows):
        ref, cand = r["reference_report"], r["candidate_report"]
        prior_block = ""
        if prior_preds is not None:
            fp_short = {SHORT_KEYS[j]: round(float(prior_preds[i, j]), 2) for j in range(6)}
            prior_block = f"System-1 Draft: {json.dumps(fp_short)}\n"
        ctx = ctx_texts[i] if ctx_texts is not None else ""
        ctx_block = f"Graph Conflicts:\n{ctx}\n\n" if ctx else ("\n" if prior_block else "")
        user = (
            f"Verify ONLY these categories: {key_desc}.\n\n"
            f"Full reports:\nReference:\n{ref}\n\n"
            f"Candidate:\n{cand}\n\n"
            + prior_block
            + ctx_block
            + f"Output verified integer counts ONLY for [{','.join(all_keys)}] and a 1-sentence audit in JSON."
        )
        sp, up = wrap_prompt(tmpl, SYS_E3A, user)
        req = {
            "sample_id": f"{tag}_{i}",
            "static_prefix": sp,
            "user_prompt": up,
            "keys": all_keys,
            "inject_prefixes": inject_prefixes,
            "skip_if_empty": False,
        }
        proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
        proc.stdin.flush()
        rec = json.loads(proc.stdout.readline())
        rec["sel_idx"] = [0, 1, 2, 3, 4, 5]
        recs.append(rec)
    return recs


def per_class_ap_breakdown(gt: np.ndarray, prob: np.ndarray) -> dict:
    names = ["FP", "OM", "LOC", "SEV", "FC", "OC"]
    per_c = {}
    for c, nm in enumerate(names):
        yb = (gt[:, c] > 0).astype(int)
        per_c[nm] = {
            "n_pos": int(yb.sum()),
            "ap": round(float(average_precision_score(yb, prob[:, c])), 5) if (0 < yb.sum() < len(yb)) else None,
        }
    non_rare = [per_c[nm]["ap"] for nm in ["FP", "OM", "FC", "OC"] if per_c[nm]["ap"] is not None]
    all6 = [per_c[nm]["ap"] for nm in names if per_c[nm]["ap"] is not None]
    return {
        "per_class": per_c,
        "macro_ap_all6": round(float(np.mean(all6)), 5),
        "macro_ap_4_nonrare_excl_LOC_SEV": round(float(np.mean(non_rare)), 5),
    }


def alert_confusion_sig_om(gt_sig_om: np.ndarray, pred_om_std: np.ndarray, pred_om_q833: np.ndarray) -> dict:
    yb = (gt_sig_om > 0).astype(int)
    out = {}
    for k, pred in [("std", pred_om_std), ("q833", pred_om_q833)]:
        al = (pred >= 0.5).astype(int)
        tp = int(((al == 1) & (yb == 1)).sum())
        fp = int(((al == 1) & (yb == 0)).sum())
        tn = int(((al == 0) & (yb == 0)).sum())
        fn = int(((al == 0) & (yb == 1)).sum())
        out[k] = {
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "recall": round(tp / max(1, tp + fn), 4),
            "specificity": round(tn / max(1, tn + fp), 4),
            "alert_rate": round((tp + fp) / len(yb), 4),
        }
    return out


def intrinsic_kg_audit_with_per_sample(rg: RadGraph, rows: list[dict], gt: np.ndarray, name: str):
    n_ref_a, n_cand_a, n_anat_linked = [], [], []
    n_unm_ref, n_unm_cand, n_pol, n_loc, n_sev, n_tmp, n_tot_sig = [], [], [], [], [], [], []
    ctx_full, ctx_greedy, ctx_entonly = [], [], []
    per_sample_signals = []
    n_empty_ref = n_empty_cand = n_empty_both = 0

    for r in rows:
        ref, cand = r["reference_report"], r["candidate_report"]
        rg_out = rg([ref, cand])
        ra = extract_merged_assertions(rg_out["0"], ref)
        ca = extract_merged_assertions(rg_out["1"], cand)
        if len(ra) == 0 and len(ca) == 0:
            n_empty_both += 1
        elif len(ra) == 0:
            n_empty_ref += 1
        elif len(ca) == 0:
            n_empty_cand += 1

        _, _, subg = align_and_extract_features(ra, ca)
        subg_gr = align_greedy_ablation_parity(ra, ca)

        ctx_full.append(compact_subgraph_text(subg))
        ctx_greedy.append(compact_subgraph_text(subg_gr))
        ctx_entonly.append(build_entity_only_context_fixed(subg))

        n_ref_a.append(len(ra))
        n_cand_a.append(len(ca))
        tot_a = len(ra) + len(ca)
        anat_a = sum(1 for a in ra + ca if a.anatomy != "unspecified")
        anat_rate = anat_a / max(1, tot_a)
        n_anat_linked.append(anat_rate)

        ur = len(subg.get("unmatched_ref_positive", []))
        uc = len(subg.get("unmatched_cand_positive", []))
        confs = subg.get("conflicts", [])
        pol = sum(1 for x in confs if x.get("flags", {}).get("pol", 0) or x.get("flags", {}).get("unc", 0))
        loc = sum(1 for x in confs if x.get("flags", {}).get("lat", 0) or x.get("flags", {}).get("anat", 0))
        sev = sum(1 for x in confs if x.get("flags", {}).get("sev", 0))
        tmp = sum(1 for x in confs if x.get("flags", {}).get("temp", 0))
        tot_s = ur + uc + len(confs)

        n_unm_ref.append(ur); n_unm_cand.append(uc); n_pol.append(pol)
        n_loc.append(loc); n_sev.append(sev); n_tmp.append(tmp); n_tot_sig.append(tot_s)
        per_sample_signals.append({
            "n_ref_assert": len(ra),
            "n_cand_assert": len(ca),
            "anat_linked_rate": round(anat_rate, 4),
            "unm_ref_pos": ur,
            "unm_cand_pos": uc,
            "pol_sig": pol,
            "fp_sig": uc + pol,
            "om_sig": ur + pol,
            "loc_sig": loc,
            "sev_sig": sev,
            "tmp_sig": tmp,
            "tot_sig": tot_s,
            "empty_side": (len(ra) == 0) or (len(ca) == 0),
        })

    def link_stat(sig_arr, gt_col):
        s = np.asarray(sig_arr, dtype=np.float64)
        g = np.asarray(gt_col, dtype=np.float64)
        yb = (g > 0).astype(int)
        rho = float(spearmanr(s, g).statistic) if (np.std(s) > 1e-9 and np.std(g) > 1e-9) else 0.0
        auc = float(roc_auc_score(yb, s)) if (0 < yb.sum() < len(yb)) else None
        ap = float(average_precision_score(yb, s)) if (0 < yb.sum() < len(yb)) else None
        return {
            "prevalence": round(float(yb.mean()), 4),
            "spearman_rho": round(rho, 4),
            "auroc": round(auc, 4) if auc is not None else None,
            "ap": round(ap, 4) if ap is not None else None,
        }

    audit = {
        "split": name,
        "n": len(rows),
        "empty_side_counts": {
            "empty_ref_only": n_empty_ref,
            "empty_cand_only": n_empty_cand,
            "empty_both": n_empty_both,
            "total_empty_side": n_empty_ref + n_empty_cand + n_empty_both,
        },
        "extraction_stats": {
            "mean_ref_assertions": round(float(np.mean(n_ref_a)), 2),
            "mean_cand_assertions": round(float(np.mean(n_cand_a)), 2),
            "mean_anatomy_linked_rate": round(float(np.mean(n_anat_linked)), 4),
            "mean_unmatched_ref_positive": round(float(np.mean(n_unm_ref)), 2),
            "mean_unmatched_cand_positive": round(float(np.mean(n_unm_cand)), 2),
            "mean_polarity_conflicts": round(float(np.mean(n_pol)), 2),
            "mean_location_conflicts": round(float(np.mean(n_loc)), 2),
            "mean_severity_conflicts": round(float(np.mean(n_sev)), 2),
            "mean_temporal_conflicts": round(float(np.mean(n_tmp)), 2),
            "mean_total_graph_signals": round(float(np.mean(n_tot_sig)), 2),
        },
        "intrinsic_error_linkage_zero_llm": {
            "unmatched_cand_plus_pol_to_FP_cat0": link_stat(np.array(n_unm_cand) + np.array(n_pol), gt[:, 0]),
            "unmatched_ref_plus_pol_to_OM_cat1": link_stat(np.array(n_unm_ref) + np.array(n_pol), gt[:, 1]),
            "loc_conflicts_to_LOC_cat2": link_stat(n_loc, gt[:, 2]),
            "sev_conflicts_to_SEV_cat3": link_stat(n_sev, gt[:, 3]),
            "total_graph_signals_to_total_errors": link_stat(n_tot_sig, gt.sum(axis=1)),
        },
    }
    return audit, ctx_full, ctx_greedy, ctx_entonly, per_sample_signals


def main():
    t0 = time.time()
    self_test_p1_1_and_p1_2()
    print("=== Stage 6.2 Full P1/P2 Closure: Unified 45-Esc Live Timing + Full Forensic JSONL + KG Parity ===", flush=True)

    train_20k = load_jsonl(DATA_A / "train_20k.jsonl")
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
        "radevalx_100": (
            rad_rows,
            np.array([r["gt_err6"] for r in rad_rows], dtype=np.float64),
            np.array([r["gt_err6_sig"] for r in rad_rows], dtype=np.float64),
        ),
    }

    # ==================== PART 1: UNIFIED bs=1 S1 + A0 ACROSS ALL 6 SPLITS ====================
    tok = AutoTokenizer.from_pretrained("gihuncho/crepe-biomedbert", local_files_only=True)
    base = BertForCategoryErrorRegression.from_pretrained("gihuncho/crepe-biomedbert", local_files_only=True)
    s1 = DistributionalCREPE(base.bert, hidden_size=base.config.hidden_size).to(DEVICE)
    del base
    s1.load_state_dict(torch.load(CKPT_DIR / "KD_Dual_Rel_21.5k.pt", map_location=DEVICE))
    s1.eval()
    a0_model = BertForCategoryErrorRegression.from_pretrained("gihuncho/crepe-biomedbert", local_files_only=True).to(DEVICE)
    a0_model.eval()
    bins = np.arange(6, dtype=np.float64)[None, None, :]

    @torch.no_grad()
    def infer_s1_single(ref: str, cand: str) -> dict:
        enc = tok([ref], [cand], padding=True, truncation=True, max_length=384, return_tensors="pt").to(DEVICE)
        with torch.amp.autocast("cuda", enabled=True):
            dl, el, rp = s1(enc["input_ids"], enc["attention_mask"], enc.get("token_type_ids"))
        probs = F.softmax(dl.float(), dim=-1).cpu().numpy()
        ex_h = torch.sigmoid(el.float()).cpu().numpy()
        rp_n = rp.float().cpu().numpy()
        cnt_mean = (probs * bins).sum(axis=-1)
        cdf = np.cumsum(probs, axis=-1)
        cnt_med = (cdf < 0.5).sum(axis=-1).astype(np.float64)
        cnt_q833 = (cdf < (5.0 / 6.0)).sum(axis=-1).astype(np.float64)
        prob_ex = 0.5 * (1.0 - probs[:, :, 0]) + 0.5 * ex_h
        ent = -np.sum(np.clip(probs, 1e-8, 1.0) * np.log(np.clip(probs, 1e-8, 1.0)), axis=-1)
        wl = np.array([len(ref.split()) + len(cand.split())], dtype=np.float64)
        feat = np.hstack([
            cnt_mean, rp_n, ent, prob_ex,
            cnt_mean.sum(axis=1, keepdims=True), cnt_mean.max(axis=1, keepdims=True),
            rp_n.sum(axis=1, keepdims=True), rp_n.max(axis=1, keepdims=True),
            ent.sum(axis=1, keepdims=True), ent.max(axis=1, keepdims=True),
            np.abs(cnt_mean - cnt_med).sum(axis=1, keepdims=True),
            (prob_ex * (1.0 - prob_ex)).sum(axis=1, keepdims=True),
            cnt_mean[:, 1:2], rp_n[:, 1:2], ent[:, 1:2], np.log1p(wl[:, None]),
        ])
        return {
            "cnt_med": cnt_med[0], "cnt_mean": cnt_mean[0], "cnt_q833": cnt_q833[0],
            "prob_exist": prob_ex[0], "entropy": ent[0], "risk_pred": rp_n[0], "feat": feat,
        }

    @torch.no_grad()
    def infer_a0_single(ref: str, cand: str) -> np.ndarray:
        enc = tok([ref], [cand], padding=True, truncation=True, max_length=384, return_tensors="pt").to(DEVICE)
        with torch.amp.autocast("cuda", enabled=True):
            o = a0_model(**enc)
            preds = torch.cat(o.all_logits, dim=-1).clamp(min=0.0)
        return preds.float().cpu().numpy()[0].astype(np.float64)

    s1_bs1, a0_bs1 = {}, {}
    for sp_name, (rs, _, _) in splits.items():
        s1_list = [infer_s1_single(r["reference_report"], r["candidate_report"]) for r in rs]
        s1_bs1[sp_name] = {
            "cnt_med": np.stack([x["cnt_med"] for x in s1_list]),
            "cnt_mean": np.stack([x["cnt_mean"] for x in s1_list]),
            "cnt_q833": np.stack([x["cnt_q833"] for x in s1_list]),
            "prob_exist": np.stack([x["prob_exist"] for x in s1_list]),
            "entropy": np.stack([x["entropy"] for x in s1_list]),
            "risk_pred": np.stack([x["risk_pred"] for x in s1_list]),
            "feat": np.vstack([x["feat"] for x in s1_list]),
        }
        a0_bs1[sp_name] = np.stack([infer_a0_single(r["reference_report"], r["candidate_report"]) for r in rs])
        print(f"  [bs=1 S1+A0 done] {sp_name} (n={len(rs)})", flush=True)

    mk = "medgemma2_e4b"
    g3_dec, g0_dec = {}, {}
    for sp_name in splits:
        recs = load_jsonl(G3_CACHE_DIR / f"{mk}_{sp_name}_G3_Full6.jsonl")
        p_cnt, p_rnk, p_prob, p_q833 = decode_full6_anchored(recs, a0_bs1[sp_name], mk, lam=0.8)
        g3_dec[sp_name] = {"cnt_med": p_cnt, "cnt_mean": p_rnk, "prob_exist": p_prob, "cnt_q833": p_q833}

    g0_map = {
        "dev_1200": TEACHER_CACHE / f"{mk}_dev1200_Full6_hot.jsonl",
        "cal_prob_600": TEACHER_CACHE / f"{mk}_cal_prob600_Full6_hot.jsonl",
        "cal_risk_600": TEACHER_CACHE / f"{mk}_cal_risk600_Full6_hot.jsonl",
        "locked_test_1200": TEACHER_CACHE / f"{mk}_locked1200_Full6_hot.jsonl",
    }
    for sp_name, pth in g0_map.items():
        recs = load_jsonl(pth)
        p_cnt, p_rnk, p_prob, p_q833 = decode_full6_anchored(recs, a0_bs1[sp_name], mk, lam=0.8)
        g0_dec[sp_name] = {"cnt_med": p_cnt, "cnt_mean": p_rnk, "prob_exist": p_prob, "cnt_q833": p_q833}

    def fit_and_eval(v_dec: dict, eval_names: tuple[str, ...]):
        X_fit = np.vstack([s1_bs1["dev_1200"]["feat"], s1_bs1["cal_prob_600"]["feat"]])
        ls_fit = np.concatenate([
            np.mean(np.abs(s1_bs1["dev_1200"]["cnt_med"] - splits["dev_1200"][1]), axis=1),
            np.mean(np.abs(s1_bs1["cal_prob_600"]["cnt_med"] - splits["cal_prob_600"][1]), axis=1),
        ])
        lv_fit = np.concatenate([
            np.mean(np.abs(v_dec["dev_1200"]["cnt_med"] - splits["dev_1200"][1]), axis=1),
            np.mean(np.abs(v_dec["cal_prob_600"]["cnt_med"] - splits["cal_prob_600"][1]), axis=1),
        ])
        scaler = StandardScaler().fit(X_fit)
        reg = Ridge(alpha=50.0).fit(scaler.transform(X_fit), np.maximum(0.0, ls_fit - lv_fit))

        sc_cr = reg.predict(scaler.transform(s1_bs1["cal_risk_600"]["feat"]))
        ls_cr = np.mean(np.abs(s1_bs1["cal_risk_600"]["cnt_med"] - splits["cal_risk_600"][1]), axis=1)
        lv_cr = np.mean(np.abs(v_dec["cal_risk_600"]["cnt_med"] - splits["cal_risk_600"][1]), axis=1)
        tau_star, crc_diag = crc_tie_safe_threshold(sc_cr, np.maximum(0.0, ls_cr - lv_cr), eps=0.015, b_max=5.0)

        out = {
            "tau_star": float(tau_star),
            "crc_diagnostics": crc_diag,
            "scaler": scaler, "reg": reg,
            "cal_scores": sc_cr, "cal_loss_d": ls_cr, "cal_loss_v": lv_cr,
            "splits": {},
        }
        rng_mc = np.random.default_rng(2026)
        for sp in eval_names:
            rs, gt, gt_sig = splits[sp]
            n_tot = len(rs)
            sc = reg.predict(scaler.transform(s1_bs1[sp]["feat"]))
            acc = sc <= tau_star
            esc = ~acc
            n_esc = int(esc.sum())
            sd, vd = s1_bs1[sp], v_dec[sp]
            cas_cnt = np.where(acc[:, None], sd["cnt_med"], vd["cnt_med"])
            cas_rnk = np.where(acc[:, None], sd["cnt_mean"], vd["cnt_mean"])
            cas_prob = np.where(acc[:, None], sd["prob_exist"], vd["prob_exist"])
            cas_q833 = np.where(acc[:, None], sd["cnt_q833"], vd["cnt_q833"])
            ld = np.mean(np.abs(sd["cnt_med"] - gt), axis=1)
            lv = np.mean(np.abs(vd["cnt_med"] - gt), axis=1)
            lc = np.mean(np.abs(cas_cnt - gt), axis=1)
            ni = paired_noninferiority_upper_bound(lc, lv, n_boot=10000, seed=42)

            mc_maes = []
            for _ in range(1000):
                ix = rng_mc.choice(n_tot, size=n_esc, replace=False) if n_esc > 0 else np.array([], dtype=int)
                ar = np.ones(n_tot, dtype=bool); ar[ix] = False
                mc_maes.append(float(np.where(ar, ld, lv).mean()))
            mc_arr = np.array(mc_maes)
            n_le = int((mc_arr <= float(lc.mean())).sum())

            ent_sum = sd["entropy"].sum(axis=1)
            rsk_sum = sd["risk_pred"].sum(axis=1)
            sg = {}
            for gname, gsc in [("naive_entropy_topk", ent_sum), ("naive_riskhead_topk", rsk_sum)]:
                ag = np.ones(n_tot, dtype=bool)
                if n_esc > 0:
                    ag[np.argsort(-gsc)[:n_esc]] = False
                lg = np.where(ag, ld, lv)
                sg[gname] = {
                    "n_esc": n_esc, "mae": round(float(lg.mean()), 5),
                    "R_plus": round(float(np.mean(ag * np.maximum(0.0, ld - lv))), 5),
                    "boot_naive_minus_crc": paired_boot_diff(lg, lc, n_boot=10000, seed=42),
                }

            d_sp = {
                "n": n_tot, "n_escalated": n_esc, "accept_rate": round(float(acc.mean()), 4),
                "quality_standalone_draft": summarize_predictions(gt, sd["cnt_med"], sd["cnt_mean"], sd["prob_exist"], sd["cnt_q833"], gt_sig),
                "quality_unified_cascade": summarize_predictions(gt, cas_cnt, cas_rnk, cas_prob, cas_q833, gt_sig),
                "quality_always_verify": summarize_predictions(gt, vd["cnt_med"], vd["cnt_mean"], vd["prob_exist"], vd["cnt_q833"], gt_sig),
                "per_class_ap_draft": per_class_ap_breakdown(gt, sd["prob_exist"]),
                "per_class_ap_cascade": per_class_ap_breakdown(gt, cas_prob),
                "per_class_ap_always_verify": per_class_ap_breakdown(gt, vd["prob_exist"]),
                "risk_decomposition": {
                    "standalone_draft_mae": round(float(ld.mean()), 5),
                    "unified_cascade_mae": round(float(lc.mean()), 5),
                    "always_verify_mae": round(float(lv.mean()), 5),
                    "R_plus_all_draft": round(float(np.mean(np.maximum(0.0, ld - lv))), 5),
                    "R_plus_cascade": round(float(np.mean(acc * np.maximum(0.0, ld - lv))), 5),
                    "R_minus_cascade": round(float(np.mean(acc * np.maximum(0.0, lv - ld))), 5),
                    "net_diff_cascade_minus_verifier": round(float(lc.mean() - lv.mean()), 5),
                    "noninf_u95_cascade_minus_verifier": ni["upper_95_noninf"],
                    "G_review_escalated": round(float((ld[esc] - lv[esc]).mean()), 5) if n_esc > 0 else 0.0,
                    "n_improved": int(((ld[esc] - lv[esc]) > 1e-6).sum()) if n_esc > 0 else 0,
                    "n_degraded": int(((ld[esc] - lv[esc]) < -1e-6).sum()) if n_esc > 0 else 0,
                },
                "paired_bootstrap": {
                    "draft_minus_cascade": paired_boot_diff(ld, lc, n_boot=10000, seed=42),
                    "escalated_draft_minus_verifier": paired_boot_diff(ld[esc], lv[esc], n_boot=10000, seed=42) if n_esc >= 2 else None,
                    "verifier_minus_cascade": paired_boot_diff(lv, lc, n_boot=10000, seed=42),
                },
                "competing_gates_same_budget": {
                    "random_mc1000": {
                        "mae_mean": round(float(mc_arr.mean()), 5),
                        "mae_sd": round(float(mc_arr.std()), 5),
                        "crc_beats_mc_pct": round(100.0 * float(np.mean(mc_arr > float(lc.mean()))), 2),
                        "p_mc_empirical": round((n_le + 1.0) / 1001.0, 5),
                    },
                    "simple_gates": sg,
                },
                "_arrays": {
                    "rscore": sc, "accepted": acc, "ld": ld, "lc": lc, "lv": lv,
                    "cas_cnt": cas_cnt, "cas_rnk": cas_rnk, "cas_prob": cas_prob, "cas_q833": cas_q833,
                    "ent_sum": ent_sum, "rsk_sum": rsk_sum,
                },
            }
            if gt_sig is not None:
                d_sp["sig_om_alerting_table8b"] = {
                    "standalone_draft": alert_confusion_sig_om(gt_sig[:, 1], sd["cnt_med"][:, 1], sd["cnt_q833"][:, 1]),
                    "unified_g3_cascade": alert_confusion_sig_om(gt_sig[:, 1], cas_cnt[:, 1], cas_q833[:, 1]),
                    "unified_g3_always_verify": alert_confusion_sig_om(gt_sig[:, 1], vd["cnt_med"][:, 1], vd["cnt_q833"][:, 1]),
                }
            out["splits"][sp] = d_sp
        return out

    res_g3 = fit_and_eval(g3_dec, ("locked_test_1200", "mimic_300", "radevalx_100"))
    res_g0 = fit_and_eval(g0_dec, ("locked_test_1200",))

    # ==================== PART 2: EXACT 45-ESC LIVE FULL-QUEUE TIMING (P1-4) + PARITY KG ARMS (P1-2) ====================
    print("\n=== Part 2: Fixed Intrinsic KG Audit (with empty-side counts & per-sample signals) ===", flush=True)
    rg = RadGraph(model_type="radgraph")
    aud_rad, ctx_rad_full, ctx_rad_greedy, ctx_rad_ent, sig_rad = intrinsic_kg_audit_with_per_sample(
        rg, rad_rows, splits["radevalx_100"][1], "radevalx_100"
    )
    aud_lck, _, _, _, sig_lck = intrinsic_kg_audit_with_per_sample(
        rg, locked_1200, splits["locked_test_1200"][1], "locked_test_1200"
    )
    print(f"  [Empty-Side Counts] RadEvalX={aud_rad['empty_side_counts']} | locked_1200={aud_lck['empty_side_counts']}", flush=True)

    # Start native libllama engine co-resident with S1 + A0 + RadGraph for EXACT live 45-esc timing (P1-4) AND 6-arm KG parity (P1-2)!
    cmd = [
        BIN, "--model", MODELS[mk]["gguf"],
        "--input", "-", "--output", "-",
        "--mode", "inject", "--fa", "off", "--ctx", "4096", "--max-digit", "5", "--prefix-cache",
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
    assert proc.stdin is not None and proc.stdout is not None

    tmpl = MODELS[mk]["template"]
    all_keys = [SHORT_KEYS[c] for c in range(6)]
    key_desc = ", ".join(f"{k}={SHORT_DESC[k]}" for k in all_keys)
    inject_prefixes = [f'{{"{k}": ' if c == 0 else f', "{k}": ' for c, k in enumerate(all_keys)]

    def run_live_g3_single(sample_id: str, ref: str, cand: str):
        t_rg0 = time.perf_counter()
        rg_out = rg([ref, cand])
        ra = extract_merged_assertions(rg_out["0"], ref)
        ca = extract_merged_assertions(rg_out["1"], cand)
        _, _, subg = align_and_extract_features(ra, ca)
        ctx_txt = compact_subgraph_text(subg)
        t_rg = (time.perf_counter() - t_rg0) * 1000.0

        t_a0_0 = time.perf_counter()
        a0_pred = infer_a0_single(ref, cand)
        torch.cuda.synchronize()
        t_a0 = (time.perf_counter() - t_a0_0) * 1000.0

        t_l0 = time.perf_counter()
        ctx_block = f"Graph Conflicts:\n{ctx_txt}\n\n" if ctx_txt else ""
        user = (
            f"Verify ONLY these categories: {key_desc}.\n\n"
            f"Full reports:\nReference:\n{ref}\n\n"
            f"Candidate:\n{cand}\n\n"
            + ctx_block
            + f"Output verified integer counts ONLY for [{','.join(all_keys)}] and a 1-sentence audit in JSON."
        )
        sp_txt, up_txt = wrap_prompt(tmpl, SYS_E3A, user)
        req = {
            "sample_id": sample_id, "static_prefix": sp_txt, "user_prompt": up_txt,
            "keys": all_keys, "inject_prefixes": inject_prefixes, "skip_if_empty": False,
        }
        proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
        proc.stdin.flush()
        rec = json.loads(proc.stdout.readline())
        rec["sel_idx"] = [0, 1, 2, 3, 4, 5]
        _ = decode_full6_anchored([rec], a0_pred[None, :], mk, lam=0.8)
        t_llm = (time.perf_counter() - t_l0) * 1000.0
        return t_rg, t_a0, t_llm

    live_45_summary = {}
    live_45_lats = []
    kg_arms_res, kg_arms_4class, kg_boot = {}, {}, {}
    kg_per_sample_rows = []
    try:
        # Warmup 3 items across full co-resident stack
        for i in range(3):
            _ = infer_s1_single(m300_rows[i]["reference_report"], m300_rows[i]["candidate_report"])
            _ = run_live_g3_single(f"warm_{i}", m300_rows[i]["reference_report"], m300_rows[i]["candidate_report"])

        # (A) EXACT 45-ESC FULL-QUEUE LIVE TIMING ON locked_test_1200 (P1-4!)
        print("\n=== Part 2A: Exact 45-Esc (96.25%) Full-Queue Live Timing on locked_test_1200 (n=1,200) ===", flush=True)
        tau_45 = res_g3["tau_star"]
        scaler_g3, reg_g3 = res_g3["scaler"], res_g3["reg"]
        vmon = PeakVRAMMonitor(0.05)
        vmon.start()
        s1_ts, rg_ts, a0_ts, llm_ts = [], [], [], []
        n_esc_live = 0
        tw0 = time.perf_counter()
        for i, r in enumerate(locked_1200):
            ref, cand = r["reference_report"], r["candidate_report"]
            torch.cuda.synchronize()
            ts0 = time.perf_counter()
            o_s1 = infer_s1_single(ref, cand)
            rsc = float(reg_g3.predict(scaler_g3.transform(o_s1["feat"]))[0])
            torch.cuda.synchronize()
            t_s1 = (time.perf_counter() - ts0) * 1000.0
            if rsc <= tau_45:
                live_45_lats.append(t_s1)
                s1_ts.append(t_s1); rg_ts.append(0.0); a0_ts.append(0.0); llm_ts.append(0.0)
            else:
                n_esc_live += 1
                t_rg, t_a0, t_llm = run_live_g3_single(f"cas45_lck_{i}", ref, cand)
                live_45_lats.append((time.perf_counter() - ts0) * 1000.0)
                s1_ts.append(t_s1); rg_ts.append(t_rg); a0_ts.append(t_a0); llm_ts.append(t_llm)
        wall_45 = time.perf_counter() - tw0
        vram_45 = vmon.stop()
        assert n_esc_live == 45, f"Expected exact 45 escalations live, got {n_esc_live}!"
        la = np.array(live_45_lats, dtype=np.float64)
        # Load Stage 6 Part 1 Always-Verify full-queue wall/mean for exact matched speedup
        s6p1 = json.loads((OUT_DIR / "stage6_part1_unified_e2e.json").read_text(encoding="utf-8"))
        t_ref = s6p1["step3_unified_live_e2e_splits"]["locked_test_1200"]["timing_full_queue_bs1"]
        full_mean_ms = float(t_ref["always_verify_ms"]["mean"])
        full_qps = float(t_ref["always_verify_q_reports_per_sec"])
        qps_45 = len(locked_1200) / wall_45
        live_45_summary = {
            "n": len(locked_1200),
            "tau_star": round(tau_45, 6),
            "n_escalated_live": n_esc_live,
            "accept_rate_live": round((len(locked_1200) - n_esc_live) / len(locked_1200), 4),
            "idx_845_live_ms": round(float(la[845]), 3),
            "wall_s": round(wall_45, 3),
            "mean_ms": round(float(la.mean()), 2),
            "p50_ms": round(float(np.percentile(la, 50)), 2),
            "p95_ms": round(float(np.percentile(la, 95)), 2),
            "p99_ms": round(float(np.percentile(la, 99)), 2),
            "throughput_pairs_per_s": round(qps_45, 2),
            "q_llm_calls_per_s": round(n_esc_live / wall_45, 2),
            "speedup_vs_full_g3_mean": round(full_mean_ms / float(la.mean()), 2),
            "speedup_vs_full_g3_qps": round(qps_45 / full_qps, 2),
            "stage_breakdown_mean_ms": {
                "s1_draft_gate": round(float(np.mean(s1_ts)), 2),
                "radgraph_amortized": round(float(np.mean(rg_ts)), 2),
                "a0_anchor_amortized": round(float(np.mean(a0_ts)), 2),
                "llm_decode_amortized": round(float(np.mean(llm_ts)), 2),
            },
            "peak_vram": vram_45,
        }
        print(f"  [LIVE 45-ESC locked_test_1200] mean={live_45_summary['mean_ms']} ms, Q={live_45_summary['throughput_pairs_per_s']} p/s, speedup={live_45_summary['speedup_vs_full_g3_qps']}x, P50/95/99={live_45_summary['p50_ms']}/{live_45_summary['p95_ms']}/{live_45_summary['p99_ms']}, idx845={live_45_summary['idx_845_live_ms']}ms, VRAM={vram_45}", flush=True)

        # (B) EXACT PARITY 6-ARM KG MECHANISM ABLATION ON RadEvalX 100 (P1-2 & P1-5!)
        print("\n=== Part 2B: Capacity-Parity (conflicts[:6]) 6-Arm KG Ablation on RadEvalX 100 ===", flush=True)
        a0_rad = a0_bs1["radevalx_100"]
        gt_rad = splits["radevalx_100"][1]
        gt_rad_sig = splits["radevalx_100"][2]
        arm_specs = [
            ("F00_G0_NoPrior", None, None),
            ("F10_G3_NoPrior", ctx_rad_full, None),
            ("F01_G0_WithA0Prior", None, a0_rad),
            ("F11_G3_WithA0Prior", ctx_rad_full, a0_rad),
            ("M1_G3a_GreedyMatch_Parity6_NoPrior", ctx_rad_greedy, None),
            ("M2_G3b_EntityOnlyNoAttr_Parity_NoPrior", ctx_rad_ent, None),
        ]
        arm_losses = {}
        for aname, ctx_list, prior_arr in arm_specs:
            recs = run_full6_arm(proc, mk, rad_rows, ctx_list, prior_arr, aname)
            p_cnt, p_rnk, p_prob, p_q833 = decode_full6_anchored(recs, a0_rad, mk, lam=0.8)
            loss_arr = np.mean(np.abs(p_cnt - gt_rad), axis=1)
            arm_losses[aname] = loss_arr
            kg_arms_res[aname] = summarize_predictions(gt_rad, p_cnt, p_rnk, p_prob, p_q833, gt_rad_sig)
            kg_arms_4class[aname] = per_class_ap_breakdown(gt_rad, p_prob)
            print(
                f"  [PARITY RadEvalX | {aname:38s}] MAE={kg_arms_res[aname]['mae']:.5f} "
                f"AP6={kg_arms_4class[aname]['macro_ap_all6']:.4f} AP4_nonrare={kg_arms_4class[aname]['macro_ap_4_nonrare_excl_LOC_SEV']:.4f} "
                f"Brier={kg_arms_res[aname]['brier']:.5f} Cost5={kg_arms_res[aname]['om_cost5_std']:.4f}/{kg_arms_res[aname]['om_cost5_q833']:.4f}",
                flush=True,
            )
            for i in range(len(rad_rows)):
                kg_per_sample_rows.append({
                    "arm": aname, "idx": i, "sample_id": rad_rows[i].get("sample_id", f"rad_{i}"),
                    "gt": [int(x) for x in gt_rad[i].tolist()],
                    "gt_sig_om": int(gt_rad_sig[i, 1] > 0),
                    "cnt_med": [round(float(x), 4) for x in p_cnt[i].tolist()],
                    "cnt_mean": [round(float(x), 6) for x in p_rnk[i].tolist()],
                    "prob_exist": [round(float(x), 6) for x in p_prob[i].tolist()],
                    "cnt_q833": [round(float(x), 4) for x in p_q833[i].tolist()],
                    "loss": round(float(loss_arr[i]), 6),
                })

        comps = {
            "G0_vs_G3_NoPrior": ("F00_G0_NoPrior", "F10_G3_NoPrior"),
            "G0_vs_G3_WithA0Prior": ("F01_G0_WithA0Prior", "F11_G3_WithA0Prior"),
            "NoPrior_vs_WithA0Prior_under_G0": ("F00_G0_NoPrior", "F01_G0_WithA0Prior"),
            "NoPrior_vs_WithA0Prior_under_G3": ("F10_G3_NoPrior", "F11_G3_WithA0Prior"),
            "GreedyParity6_vs_Hungarian_G3": ("M1_G3a_GreedyMatch_Parity6_NoPrior", "F10_G3_NoPrior"),
            "EntityOnly_vs_Full7Attr_G3": ("M2_G3b_EntityOnlyNoAttr_Parity_NoPrior", "F10_G3_NoPrior"),
            "G0_vs_EntityOnly": ("F00_G0_NoPrior", "M2_G3b_EntityOnlyNoAttr_Parity_NoPrior"),
            "G0_vs_GreedyParity6": ("F00_G0_NoPrior", "M1_G3a_GreedyMatch_Parity6_NoPrior"),
        }
        for cname, (a, b) in comps.items():
            kg_boot[cname] = paired_boot_diff(arm_losses[a], arm_losses[b], n_boot=10000, seed=42)
            print(f"    [KG Boot {cname:34s}] diff={kg_boot[cname]['diff']:+.5f} CI={kg_boot[cname]['ci95']} p={kg_boot[cname]['p_boot']:.5f}", flush=True)
        kg_boot["interaction_Graph_x_Prior"] = paired_boot_diff(
            arm_losses["F00_G0_NoPrior"] - arm_losses["F10_G3_NoPrior"],
            arm_losses["F01_G0_WithA0Prior"] - arm_losses["F11_G3_WithA0Prior"],
            n_boot=10000, seed=42,
        )
        print(f"    [KG Interaction] {kg_boot['interaction_Graph_x_Prior']}", flush=True)
    finally:
        if proc.stdin:
            proc.stdin.close()
        proc.wait(timeout=15)

    # ==================== PART 3: STRATIFICATION (GEN-MODE + EXACT-COUNT + BANK A/B) & ENRICHED JSONLS ====================
    train_pairs_set = {(norm_txt(r["reference_report"]), norm_txt(r["candidate_report"])) for r in train_20k}
    locked_is_dup = np.array([(norm_txt(r["reference_report"]), norm_txt(r["candidate_report"])) in train_pairs_set for r in locked_1200], dtype=bool)
    locked_is_noise = np.array([norm_txt(r["reference_report"]) == norm_txt(r["candidate_report"]) and sum(r["gt_counts"]) > 0 for r in locked_1200], dtype=bool)
    gt_lck = splits["locked_test_1200"][1]
    arr_lck = res_g3["splits"]["locked_test_1200"]["_arrays"]
    arr_lck_g0 = res_g0["splits"]["locked_test_1200"]["_arrays"]
    ld_l, lc_l, lv_l, acc_l = arr_lck["ld"], arr_lck["lc"], arr_lck["lv"], arr_lck["accepted"]

    dedup_sens = {}
    for k, m in [
        ("full_1200", np.ones(len(locked_1200), dtype=bool)),
        ("no_identical_noise_1187", ~locked_is_noise),
        ("no_train_dup_1176", ~locked_is_dup),
        ("clean_dedup_1167", (~locked_is_noise) & (~locked_is_dup)),
    ]:
        dedup_sens[k] = {
            "n": int(m.sum()), "n_esc": int((~acc_l[m]).sum()),
            "draft_mae": round(float(ld_l[m].mean()), 5),
            "cascade_mae": round(float(lc_l[m].mean()), 5),
            "R_plus": round(float(np.mean(acc_l[m] * np.maximum(0.0, ld_l[m] - lv_l[m]))), 5),
            "boot_draft_minus_cascade": paired_boot_diff(ld_l[m], lc_l[m], n_boot=10000, seed=42),
        }

    tot_err_lck = gt_lck.sum(axis=1)
    nz_cats_lck = (gt_lck > 0).sum(axis=1)
    strat_masks = {
        "true_err_0": tot_err_lck == 0,
        "true_err_eq1": tot_err_lck == 1,
        "true_err_ge2": tot_err_lck >= 2,
        "true_has_error": tot_err_lck > 0,
        "true_cats_eq1": nz_cats_lck == 1,
        "true_cats_ge2": nz_cats_lck >= 2,
        "bank_A": np.array([r.get("gen_family") == "bank_A" for r in locked_1200], dtype=bool),
        "bank_B": np.array([r.get("gen_family") == "bank_B" for r in locked_1200], dtype=bool),
        "bank_A_zero_err": np.array([r.get("gen_family") == "bank_A" for r in locked_1200], dtype=bool) & (tot_err_lck == 0),
        "bank_B_zero_err": np.array([r.get("gen_family") == "bank_B" for r in locked_1200], dtype=bool) & (tot_err_lck == 0),
    }
    for reg_val in sorted(set(r.get("regime", "unknown") for r in locked_1200)):
        strat_masks[f"gen_mode_{reg_val}"] = np.array([r.get("regime") == reg_val for r in locked_1200], dtype=bool)

    strat_lck = {}
    for k, m in strat_masks.items():
        if int(m.sum()) == 0:
            continue
        strat_lck[k] = {
            "n": int(m.sum()), "n_esc": int((~acc_l[m]).sum()),
            "draft_mae": round(float(ld_l[m].mean()), 5),
            "cascade_mae": round(float(lc_l[m].mean()), 5),
            "full_g3_mae": round(float(lv_l[m].mean()), 5),
            "R_plus": round(float(np.mean(acc_l[m] * np.maximum(0.0, ld_l[m] - lv_l[m]))), 5),
            "boot_draft_minus_cascade": paired_boot_diff(ld_l[m], lc_l[m], n_boot=10000, seed=42),
        }

    # Merge Stage 6 Part 1 latencies for standalone & always_verify + MIMIC/RadEvalX cascade; use NEW live 45-esc lats for locked_test cascade!
    old_lats = {}
    old_p = OUT_DIR / "stage6_per_sample_records.jsonl"
    if old_p.exists():
        for row in load_jsonl(old_p):
            old_lats[(row["split"], row["idx"])] = (row["lat_iso_draft_ms"], row["lat_cascade_ms"], row["lat_full_g3_ms"])

    full_ps_path = OUT_DIR / "stage6p2_per_sample_full.jsonl"
    with full_ps_path.open("w", encoding="utf-8") as fp:
        rs_cr, gt_cr, _ = splits["cal_risk_600"]
        for i in range(len(rs_cr)):
            fp.write(json.dumps({
                "split": "cal_risk_600", "idx": i, "sample_id": rs_cr[i].get("sample_id", f"cal_risk_{i}"),
                "gt": [int(x) for x in gt_cr[i].tolist()],
                "rscore": round(float(res_g3["cal_scores"][i]), 10),
                "loss_draft": round(float(res_g3["cal_loss_d"][i]), 8),
                "loss_full_g3": round(float(res_g3["cal_loss_v"][i]), 8),
                "rscore_g0": round(float(res_g0["cal_scores"][i]), 10),
                "loss_full_g0": round(float(res_g0["cal_loss_v"][i]), 8),
            }, ensure_ascii=False) + "\n")

        for sp in ("locked_test_1200", "mimic_300", "radevalx_100"):
            rs, gt, gt_sig = splits[sp]
            arr = res_g3["splits"][sp]["_arrays"]
            sd, vd = s1_bs1[sp], g3_dec[sp]
            for i in range(len(rs)):
                lats = old_lats.get((sp, i), (None, None, None))
                lat_cas = round(float(live_45_lats[i]), 3) if sp == "locked_test_1200" else lats[1]
                rec_out = {
                    "split": sp, "idx": i, "sample_id": rs[i].get("sample_id", f"{sp}_{i}"),
                    "gt": [int(x) for x in gt[i].tolist()],
                    "s1_cnt_med": [round(float(x), 4) for x in sd["cnt_med"][i].tolist()],
                    "s1_cnt_mean": [round(float(x), 6) for x in sd["cnt_mean"][i].tolist()],
                    "s1_prob_exist": [round(float(x), 6) for x in sd["prob_exist"][i].tolist()],
                    "s1_cnt_q833": [round(float(x), 4) for x in sd["cnt_q833"][i].tolist()],
                    "s1_ent_sum": round(float(arr["ent_sum"][i]), 8),
                    "s1_rsk_sum": round(float(arr["rsk_sum"][i]), 8),
                    "cas_cnt_med": [round(float(x), 4) for x in arr["cas_cnt"][i].tolist()],
                    "cas_cnt_mean": [round(float(x), 6) for x in arr["cas_rnk"][i].tolist()],
                    "cas_prob_exist": [round(float(x), 6) for x in arr["cas_prob"][i].tolist()],
                    "cas_cnt_q833": [round(float(x), 4) for x in arr["cas_q833"][i].tolist()],
                    "full_g3_cnt_med": [round(float(x), 4) for x in vd["cnt_med"][i].tolist()],
                    "full_g3_cnt_mean": [round(float(x), 6) for x in vd["cnt_mean"][i].tolist()],
                    "full_g3_prob_exist": [round(float(x), 6) for x in vd["prob_exist"][i].tolist()],
                    "full_g3_cnt_q833": [round(float(x), 4) for x in vd["cnt_q833"][i].tolist()],
                    "rscore": round(float(arr["rscore"][i]), 10),
                    "accepted": bool(arr["accepted"][i]),
                    "loss_draft": round(float(arr["ld"][i]), 8),
                    "loss_cascade": round(float(arr["lc"][i]), 8),
                    "loss_full_g3": round(float(arr["lv"][i]), 8),
                    "lat_iso_draft_ms": lats[0],
                    "lat_cascade_ms": lat_cas,
                    "lat_full_g3_ms": lats[2],
                }
                if sp == "locked_test_1200":
                    rec_out.update({
                        "full_g0_cnt_med": [round(float(x), 4) for x in g0_dec["locked_test_1200"]["cnt_med"][i].tolist()],
                        "loss_full_g0": round(float(arr_lck_g0["lv"][i]), 8),
                        "cas_g0_accepted": bool(arr_lck_g0["accepted"][i]),
                        "loss_cas_g0": round(float(arr_lck_g0["lc"][i]), 8),
                        "is_exact_dup": bool(locked_is_dup[i]),
                        "is_cancel_noise": bool(locked_is_noise[i]),
                        "rule_bank": rs[i].get("gen_family", "unknown"),
                        "gen_regime": rs[i].get("regime", "unknown"),
                        "true_error_total": int(tot_err_lck[i]),
                        "true_error_cats": int(nz_cats_lck[i]),
                        "kg_signals": sig_lck[i],
                    })
                elif sp == "radevalx_100":
                    rec_out.update({
                        "gt_sig_om": int(gt_sig[i, 1] > 0),
                        "kg_signals": sig_rad[i],
                    })
                fp.write(json.dumps(rec_out, ensure_ascii=False) + "\n")

    kg_ps_path = OUT_DIR / "stage6p2_kg_arms_radevalx_per_sample.jsonl"
    with kg_ps_path.open("w", encoding="utf-8") as fk:
        for row in kg_per_sample_rows:
            fk.write(json.dumps(row, ensure_ascii=False) + "\n")

    def clean_res(r):
        out_r = {k: v for k, v in r.items() if k not in ("scaler", "reg", "cal_scores", "cal_loss_d", "cal_loss_v", "splits")}
        out_r["tau_star"] = round(float(r["tau_star"]), 6)
        out_r["splits"] = {sp: {kk: vv for kk, vv in d.items() if kk != "_arrays"} for sp, d in r["splits"].items()}
        return out_r

    lc_g0, lc_g3 = arr_lck_g0["lc"], arr_lck["lc"]
    lv_g0, lv_g3 = arr_lck_g0["lv"], arr_lck["lv"]
    direct_g0_g3 = {
        "g0_cascade_mae": round(float(lc_g0.mean()), 5),
        "g3_cascade_mae": round(float(lc_g3.mean()), 5),
        "g0_n_esc": res_g0["splits"]["locked_test_1200"]["n_escalated"],
        "g3_n_esc": res_g3["splits"]["locked_test_1200"]["n_escalated"],
        "boot_g0_cas_minus_g3_cas": paired_boot_diff(lc_g0, lc_g3, n_boot=10000, seed=42),
        "boot_g0_full_minus_g3_full": paired_boot_diff(lv_g0, lv_g3, n_boot=10000, seed=42),
    }
    lck_s = res_g3["splits"]["locked_test_1200"]
    primary_pvals = {
        "H1_locked_draft_vs_cascade": lck_s["paired_bootstrap"]["draft_minus_cascade"]["p_boot"],
        "H2_locked_entropy_vs_crc": lck_s["competing_gates_same_budget"]["simple_gates"]["naive_entropy_topk"]["boot_naive_minus_crc"]["p_boot"],
        "H3_locked_riskhead_vs_crc": lck_s["competing_gates_same_budget"]["simple_gates"]["naive_riskhead_topk"]["boot_naive_minus_crc"]["p_boot"],
        "H4_locked_verifier_vs_cascade": lck_s["paired_bootstrap"]["verifier_minus_cascade"]["p_boot"],
    }

    final_out = {
        "stage": "Stage 6.2 Full P1/P2 Forensic Closure",
        "unified_bs1_g3_cascade": clean_res(res_g3),
        "unified_bs1_g0_cascade_locked_only": clean_res(res_g0),
        "live_45_esc_locked1200_runtime": live_45_summary,
        "direct_paired_g0_vs_g3_locked1200": direct_g0_g3,
        "dedup_denoise_sensitivity_locked1200": dedup_sens,
        "stratified_breakdown_locked1200": strat_lck,
        "primary_confirmatory_holm": {
            "raw_pvals": primary_pvals,
            "holm_adjusted_pvals": holm_bonferroni(primary_pvals),
        },
        "fixed_intrinsic_kg_audit": {"radevalx_100": aud_rad, "locked_test_1200": aud_lck},
        "parity_kg_arms_radevalx100": {
            "arms": kg_arms_res,
            "per_class_ap_breakdown": kg_arms_4class,
            "paired_bootstrap": kg_boot,
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p = OUT_DIR / "stage6p2_p1_closure.json"
    out_p.write_text(json.dumps(final_out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== Stage 6.2 P1/P2 Closure COMPLETE ({final_out['elapsed_sec']}s) -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
