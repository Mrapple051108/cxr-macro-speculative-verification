#!/usr/bin/env python3
"""
Stage 6 Part 2:
  (A) Deep Knowledge Graph Mechanism Ablation + 2x2 Factorial + Intrinsic KG-to-Error Audit:
      1. 2x2 Factorial on RadEvalX 100 (MedGemma2:E4B Full6, fixed A0 anchor lam=0.8):
           Graph Context {G0_NoGraph, G3_RadGraphHungarian} x Prior Draft Hint {NoPrior, WithA0Prior}
      2. KG Mechanism Sub-Ablation on RadEvalX 100 (NoPrior, isolating EACH graph component):
           - G3_Full               : RadGraph + 7-attr assertions + Separated Hungarian + 5-dim Conflict Edges
           - G3a_GreedyMatch       : RadGraph + 7-attr assertions + Greedy Nearest-Neighbor Match (isolates Hungarian!)
           - G3b_EntityOnlyNoAttr  : RadGraph entities + Hungarian Match, NO 5-dim attr conflicts (isolates 7-attr conflicts!)
      3. Intrinsic Knowledge Graph Structural Quality & Clinical Error-Linkage Audit (ZERO LLM):
           Quantifies assertion extraction stats + direct correlation/AUROC/AP between raw KG conflict
           counts (unmatched_ref -> OM, unmatched_cand -> FP, loc_conflict -> LOC, sev_conflict -> SEV,
           total_conflicts -> total errors) on BOTH RadEvalX 100 AND locked_test_1200!
  (B) Unconfounded Single-Teacher Control (`KD_Single_G4_Unfiltered_21.5k`):
      Identical 21,500 pairs, identical 5,500 UNFILTERED cached slots (w_g4=1.0, w_mg2=0.0, ZERO error filtering),
      identical hyperparameters & seed=42 to `KD_Dual_Equal_21.5k` (w_g4=0.5, w_mg2=0.5).
      Isolates the exact 4-step causal ladder with ZERO confounders:
        Sup_Hybrid (No KD) -> KD_Single_G4_Unfiltered -> KD_Single_G4_Filtered (filter effect)
        KD_Single_G4_Unfiltered -> KD_Dual_Equal (100% pure 2nd-teacher effect!)
        KD_Dual_Equal -> KD_Dual_Rel (100% pure reliability/JSD weighting effect!)

Output: results/v2_final_audit/stage6_part2_kg_and_unfiltered_kd.json
"""
from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

PROJ = Path("/home/mrapple/KG_FinalProject")
os.environ["HF_HOME"] = str(PROJ / "models" / "hf_cache")
os.environ["HUGGINGFACE_HUB_CACHE"] = str(PROJ / "models" / "hf_cache" / "hub")
os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score
from transformers import AutoTokenizer

sys.path.insert(0, str(PROJ / "repos" / "crepe"))
sys.path.insert(0, str(PROJ / "src"))
sys.path.insert(0, str(PROJ / "scripts"))

from crepe.models import BertForCategoryErrorRegression
from exp_e1_e2_e3_dev60_pilot import SHORT_DESC, SHORT_KEYS, compact_subgraph_text
from ext_v100_L5_cat_gain_gate import load_train_1500_with_text
from graph_engine import (
    align_and_extract_features,
    extract_merged_assertions,
    token_jaccard,
)
from radgraph import RadGraph
from run_unified_3models_suite import CACHE_DIR, MODELS, SYS_E3A, load_dev_500_all, load_rad_100, wrap_prompt
from stage1_routeA_distributional_crepe import (
    eval_metrics,
    infer_dist_crepe,
    infer_orig_crepe,
    load_jsonl,
)
from stage2_routeA_teacher_kd import HybridKDDataset, extract_teacher_logits, train_kd_model
from stage4_final_f1_f10_audit import decode_full6_anchored, paired_boot_diff, summarize_predictions

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BIN = "/home/mrapple/KG_FinalProject/cpp/unified_eval"
DATA_A = PROJ / "data" / "v2_large_scale" / "routeA"
MIMIC_CACHE = PROJ / "data" / "cache" / "mimic_ext"
TEACHER_CACHE = PROJ / "data" / "cache" / "v2_routeA_teachers"
OUT_RES = PROJ / "results" / "v2_routeA"
OUT_AUDIT = PROJ / "results" / "v2_final_audit"
OUT_AUDIT.mkdir(parents=True, exist_ok=True)


# ==================== KG MECHANISM ABLATION VARIANTS ====================
def align_greedy_ablation(ref_asserts, cand_asserts, match_thresh: float = 0.65) -> dict:
    """Identical 7-attr assertions & separated cost matrix, but GREEDY matching instead of Hungarian."""
    n_r, n_c = len(ref_asserts), len(cand_asserts)
    if n_r == 0 or n_c == 0:
        return {
            "conflicts": [],
            "unmatched_ref_positive": [
                {"concept": a.concept, "polarity": a.polarity, "anatomy": a.anatomy,
                 "laterality": a.laterality, "temporal": a.temporal, "sentence": a.sentence}
                for a in ref_asserts if a.polarity != "absent"
            ][:5],
            "unmatched_cand_positive": [
                {"concept": a.concept, "polarity": a.polarity, "anatomy": a.anatomy,
                 "laterality": a.laterality, "temporal": a.temporal, "sentence": a.sentence}
                for a in cand_asserts if a.polarity != "absent"
            ][:5],
        }
    cost = np.ones((n_r, n_c), dtype=np.float32)
    for i, r in enumerate(ref_asserts):
        for j, c in enumerate(cand_asserts):
            d_con = 0.0 if r.concept == c.concept else (1.0 - token_jaccard(r.concept, c.concept))
            d_anat = 0.35 if (r.anatomy == "unspecified" or c.anatomy == "unspecified") else (
                0.0 if r.anatomy == c.anatomy else (1.0 - token_jaccard(r.anatomy, c.anatomy))
            )
            cost[i, j] = 0.80 * d_con + 0.20 * d_anat

    # Greedy sequential assignment (row-order nearest neighbor below threshold)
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
    unmatched_ref = [
        {"concept": ref_asserts[i].concept, "polarity": ref_asserts[i].polarity, "anatomy": ref_asserts[i].anatomy,
         "laterality": ref_asserts[i].laterality, "temporal": ref_asserts[i].temporal, "sentence": ref_asserts[i].sentence}
        for i in range(n_r) if i not in matched_r
    ]
    unmatched_cand = [
        {"concept": cand_asserts[j].concept, "polarity": cand_asserts[j].polarity, "anatomy": cand_asserts[j].anatomy,
         "laterality": cand_asserts[j].laterality, "temporal": cand_asserts[j].temporal, "sentence": cand_asserts[j].sentence}
        for j in range(n_c) if j not in matched_c
    ]
    return {
        "conflicts": conflicts[:6],
        "unmatched_ref_positive": [u for u in unmatched_ref if u["polarity"] != "absent"][:5],
        "unmatched_cand_positive": [u for u in unmatched_cand if u["polarity"] != "absent"][:5],
    }


def build_entity_only_context(subg_full: dict) -> str:
    """Strips 5-dim attribute conflict edges, keeping ONLY unmatched ref/cand concepts from Hungarian match."""
    stripped = {
        "conflicts": [],
        "unmatched_ref_positive": subg_full.get("unmatched_ref_positive", []),
        "unmatched_cand_positive": subg_full.get("unmatched_cand_positive", []),
    }
    return compact_subgraph_text(stripped)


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


def intrinsic_kg_audit(rg: RadGraph, rows: list[dict], gt: np.ndarray, name: str) -> tuple[dict, list[dict], list[str], list[str], list[str]]:
    """Computes intrinsic KG extraction stats & direct KG-conflict -> GT clinical error correlation (ZERO LLM)."""
    n_ref_a, n_cand_a, n_anat_linked = [], [], []
    n_unm_ref, n_unm_cand, n_pol, n_loc, n_sev, n_tmp, n_tot_sig = [], [], [], [], [], [], []
    subgs_full, ctx_full, ctx_greedy, ctx_entonly = [], [], [], []

    for r in rows:
        ref, cand = r["reference_report"], r["candidate_report"]
        rg_out = rg([ref, cand])
        ra = extract_merged_assertions(rg_out["0"], ref)
        ca = extract_merged_assertions(rg_out["1"], cand)
        _, _, subg = align_and_extract_features(ra, ca)
        subg_gr = align_greedy_ablation(ra, ca)

        subgs_full.append(subg)
        ctx_full.append(compact_subgraph_text(subg))
        ctx_greedy.append(compact_subgraph_text(subg_gr))
        ctx_entonly.append(build_entity_only_context(subg))

        n_ref_a.append(len(ra))
        n_cand_a.append(len(ca))
        tot_a = len(ra) + len(ca)
        anat_a = sum(1 for a in ra + ca if a.anatomy != "unspecified")
        n_anat_linked.append(anat_a / max(1, tot_a))

        ur = len(subg.get("unmatched_ref_positive", []))
        uc = len(subg.get("unmatched_cand_positive", []))
        confs = subg.get("conflicts", [])
        pol = sum(1 for x in confs if x.get("flags", {}).get("pol", 0) or x.get("flags", {}).get("unc", 0))
        loc = sum(1 for x in confs if x.get("flags", {}).get("lat", 0) or x.get("flags", {}).get("anat", 0))
        sev = sum(1 for x in confs if x.get("flags", {}).get("sev", 0))
        tmp = sum(1 for x in confs if x.get("flags", {}).get("temp", 0))
        n_unm_ref.append(ur)
        n_unm_cand.append(uc)
        n_pol.append(pol)
        n_loc.append(loc)
        n_sev.append(sev)
        n_tmp.append(tmp)
        n_tot_sig.append(ur + uc + len(confs))

    def link_stat(sig_arr, gt_col):
        s = np.asarray(sig_arr, dtype=np.float64)
        g = np.asarray(gt_col, dtype=np.float64)
        yb = (g > 0).astype(int)
        rho = float(spearmanr(s, g).statistic) if (np.std(s) > 1e-9 and np.std(g) > 1e-9) else 0.0
        auc = float(roc_auc_score(yb, s)) if (0 < yb.sum() < len(yb)) else None
        ap = float(average_precision_score(yb, s)) if (0 < yb.sum() < len(yb)) else None
        prev = float(yb.mean())
        return {
            "prevalence": round(prev, 4),
            "spearman_rho": round(rho, 4),
            "auroc": round(auc, 4) if auc is not None else None,
            "ap": round(ap, 4) if ap is not None else None,
        }

    audit = {
        "split": name,
        "n": len(rows),
        "extraction_stats": {
            "mean_ref_assertions": round(float(np.mean(n_ref_a)), 2),
            "mean_cand_assertions": round(float(np.mean(n_cand_a)), 2),
            "mean_anatomy_linked_rate": round(float(np.mean(n_anat_linked)), 4),
            "mean_unmatched_ref": round(float(np.mean(n_unm_ref)), 2),
            "mean_unmatched_cand": round(float(np.mean(n_unm_cand)), 2),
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
    return audit, subgs_full, ctx_full, ctx_greedy, ctx_entonly


def main():
    t0 = time.time()
    print("=== Stage 6 Part 2: KG Deep Mechanism Ablation + Unfiltered Single-Teacher Control ===", flush=True)

    # Load common splits
    train_20k = load_jsonl(DATA_A / "train_20k.jsonl")
    dev_1200 = load_jsonl(DATA_A / "dev_1200.jsonl")
    cal_prob_600 = load_jsonl(DATA_A / "cal_prob_600.jsonl")
    cal_risk_600 = load_jsonl(DATA_A / "cal_risk_600.jsonl")
    locked_1200 = load_jsonl(DATA_A / "locked_test_1200.jsonl")
    dev500_rows, _, _ = load_dev_500_all()
    rad_rows, _, _ = load_rad_100()
    m300_rows = json.loads((MIMIC_CACHE / "mimic_ext_300_prepped.json").read_text(encoding="utf-8"))
    for r in dev500_rows + rad_rows:
        if "reference_report" not in r:
            r["reference_report"] = r.get("ref_report", r.get("gt_report", r.get("reference", "")))
        if "candidate_report" not in r:
            r["candidate_report"] = r.get("cand_report", r.get("pred_report", r.get("candidate", "")))

    gt_rad = np.array([r["gt_err6"] for r in rad_rows], dtype=np.float64)
    gt_rad_sig = np.array([r["gt_err6_sig"] for r in rad_rows], dtype=np.float64)
    gt_locked = np.array([r["gt_counts"] for r in locked_1200], dtype=np.float64)
    p_a0 = dict(np.load(OUT_RES / "preds_A0_OrigCREPE.npz"))

    out = {
        "part2A_intrinsic_kg_audit": {},
        "part2A_kg_2x2_and_mechanism_radevalx100": {},
        "part2B_unfiltered_single_teacher_kd": {},
    }

    # ==================== PART 2A: INTRINSIC KG AUDIT + 2x2 FACTORIAL + MECHANISM ABLATION ====================
    print("\n=== Part 2A: Intrinsic KG Audit (RadEvalX 100 & locked_test_1200) + 2x2 & Mechanism Ablation ===", flush=True)
    rg = RadGraph(model_type="radgraph")
    aud_rad, _, ctx_rad_full, ctx_rad_greedy, ctx_rad_ent = intrinsic_kg_audit(rg, rad_rows, gt_rad, "radevalx_100")
    aud_lck, _, _, _, _ = intrinsic_kg_audit(rg, locked_1200, gt_locked, "locked_test_1200")
    out["part2A_intrinsic_kg_audit"] = {"radevalx_100": aud_rad, "locked_test_1200": aud_lck}
    print(f"  [Intrinsic KG RadEvalX] {aud_rad['intrinsic_error_linkage_zero_llm']}", flush=True)
    print(f"  [Intrinsic KG locked_1200] {aud_lck['intrinsic_error_linkage_zero_llm']}", flush=True)

    del rg
    gc.collect()
    torch.cuda.empty_cache()

    mk = "medgemma2_e4b"
    cmd = [
        BIN, "--model", MODELS[mk]["gguf"],
        "--input", "-", "--output", "-",
        "--mode", "inject", "--fa", "off", "--ctx", "4096", "--max-digit", "5", "--prefix-cache",
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
    assert proc.stdin is not None and proc.stdout is not None

    try:
        # Warmup 3
        _ = run_full6_arm(proc, mk, rad_rows[:3], None, None, "warm")

        a0_rad = p_a0["radevalx_100__cnt_mean"]
        arm_specs = [
            ("F00_G0_NoPrior", None, None),
            ("F10_G3_NoPrior", ctx_rad_full, None),
            ("F01_G0_WithA0Prior", None, a0_rad),
            ("F11_G3_WithA0Prior", ctx_rad_full, a0_rad),
            ("M1_G3a_GreedyMatch_NoPrior", ctx_rad_greedy, None),
            ("M2_G3b_EntityOnlyNoAttr_NoPrior", ctx_rad_ent, None),
        ]
        arm_losses = {}
        arm_results = {}
        for aname, ctx_list, prior_arr in arm_specs:
            recs = run_full6_arm(proc, mk, rad_rows, ctx_list, prior_arr, aname)
            p_cnt, p_rnk, p_prob, p_q833 = decode_full6_anchored(recs, a0_rad, mk, lam=0.8)
            loss_arr = np.mean(np.abs(p_cnt - gt_rad), axis=1)
            arm_losses[aname] = loss_arr
            arm_results[aname] = summarize_predictions(gt_rad, p_cnt, p_rnk, p_prob, p_q833, gt_rad_sig)
            print(f"  [RadEvalX 100 | {aname}] MAE={arm_results[aname]['mae']:.5f} MacroAP={arm_results[aname]['macro_ap']:.4f} Brier={arm_results[aname]['brier']:.5f}", flush=True)

        # Paired bootstraps for 2x2 factorial + mechanism ablations
        comps = {
            "G0_vs_G3_NoPrior": ("F00_G0_NoPrior", "F10_G3_NoPrior"),
            "G0_vs_G3_WithA0Prior": ("F01_G0_WithA0Prior", "F11_G3_WithA0Prior"),
            "NoPrior_vs_WithA0Prior_under_G0": ("F00_G0_NoPrior", "F01_G0_WithA0Prior"),
            "NoPrior_vs_WithA0Prior_under_G3": ("F10_G3_NoPrior", "F11_G3_WithA0Prior"),
            "Greedy_vs_Hungarian_G3": ("M1_G3a_GreedyMatch_NoPrior", "F10_G3_NoPrior"),
            "EntityOnlyNoAttr_vs_Full7Attr_G3": ("M2_G3b_EntityOnlyNoAttr_NoPrior", "F10_G3_NoPrior"),
            "G0_vs_EntityOnlyNoAttr": ("F00_G0_NoPrior", "M2_G3b_EntityOnlyNoAttr_NoPrior"),
            "G0_vs_GreedyMatch": ("F00_G0_NoPrior", "M1_G3a_GreedyMatch_NoPrior"),
        }
        boot_kg = {}
        for cname, (a, b) in comps.items():
            boot_kg[cname] = paired_boot_diff(arm_losses[a], arm_losses[b], n_boot=10000, seed=42)
            print(f"    [KG Boot {cname}] diff={boot_kg[cname]['diff']:+.5f} CI={boot_kg[cname]['ci95']} p={boot_kg[cname]['p_boot']:.5f}", flush=True)

        # 2x2 interaction: (G0_NoP - G3_NoP) - (G0_WithP - G3_WithP)
        inter_arr = (arm_losses["F00_G0_NoPrior"] - arm_losses["F10_G3_NoPrior"]) - (
            arm_losses["F01_G0_WithA0Prior"] - arm_losses["F11_G3_WithA0Prior"]
        )
        boot_kg["interaction_Graph_x_Prior"] = paired_boot_diff(
            arm_losses["F00_G0_NoPrior"] - arm_losses["F10_G3_NoPrior"],
            arm_losses["F01_G0_WithA0Prior"] - arm_losses["F11_G3_WithA0Prior"],
            n_boot=10000,
            seed=42,
        )
        out["part2A_kg_2x2_and_mechanism_radevalx100"] = {
            "arms": arm_results,
            "paired_bootstrap": boot_kg,
        }

        # Also compare Full-1,200 locked_test G0 (cached) vs G3 (Stage 6 Part 1 unified cache)!
        g0_lck_p = TEACHER_CACHE / f"{mk}_locked1200_Full6_hot.jsonl"
        g3_lck_p = OUT_AUDIT / "unified_g3_cache" / f"{mk}_locked_test_1200_G3_Full6.jsonl"
        if g0_lck_p.exists() and g3_lck_p.exists():
            rec_g0 = load_jsonl(g0_lck_p)
            rec_g3 = load_jsonl(g3_lck_p)
            a0_lck = p_a0["locked_test_1200__cnt_mean"]
            c_g0, _, _, _ = decode_full6_anchored(rec_g0, a0_lck, mk, lam=0.8)
            c_g3, _, _, _ = decode_full6_anchored(rec_g3, a0_lck, mk, lam=0.8)
            l_g0 = np.mean(np.abs(c_g0 - gt_locked), axis=1)
            l_g3 = np.mean(np.abs(c_g3 - gt_locked), axis=1)
            b_lck_g0_g3 = paired_boot_diff(l_g0, l_g3, n_boot=10000, seed=42)
            out["part2A_locked1200_full_g0_vs_g3"] = {
                "g0_mae": round(float(l_g0.mean()), 5),
                "g3_mae": round(float(l_g3.mean()), 5),
                "boot_g0_minus_g3": b_lck_g0_g3,
            }
            print(
                f"  [locked_test_1200 FULL G0 vs G3] G0={l_g0.mean():.5f} -> G3={l_g3.mean():.5f} "
                f"diff={b_lck_g0_g3['diff']:+.5f} CI={b_lck_g0_g3['ci95']} p={b_lck_g0_g3['p_boot']:.5f}",
                flush=True,
            )
    finally:
        if proc.stdin:
            proc.stdin.close()
        proc.wait(timeout=15)

    gc.collect()
    torch.cuda.empty_cache()

    # ==================== PART 2B: UNCONFOUNDED SINGLE-TEACHER UNFILTERED CONTROL ====================
    print("\n=== Part 2B: Training Unfiltered Single-Teacher Control (`KD_Single_G4_Unfiltered_21.5k`) ===", flush=True)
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

    # STRICT UNFILTERED SINGLE-TEACHER CONTROL: w_g4=1.0 on ALL 5,500 cached pairs, w_mg2=0.0, ZERO error filtering!
    w_g4_unf = np.repeat(valid_kd.astype(np.float32)[:, None], 6, axis=1)
    w_mg2_zero = np.zeros((n_tot, 6), dtype=np.float32)

    tok = AutoTokenizer.from_pretrained("gihuncho/crepe-biomedbert", local_files_only=True)
    orig_crepe = BertForCategoryErrorRegression.from_pretrained("gihuncho/crepe-biomedbert", local_files_only=True).to(DEVICE).eval()
    orig_preds = infer_orig_crepe(orig_crepe, tok, all_train, batch_size=64, max_len=384)["cnt_mean"].astype(np.float32)
    del orig_crepe
    gc.collect()
    torch.cuda.empty_cache()

    ds_unf = HybridKDDataset(all_train, orig_preds, lg_g4, lg_mg2, w_g4_unf, w_mg2_zero)
    dev1200_gt = np.array([r["gt_counts"] for r in dev_1200], dtype=np.float64)

    tag = "KD_Single_G4_Unfiltered_21.5k"
    model, hist, elap = train_kd_model(
        tag, ds_unf, dev_1200, dev1200_gt, tok, kd_mode="single_g4", gamma_kd=0.30, T_d=1.8, epochs=3, seed=42
    )

    outs = {
        "dev_1200": infer_dist_crepe(model, tok, dev_1200, batch_size=32),
        "cal_prob_600": infer_dist_crepe(model, tok, cal_prob_600, batch_size=32),
        "cal_risk_600": infer_dist_crepe(model, tok, cal_risk_600, batch_size=32),
        "locked_test_1200": infer_dist_crepe(model, tok, locked_1200, batch_size=32),
        "radevalx_100": infer_dist_crepe(model, tok, rad_rows, batch_size=32),
        "mimic_300": infer_dist_crepe(model, tok, m300_rows, batch_size=32),
        "dev_500": infer_dist_crepe(model, tok, dev500_rows, batch_size=32),
    }

    pack_unf = {}
    for sp_k, sp_o in outs.items():
        for ak in ("cnt_med", "cnt_mean", "cnt_q833", "prob_exist", "risk_pred", "probs", "entropy"):
            if ak in sp_o and isinstance(sp_o[ak], np.ndarray):
                pack_unf[f"{sp_k}__{ak}"] = sp_o[ak].astype(np.float32)
    np.savez_compressed(OUT_RES / f"preds_{tag}.npz", **pack_unf)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    # Compare full 5-rung unconfounded KD ladder across ALL splits!
    p_hyb = dict(np.load(OUT_RES / "preds_Sup_Hybrid_21.5k.npz"))
    p_kd1_flt = dict(np.load(OUT_RES / "preds_KD_Single_G4_21.5k.npz"))
    p_kd2_eq = dict(np.load(OUT_RES / "preds_KD_Dual_Equal_21.5k.npz"))
    p_kd2_rel = dict(np.load(OUT_RES / "preds_KD_Dual_Rel_21.5k.npz"))

    eval_splits = {
        "dev_1200": (dev1200_gt, None),
        "locked_test_1200": (gt_locked, None),
        "mimic_300": (np.array([r["gt_err6"] for r in m300_rows], dtype=np.float64), None),
        "radevalx_100": (gt_rad, gt_rad_sig),
        "dev_500": (np.array([r["gt_err6"] for r in dev500_rows], dtype=np.float64), None),
    }

    ladder_models = {
        "Sup_Hybrid_21.5k": p_hyb,
        "KD_Single_G4_Unfiltered_21.5k": pack_unf,
        "KD_Single_G4_Filtered_21.5k": p_kd1_flt,
        "KD_Dual_Equal_21.5k": p_kd2_eq,
        "KD_Dual_Rel_21.5k": p_kd2_rel,
    }
    exact_table = {}
    for mname, pk in ladder_models.items():
        exact_table[mname] = {"med": {}, "mean": {}}
        for sp, (gt_s, gt_sig_s) in eval_splits.items():
            for est in ("med", "mean"):
                exact_table[mname][est][sp] = summarize_predictions(
                    gt_s, pk[f"{sp}__cnt_{est}"], pk[f"{sp}__cnt_mean"], pk[f"{sp}__prob_exist"], pk[f"{sp}__cnt_q833"], gt_sig_s
                )

    boot_kd = {}
    for sp in ("locked_test_1200", "mimic_300", "radevalx_100", "dev_500"):
        gt_s, _ = eval_splits[sp]
        boot_kd[sp] = {}
        for est in ("mean", "med"):
            l_hyb = np.mean(np.abs(p_hyb[f"{sp}__cnt_{est}"] - gt_s), axis=1)
            l_unf = np.mean(np.abs(pack_unf[f"{sp}__cnt_{est}"] - gt_s), axis=1)
            l_flt = np.mean(np.abs(p_kd1_flt[f"{sp}__cnt_{est}"] - gt_s), axis=1)
            l_eq = np.mean(np.abs(p_kd2_eq[f"{sp}__cnt_{est}"] - gt_s), axis=1)
            l_rel = np.mean(np.abs(p_kd2_rel[f"{sp}__cnt_{est}"] - gt_s), axis=1)
            boot_kd[sp][f"{est}__Hybrid_minus_SingleUnf"] = paired_boot_diff(l_hyb, l_unf, n_boot=10000, seed=42)
            boot_kd[sp][f"{est}__SingleUnf_minus_SingleFlt"] = paired_boot_diff(l_unf, l_flt, n_boot=10000, seed=42)
            boot_kd[sp][f"{est}__SingleUnf_minus_DualEqual"] = paired_boot_diff(l_unf, l_eq, n_boot=10000, seed=42)
            boot_kd[sp][f"{est}__DualEqual_minus_DualRel"] = paired_boot_diff(l_eq, l_rel, n_boot=10000, seed=42)
        yb = (gt_s > 0).astype(np.float64)
        b_unf = np.mean((np.clip(pack_unf[f"{sp}__prob_exist"], 1e-6, 1 - 1e-6) - yb) ** 2, axis=1)
        b_flt = np.mean((np.clip(p_kd1_flt[f"{sp}__prob_exist"], 1e-6, 1 - 1e-6) - yb) ** 2, axis=1)
        b_eq = np.mean((np.clip(p_kd2_eq[f"{sp}__prob_exist"], 1e-6, 1 - 1e-6) - yb) ** 2, axis=1)
        b_rel = np.mean((np.clip(p_kd2_rel[f"{sp}__prob_exist"], 1e-6, 1 - 1e-6) - yb) ** 2, axis=1)
        boot_kd[sp]["brier__SingleUnf_minus_SingleFlt"] = paired_boot_diff(b_unf, b_flt, n_boot=10000, seed=42)
        boot_kd[sp]["brier__SingleUnf_minus_DualEqual"] = paired_boot_diff(b_unf, b_eq, n_boot=10000, seed=42)
        boot_kd[sp]["brier__DualEqual_minus_DualRel"] = paired_boot_diff(b_eq, b_rel, n_boot=10000, seed=42)

    out["part2B_unfiltered_single_teacher_kd"] = {
        "train_sec": round(elap, 1),
        "history": hist,
        "exact_5rung_ladder_metrics": exact_table,
        "paired_bootstrap": boot_kd,
    }
    out["elapsed_sec"] = round(time.time() - t0, 1)

    out_p = OUT_AUDIT / "stage6_part2_kg_and_unfiltered_kd.json"
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== Stage 6 Part 2 COMPLETE ({out['elapsed_sec']}s) -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
