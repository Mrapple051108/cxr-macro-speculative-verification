#!/usr/bin/env python3
"""
Stage 5 Part 1:
  (A) Unified Stage 4 Quality, Direct Paired Bootstrap Significance, Strong Baselines
      (Standalone Draft, Same-Budget Random Monte Carlo, Simple Uncertainty Gate vs CRC),
      AND Exact-Operating-Point Single-GPU V100 Live E2E Benchmark (bs=1) on FULL queues:
        - locked_test_1200 (ALL 1,200 reports -> exact 96.17% acceptance, 46 escalated!)
        - mimic_300        (ALL 300 reports   -> exact 98.33% acceptance, 5 escalated!)
        - radevalx_100     (ALL 100 reports   -> exact 80.00% acceptance, 20 escalated!)
      Includes Standalone Draft TRUE isolated live timing + VRAM before loading RadGraph/libllama!
  (B) Final Stage 4 Fixed-Escalation 4-Arm Knowledge Graph Ablation (same MedGemma2:E4B Full6
      native engine, fixed A0_OrigCREPE anchor lam=0.8, identical post-processing):
        - G0_NoGraph           : Reference + Candidate only (zero conflict hint)
        - G1_LexiconRules      : Cheap CPU medical lexicon + negation/laterality/severity regex diff
        - G2_TextDiff          : Cheap CPU sentence-level token/difflib diff
        - G3_RadGraphHungarian : Full RadGraph + 7-attr assertion merging + Hungarian alignment
      Evaluated on BOTH exact escalated sets (locked_test 46, RadEvalX 20) AND full RadEvalX 100 + MIMIC-300!

Output: results/v2_final_audit/stage5_part1_unified_and_kg.json
"""
from __future__ import annotations

import difflib
import gc
import json
import os
import re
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
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer

sys.path.insert(0, str(PROJ / "repos" / "crepe"))
sys.path.insert(0, str(PROJ / "src"))
sys.path.insert(0, str(PROJ / "scripts"))

from crepe.models import BertForCategoryErrorRegression
from exp_e1_e2_e3_dev60_pilot import SHORT_DESC, SHORT_KEYS, compact_subgraph_text
from graph_engine import (
    CONCEPT_SYNONYMS,
    LAT_PAT,
    SEV_PAT,
    TEMP_PAT,
    align_and_extract_features,
    extract_merged_assertions,
    split_sentences,
)
from radgraph import RadGraph
from run_unified_3models_suite import MODELS, SYS_E3A, load_rad_100, wrap_prompt
from stage1_routeA_distributional_crepe import DistributionalCREPE, load_jsonl
from stage2c_cascade_and_concurrency import (
    crc_positive_excess_loss_threshold,
    extract_deferral_features,
    query_vram_mib,
)
from stage4_final_f1_f10_audit import decode_full6_anchored, paired_boot_diff, summarize_predictions

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BIN = "/home/mrapple/KG_FinalProject/cpp/unified_eval"
DATA_A = PROJ / "data" / "v2_large_scale" / "routeA"
MIMIC_CACHE = PROJ / "data" / "cache" / "mimic_ext"
TEACHER_CACHE = PROJ / "data" / "cache" / "v2_routeA_teachers"
ROUTE_A_RES = PROJ / "results" / "v2_routeA"
CKPT_DIR = PROJ / "models" / "checkpoints" / "v2_routeA"
OUT_DIR = PROJ / "results" / "v2_final_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ==================== CHEAP COMPETING CONTEXT BASELINES (G1 & G2) ====================
LEX_TERMS = sorted(
    set(
        list(CONCEPT_SYNONYMS.keys())
        + list(CONCEPT_SYNONYMS.values())
        + [
            "pneumothorax", "atelectasis", "consolidation", "opacity", "edema",
            "cardiomegaly", "pleural effusion", "effusion", "nodule", "mass",
            "fracture", "pneumonia", "emphysema", "congestion", "calcification",
            "hyperinflation", "catheter", "tube", "pacemaker", "sternotomy",
        ]
    ),
    key=len,
    reverse=True,
)
NEG_RULE = re.compile(
    r"\b(no|without|absent|free of|negative for|rules? out|normal|unremarkable|clear|within normal limits)\b",
    re.I,
)


def build_g1_lexicon_context(ref: str, cand: str) -> str:
    """Cheap CPU medical lexicon + negation/laterality/severity/temporal diff (ZERO RadGraph!)."""
    def scan(txt: str) -> dict[str, tuple[str, str, str, str]]:
        found: dict[str, tuple[str, str, str, str]] = {}
        for s in split_sentences(txt):
            sl = s.lower()
            for term in LEX_TERMS:
                if re.search(r"\b" + re.escape(term) + r"\b", sl):
                    canon = CONCEPT_SYNONYMS.get(term, term)
                    pol = "absent" if NEG_RULE.search(sl) else "present"
                    lat = next((k for k, pat in LAT_PAT.items() if pat.search(sl)), "none")
                    sev = next((k for k, pat in SEV_PAT.items() if pat.search(sl)), "none")
                    tmp = next((k for k, pat in TEMP_PAT.items() if pat.search(sl)), "current")
                    # Prefer present over absent if concept appears twice
                    if canon not in found or (found[canon][0] == "absent" and pol == "present"):
                        found[canon] = (pol, lat, sev, tmp)
        return found

    r_map, c_map = scan(ref), scan(cand)
    lines = []
    for k in sorted(set(r_map) | set(c_map)):
        rv, cv = r_map.get(k), c_map.get(k)
        if rv is None and cv is not None and cv[0] == "present":
            lines.append(f"CAND_ONLY({k}, lat={cv[1]}, sev={cv[2]})")
        elif cv is None and rv is not None and rv[0] == "present":
            lines.append(f"REF_ONLY({k}, lat={rv[1]}, sev={rv[2]})")
        elif rv is not None and cv is not None:
            diffs = []
            if rv[0] != cv[0]:
                diffs.append(f"pol:{rv[0]}->{cv[0]}")
            if rv[1] != cv[1] and (rv[1] != "none" or cv[1] != "none"):
                diffs.append(f"lat:{rv[1]}->{cv[1]}")
            if rv[2] != cv[2] and (rv[2] != "none" or cv[2] != "none"):
                diffs.append(f"sev:{rv[2]}->{cv[2]}")
            if rv[3] != cv[3]:
                diffs.append(f"temp:{rv[3]}->{cv[3]}")
            if diffs:
                lines.append(f"DIFF({k}: {', '.join(diffs)})")
    return "; ".join(lines[:10]) if lines else "None"


def build_g2_text_diff_context(ref: str, cand: str) -> str:
    """Cheap CPU sentence-level difflib/token diff highlighting added/removed/changed sentences."""
    rs = [re.sub(r"\s+", " ", s.strip()) for s in split_sentences(ref) if s.strip()]
    cs = [re.sub(r"\s+", " ", s.strip()) for s in split_sentences(cand) if s.strip()]
    sm = difflib.SequenceMatcher(None, [x.lower() for x in rs], [x.lower() for x in cs])
    parts = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        elif tag == "delete":
            for s in rs[i1:i2]:
                parts.append(f"OMITTED_SENT: {s}")
        elif tag == "insert":
            for s in cs[j1:j2]:
                parts.append(f"ADDED_SENT: {s}")
        elif tag == "replace":
            r_seg = " ".join(rs[i1:i2])
            c_seg = " ".join(cs[j1:j2])
            parts.append(f"CHANGED: [REF] {r_seg} -> [CAND] {c_seg}")
    return " | ".join(parts[:6]) if parts else "No sentence differences"


def run_native_full6_batch(proc, mk: str, rows: list[dict], ctx_texts: list[str] | None, tag: str) -> list[dict]:
    tmpl = MODELS[mk]["template"]
    all_keys = [SHORT_KEYS[c] for c in range(6)]
    key_desc = ", ".join(f"{k}={SHORT_DESC[k]}" for k in all_keys)
    inject_prefixes = [f'{{"{k}": ' if c == 0 else f', "{k}": ' for c, k in enumerate(all_keys)]

    recs = []
    for i, r in enumerate(rows):
        ref, cand = r["reference_report"], r["candidate_report"]
        ctx = ctx_texts[i] if ctx_texts is not None else ""
        user = (
            f"Verify ONLY these categories: {key_desc}.\n\n"
            f"Full reports:\nReference:\n{ref}\n\n"
            f"Candidate:\n{cand}\n\n"
            + (f"Graph Conflicts:\n{ctx}\n\n" if ctx else "")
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
        out_rec = json.loads(proc.stdout.readline())
        out_rec["sel_idx"] = [0, 1, 2, 3, 4, 5]
        recs.append(out_rec)
    return recs


def main():
    t_all0 = time.time()
    print("=== Stage 5 Part 1: Unified Stage 4 Timing, Direct Paired Significance & 4-Arm KG Ablation ===", flush=True)

    # 1. Load datasets (exact Stage 4 splits!)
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

    p_a0 = dict(np.load(ROUTE_A_RES / "preds_A0_OrigCREPE.npz"))
    p_s20 = dict(np.load(ROUTE_A_RES / "preds_Sup_20k.npz"))
    p_kd2 = dict(np.load(ROUTE_A_RES / "preds_KD_Dual_Rel_21.5k.npz"))
    packs = {"Sup_20k": p_s20, "KD_Dual_Rel_21.5k": p_kd2}

    # Load exact Stage 4 cached MedGemma2 Full6 records & fixed A0 anchor (lam=0.8)
    mk = "medgemma2_e4b"
    t_recs = {
        "dev_1200": load_jsonl(TEACHER_CACHE / f"{mk}_dev1200_Full6_hot.jsonl"),
        "cal_prob_600": load_jsonl(TEACHER_CACHE / f"{mk}_cal_prob600_Full6_hot.jsonl"),
        "cal_risk_600": load_jsonl(TEACHER_CACHE / f"{mk}_cal_risk600_Full6_hot.jsonl"),
        "locked_test_1200": load_jsonl(TEACHER_CACHE / f"{mk}_locked1200_Full6_hot.jsonl"),
        "mimic_300": load_jsonl(MIMIC_CACHE / f"{mk}_mimic300_Full6_L3_hot.jsonl"),
        "radevalx_100": load_jsonl(MIMIC_CACHE / f"{mk}_radevalx100_Full6_L3_hot.jsonl"),
    }
    t_dec = {sp: decode_full6_anchored(recs, p_a0[f"{sp}__cnt_mean"], mk, lam=0.8) for sp, recs in t_recs.items()}

    out = {
        "partA_direct_significance_and_gates": {},
        "partA_live_stage4_exact_timing": {},
        "partB_stage4_4arm_kg_ablation": {},
    }

    # ==================== PART A.1: DIRECT PAIRED SIGNIFICANCE + COMPETING GATES ====================
    kd2_stage4_gate = None
    kd2_esc_masks = {}

    for s1_tag, pk in packs.items():
        X_fit = np.vstack([
            extract_deferral_features(pk, "dev_1200", wls["dev_1200"]),
            extract_deferral_features(pk, "cal_prob_600", wls["cal_prob_600"]),
        ])
        ls_fit = np.concatenate([
            np.mean(np.abs(pk["dev_1200__cnt_med"] - splits["dev_1200"][1]), axis=1),
            np.mean(np.abs(pk["cal_prob_600__cnt_med"] - splits["cal_prob_600"][1]), axis=1),
        ])
        lv_fit = np.concatenate([
            np.mean(np.abs(t_dec["dev_1200"][0] - splits["dev_1200"][1]), axis=1),
            np.mean(np.abs(t_dec["cal_prob_600"][0] - splits["cal_prob_600"][1]), axis=1),
        ])
        scaler = StandardScaler().fit(X_fit)
        reg = Ridge(alpha=50.0).fit(scaler.transform(X_fit), np.maximum(0.0, ls_fit - lv_fit))

        sc_cr = reg.predict(scaler.transform(extract_deferral_features(pk, "cal_risk_600", wls["cal_risk_600"])))
        ls_cr = np.mean(np.abs(pk["cal_risk_600__cnt_med"] - splits["cal_risk_600"][1]), axis=1)
        lv_cr = np.mean(np.abs(t_dec["cal_risk_600"][0] - splits["cal_risk_600"][1]), axis=1)
        tau_star = crc_positive_excess_loss_threshold(sc_cr, np.maximum(0.0, ls_cr - lv_cr), eps=0.015, b_max=5.0)

        if s1_tag == "KD_Dual_Rel_21.5k":
            kd2_stage4_gate = (scaler, reg, tau_star)

        res_tag = {"tau_star_B5_eps015": round(tau_star, 5), "splits": {}}
        rng_mc = np.random.default_rng(2026)

        for sp in ("locked_test_1200", "mimic_300", "radevalx_100"):
            _, gt, _ = splits[sp]
            sc_ev = reg.predict(scaler.transform(extract_deferral_features(pk, sp, wls[sp])))
            acc_crc = (sc_ev <= tau_star)
            esc_crc = ~acc_crc
            n_esc = int(esc_crc.sum())
            if s1_tag == "KD_Dual_Rel_21.5k":
                kd2_esc_masks[sp] = esc_crc

            s_cnt = pk[f"{sp}__cnt_med"]
            v_cnt = t_dec[sp][0]
            loss_d = np.mean(np.abs(s_cnt - gt), axis=1)
            loss_v = np.mean(np.abs(v_cnt - gt), axis=1)
            loss_crc = np.where(acc_crc, loss_d, loss_v)

            # 1. Direct paired bootstrap: Draft - CRC Cascade (positive = cascade better than standalone draft!)
            boot_d_vs_crc = paired_boot_diff(loss_d, loss_crc, n_boot=10000, seed=42)
            # Also conditional escalated subset bootstrap (positive = verifier better on escalated!)
            boot_esc = paired_boot_diff(loss_d[esc_crc], loss_v[esc_crc], n_boot=10000, seed=42) if n_esc >= 2 else None

            # 2. Standalone 100%-accept empirical R_+
            r_plus_all_draft = float(np.mean(np.maximum(0.0, loss_d - loss_v)))
            r_plus_crc = float(np.mean(acc_crc * np.maximum(0.0, loss_d - loss_v)))

            # 3. Same-budget Random Escalation (1,000 Monte Carlo draws, exact same n_esc!)
            mc_maes, mc_rplus = [], []
            n_tot = len(gt)
            for _ in range(1000):
                esc_idx = rng_mc.choice(n_tot, size=n_esc, replace=False) if n_esc > 0 else np.array([], dtype=int)
                acc_r = np.ones(n_tot, dtype=bool)
                acc_r[esc_idx] = False
                mc_maes.append(float(np.where(acc_r, loss_d, loss_v).mean()))
                mc_rplus.append(float(np.mean(acc_r * np.maximum(0.0, loss_d - loss_v))))

            # 4. Simple Uncertainty Gate (ZERO Ridge! Escalate exact same n_esc with highest total entropy OR highest total risk_pred!)
            ent_score = pk[f"{sp}__entropy"].sum(axis=1)
            rsk_score = pk[f"{sp}__risk_pred"].sum(axis=1)
            simple_gates = {}
            for gname, gscore in [("simple_entropy_topk", ent_score), ("simple_riskhead_topk", rsk_score)]:
                acc_g = np.ones(n_tot, dtype=bool)
                if n_esc > 0:
                    top_idx = np.argsort(-gscore)[:n_esc]
                    acc_g[top_idx] = False
                loss_g = np.where(acc_g, loss_d, loss_v)
                esc_g = ~acc_g
                g_rev = float((loss_d[esc_g] - loss_v[esc_g]).mean()) if n_esc > 0 else 0.0
                simple_gates[gname] = {
                    "n_esc": n_esc,
                    "mae": round(float(loss_g.mean()), 5),
                    "R_plus": round(float(np.mean(acc_g * np.maximum(0.0, loss_d - loss_v))), 5),
                    "G_review": round(g_rev, 5),
                    "n_improved": int(((loss_d[esc_g] - loss_v[esc_g]) > 1e-6).sum()) if n_esc > 0 else 0,
                    "n_degraded": int(((loss_d[esc_g] - loss_v[esc_g]) < -1e-6).sum()) if n_esc > 0 else 0,
                    "boot_simple_minus_crc": paired_boot_diff(loss_g, loss_crc, n_boot=10000, seed=42),
                }

            res_tag["splits"][sp] = {
                "n": n_tot,
                "accept_rate": round(float(acc_crc.mean()), 4),
                "n_esc": n_esc,
                "standalone_draft_mae": round(float(loss_d.mean()), 5),
                "standalone_draft_all_accept_R_plus": round(r_plus_all_draft, 5),
                "crc_cascade_mae": round(float(loss_crc.mean()), 5),
                "crc_cascade_R_plus": round(r_plus_crc, 5),
                "full6_mae": round(float(loss_v.mean()), 5),
                "boot_draft_minus_crc": boot_d_vs_crc,
                "boot_escalated_subset_gain": boot_esc,
                "random_same_budget_mc1000": {
                    "mae_mean": round(float(np.mean(mc_maes)), 5),
                    "mae_sd": round(float(np.std(mc_maes)), 5),
                    "R_plus_mean": round(float(np.mean(mc_rplus)), 5),
                    "crc_beats_mc_pct": round(100.0 * float(np.mean(np.array(mc_maes) > float(loss_crc.mean()))), 2),
                },
                "simple_uncertainty_gates": simple_gates,
            }
            print(
                f"  [Direct Sig | {s1_tag} | {sp}] Draft={loss_d.mean():.5f} (R+={r_plus_all_draft:.5f}) -> CRC={loss_crc.mean():.5f} (R+={r_plus_crc:.5f}, acc={acc_crc.mean()*100:.2f}%, n_esc={n_esc}) | "
                f"diff={boot_d_vs_crc['diff']:+.5f} CI={boot_d_vs_crc['ci95']} p={boot_d_vs_crc['p_boot']:.5f} | "
                f"RandMC={np.mean(mc_maes):.5f} | EntTopK={simple_gates['simple_entropy_topk']['mae']:.5f} | RiskTopK={simple_gates['simple_riskhead_topk']['mae']:.5f}",
                flush=True,
            )
        out["partA_direct_significance_and_gates"][s1_tag] = res_tag

    # ==================== PART A.2: TRUE STANDALONE DRAFT LIVE TIMING (ISOLATED VRAM!) ====================
    print("\n=== Part A.2: Isolated Standalone Dual-KD Drafter Live Timing (bs=1, ZERO RadGraph/libllama!) ===", flush=True)
    tok = AutoTokenizer.from_pretrained("gihuncho/crepe-biomedbert", local_files_only=True)
    base = BertForCategoryErrorRegression.from_pretrained("gihuncho/crepe-biomedbert", local_files_only=True)
    s1 = DistributionalCREPE(base.bert, hidden_size=base.config.hidden_size).to(DEVICE)
    del base
    s1.load_state_dict(torch.load(CKPT_DIR / "KD_Dual_Rel_21.5k.pt", map_location=DEVICE))
    s1.eval()
    scaler_kd2, reg_kd2, tau_kd2 = kd2_stage4_gate

    @torch.no_grad()
    def run_s1_single(ref: str, cand: str):
        enc = tok([ref], [cand], padding=True, truncation=True, max_length=384, return_tensors="pt").to(DEVICE)
        with torch.amp.autocast("cuda", enabled=True):
            dl, el, rp = s1(enc["input_ids"], enc["attention_mask"], enc.get("token_type_ids"))
        probs = F.softmax(dl.float(), dim=-1).cpu().numpy()
        ex_h = torch.sigmoid(el.float()).cpu().numpy()
        rp_n = rp.float().cpu().numpy()
        bins = np.arange(6, dtype=np.float64)[None, None, :]
        cnt_mean = (probs * bins).sum(axis=-1)
        cdf = np.cumsum(probs, axis=-1)
        cnt_med = (cdf < 0.5).sum(axis=-1).astype(np.float64)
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
        rscore = float(reg_kd2.predict(scaler_kd2.transform(feat))[0])
        return cnt_med[0], rscore

    # Warmup standalone drafter
    for i in range(10):
        run_s1_single(locked_1200[i]["reference_report"], locked_1200[i]["candidate_report"])
    torch.cuda.synchronize()
    vram_standalone = query_vram_mib()

    standalone_timing = {"isolated_peak_vram_mib": vram_standalone, "splits": {}}
    for sp_name, rs in [("locked_test_1200", locked_1200), ("mimic_300", m300_rows), ("radevalx_100", rad_rows)]:
        lats = []
        t0 = time.perf_counter()
        for r in rs:
            torch.cuda.synchronize()
            ts0 = time.perf_counter()
            run_s1_single(r["reference_report"], r["candidate_report"])
            torch.cuda.synchronize()
            lats.append((time.perf_counter() - ts0) * 1000.0)
        wall = time.perf_counter() - t0
        a = np.array(lats)
        standalone_timing["splits"][sp_name] = {
            "n": len(rs),
            "wall_sec": round(wall, 3),
            "mean_ms": round(float(a.mean()), 2),
            "p50_ms": round(float(np.percentile(a, 50)), 2),
            "p95_ms": round(float(np.percentile(a, 95)), 2),
            "p99_ms": round(float(np.percentile(a, 99)), 2),
            "q_reports_per_sec": round(len(rs) / wall, 2),
        }
        print(f"  [Standalone Draft ONLY | {sp_name} n={len(rs)}] mean={a.mean():.2f}ms P95={np.percentile(a,95):.2f}ms P99={np.percentile(a,99):.2f}ms | Q={len(rs)/wall:.2f} p/s | VRAM={vram_standalone} MiB", flush=True)
    out["partA_live_stage4_exact_timing"]["standalone_draft_isolated"] = standalone_timing

    # ==================== PART A.3: EXACT STAGE 4 CO-RESIDENT LIVE TIMING ====================
    print("\n=== Part A.3: Exact Stage 4 (B_L=5.0, median, tau*=0.07031) Co-Resident Live E2E Timing ===", flush=True)
    rg = RadGraph(model_type="radgraph")
    tmpl = MODELS[mk]["template"]
    all_keys = [SHORT_KEYS[c] for c in range(6)]
    key_desc = ", ".join(f"{k}={SHORT_DESC[k]}" for k in all_keys)
    inject_prefixes = [f'{{"{k}": ' if c == 0 else f', "{k}": ' for c, k in enumerate(all_keys)]

    cmd = [
        BIN, "--model", MODELS[mk]["gguf"],
        "--input", "-", "--output", "-",
        "--mode", "inject", "--fa", "off", "--ctx", "4096", "--max-digit", "5", "--prefix-cache",
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
    assert proc.stdin is not None and proc.stdout is not None

    try:
        def run_llm_single(sid: str, ref: str, cand: str, use_rg: bool = True):
            t_rg = 0.0
            subg_txt = ""
            if use_rg:
                torch.cuda.synchronize()
                tr0 = time.perf_counter()
                rg_out = rg([ref, cand])
                torch.cuda.synchronize()
                ra = extract_merged_assertions(rg_out["0"], ref)
                ca = extract_merged_assertions(rg_out["1"], cand)
                _, _, subg = align_and_extract_features(ra, ca)
                subg_txt = compact_subgraph_text(subg)
                t_rg = (time.perf_counter() - tr0) * 1000.0
            tl0 = time.perf_counter()
            user = (
                f"Verify ONLY these categories: {key_desc}.\n\nFull reports:\nReference:\n{ref}\n\n"
                f"Candidate:\n{cand}\n\n"
                + (f"Graph Conflicts:\n{subg_txt}\n\n" if subg_txt else "")
                + f"Output verified integer counts ONLY for [{','.join(all_keys)}] and a 1-sentence audit in JSON."
            )
            sp, up = wrap_prompt(tmpl, SYS_E3A, user)
            req = {
                "sample_id": sid, "static_prefix": sp, "user_prompt": up,
                "keys": all_keys, "inject_prefixes": inject_prefixes, "skip_if_empty": False,
            }
            proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
            proc.stdin.flush()
            _ = json.loads(proc.stdout.readline())
            return t_rg, (time.perf_counter() - tl0) * 1000.0

        # Warmup 3 pairs
        for i in range(3):
            run_s1_single(m300_rows[i]["reference_report"], m300_rows[i]["candidate_report"])
            run_llm_single(f"w_{i}", m300_rows[i]["reference_report"], m300_rows[i]["candidate_report"], use_rg=True)
        vram_co = query_vram_mib()

        co_timing = {"co_resident_vram_mib": vram_co, "tau_star": round(tau_kd2, 5), "splits": {}}
        for sp_name, rs in [("locked_test_1200", locked_1200), ("mimic_300", m300_rows), ("radevalx_100", rad_rows)]:
            lats_cas, s1_ts, rg_ts, llm_ts = [], [], [], []
            n_acc = 0
            t_w0 = time.perf_counter()
            for i, r in enumerate(rs):
                ref, cand = r["reference_report"], r["candidate_report"]
                torch.cuda.synchronize()
                ts0 = time.perf_counter()
                _, rscore = run_s1_single(ref, cand)
                torch.cuda.synchronize()
                ts1 = (time.perf_counter() - ts0) * 1000.0
                if rscore <= tau_kd2:
                    n_acc += 1
                    lats_cas.append(ts1)
                    s1_ts.append(ts1); rg_ts.append(0.0); llm_ts.append(0.0)
                else:
                    trg, tllm = run_llm_single(f"s4_{sp_name}_{i}", ref, cand, use_rg=True)
                    lats_cas.append((time.perf_counter() - ts0) * 1000.0)
                    s1_ts.append(ts1); rg_ts.append(trg); llm_ts.append(tllm)
            wall_cas = time.perf_counter() - t_w0
            vram_pk = max(vram_co, query_vram_mib())

            # Always-Verify Full6 on first 100 items of exact same queue
            sub_n = min(100, len(rs))
            lats_full = []
            t_wf0 = time.perf_counter()
            for i in range(sub_n):
                ref, cand = rs[i]["reference_report"], rs[i]["candidate_report"]
                torch.cuda.synchronize()
                tf0 = time.perf_counter()
                run_s1_single(ref, cand)
                run_llm_single(f"full_{sp_name}_{i}", ref, cand, use_rg=True)
                lats_full.append((time.perf_counter() - tf0) * 1000.0)
            wall_full = time.perf_counter() - t_wf0

            a_cas = np.array(lats_cas)
            a_full = np.array(lats_full)
            q_cas = len(rs) / wall_cas
            q_llm = (len(rs) - n_acc) / wall_cas
            q_full = sub_n / wall_full
            co_timing["splits"][sp_name] = {
                "n": len(rs),
                "n_escalated_live": len(rs) - n_acc,
                "accept_rate_live": round(n_acc / len(rs), 4),
                "wall_sec": round(wall_cas, 3),
                "cascade_e2e_ms": {
                    "mean": round(float(a_cas.mean()), 2),
                    "p50": round(float(np.percentile(a_cas, 50)), 2),
                    "p95": round(float(np.percentile(a_cas, 95)), 2),
                    "p99": round(float(np.percentile(a_cas, 99)), 2),
                },
                "stage_means_ms": {
                    "s1": round(float(np.mean(s1_ts)), 2),
                    "lazy_rg": round(float(np.mean(rg_ts)), 2),
                    "lazy_llm": round(float(np.mean(llm_ts)), 2),
                },
                "cascade_q_reports_per_sec": round(q_cas, 2),
                "cascade_q_llm_per_sec": round(q_llm, 2),
                "always_full6_e2e_mean_ms": round(float(a_full.mean()), 2),
                "always_full6_q_reports_per_sec": round(q_full, 2),
                "speedup_vs_always_full6": round(q_cas / max(1e-6, q_full), 2),
                "vram_observed_mib": vram_pk,
            }
            print(
                f"  [Exact Stage 4 Live | {sp_name} n={len(rs)}] acc={n_acc/len(rs)*100:.2f}% (esc={len(rs)-n_acc}) | "
                f"mean={a_cas.mean():.2f}ms P50={np.percentile(a_cas,50):.2f} P95={np.percentile(a_cas,95):.2f} P99={np.percentile(a_cas,99):.2f} | "
                f"Q={q_cas:.2f} p/s (Q_LLM={q_llm:.2f}) vs AlwaysFull6={a_full.mean():.2f}ms ({q_full:.2f} p/s) -> {q_cas/q_full:.2f}x | VRAM={vram_pk} MiB",
                flush=True,
            )
        out["partA_live_stage4_exact_timing"]["stage4_exact_cascade"] = co_timing

        # ==================== PART B: FINAL STAGE 4 4-ARM KNOWLEDGE GRAPH ABLATION ====================
        print("\n=== Part B: Final Stage 4 Fixed-Escalation & Full-Set 4-Arm Knowledge Graph Ablation ===", flush=True)
        # Evaluate on:
        #   1) locked_test_1200 EXACT escalated subset (n=46) -> also compute FULL 1,200 cascade MAE!
        #   2) radevalx_100 EXACT escalated subset (n=20) + FULL radevalx_100 (n=100)
        #   3) mimic_300 FULL set (n=300, high statistical power on long reports!)
        kg_targets = [
            ("locked_test_1200_esc46", locked_1200, np.where(kd2_esc_masks["locked_test_1200"])[0], "locked_test_1200"),
            ("radevalx_100_full_and_esc20", rad_rows, np.arange(len(rad_rows)), "radevalx_100"),
            ("mimic_300_full", m300_rows, np.arange(len(m300_rows)), "mimic_300"),
        ]

        for tgt_name, full_rows, idxs, sp_key in kg_targets:
            sub_rows = [full_rows[i] for i in idxs]
            _, full_gt, full_gt_sig = splits[sp_key]
            sub_gt = full_gt[idxs]
            sub_a0 = p_a0[f"{sp_key}__cnt_mean"][idxs]
            full_s1_cnt = p_kd2[f"{sp_key}__cnt_med"]
            sub_s1_loss = np.mean(np.abs(full_s1_cnt[idxs] - sub_gt), axis=1)
            full_s1_loss = np.mean(np.abs(full_s1_cnt - full_gt), axis=1)

            # Build & time all 4 context arms
            t_g1_0 = time.perf_counter()
            ctx_g1 = [build_g1_lexicon_context(r["reference_report"], r["candidate_report"]) for r in sub_rows]
            ms_g1 = (time.perf_counter() - t_g1_0) * 1000.0 / max(1, len(sub_rows))

            t_g2_0 = time.perf_counter()
            ctx_g2 = [build_g2_text_diff_context(r["reference_report"], r["candidate_report"]) for r in sub_rows]
            ms_g2 = (time.perf_counter() - t_g2_0) * 1000.0 / max(1, len(sub_rows))

            torch.cuda.synchronize()
            t_g3_0 = time.perf_counter()
            ctx_g3 = []
            for r in sub_rows:
                rg_out = rg([r["reference_report"], r["candidate_report"]])
                ra = extract_merged_assertions(rg_out["0"], r["reference_report"])
                ca = extract_merged_assertions(rg_out["1"], r["candidate_report"])
                _, _, subg = align_and_extract_features(ra, ca)
                ctx_g3.append(compact_subgraph_text(subg))
            torch.cuda.synchronize()
            ms_g3 = (time.perf_counter() - t_g3_0) * 1000.0 / max(1, len(sub_rows))

            arms = [
                ("G0_NoGraph", None, 0.0),
                ("G1_LexiconRules", ctx_g1, ms_g1),
                ("G2_TextDiff", ctx_g2, ms_g2),
                ("G3_RadGraphHungarian", ctx_g3, ms_g3),
            ]
            arm_losses = {}
            arm_res = {"n_eval": len(sub_rows), "arms": {}, "paired_boot": {}}

            for arm_name, ctx_list, ctx_ms in arms:
                tl0 = time.perf_counter()
                recs = run_native_full6_batch(proc, mk, sub_rows, ctx_list, f"{tgt_name}_{arm_name}")
                llm_ms = (time.perf_counter() - tl0) * 1000.0 / max(1, len(sub_rows))
                v_cnt, v_rnk, v_prb, v_q83 = decode_full6_anchored(recs, sub_a0, mk, lam=0.8)
                v_loss = np.mean(np.abs(v_cnt - sub_gt), axis=1)
                arm_losses[arm_name] = v_loss
                per_cat_mae = [round(float(np.mean(np.abs(v_cnt[:, c] - sub_gt[:, c]))), 4) for c in range(6)]
                gain_vs_draft = sub_s1_loss - v_loss

                entry = {
                    "context_extract_ms": round(ctx_ms, 3),
                    "llm_engine_ms": round(llm_ms, 2),
                    "total_verify_ms": round(ctx_ms + llm_ms, 2),
                    "subset_verifier_mae": round(float(v_loss.mean()), 5),
                    "subset_per_cat_mae": per_cat_mae,
                    "subset_G_review_vs_draft": round(float(gain_vs_draft.mean()), 5),
                    "subset_n_improved": int((gain_vs_draft > 1e-6).sum()),
                    "subset_n_unchanged": int((np.abs(gain_vs_draft) <= 1e-6).sum()),
                    "subset_n_degraded": int((gain_vs_draft < -1e-6).sum()),
                }

                # Compute full cascade MAE plugging this arm into the EXACT Stage 4 escalated indices!
                if sp_key in ("locked_test_1200", "radevalx_100"):
                    esc_mask = kd2_esc_masks[sp_key]
                    casc_loss = full_s1_loss.copy()
                    if sp_key == "locked_test_1200":
                        casc_loss[idxs] = v_loss
                    else:
                        # radevalx_100 evaluated on all 100 -> extract exact esc20 slice too!
                        esc20_idx = np.where(esc_mask)[0]
                        casc_loss[esc20_idx] = v_loss[esc20_idx]
                        g20 = full_s1_loss[esc20_idx] - v_loss[esc20_idx]
                        entry["esc20_verifier_mae"] = round(float(v_loss[esc20_idx].mean()), 5)
                        entry["esc20_G_review_vs_draft"] = round(float(g20.mean()), 5)
                        entry["esc20_n_improved"] = int((g20 > 1e-6).sum())
                        entry["esc20_n_degraded"] = int((g20 < -1e-6).sum())
                    entry["full_cascade_mae"] = round(float(casc_loss.mean()), 5)
                    entry["full_cascade_delta_vs_draft"] = round(float(full_s1_loss.mean() - casc_loss.mean()), 5)

                arm_res["arms"][arm_name] = entry
                print(
                    f"  [4-Arm KG | {tgt_name} | {arm_name:20s}] ver_MAE={v_loss.mean():.5f} | G_rev={gain_vs_draft.mean():+.5f} "
                    f"(+{entry['subset_n_improved']}/-{entry['subset_n_degraded']}) | ctx={ctx_ms:.2f}ms llm={llm_ms:.1f}ms"
                    + (f" | full_casc_MAE={entry['full_cascade_mae']:.5f}" if "full_cascade_mae" in entry else ""),
                    flush=True,
                )

            # Paired bootstrap comparisons (positive diff means second arm has LOWER MAE!)
            for a1, a2 in [
                ("G0_NoGraph", "G3_RadGraphHungarian"),
                ("G1_LexiconRules", "G3_RadGraphHungarian"),
                ("G2_TextDiff", "G3_RadGraphHungarian"),
                ("G0_NoGraph", "G1_LexiconRules"),
                ("G0_NoGraph", "G2_TextDiff"),
            ]:
                arm_res["paired_boot"][f"{a1}_minus_{a2}"] = paired_boot_diff(arm_losses[a1], arm_losses[a2], n_boot=10000, seed=42)
                if sp_key == "radevalx_100":
                    esc20_idx = np.where(kd2_esc_masks["radevalx_100"])[0]
                    arm_res["paired_boot"][f"esc20_{a1}_minus_{a2}"] = paired_boot_diff(arm_losses[a1][esc20_idx], arm_losses[a2][esc20_idx], n_boot=10000, seed=42)

            out["partB_stage4_4arm_kg_ablation"][tgt_name] = arm_res
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()

    out["elapsed_sec"] = round(time.time() - t_all0, 1)
    out_p = OUT_DIR / "stage5_part1_unified_and_kg.json"
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== STAGE 5 PART 1 COMPLETE in {out['elapsed_sec']}s -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
