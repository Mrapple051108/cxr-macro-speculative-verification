#!/usr/bin/env python3
"""
Stage 6 Part 1: SINGLE UNIFIED EXECUTABLE END-TO-END PROTOCOL (Forensic-Proof Closure)

Eliminates BOTH P0 findings and all calibration/timing/VRAM/sensitivity gaps in ONE script:
  1. Strict Tie-Safe Finite-Grid CRC (`crc_tie_safe_threshold`): evaluates feasibility
     atomically per unique score group and returns -inf if infeasible (100% matching §3.3).
  2. Continuous 50ms Background Peak VRAM Monitor (`PeakVRAMMonitor`) via nvidia-smi.
  3. ONE Unified Executable Verifier Pipeline across ALL 6 splits:
       Verifier = RadGraph + 7-attr Hungarian Conflict Subgraph (G3)
                + Native libllama MedGemma2:E4B Full6 (no draft-count leak)
                + Online A0_OrigCREPE Anchor (lam=0.8) + exact decode_full6_anchored.
     - Step 1: Isolated Standalone Dual-KD Drafter live bs=1 on FULL queues (1,200 / 300 / 100)
               BEFORE loading RadGraph / A0 / libllama, with 50ms continuous peak VRAM.
     - Step 2: Cache Unified G3 Full6 outputs on dev_1200 (1,200), cal_prob_600 (600),
               cal_risk_600 (600); fit Ridge(alpha=50) and calibrate tie-safe CRC tau*_G3
               on cal_risk_600 (eps=0.015, B_L=5.0).
     - Step 3: Live Single-Stream bs=1 Execution on FULL Queues (locked_test_1200 n=1,200,
               MIMIC-300 n=300, RadEvalX 100 n=100) for BOTH:
                 (a) Unified G3 Risk Cascade (exact live predictions == quality metrics!)
                 (b) Unified G3 Always-Verify Full6 on EVERY SINGLE SAMPLE (ZERO sub_n=100!)
               Saves complete per-sample prediction + latency + routing JSONL!
     - Step 4: Full Deduplicated & Denoised Sensitivity Analysis on locked_test_1200
               (Full 1,200 / No-Noise 1,187 / No-Dup 1,176 / Clean+Dedup 1,163),
               Matched-Budget Competing Gates (Random 1,000-MC with empirical p_mc,
               Naive Entropy Top-k, Naive RiskHead Top-k), AND Holm-Bonferroni adjusted
               Primary Confirmatory Hypothesis Family!
     - Step 5: Live Single-V100 Concurrency Benchmark (c=1, 2, 4, 8 clients) under the
               EXACT Primary Operating Point (~3.8% escalation on 300 locked_test items).

Outputs:
  - results/v2_final_audit/stage6_part1_unified_e2e.json
  - results/v2_final_audit/stage6_per_sample_records.jsonl
"""
from __future__ import annotations

import concurrent.futures
import gc
import json
import os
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
import torch.nn.functional as F
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer

sys.path.insert(0, str(PROJ / "repos" / "crepe"))
sys.path.insert(0, str(PROJ / "src"))
sys.path.insert(0, str(PROJ / "scripts"))

from crepe.models import BertForCategoryErrorRegression
from exp_e1_e2_e3_dev60_pilot import SHORT_DESC, SHORT_KEYS, compact_subgraph_text
from graph_engine import align_and_extract_features, extract_merged_assertions
from radgraph import RadGraph
from run_unified_3models_suite import MODELS, SYS_E3A, load_rad_100, wrap_prompt
from stage1_routeA_distributional_crepe import DistributionalCREPE, load_jsonl
from stage2c_cascade_and_concurrency import extract_deferral_features, query_vram_mib
from stage4_final_f1_f10_audit import decode_full6_anchored, paired_boot_diff, summarize_predictions

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BIN = "/home/mrapple/KG_FinalProject/cpp/unified_eval"
DATA_A = PROJ / "data" / "v2_large_scale" / "routeA"
MIMIC_CACHE = PROJ / "data" / "cache" / "mimic_ext"
ROUTE_A_RES = PROJ / "results" / "v2_routeA"
CKPT_DIR = PROJ / "models" / "checkpoints" / "v2_routeA"
OUT_DIR = PROJ / "results" / "v2_final_audit"
G3_CACHE_DIR = OUT_DIR / "unified_g3_cache"
OUT_DIR.mkdir(parents=True, exist_ok=True)
G3_CACHE_DIR.mkdir(parents=True, exist_ok=True)


# ==================== CONTINUOUS 50ms PEAK VRAM MONITOR ====================
class PeakVRAMMonitor:
    """Background daemon polling nvidia-smi every 50ms to capture true continuous peak VRAM."""

    def __init__(self, interval_sec: float = 0.05):
        self.interval_sec = interval_sec
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.peak_mib: int = 0
        self.samples: int = 0
        self.start_mib: int = 0

    def _loop(self):
        while not self._stop.is_set():
            v = query_vram_mib()
            if v > 0:
                self.samples += 1
                if v > self.peak_mib:
                    self.peak_mib = v
            self._stop.wait(self.interval_sec)

    def start(self):
        self.start_mib = query_vram_mib()
        self.peak_mib = self.start_mib
        self.samples = 1
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> dict:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        end_mib = query_vram_mib()
        if end_mib > self.peak_mib:
            self.peak_mib = end_mib
        return {
            "start_mib": int(self.start_mib),
            "end_mib": int(end_mib),
            "continuous_peak_mib": int(self.peak_mib),
            "n_samples_50ms": int(self.samples),
        }


# ==================== STRICT TIE-SAFE FINITE-GRID CRC ====================
def crc_tie_safe_threshold(
    scores_cal: np.ndarray, pos_excess_cal: np.ndarray, eps: float, b_max: float = 5.0
) -> tuple[float, dict]:
    """
    Exact Tie-Safe Finite-Sample Conformal Risk Control (matches §3.3 theorem verbatim):
      - Evaluates feasibility atomically per unique score value u (all ties <= u included together).
      - Returns float('-inf') if no finite candidate threshold satisfies (sum L_i(u) + B) / (n + 1) <= eps.
    """
    scores = np.asarray(scores_cal, dtype=np.float64)
    clipped = np.minimum(b_max, np.maximum(0.0, np.asarray(pos_excess_cal, dtype=np.float64)))
    n = len(scores)
    uniq = np.unique(scores)

    best_tau = float("-inf")
    best_emp = 0.0
    best_ub = b_max / (n + 1.0)
    best_n_acc = 0

    for u in uniq:
        mask = scores <= u
        s_loss = float(clipped[mask].sum())
        ub = (s_loss + b_max) / (n + 1.0)
        if ub <= eps:
            best_tau = float(u)
            best_emp = s_loss / n
            best_ub = ub
            best_n_acc = int(mask.sum())

    n_tied_at_tau = int(np.sum(scores == best_tau)) if np.isfinite(best_tau) else 0
    diag = {
        "n_cal": n,
        "n_unique_scores": int(len(uniq)),
        "n_tied_at_tau": n_tied_at_tau,
        "n_cal_accepted": best_n_acc,
        "cal_accept_rate": round(best_n_acc / n, 4),
        "cal_emp_risk": round(best_emp, 6),
        "cal_crc_ub": round(best_ub, 6),
        "eps": eps,
        "b_max": b_max,
        "is_finite": bool(np.isfinite(best_tau)),
    }
    return best_tau, diag


def holm_bonferroni(pvals: dict[str, float]) -> dict[str, float]:
    """Exact Holm-Bonferroni step-down adjusted p-values for a pre-specified family."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        val = min(1.0, (m - idx) * float(p))
        running_max = max(running_max, val)
        adj[k] = round(running_max, 5)
    return adj


def norm_txt(s: str) -> str:
    return " ".join((s or "").strip().lower().split())


def main():
    t_all0 = time.time()
    print("=== Stage 6 Part 1: Single Unified Executable E2E G3 Protocol ===", flush=True)

    # 1. Load datasets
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
    wls = {
        sp: np.array([len(r["reference_report"].split()) + len(r["candidate_report"].split()) for r in rs], dtype=np.float64)
        for sp, (rs, _, _) in splits.items()
    }

    p_a0 = dict(np.load(ROUTE_A_RES / "preds_A0_OrigCREPE.npz"))
    p_kd2 = dict(np.load(ROUTE_A_RES / "preds_KD_Dual_Rel_21.5k.npz"))
    mk = "medgemma2_e4b"

    out = {
        "protocol_spec": {
            "canonical_drafter": "KD_Dual_Rel_21.5k (Distributional BioMedBERT, FP16 autocast, bs=1)",
            "canonical_verifier": "RadGraph + 7-attr Hungarian G3 -> Native libllama MedGemma2:E4B Full6 (no draft-count leak) + Online A0_OrigCREPE Anchor (lam=0.8)",
            "crc_rule": "Tie-safe finite-grid CRC on cal_risk_600 (eps=0.015, B_L=5.0, fallback=-inf)",
            "vram_monitoring": "Continuous 50ms background nvidia-smi polling thread",
            "full_queue_timing": "100% of locked_test_1200 (1,200), mimic_300 (300), radevalx_100 (100) for ALL three policies",
        },
        "step1_isolated_standalone_draft": {},
        "step2_unified_g3_crc_calibration": {},
        "step3_unified_live_e2e_splits": {},
        "step4_dedup_denoise_sensitivity": {},
        "step4_primary_confirmatory_holm": {},
        "step5_primary_op_concurrency": {},
    }

    # ==================== STEP 1: ISOLATED STANDALONE DRAFTER (FULL QUEUES + 50ms PEAK VRAM) ====================
    print("\n=== Step 1: Isolated Standalone Dual-KD Drafter (bs=1, ZERO RadGraph/A0/libllama!) ===", flush=True)
    tok = AutoTokenizer.from_pretrained("gihuncho/crepe-biomedbert", local_files_only=True)
    base = BertForCategoryErrorRegression.from_pretrained("gihuncho/crepe-biomedbert", local_files_only=True)
    s1 = DistributionalCREPE(base.bert, hidden_size=base.config.hidden_size).to(DEVICE)
    del base
    s1.load_state_dict(torch.load(CKPT_DIR / "KD_Dual_Rel_21.5k.pt", map_location=DEVICE))
    s1.eval()

    @torch.no_grad()
    def run_s1_full_single(ref: str, cand: str):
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
            "cnt_med": cnt_med[0],
            "cnt_mean": cnt_mean[0],
            "cnt_q833": cnt_q833[0],
            "prob_exist": prob_ex[0],
            "entropy": ent[0],
            "risk_pred": rp_n[0],
            "feat": feat,
        }

    # Warmup 10 samples
    for i in range(10):
        run_s1_full_single(locked_1200[i]["reference_report"], locked_1200[i]["candidate_report"])
    torch.cuda.synchronize()

    vmon_iso = PeakVRAMMonitor(0.05)
    vmon_iso.start()
    s1_live_preds = {}
    s1_iso_splits = {}
    for sp_name in ("locked_test_1200", "mimic_300", "radevalx_100"):
        rs, gt, gt_sig = splits[sp_name]
        lats = []
        c_meds, c_means, c_q833s, p_exs = [], [], [], []
        t0 = time.perf_counter()
        for r in rs:
            torch.cuda.synchronize()
            ts0 = time.perf_counter()
            o = run_s1_full_single(r["reference_report"], r["candidate_report"])
            torch.cuda.synchronize()
            lats.append((time.perf_counter() - ts0) * 1000.0)
            c_meds.append(o["cnt_med"])
            c_means.append(o["cnt_mean"])
            c_q833s.append(o["cnt_q833"])
            p_exs.append(o["prob_exist"])
        wall = time.perf_counter() - t0
        a = np.array(lats)
        c_meds = np.stack(c_meds)
        c_means = np.stack(c_means)
        c_q833s = np.stack(c_q833s)
        p_exs = np.stack(p_exs)
        s1_live_preds[sp_name] = {
            "cnt_med": c_meds, "cnt_mean": c_means, "cnt_q833": c_q833s, "prob_exist": p_exs, "lats_ms": a
        }
        max_diff_vs_npz = float(np.max(np.abs(c_means - p_kd2[f"{sp_name}__cnt_mean"])))
        s1_iso_splits[sp_name] = {
            "n": len(rs),
            "wall_sec": round(wall, 3),
            "mean_ms": round(float(a.mean()), 2),
            "p50_ms": round(float(np.percentile(a, 50)), 2),
            "p95_ms": round(float(np.percentile(a, 95)), 2),
            "p99_ms": round(float(np.percentile(a, 99)), 2),
            "q_reports_per_sec": round(len(rs) / wall, 2),
            "max_abs_diff_cnt_mean_vs_bs32_npz": round(max_diff_vs_npz, 6),
            "quality": summarize_predictions(gt, c_meds, c_means, p_exs, c_q833s, gt_sig),
        }
        print(
            f"  [Isolated Standalone Draft | {sp_name} n={len(rs)}] mean={a.mean():.2f}ms P95={np.percentile(a,95):.2f}ms "
            f"Q={len(rs)/wall:.2f} p/s | MAE={s1_iso_splits[sp_name]['quality']['mae']:.5f}",
            flush=True,
        )
    vram_iso_stat = vmon_iso.stop()
    out["step1_isolated_standalone_draft"] = {
        "vram": vram_iso_stat,
        "splits": s1_iso_splits,
    }
    print(f"  [Isolated Standalone Draft Continuous Peak VRAM] {vram_iso_stat}", flush=True)

    # ==================== STEP 2: LOAD UNIFIED CO-RESIDENT STACK (RadGraph + A0 + libllama) ====================
    print("\n=== Step 2: Loading Co-Resident Unified G3 Stack (S1 + A0_OrigCREPE + RadGraph + libllama) ===", flush=True)
    a0_model = BertForCategoryErrorRegression.from_pretrained("gihuncho/crepe-biomedbert", local_files_only=True).to(DEVICE)
    a0_model.eval()
    rg = RadGraph(model_type="radgraph")

    @torch.no_grad()
    def run_a0_single(ref: str, cand: str) -> np.ndarray:
        enc = tok([ref], [cand], padding=True, truncation=True, max_length=384, return_tensors="pt").to(DEVICE)
        with torch.amp.autocast("cuda", enabled=True):
            o = a0_model(**enc)
            preds = torch.cat(o.all_logits, dim=-1).clamp(min=0.0)
        return preds.float().cpu().numpy()[0].astype(np.float64)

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
        def run_unified_g3_verifier_single(sid: str, ref: str, cand: str):
            # 1. Online RadGraph + 7-attr Hungarian G3
            torch.cuda.synchronize()
            tr0 = time.perf_counter()
            rg_out = rg([ref, cand])
            torch.cuda.synchronize()
            ra = extract_merged_assertions(rg_out["0"], ref)
            ca = extract_merged_assertions(rg_out["1"], cand)
            _, _, subg = align_and_extract_features(ra, ca)
            subg_txt = compact_subgraph_text(subg)
            t_rg = (time.perf_counter() - tr0) * 1000.0

            # 2. Online A0_OrigCREPE Anchor
            torch.cuda.synchronize()
            ta0 = time.perf_counter()
            a0_pred = run_a0_single(ref, cand)
            torch.cuda.synchronize()
            t_a0 = (time.perf_counter() - ta0) * 1000.0

            # 3. Native libllama MedGemma2:E4B Full6 (G3 context, NO prior draft count)
            tl0 = time.perf_counter()
            user = (
                f"Verify ONLY these categories: {key_desc}.\n\n"
                f"Full reports:\nReference:\n{ref}\n\n"
                f"Candidate:\n{cand}\n\n"
                + (f"Graph Conflicts:\n{subg_txt}\n\n" if subg_txt else "")
                + f"Output verified integer counts ONLY for [{','.join(all_keys)}] and a 1-sentence audit in JSON."
            )
            sp_txt, up_txt = wrap_prompt(tmpl, SYS_E3A, user)
            req = {
                "sample_id": sid,
                "static_prefix": sp_txt,
                "user_prompt": up_txt,
                "keys": all_keys,
                "inject_prefixes": inject_prefixes,
                "skip_if_empty": False,
            }
            proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
            proc.stdin.flush()
            rec = json.loads(proc.stdout.readline())
            rec["sel_idx"] = [0, 1, 2, 3, 4, 5]

            # 4. Exact online anchored decoding (lam=0.8) — canonical return order: (p_cnt, p_rnk, p_prob, p_q833)
            p_cnt, p_rnk, p_prob, p_q833 = decode_full6_anchored([rec], a0_pred[None, :], mk, lam=0.8)
            t_llm = (time.perf_counter() - tl0) * 1000.0

            return {
                "rec": rec,
                "cnt_med": p_cnt[0],
                "cnt_mean": p_rnk[0],
                "cnt_q833": p_q833[0],
                "prob_exist": p_prob[0],
                "a0_pred": a0_pred,
                "rg_ms": t_rg,
                "a0_ms": t_a0,
                "llm_ms": t_llm,
            }

        # Warmup 3 samples across full stack
        for i in range(3):
            run_s1_full_single(m300_rows[i]["reference_report"], m300_rows[i]["candidate_report"])
            run_unified_g3_verifier_single(f"warm_{i}", m300_rows[i]["reference_report"], m300_rows[i]["candidate_report"])

        # Step 2A: Generate or load Unified G3 caches for dev_1200, cal_prob_600, cal_risk_600
        g3_cal_dec = {}
        for sp_name in ("dev_1200", "cal_prob_600", "cal_risk_600"):
            rs, gt, _ = splits[sp_name]
            cache_p = G3_CACHE_DIR / f"medgemma2_e4b_{sp_name}_G3_Full6.jsonl"
            if cache_p.exists():
                recs = load_jsonl(cache_p)
                if len(recs) == len(rs):
                    print(f"  [G3 Cache HIT] {cache_p.name} ({len(recs)} rows)", flush=True)
                    g3_cal_dec[sp_name] = decode_full6_anchored(recs, p_a0[f"{sp_name}__cnt_mean"], mk, lam=0.8)
                    continue
            print(f"  [Building Unified G3 Cache] {sp_name} (n={len(rs)})...", flush=True)
            t_sp0 = time.time()
            recs = []
            for i, r in enumerate(rs):
                res_v = run_unified_g3_verifier_single(f"cal_{sp_name}_{i}", r["reference_report"], r["candidate_report"])
                recs.append(res_v["rec"])
                if (i + 1) % 300 == 0 or (i + 1) == len(rs):
                    print(f"    {sp_name}: {i+1}/{len(rs)} ({time.time()-t_sp0:.1f}s)", flush=True)
            with cache_p.open("w", encoding="utf-8") as f:
                for rec in recs:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            g3_cal_dec[sp_name] = decode_full6_anchored(recs, p_a0[f"{sp_name}__cnt_mean"], mk, lam=0.8)

        # Step 2B: Fit Ridge on dev_1200 + cal_prob_600 against Unified G3 Verifier & Calibrate Tie-Safe CRC
        X_fit = np.vstack([
            extract_deferral_features(p_kd2, "dev_1200", wls["dev_1200"]),
            extract_deferral_features(p_kd2, "cal_prob_600", wls["cal_prob_600"]),
        ])
        ls_fit = np.concatenate([
            np.mean(np.abs(p_kd2["dev_1200__cnt_med"] - splits["dev_1200"][1]), axis=1),
            np.mean(np.abs(p_kd2["cal_prob_600__cnt_med"] - splits["cal_prob_600"][1]), axis=1),
        ])
        lv_fit = np.concatenate([
            np.mean(np.abs(g3_cal_dec["dev_1200"][0] - splits["dev_1200"][1]), axis=1),
            np.mean(np.abs(g3_cal_dec["cal_prob_600"][0] - splits["cal_prob_600"][1]), axis=1),
        ])
        scaler = StandardScaler().fit(X_fit)
        reg = Ridge(alpha=50.0).fit(scaler.transform(X_fit), np.maximum(0.0, ls_fit - lv_fit))

        sc_cr = reg.predict(scaler.transform(extract_deferral_features(p_kd2, "cal_risk_600", wls["cal_risk_600"])))
        ls_cr = np.mean(np.abs(p_kd2["cal_risk_600__cnt_med"] - splits["cal_risk_600"][1]), axis=1)
        lv_cr = np.mean(np.abs(g3_cal_dec["cal_risk_600"][0] - splits["cal_risk_600"][1]), axis=1)
        tau_g3, crc_diag = crc_tie_safe_threshold(sc_cr, np.maximum(0.0, ls_cr - lv_cr), eps=0.015, b_max=5.0)
        out["step2_unified_g3_crc_calibration"] = {
            "tau_star_g3": round(tau_g3, 6) if np.isfinite(tau_g3) else None,
            "crc_diagnostics": crc_diag,
            "cal_verifier_g3_mae": round(float(lv_cr.mean()), 5),
            "cal_draft_mae": round(float(ls_cr.mean()), 5),
        }
        print(f"  [Unified G3 Tie-Safe CRC] tau*={tau_g3:.6f} | diag={crc_diag}", flush=True)

        # ==================== STEP 3: UNIFIED LIVE SINGLE-STREAM bs=1 ON FULL QUEUES ====================
        print("\n=== Step 3: Live bs=1 Unified G3 Cascade + FULL-QUEUE Always-Verify G3 (1,200 / 300 / 100) ===", flush=True)
        per_sample_path = OUT_DIR / "stage6_per_sample_records.jsonl"
        all_per_sample_rows = []
        rng_mc = np.random.default_rng(2026)

        # Pre-compute train_20k duplicate & identical-text noise masks on locked_test_1200
        train_pairs_set = {(norm_txt(r["reference_report"]), norm_txt(r["candidate_report"])) for r in train_20k}
        locked_is_dup = np.array(
            [(norm_txt(r["reference_report"]), norm_txt(r["candidate_report"])) in train_pairs_set for r in locked_1200],
            dtype=bool,
        )
        locked_is_noise = np.array(
            [norm_txt(r["reference_report"]) == norm_txt(r["candidate_report"]) and sum(r["gt_counts"]) > 0 for r in locked_1200],
            dtype=bool,
        )

        # Store key p-values for Primary Confirmatory Family Holm-Bonferroni
        primary_pvals = {}

        for sp_name in ("locked_test_1200", "mimic_300", "radevalx_100"):
            rs, gt, gt_sig = splits[sp_name]
            n_tot = len(rs)

            # ---- (A) LIVE UNIFIED G3 RISK CASCADE (FULL QUEUE) ----
            vmon_cas = PeakVRAMMonitor(0.05)
            vmon_cas.start()
            cas_cnt_med = np.zeros((n_tot, 6), dtype=np.float64)
            cas_cnt_mean = np.zeros((n_tot, 6), dtype=np.float64)
            cas_cnt_q833 = np.zeros((n_tot, 6), dtype=np.float64)
            cas_prob = np.zeros((n_tot, 6), dtype=np.float64)
            s1_cnt_med = np.zeros((n_tot, 6), dtype=np.float64)
            s1_ent_sum = np.zeros(n_tot, dtype=np.float64)
            s1_rsk_sum = np.zeros(n_tot, dtype=np.float64)
            rscores = np.zeros(n_tot, dtype=np.float64)
            acc_mask = np.zeros(n_tot, dtype=bool)
            lats_cas, s1_ts, rg_ts, a0_ts, llm_ts = [], [], [], [], []

            t_wc0 = time.perf_counter()
            for i, r in enumerate(rs):
                ref, cand = r["reference_report"], r["candidate_report"]
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                o_s1 = run_s1_full_single(ref, cand)
                rscore = float(reg.predict(scaler.transform(o_s1["feat"]))[0])
                torch.cuda.synchronize()
                t_s1 = (time.perf_counter() - t0) * 1000.0

                s1_cnt_med[i] = o_s1["cnt_med"]
                s1_ent_sum[i] = float(o_s1["entropy"].sum())
                s1_rsk_sum[i] = float(o_s1["risk_pred"].sum())
                rscores[i] = rscore

                if rscore <= tau_g3:
                    acc_mask[i] = True
                    cas_cnt_med[i] = o_s1["cnt_med"]
                    cas_cnt_mean[i] = o_s1["cnt_mean"]
                    cas_cnt_q833[i] = o_s1["cnt_q833"]
                    cas_prob[i] = o_s1["prob_exist"]
                    lats_cas.append(t_s1)
                    s1_ts.append(t_s1); rg_ts.append(0.0); a0_ts.append(0.0); llm_ts.append(0.0)
                else:
                    acc_mask[i] = False
                    o_v = run_unified_g3_verifier_single(f"cas_{sp_name}_{i}", ref, cand)
                    cas_cnt_med[i] = o_v["cnt_med"]
                    cas_cnt_mean[i] = o_v["cnt_mean"]
                    cas_cnt_q833[i] = o_v["cnt_q833"]
                    cas_prob[i] = o_v["prob_exist"]
                    lats_cas.append((time.perf_counter() - t0) * 1000.0)
                    s1_ts.append(t_s1); rg_ts.append(o_v["rg_ms"]); a0_ts.append(o_v["a0_ms"]); llm_ts.append(o_v["llm_ms"])
            wall_cas = time.perf_counter() - t_wc0
            vram_cas = vmon_cas.stop()

            # ---- (B) LIVE UNIFIED ALWAYS-VERIFY G3 FULL6 (100% FULL QUEUE — EVERY SAMPLE!) ----
            print(f"  [Full-Queue Always-Verify G3 | {sp_name} n={n_tot}] running ALL {n_tot} items...", flush=True)
            vmon_full = PeakVRAMMonitor(0.05)
            vmon_full.start()
            full_cnt_med = np.zeros((n_tot, 6), dtype=np.float64)
            full_cnt_mean = np.zeros((n_tot, 6), dtype=np.float64)
            full_cnt_q833 = np.zeros((n_tot, 6), dtype=np.float64)
            full_prob = np.zeros((n_tot, 6), dtype=np.float64)
            lats_full, f_rg_ts, f_a0_ts, f_llm_ts = [], [], [], []
            full_g3_recs = []

            t_wf0 = time.perf_counter()
            for i, r in enumerate(rs):
                ref, cand = r["reference_report"], r["candidate_report"]
                torch.cuda.synchronize()
                tf0 = time.perf_counter()
                o_v = run_unified_g3_verifier_single(f"full_{sp_name}_{i}", ref, cand)
                lats_full.append((time.perf_counter() - tf0) * 1000.0)
                f_rg_ts.append(o_v["rg_ms"]); f_a0_ts.append(o_v["a0_ms"]); f_llm_ts.append(o_v["llm_ms"])
                full_cnt_med[i] = o_v["cnt_med"]
                full_cnt_mean[i] = o_v["cnt_mean"]
                full_cnt_q833[i] = o_v["cnt_q833"]
                full_prob[i] = o_v["prob_exist"]
                full_g3_recs.append(o_v["rec"])
                if (i + 1) % 300 == 0 or (i + 1) == n_tot:
                    print(f"    Always-Verify {sp_name}: {i+1}/{n_tot} ({time.perf_counter()-t_wf0:.1f}s)", flush=True)
            wall_full = time.perf_counter() - t_wf0
            vram_full = vmon_full.stop()

            # Save G3 cache for test splits too
            with (G3_CACHE_DIR / f"medgemma2_e4b_{sp_name}_G3_Full6.jsonl").open("w", encoding="utf-8") as fg:
                for rec in full_g3_recs:
                    fg.write(json.dumps(rec, ensure_ascii=False) + "\n")

            # ---- (C) EXACT UNIFIED QUALITY, RISK DECOMPOSITION & COMPETING GATES ----
            loss_d = np.mean(np.abs(s1_cnt_med - gt), axis=1)
            loss_v = np.mean(np.abs(full_cnt_med - gt), axis=1)
            loss_cas = np.mean(np.abs(cas_cnt_med - gt), axis=1)
            esc_mask = ~acc_mask
            n_esc = int(esc_mask.sum())

            r_plus = float(np.mean(acc_mask * np.maximum(0.0, loss_d - loss_v)))
            r_minus = float(np.mean(acc_mask * np.maximum(0.0, loss_v - loss_d)))
            r_plus_all_draft = float(np.mean(np.maximum(0.0, loss_d - loss_v)))
            g_review = float((loss_d[esc_mask] - loss_v[esc_mask]).mean()) if n_esc > 0 else 0.0
            n_imp = int(((loss_d[esc_mask] - loss_v[esc_mask]) > 1e-6).sum()) if n_esc > 0 else 0
            n_deg = int(((loss_d[esc_mask] - loss_v[esc_mask]) < -1e-6).sum()) if n_esc > 0 else 0
            n_eq = n_esc - n_imp - n_deg

            boot_d_vs_cas = paired_boot_diff(loss_d, loss_cas, n_boot=10000, seed=42)
            boot_esc = paired_boot_diff(loss_d[esc_mask], loss_v[esc_mask], n_boot=10000, seed=42) if n_esc >= 2 else None
            boot_v_vs_cas = paired_boot_diff(loss_v, loss_cas, n_boot=10000, seed=42)

            # Same-budget Random Escalation (1,000 Monte Carlo draws -> report win pct & empirical p_mc!)
            mc_maes, mc_rplus = [], []
            for _ in range(1000):
                e_ix = rng_mc.choice(n_tot, size=n_esc, replace=False) if n_esc > 0 else np.array([], dtype=int)
                a_r = np.ones(n_tot, dtype=bool)
                a_r[e_ix] = False
                mc_maes.append(float(np.where(a_r, loss_d, loss_v).mean()))
                mc_rplus.append(float(np.mean(a_r * np.maximum(0.0, loss_d - loss_v))))
            mc_arr = np.array(mc_maes)
            n_mc_le = int((mc_arr <= float(loss_cas.mean())).sum())
            p_mc_emp = (n_mc_le + 1.0) / (len(mc_arr) + 1.0)

            # Naive Entropy Top-k & Naive RiskHead Top-k (exact same n_esc)
            simple_gates = {}
            for gname, gscore in [("naive_entropy_topk", s1_ent_sum), ("naive_riskhead_topk", s1_rsk_sum)]:
                a_g = np.ones(n_tot, dtype=bool)
                if n_esc > 0:
                    a_g[np.argsort(-gscore)[:n_esc]] = False
                l_g = np.where(a_g, loss_d, loss_v)
                e_g = ~a_g
                simple_gates[gname] = {
                    "n_esc": n_esc,
                    "mae": round(float(l_g.mean()), 5),
                    "R_plus": round(float(np.mean(a_g * np.maximum(0.0, loss_d - loss_v))), 5),
                    "G_review": round(float((loss_d[e_g] - loss_v[e_g]).mean()), 5) if n_esc > 0 else 0.0,
                    "boot_naive_minus_crc": paired_boot_diff(l_g, loss_cas, n_boot=10000, seed=42),
                }

            a_cas = np.array(lats_cas)
            a_full = np.array(lats_full)
            q_cas = n_tot / wall_cas
            q_llm = n_esc / wall_cas
            q_full = n_tot / wall_full

            out["step3_unified_live_e2e_splits"][sp_name] = {
                "n": n_tot,
                "n_escalated": n_esc,
                "accept_rate": round(float(acc_mask.mean()), 4),
                "quality_standalone_draft": s1_iso_splits[sp_name]["quality"],
                "quality_unified_cascade": summarize_predictions(gt, cas_cnt_med, cas_cnt_mean, cas_prob, cas_cnt_q833, gt_sig),
                "quality_always_verify_g3": summarize_predictions(gt, full_cnt_med, full_cnt_mean, full_prob, full_cnt_q833, gt_sig),
                "risk_decomposition": {
                    "standalone_draft_mae": round(float(loss_d.mean()), 5),
                    "unified_cascade_mae": round(float(loss_cas.mean()), 5),
                    "always_verify_g3_mae": round(float(loss_v.mean()), 5),
                    "R_plus_all_draft": round(r_plus_all_draft, 5),
                    "R_plus_cascade": round(r_plus, 5),
                    "R_minus_cascade": round(r_minus, 5),
                    "identity_check_Rpi_minus_RV": round(float(loss_cas.mean() - loss_v.mean()), 5),
                    "identity_check_Rplus_minus_Rminus": round(r_plus - r_minus, 5),
                    "G_review_escalated": round(g_review, 5),
                    "n_improved": n_imp,
                    "n_unchanged": n_eq,
                    "n_degraded": n_deg,
                },
                "paired_bootstrap": {
                    "draft_minus_cascade": boot_d_vs_cas,
                    "escalated_draft_minus_verifier": boot_esc,
                    "verifier_minus_cascade": boot_v_vs_cas,
                },
                "competing_gates_same_budget": {
                    "random_mc1000": {
                        "mae_mean": round(float(mc_arr.mean()), 5),
                        "mae_sd": round(float(mc_arr.std()), 5),
                        "R_plus_mean": round(float(np.mean(mc_rplus)), 5),
                        "crc_beats_mc_pct": round(100.0 * float(np.mean(mc_arr > float(loss_cas.mean()))), 2),
                        "n_mc_le_crc": n_mc_le,
                        "p_mc_empirical": round(p_mc_emp, 5),
                    },
                    "simple_gates": simple_gates,
                },
                "timing_full_queue_bs1": {
                    "cascade_wall_sec": round(wall_cas, 3),
                    "cascade_ms": {
                        "mean": round(float(a_cas.mean()), 2),
                        "p50": round(float(np.percentile(a_cas, 50)), 2),
                        "p95": round(float(np.percentile(a_cas, 95)), 2),
                        "p99": round(float(np.percentile(a_cas, 99)), 2),
                    },
                    "cascade_stage_means_ms": {
                        "s1": round(float(np.mean(s1_ts)), 2),
                        "lazy_rg": round(float(np.mean(rg_ts)), 2),
                        "lazy_a0": round(float(np.mean(a0_ts)), 2),
                        "lazy_llm_and_decode": round(float(np.mean(llm_ts)), 2),
                    },
                    "cascade_q_reports_per_sec": round(q_cas, 2),
                    "cascade_q_llm_per_sec": round(q_llm, 2),
                    "cascade_vram": vram_cas,
                    "always_verify_n_measured": n_tot,
                    "always_verify_wall_sec": round(wall_full, 3),
                    "always_verify_ms": {
                        "mean": round(float(a_full.mean()), 2),
                        "p50": round(float(np.percentile(a_full, 50)), 2),
                        "p95": round(float(np.percentile(a_full, 95)), 2),
                        "p99": round(float(np.percentile(a_full, 99)), 2),
                    },
                    "always_verify_stage_means_ms": {
                        "rg": round(float(np.mean(f_rg_ts)), 2),
                        "a0": round(float(np.mean(f_a0_ts)), 2),
                        "llm_and_decode": round(float(np.mean(f_llm_ts)), 2),
                    },
                    "always_verify_q_reports_per_sec": round(q_full, 2),
                    "always_verify_vram": vram_full,
                    "exact_full_queue_speedup": round(q_cas / max(1e-9, q_full), 2),
                },
            }

            # Append per-sample auditable rows
            for i in range(n_tot):
                all_per_sample_rows.append({
                    "split": sp_name,
                    "idx": i,
                    "sample_id": rs[i].get("sample_id", f"{sp_name}_{i}"),
                    "gt": [int(x) for x in gt[i].tolist()],
                    "s1_cnt_med": [round(float(x), 4) for x in s1_cnt_med[i].tolist()],
                    "cas_cnt_med": [round(float(x), 4) for x in cas_cnt_med[i].tolist()],
                    "full_g3_cnt_med": [round(float(x), 4) for x in full_cnt_med[i].tolist()],
                    "rscore": round(float(rscores[i]), 6),
                    "accepted": bool(acc_mask[i]),
                    "loss_draft": round(float(loss_d[i]), 6),
                    "loss_cascade": round(float(loss_cas[i]), 6),
                    "loss_full_g3": round(float(loss_v[i]), 6),
                    "lat_iso_draft_ms": round(float(s1_live_preds[sp_name]["lats_ms"][i]), 3),
                    "lat_cascade_ms": round(float(a_cas[i]), 3),
                    "lat_full_g3_ms": round(float(a_full[i]), 3),
                })

            print(
                f"  [UNIFIED FULL-QUEUE | {sp_name} n={n_tot}] acc={acc_mask.mean()*100:.2f}% (esc={n_esc}) | "
                f"Draft={loss_d.mean():.5f} -> Cas={loss_cas.mean():.5f} (R+={r_plus:.5f}, p={boot_d_vs_cas['p_boot']:.5f}) | "
                f"FullG3={loss_v.mean():.5f} | Cas={a_cas.mean():.2f}ms ({q_cas:.2f} p/s) vs FullG3={a_full.mean():.2f}ms ({q_full:.2f} p/s) -> {q_cas/q_full:.2f}x | "
                f"PeakVRAM Cas={vram_cas['continuous_peak_mib']} Full={vram_full['continuous_peak_mib']} MiB",
                flush=True,
            )

            # ---- STEP 4: DEDUP & DENOISE SENSITIVITY ON locked_test_1200 ----
            if sp_name == "locked_test_1200":
                primary_pvals["H1_locked_draft_vs_cascade"] = boot_d_vs_cas["p_boot"]
                primary_pvals["H2_locked_entropy_vs_crc"] = simple_gates["naive_entropy_topk"]["boot_naive_minus_crc"]["p_boot"]
                primary_pvals["H3_locked_riskhead_vs_crc"] = simple_gates["naive_riskhead_topk"]["boot_naive_minus_crc"]["p_boot"]
                primary_pvals["H4_locked_verifier_vs_cascade"] = boot_v_vs_cas["p_boot"]

                subsets = {
                    "full_1200": np.ones(n_tot, dtype=bool),
                    "no_identical_noise_1187": ~locked_is_noise,
                    "no_train_dup_1176": ~locked_is_dup,
                    "clean_dedup_1163": (~locked_is_noise) & (~locked_is_dup),
                }
                for sub_k, m in subsets.items():
                    ld_s, lc_s, lv_s, acc_s = loss_d[m], loss_cas[m], loss_v[m], acc_mask[m]
                    out["step4_dedup_denoise_sensitivity"][sub_k] = {
                        "n": int(m.sum()),
                        "n_esc": int((~acc_s).sum()),
                        "accept_rate": round(float(acc_s.mean()), 4),
                        "draft_mae": round(float(ld_s.mean()), 5),
                        "cascade_mae": round(float(lc_s.mean()), 5),
                        "full_g3_mae": round(float(lv_s.mean()), 5),
                        "R_plus": round(float(np.mean(acc_s * np.maximum(0.0, ld_s - lv_s))), 5),
                        "boot_draft_minus_cascade": paired_boot_diff(ld_s, lc_s, n_boot=10000, seed=42),
                    }
                    print(
                        f"    [Sensitivity {sub_k} n={int(m.sum())}] Draft={ld_s.mean():.5f} -> Cas={lc_s.mean():.5f} "
                        f"(diff={out['step4_dedup_denoise_sensitivity'][sub_k]['boot_draft_minus_cascade']['diff']:+.5f}, "
                        f"p={out['step4_dedup_denoise_sensitivity'][sub_k]['boot_draft_minus_cascade']['p_boot']:.5f}, "
                        f"R+={out['step4_dedup_denoise_sensitivity'][sub_k]['R_plus']:.5f})",
                        flush=True,
                    )

        out["step4_primary_confirmatory_holm"] = {
            "raw_pvals": primary_pvals,
            "holm_adjusted_pvals": holm_bonferroni(primary_pvals),
        }

        with per_sample_path.open("w", encoding="utf-8") as fp:
            for row in all_per_sample_rows:
                fp.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"  [Saved Per-Sample Auditable Cache] {per_sample_path} ({len(all_per_sample_rows)} rows)", flush=True)

        # ==================== STEP 5: CONCURRENCY BENCHMARK UNDER EXACT PRIMARY (~3.8% ESC) OPERATING POINT ====================
        print("\n=== Step 5: Live Single-V100 Concurrency Under Exact Primary (~3.8% Esc) Operating Point ===", flush=True)
        conc_rows = locked_1200[:300]
        gpu_lock = threading.Lock()

        def handle_request_primary(idx: int, r: dict):
            ref, cand = r["reference_report"], r["candidate_report"]
            t_arr = time.perf_counter()
            with gpu_lock:
                o_s1 = run_s1_full_single(ref, cand)
                rscore = float(reg.predict(scaler.transform(o_s1["feat"]))[0])
                esc = rscore > tau_g3
                if esc:
                    _ = run_unified_g3_verifier_single(f"conc_{idx}", ref, cand)
            return (time.perf_counter() - t_arr) * 1000.0, esc

        for n_cli in (1, 2, 4, 8):
            t_c0 = time.perf_counter()
            lats_c = []
            esc_c = 0
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_cli) as ex:
                futs = [ex.submit(handle_request_primary, i, r) for i, r in enumerate(conc_rows)]
                for f in concurrent.futures.as_completed(futs):
                    lat_ms, is_esc = f.result()
                    lats_c.append(lat_ms)
                    if is_esc:
                        esc_c += 1
            wall_c = time.perf_counter() - t_c0
            ac = np.array(lats_c)
            out["step5_primary_op_concurrency"][f"c{n_cli}"] = {
                "clients": n_cli,
                "n_requests": len(conc_rows),
                "n_escalated": esc_c,
                "escalation_rate": round(esc_c / len(conc_rows), 4),
                "wall_sec": round(wall_c, 3),
                "q_reports_per_sec": round(len(conc_rows) / wall_c, 2),
                "mean_ms": round(float(ac.mean()), 2),
                "p50_ms": round(float(np.percentile(ac, 50)), 2),
                "p95_ms": round(float(np.percentile(ac, 95)), 2),
                "p99_ms": round(float(np.percentile(ac, 99)), 2),
            }
            print(
                f"  [Primary Op Concurrency c={n_cli} | esc={esc_c}/300 ({esc_c/3:.1f}%)] "
                f"Q={len(conc_rows)/wall_c:.2f} p/s | mean={ac.mean():.2f}ms P50={np.percentile(ac,50):.2f} "
                f"P95={np.percentile(ac,95):.2f} P99={np.percentile(ac,99):.2f}",
                flush=True,
            )

    finally:
        if proc.stdin:
            proc.stdin.close()
        proc.wait(timeout=15)

    out["elapsed_sec"] = round(time.time() - t_all0, 1)
    out_p = OUT_DIR / "stage6_part1_unified_e2e.json"
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== Stage 6 Part 1 COMPLETE ({out['elapsed_sec']}s) -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
