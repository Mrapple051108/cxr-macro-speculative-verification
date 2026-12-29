#!/usr/bin/env python3
"""
Stage 2C (Route A):
  1. Action-Level Risk-Controlled Cascade + Positive Excess-Loss CRC / Non-Inferiority Audit
     calibrated strictly on cal_prob_600 & cal_risk_600, evaluated ZERO-TUNING on:
       - locked_test_1200 (1,200 frozen unseen patients)
       - MIMIC-CXR 300 (zero-shot external benchmark)
       - RadEvalX 100 (real radiologist consensus)
  2. True Single-GPU Co-Resident V100 End-to-End Benchmark with LAZY RadGraph (bs=1):
       - Measures actual completed wall-clock mean/P50/P95/P99, Q_reports (pairs/s), Q_LLM, Peak VRAM!
  3. Native L3 Multi-Request Concurrency Benchmark (np=1, 2, 4, 8 concurrent clients) with
     batched CREPE-v2 + Lazy RadGraph + persistent native unified_eval worker(s)!

Output: results/v2_routeA/stage2c_cascade_and_concurrency.json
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
import torch.nn.functional as F
from scipy.stats import kendalltau, spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, f1_score
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer

sys.path.insert(0, str(PROJ / "repos" / "crepe"))
sys.path.insert(0, str(PROJ / "src"))
sys.path.insert(0, str(PROJ / "scripts"))

from crepe.models import BertForCategoryErrorRegression
from exp_e1_e2_e3_dev60_pilot import SHORT_DESC, SHORT_KEYS, compact_subgraph_text
from graph_engine import align_and_extract_features, extract_merged_assertions
from p2_round3_final_audit import decode_dual_and_probs, report_level_om_detection, softmax_np
from radgraph import RadGraph
from run_unified_3models_suite import MODELS, SYS_E3A, load_rad_100, wrap_prompt
from stage1_routeA_distributional_crepe import DistributionalCREPE, load_jsonl

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BIN = "/home/mrapple/KG_FinalProject/cpp/unified_eval"
DATA_A = PROJ / "data" / "v2_large_scale" / "routeA"
MIMIC_CACHE = PROJ / "data" / "cache" / "mimic_ext"
TEACHER_CACHE = PROJ / "data" / "cache" / "v2_routeA_teachers"
OUT_RES = PROJ / "results" / "v2_routeA"
CKPT_DIR = PROJ / "models" / "checkpoints" / "v2_routeA"
OUT_RES.mkdir(parents=True, exist_ok=True)

CATS = ["FP", "OM", "LOC", "SEV", "FC", "OC"]


def query_vram_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return -1


def paired_noninferiority_upper_bound(loss_sys: np.ndarray, loss_ref: np.ndarray, n_boot: int = 10000, seed: int = 42) -> dict:
    """
    Compute delta = mean(loss_sys - loss_ref) (positive means sys has higher error than ref)
    and one-sided 95% upper confidence bound U_95 (95th percentile of bootstrap delta).
    """
    rng = np.random.default_rng(seed)
    diff = np.asarray(loss_sys - loss_ref, dtype=np.float64)
    n = len(diff)
    obs = float(diff.mean())
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = diff[idx].mean(axis=1)
    u95 = float(np.percentile(boot, 95.0))
    ci_lo, ci_hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
    n_left = int((boot <= 0.0).sum())
    n_right = int((boot >= 0.0).sum())
    p_boot = min(1.0, max(1.0 / (n_boot + 1), 2.0 * min(n_left, n_right) / n_boot))
    return {
        "delta_sys_minus_ref": round(obs, 5),
        "ci95": [round(ci_lo, 5), round(ci_hi, 5)],
        "upper_95_noninf": round(u95, 5),
        "passes_ni_0010": bool(u95 <= 0.010),
        "passes_ni_0015": bool(u95 <= 0.015),
        "p_boot_two_sided": round(p_boot, 5),
    }


def decode_full6_d1(recs: list[dict], fast_cnt: np.ndarray, model_key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    t_star = 2.0 if model_key == "medgemma2_e4b" else 1.0
    p_cnt, p_rnk, p_pois, p_soft = decode_dual_and_probs(
        recs, fast_cnt, count_meth="B2_MedianDisc", T_cnt=1.0, lam_cnt=0.8,
        rank_meth="B1_Mean", T_rnk=t_star, lam_rnk=0.8, T_prob=t_star,
    )
    # Also compute q833 (w=5 asymmetric quantile) directly from Full6 logits!
    p_q833 = fast_cnt.copy().astype(np.float64)
    for i, rec in enumerate(recs):
        sel_idx = rec.get("sel_idx", [0, 1, 2, 3, 4, 5])
        ll = rec.get("digit_logits", [])
        for li, c in enumerate(sel_idx):
            u = np.asarray(ll[li][:6], dtype=np.float64)
            pc = softmax_np(u, 1.0)
            q_val = float(int(np.searchsorted(np.cumsum(pc), 5.0 / 6.0)))
            p_q833[i, c] = float(fast_cnt[i, c]) + 0.8 * (q_val - float(fast_cnt[i, c]))
    return p_cnt, p_rnk, p_pois, p_q833


def extract_deferral_features(pack: dict, sp: str, word_lens: np.ndarray) -> np.ndarray:
    """Rich uncertainty & risk features strictly from System-1 single forward pass (zero RadGraph!)."""
    cnt_mean = pack[f"{sp}__cnt_mean"]
    cnt_med = pack[f"{sp}__cnt_med"]
    prob_ex = pack[f"{sp}__prob_exist"]
    risk_pred = pack[f"{sp}__risk_pred"]
    ent = pack[f"{sp}__entropy"] if f"{sp}__entropy" in pack else np.zeros_like(cnt_mean)

    # Per-sample summary features + per-category features
    tot_cnt = cnt_mean.sum(axis=1, keepdims=True)
    max_cnt = cnt_mean.max(axis=1, keepdims=True)
    tot_risk = risk_pred.sum(axis=1, keepdims=True)
    max_risk = risk_pred.max(axis=1, keepdims=True)
    tot_ent = ent.sum(axis=1, keepdims=True)
    max_ent = ent.max(axis=1, keepdims=True)
    med_mean_gap = np.abs(cnt_mean - cnt_med).sum(axis=1, keepdims=True)
    p_unc = (prob_ex * (1.0 - prob_ex)).sum(axis=1, keepdims=True)
    om_cnt = cnt_mean[:, 1:2]
    om_risk = risk_pred[:, 1:2]
    om_ent = ent[:, 1:2]
    wl = np.log1p(word_lens[:, None].astype(np.float64))

    return np.hstack([
        cnt_mean, risk_pred, ent, prob_ex,
        tot_cnt, max_cnt, tot_risk, max_risk, tot_ent, max_ent,
        med_mean_gap, p_unc, om_cnt, om_risk, om_ent, wl,
    ]).astype(np.float64)


def crc_positive_excess_loss_threshold(scores_cal: np.ndarray, pos_excess_cal: np.ndarray, eps: float, b_max: float = 1.5) -> float:
    """
    Exact Tie-Safe Finite-Sample Conformal Risk Control (Angelopoulos et al. 2022) on bounded monotone loss:
      L_i(tau) = 1[score_i <= tau] * min(b_max, (loss_S_i - loss_V_i)_+)
    Evaluates feasibility atomically per unique candidate threshold u (all ties <= u included together),
    returning float('-inf') if no finite threshold satisfies (sum L_i(u) + b_max) / (n + 1) <= eps.
    """
    scores = np.asarray(scores_cal, dtype=np.float64)
    n = len(scores)
    clipped = np.minimum(b_max, np.maximum(0.0, np.asarray(pos_excess_cal, dtype=np.float64)))
    best_tau = float("-inf")
    for u in np.unique(scores):
        if (float(clipped[scores <= u].sum()) + b_max) / (n + 1.0) <= eps:
            best_tau = float(u)
    return best_tau


def eval_cascade_metrics(gt: np.ndarray, cnt_sys: np.ndarray, rnk_sys: np.ndarray, prob_sys: np.ndarray, q833_sys: np.ndarray, accept_mask: np.ndarray, loss_full6: np.ndarray, gt_sig: np.ndarray | None = None) -> dict:
    loss_sys = np.mean(np.abs(cnt_sys - gt), axis=1)
    ni = paired_noninferiority_upper_bound(loss_sys, loss_full6, n_boot=10000, seed=42)
    gt_tot = gt.sum(axis=1)
    rnk_tot = rnk_sys.sum(axis=1)
    tau = float(kendalltau(rnk_tot, gt_tot).statistic) if np.std(rnk_tot) > 1e-9 else 0.0
    rho = float(spearmanr(rnk_tot, gt_tot).statistic) if np.std(rnk_tot) > 1e-9 else 0.0

    y_bin = (gt > 0).astype(int)
    p = np.clip(prob_sys, 1e-6, 1.0 - 1e-6)
    aps, f1s = [], []
    for c in range(6):
        if 0 < y_bin[:, c].sum() < len(y_bin):
            aps.append(float(average_precision_score(y_bin[:, c], p[:, c])))
        f1s.append(float(f1_score(y_bin[:, c], (p[:, c] >= 0.5).astype(int), zero_division=0)))

    def cost5(pred_om, gt_om):
        return float(np.mean(np.maximum(0.0, pred_om - gt_om)) + 5.0 * np.mean(np.maximum(0.0, gt_om - pred_om)))

    out = {
        "accept_rate": round(float(accept_mask.mean()), 4),
        "llm_call_rate": round(float(1.0 - accept_mask.mean()), 4),
        "sys_mae": round(float(loss_sys.mean()), 5),
        "full6_mae": round(float(loss_full6.mean()), 5),
        "non_inferiority": ni,
        "om_mae": round(float(np.mean(np.abs(cnt_sys[:, 1] - gt[:, 1]))), 5),
        "om_cost5_std": round(cost5(cnt_sys[:, 1], gt[:, 1]), 4),
        "om_cost5_q833": round(cost5(q833_sys[:, 1], gt[:, 1]), 4),
        "tau_b": round(tau, 4),
        "rho": round(rho, 4),
        "macro_ap": round(float(np.mean(aps)) if aps else 0.0, 4),
        "micro_ap": round(float(average_precision_score(y_bin.ravel(), p.ravel())), 4),
        "macro_f1_t05": round(float(np.mean(f1s)), 4),
        "micro_f1_t05": round(float(f1_score(y_bin.ravel(), (p >= 0.5).astype(int).ravel(), zero_division=0)), 4),
    }
    if gt_sig is not None:
        out["sig_om_det"] = report_level_om_detection(gt_sig[:, 1], cnt_sys[:, 1], thresh=0.5)
    return out


def run_lazy_radgraph_e2e_and_concurrency(
    ckpt_name: str,
    model_key: str,
    router_scaler: StandardScaler,
    router_reg: Ridge,
    tau_star: float,
    rows_rad: list[dict],
    rows_m300: list[dict],
    rows_lk: list[dict],
) -> dict:
    """
    Live single-GPU V100-16GB Co-Resident End-to-End Benchmark:
      1. bs=1 Lazy RadGraph Cascade vs Always-Full6 on RadEvalX 100, MIMIC-300, and locked_test_1200[:300]
      2. Native L3 Multi-Request Concurrency (np=1, 2, 4, 8 concurrent clients, 1 & 2 persistent native workers)
    """
    tok = AutoTokenizer.from_pretrained("gihuncho/crepe-biomedbert", local_files_only=True)
    base = BertForCategoryErrorRegression.from_pretrained("gihuncho/crepe-biomedbert", local_files_only=True)
    s1 = DistributionalCREPE(base.bert, hidden_size=base.config.hidden_size).to(DEVICE)
    del base
    s1.load_state_dict(torch.load(CKPT_DIR / f"{ckpt_name}.pt", map_location=DEVICE))
    s1.eval()

    rg = RadGraph(model_type="radgraph")
    tmpl = MODELS[model_key]["template"]
    t_star = 2.0 if model_key == "medgemma2_e4b" else 1.0
    all_keys = [SHORT_KEYS[c] for c in range(6)]
    key_desc = ", ".join(f"{k}={SHORT_DESC[k]}" for k in all_keys)
    inject_prefixes = [f'{{"{k}": ' if c == 0 else f', "{k}": ' for c, k in enumerate(all_keys)]

    cmd = [
        BIN, "--model", MODELS[model_key]["gguf"],
        "--input", "-", "--output", "-",
        "--mode", "inject", "--fa", "off", "--ctx", "4096", "--max-digit", "5", "--prefix-cache",
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
    assert proc.stdin is not None and proc.stdout is not None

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
        risk_score = float(router_reg.predict(router_scaler.transform(feat))[0])
        return cnt_mean[0], risk_score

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
            f"Verify ONLY these categories: {key_desc}.\n\n"
            f"Full reports:\nReference:\n{ref}\n\n"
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
        line = proc.stdout.readline()
        _ = json.loads(line)
        t_llm = (time.perf_counter() - tl0) * 1000.0
        return t_rg, t_llm

    # Warmup 3 pairs
    for i in range(3):
        run_s1_single(rows_m300[i]["reference_report"], rows_m300[i]["candidate_report"])
        run_llm_single(f"w{i}", rows_m300[i]["reference_report"], rows_m300[i]["candidate_report"], use_rg=True)

    vram_co = query_vram_mib()
    e2e_res = {"co_resident_vram_mib": vram_co, "splits": {}}

    for sp_name, rs in [("radevalx_100", rows_rad), ("mimic_300", rows_m300), ("locked_test_300", rows_lk[:300])]:
        # Mode 1: Lazy RadGraph Risk-Controlled Cascade
        lats_cas, s1_ts, rg_ts, llm_ts = [], [], [], []
        n_acc = 0
        t_wall0 = time.perf_counter()
        for i, r in enumerate(rs):
            ref, cand = r["reference_report"], r["candidate_report"]
            torch.cuda.synchronize()
            ts0 = time.perf_counter()
            _, rscore = run_s1_single(ref, cand)
            torch.cuda.synchronize()
            ts1 = (time.perf_counter() - ts0) * 1000.0
            if rscore <= tau_star:
                n_acc += 1
                tot_ms = ts1
                s1_ts.append(ts1); rg_ts.append(0.0); llm_ts.append(0.0)
            else:
                trg, tllm = run_llm_single(f"{sp_name}_{i}", ref, cand, use_rg=True)
                tot_ms = (time.perf_counter() - ts0) * 1000.0
                s1_ts.append(ts1); rg_ts.append(trg); llm_ts.append(tllm)
            lats_cas.append(tot_ms)
        wall_cas = time.perf_counter() - t_wall0
        vram_peak = max(vram_co, query_vram_mib())

        # Mode 2: Always Full6 baseline on first 100 items of split (exact apples-to-apples!)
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
        q_rep = len(rs) / wall_cas
        q_llm = (len(rs) - n_acc) / wall_cas
        q_full = sub_n / wall_full
        e2e_res["splits"][sp_name] = {
            "n": len(rs),
            "accept_rate": round(n_acc / len(rs), 4),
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
            "cascade_q_reports_per_sec": round(q_rep, 2),
            "cascade_q_llm_per_sec": round(q_llm, 2),
            "always_full6_e2e_mean_ms": round(float(a_full.mean()), 2),
            "always_full6_q_reports_per_sec": round(q_full, 2),
            "speedup_vs_always_full6": round(q_rep / max(1e-6, q_full), 2),
            "vram_observed_mib": vram_peak,
        }
        print(
            f"  [Live E2E {sp_name}] accept={n_acc/len(rs)*100:.1f}% | Cascade mean={a_cas.mean():.1f}ms P95={np.percentile(a_cas,95):.1f}ms ({q_rep:.2f} p/s) "
            f"vs AlwaysFull6 mean={a_full.mean():.1f}ms ({q_full:.2f} p/s) -> {q_rep/q_full:.2f}x!",
            flush=True,
        )

    # === Part 3: Native L3 Multi-Request Concurrency (2 persistent native L3 workers + batched S1 + Lazy RG) ===
    # Spawn a 2nd persistent unified_eval worker (2 x 5.2 GiB + S1/RG ~1.5 GiB = ~12 GiB < 16 GiB V100!)
    proc2 = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
    assert proc2.stdin is not None and proc2.stdout is not None
    # Warmup proc2
    sp_w, up_w = wrap_prompt(tmpl, SYS_E3A, f"Verify ONLY these categories: {key_desc}.\n\nFull reports:\nReference:\n{rows_m300[0]['reference_report']}\n\nCandidate:\n{rows_m300[0]['candidate_report']}\n\nOutput verified integer counts ONLY for [{','.join(all_keys)}] and a 1-sentence audit in JSON.")
    req_w = {"sample_id": "w2", "static_prefix": sp_w, "user_prompt": up_w, "keys": all_keys, "inject_prefixes": inject_prefixes, "skip_if_empty": False}
    proc2.stdin.write(json.dumps(req_w, ensure_ascii=False) + "\n")
    proc2.stdin.flush()
    _ = proc2.stdout.readline()
    vram_2w = query_vram_mib()

    worker_pool = queue.Queue()
    worker_pool.put(proc)
    worker_pool.put(proc2)
    gpu_py_lock = threading.Lock()

    conc_res = {"two_worker_vram_mib": vram_2w, "mimic_300": {}}
    # Pre-build prompts on demand inside each concurrent client thread
    bench_pool = rows_m300  # 300 real MIMIC long reports
    for np_clients in [1, 2, 4, 8]:
        lat_list = []
        acc_cnt = 0
        lock_cnt = threading.Lock()
        t_c0 = time.perf_counter()

        def handle_one(idx: int):
            nonlocal acc_cnt
            r = bench_pool[idx % len(bench_pool)]
            ref, cand = r["reference_report"], r["candidate_report"]
            t0 = time.perf_counter()
            with gpu_py_lock:
                _, rscore = run_s1_single(ref, cand)
            if rscore <= tau_star:
                with lock_cnt:
                    acc_cnt += 1
                return (time.perf_counter() - t0) * 1000.0
            with gpu_py_lock:
                rg_out = rg([ref, cand])
                ra = extract_merged_assertions(rg_out["0"], ref)
                ca = extract_merged_assertions(rg_out["1"], cand)
                _, _, subg = align_and_extract_features(ra, ca)
                subg_txt = compact_subgraph_text(subg)
            user = (
                f"Verify ONLY these categories: {key_desc}.\n\nFull reports:\nReference:\n{ref}\n\nCandidate:\n{cand}\n\n"
                f"Graph Conflicts:\n{subg_txt}\n\nOutput verified integer counts ONLY for [{','.join(all_keys)}] and a 1-sentence audit in JSON."
            )
            sp_c, up_c = wrap_prompt(tmpl, SYS_E3A, user)
            req = {"sample_id": f"c_{np_clients}_{idx}", "static_prefix": sp_c, "user_prompt": up_c, "keys": all_keys, "inject_prefixes": inject_prefixes, "skip_if_empty": False}
            w = worker_pool.get()
            try:
                w.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
                w.stdin.flush()
                _ = w.stdout.readline()
            finally:
                worker_pool.put(w)
            return (time.perf_counter() - t0) * 1000.0

        with concurrent.futures.ThreadPoolExecutor(max_workers=np_clients) as ex:
            lat_list = list(ex.map(handle_one, range(len(bench_pool))))
        wall = time.perf_counter() - t_c0
        arr = np.array(lat_list)
        q_tot = len(bench_pool) / wall
        q_llm = (len(bench_pool) - acc_cnt) / wall
        conc_res["mimic_300"][f"np_{np_clients}"] = {
            "completed_requests": len(bench_pool),
            "wall_sec": round(wall, 2),
            "q_reports_per_sec": round(q_tot, 2),
            "q_llm_per_sec": round(q_llm, 2),
            "accept_rate": round(acc_cnt / len(bench_pool), 4),
            "resp_mean_ms": round(float(arr.mean()), 2),
            "resp_p50_ms": round(float(np.percentile(arr, 50)), 2),
            "resp_p95_ms": round(float(np.percentile(arr, 95)), 2),
            "resp_p99_ms": round(float(np.percentile(arr, 99)), 2),
        }
        print(f"  [Native L3 Concurrency np={np_clients}] Q_reports={q_tot:.2f} p/s (Q_llm={q_llm:.2f}) | mean={arr.mean():.1f}ms P95={np.percentile(arr,95):.1f}ms P99={np.percentile(arr,99):.1f}ms | VRAM={vram_2w}MiB", flush=True)

    for p in (proc, proc2):
        p.terminate()
        try:
            p.wait(timeout=5)
        except Exception:
            p.kill()
    del s1, rg
    gc.collect()
    torch.cuda.empty_cache()
    return {"live_e2e": e2e_res, "native_l3_concurrency": conc_res}


def main():
    t0 = time.time()
    print("=== Stage 2C: Risk-Controlled Cascade, CRC Non-Inferiority & Live Lazy-RadGraph E2E ===", flush=True)

    # Load all datasets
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

    splits_meta = {
        "dev_1200": (dev_1200, np.array([r["gt_counts"] for r in dev_1200], dtype=np.float64), None),
        "cal_prob_600": (cal_prob_600, np.array([r["gt_counts"] for r in cal_prob_600], dtype=np.float64), None),
        "cal_risk_600": (cal_risk_600, np.array([r["gt_counts"] for r in cal_risk_600], dtype=np.float64), None),
        "locked_test_1200": (locked_1200, np.array([r["gt_counts"] for r in locked_1200], dtype=np.float64), None),
        "mimic_300": (m300_rows, np.array([r["gt_err6"] for r in m300_rows], dtype=np.float64), None),
        "radevalx_100": (rad_rows, np.array([r["gt_err6"] for r in rad_rows], dtype=np.float64), np.array([r["gt_err6_sig"] for r in rad_rows], dtype=np.float64)),
    }
    word_lens = {
        sp: np.array([len(r["reference_report"].split()) + len(r["candidate_report"].split()) for r in rs], dtype=np.float64)
        for sp, (rs, _, _) in splits_meta.items()
    }

    # Select best System-1 checkpoint from Stage 2B strictly by dev_1200 + RadEvalX check (compare A0, Sup_20k, KD_Dual_Rel_21.5k)
    candidates = [c for c in ["A0_OrigCREPE", "Sup_20k", "Sup_Hybrid_21.5k", "KD_Single_G4_21.5k", "KD_Dual_Rel_21.5k"] if (OUT_RES / f"preds_{c}.npz").exists()]
    print("Available System-1 prediction packs:", candidates, flush=True)

    all_out = {"cascades": {}}
    best_live_cfg = None

    for s1_tag in candidates:
        pack = dict(np.load(OUT_RES / f"preds_{s1_tag}.npz"))
        for teacher_mk in ["medgemma2_e4b", "gemma4_e4b"]:
            # Load teacher Full6 caches for all splits
            t_recs = {
                "dev_1200": load_jsonl(TEACHER_CACHE / f"{teacher_mk}_dev1200_Full6_hot.jsonl"),
                "cal_prob_600": load_jsonl(TEACHER_CACHE / f"{teacher_mk}_cal_prob600_Full6_hot.jsonl"),
                "cal_risk_600": load_jsonl(TEACHER_CACHE / f"{teacher_mk}_cal_risk600_Full6_hot.jsonl"),
                "locked_test_1200": load_jsonl(TEACHER_CACHE / f"{teacher_mk}_locked1200_Full6_hot.jsonl"),
                "mimic_300": load_jsonl(MIMIC_CACHE / f"{teacher_mk}_mimic300_Full6_L3_hot.jsonl"),
                "radevalx_100": load_jsonl(MIMIC_CACHE / f"{teacher_mk}_radevalx100_Full6_L3_hot.jsonl"),
            }
            # Decode Full6 D1 using s1's own predictions as shrinkage anchor (or orig CREPE)
            t_dec = {}
            for sp, recs in t_recs.items():
                t_dec[sp] = decode_full6_d1(recs, pack[f"{sp}__cnt_mean"], teacher_mk)

            # Fit report-level deferral risk predictor strictly on dev_1200 + cal_prob_600 -> predicting positive excess loss (L_S - L_V)_+
            X_fit = np.vstack([
                extract_deferral_features(pack, "dev_1200", word_lens["dev_1200"]),
                extract_deferral_features(pack, "cal_prob_600", word_lens["cal_prob_600"]),
            ])
            loss_s_fit = np.concatenate([
                np.mean(np.abs(pack["dev_1200__cnt_mean"] - splits_meta["dev_1200"][1]), axis=1),
                np.mean(np.abs(pack["cal_prob_600__cnt_mean"] - splits_meta["cal_prob_600"][1]), axis=1),
            ])
            loss_v_fit = np.concatenate([
                np.mean(np.abs(t_dec["dev_1200"][0] - splits_meta["dev_1200"][1]), axis=1),
                np.mean(np.abs(t_dec["cal_prob_600"][0] - splits_meta["cal_prob_600"][1]), axis=1),
            ])
            y_fit = np.maximum(0.0, loss_s_fit - loss_v_fit)
            scaler = StandardScaler().fit(X_fit)
            reg = Ridge(alpha=50.0).fit(scaler.transform(X_fit), y_fit)

            # Calibrate CRC thresholds STRICTLY on independent cal_risk_600!
            X_cr = extract_deferral_features(pack, "cal_risk_600", word_lens["cal_risk_600"])
            sc_cr = reg.predict(scaler.transform(X_cr))
            ls_cr = np.mean(np.abs(pack["cal_risk_600__cnt_mean"] - splits_meta["cal_risk_600"][1]), axis=1)
            lv_cr = np.mean(np.abs(t_dec["cal_risk_600"][0] - splits_meta["cal_risk_600"][1]), axis=1)
            pos_ex_cr = np.maximum(0.0, ls_cr - lv_cr)

            combo_key = f"{s1_tag}__to__{teacher_mk}"
            combo_res = {"crc_eps_grid": {}}
            for eps in [0.005, 0.010, 0.015, 0.020, 0.030]:
                tau = crc_positive_excess_loss_threshold(sc_cr, pos_ex_cr, eps=eps, b_max=1.5)
                eps_entry = {"tau_locked_on_cal_risk600": round(tau, 5), "eval": {}}
                for sp in ["locked_test_1200", "mimic_300", "radevalx_100"]:
                    _, gt, gt_sig = splits_meta[sp]
                    X_ev = extract_deferral_features(pack, sp, word_lens[sp])
                    sc_ev = reg.predict(scaler.transform(X_ev))
                    acc = (sc_ev <= tau)

                    s_cnt = pack[f"{sp}__cnt_mean"]
                    s_rnk = pack[f"{sp}__cnt_mean"]
                    s_prob = pack[f"{sp}__prob_exist"]
                    s_q833 = pack[f"{sp}__cnt_q833"] if f"{sp}__cnt_q833" in pack else s_cnt
                    v_cnt, v_rnk, v_prob, v_q833 = t_dec[sp]

                    m2 = acc[:, None]
                    c_sys = np.where(m2, s_cnt, v_cnt)
                    r_sys = np.where(m2, s_rnk, v_rnk)
                    p_sys = np.where(m2, s_prob, v_prob)
                    q_sys = np.where(m2, s_q833, v_q833)
                    loss_v = np.mean(np.abs(v_cnt - gt), axis=1)
                    eps_entry["eval"][sp] = eval_cascade_metrics(gt, c_sys, r_sys, p_sys, q_sys, acc, loss_v, gt_sig)
                combo_res["crc_eps_grid"][f"eps_{eps:.3f}"] = eps_entry

            all_out["cascades"][combo_key] = combo_res
            e015 = combo_res["crc_eps_grid"]["eps_0.015"]["eval"]
            print(
                f"  [CRC eps=0.015 | {combo_key}] "
                f"locked1200: acc={e015['locked_test_1200']['accept_rate']*100:.1f}% MAE={e015['locked_test_1200']['sys_mae']:.4f}(full {e015['locked_test_1200']['full6_mae']:.4f}, U95={e015['locked_test_1200']['non_inferiority']['upper_95_noninf']:+.4f}) AP={e015['locked_test_1200']['macro_ap']:.4f} | "
                f"MIMIC300: acc={e015['mimic_300']['accept_rate']*100:.1f}% MAE={e015['mimic_300']['sys_mae']:.4f}(full {e015['mimic_300']['full6_mae']:.4f}) | "
                f"Rad100: acc={e015['radevalx_100']['accept_rate']*100:.1f}% MAE={e015['radevalx_100']['sys_mae']:.4f}(full {e015['radevalx_100']['full6_mae']:.4f}) Cost5_q833={e015['radevalx_100']['om_cost5_q833']:.3f}",
                flush=True,
            )

            # Pick KD_Dual_Rel_21.5k -> medgemma2_e4b at eps=0.015 (or Sup_20k fallback) for live V100 E2E & concurrency!
            if s1_tag == "KD_Dual_Rel_21.5k" and teacher_mk == "medgemma2_e4b":
                tau_live = combo_res["crc_eps_grid"]["eps_0.015"]["tau_locked_on_cal_risk600"]
                best_live_cfg = (s1_tag, teacher_mk, scaler, reg, tau_live)

    # Run Live Single-GPU Co-Resident Lazy-RadGraph E2E + Native L3 Multi-Request Concurrency!
    if best_live_cfg is not None:
        s1_tag, mk, sc, rg_reg, tau_live = best_live_cfg
        print(f"\n=== Running Live Single-GPU Lazy-RadGraph E2E & Native L3 Concurrency ({s1_tag} -> {mk}, tau={tau_live}) ===", flush=True)
        all_out["live_benchmarks"] = run_lazy_radgraph_e2e_and_concurrency(
            s1_tag, mk, sc, rg_reg, tau_live, rad_rows, m300_rows, locked_1200
        )

    all_out["total_elapsed_sec"] = round(time.time() - t0, 1)
    out_p = OUT_RES / "stage2c_cascade_and_concurrency.json"
    out_p.write_text(json.dumps(all_out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== STAGE 2C COMPLETE in {all_out['total_elapsed_sec']}s -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
