#!/usr/bin/env python3
"""
Stage 2B (Route A): Dual-Teacher Full6 Logits Caching + Reliability-Weighted Hybrid KD.
Runs on single V100-16GB:
  1. Caches raw 6x6 digit logits from BOTH Gemma4:E4B and MedGemma2:E4B (Full6 + L3 Hot) on:
       - train_20k[:4000] (4,000 MIMIC long-report pairs)
       - dev_1200, cal_prob_600, cal_risk_600, locked_test_1200 (3,600 eval/cal/test pairs for Stage 2C!)
     Plus reuses existing cached Full6 logits on IU-Xray train_1500 (1,500 pairs -> 5,500 total KD pairs!).
  2. Trains 3 controlled models on the unified 21,500-pair hybrid pool (MIMIC 20k + IU-Xray 1.5k):
       - Sup_Hybrid_21.5k       : Pure multi-task distributional supervision (no KD)
       - KD_Single_G4_21.5k     : Single-teacher Gemma4 Full6 logits KD
       - KD_Dual_Rel_21.5k      : Reliability-Weighted Dual-Teacher (Gemma4 + MedGemma2) KD
  3. Evaluates all models across dev_1200 (All / BankA / BankB), RadEvalX 100, MIMIC-300, dev_500,
     and saves complete .npz prediction packs for Stage 2C Risk-Controlled Cascade!

Output: results/v2_routeA/stage2_kd_ablation.json
"""
from __future__ import annotations

import copy
import gc
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PROJ = Path("/home/mrapple/KG_FinalProject")
os.environ["HF_HOME"] = str(PROJ / "models" / "hf_cache")
os.environ["HUGGINGFACE_HUB_CACHE"] = str(PROJ / "models" / "hf_cache" / "hub")
os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

sys.path.insert(0, str(PROJ / "repos" / "crepe"))
sys.path.insert(0, str(PROJ / "src"))
sys.path.insert(0, str(PROJ / "scripts"))

from crepe.models import BertForCategoryErrorRegression
from exp_e1_e2_e3_dev60_pilot import SHORT_DESC, SHORT_KEYS
from ext_v100_L5_cat_gain_gate import load_train_1500_with_text
from run_unified_3models_suite import CACHE_DIR, MODELS, SYS_E3A, load_dev_500_all, load_rad_100, wrap_prompt
from stage1_routeA_distributional_crepe import (
    DistributionalCREPE,
    compute_dist_loss,
    eval_metrics,
    infer_dist_crepe,
    infer_orig_crepe,
    load_jsonl,
    seed_all,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BIN = "/home/mrapple/KG_FinalProject/cpp/unified_eval"
DATA_A = PROJ / "data" / "v2_large_scale" / "routeA"
MIMIC_CACHE = PROJ / "data" / "cache" / "mimic_ext"
TEACHER_CACHE = PROJ / "data" / "cache" / "v2_routeA_teachers"
OUT_RES = PROJ / "results" / "v2_routeA"
CKPT_DIR = PROJ / "models" / "checkpoints" / "v2_routeA"
TEACHER_CACHE.mkdir(parents=True, exist_ok=True)
OUT_RES.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)


def build_full6_reqs(model_key: str, rows: list[dict]) -> list[dict]:
    tmpl = MODELS[model_key]["template"]
    all_keys = [SHORT_KEYS[c] for c in range(6)]
    sel_desc = ", ".join(f"{k}={SHORT_DESC[k]}" for k in all_keys)
    inject_prefixes = [f'{{"{k}": ' if c == 0 else f', "{k}": ' for c, k in enumerate(all_keys)]
    reqs = []
    for i, r in enumerate(rows):
        ref = r["reference_report"]
        cand = r["candidate_report"]
        user_body = (
            f"Verify ONLY these categories: {sel_desc}.\n\n"
            f"Full reports:\nReference:\n{ref}\n\n"
            f"Candidate:\n{cand}\n\n"
            f"Output verified integer counts ONLY for [{','.join(all_keys)}] and a 1-sentence audit in JSON."
        )
        sp, up = wrap_prompt(tmpl, SYS_E3A, user_body)
        reqs.append({
            "sample_id": r.get("sample_id", f"s_{i}"),
            "static_prefix": sp,
            "user_prompt": up,
            "keys": all_keys,
            "sel_idx": [0, 1, 2, 3, 4, 5],
            "mask": [1, 1, 1, 1, 1, 1],
            "inject_prefixes": inject_prefixes,
            "skip_if_empty": False,
        })
    return reqs


def run_teacher_full6_cached(model_key: str, split_tag: str, rows: list[dict], chunk_size: int = 1000) -> list[dict]:
    out_p = TEACHER_CACHE / f"{model_key}_{split_tag}_Full6_hot.jsonl"
    if out_p.exists():
        cached = load_jsonl(out_p)
        if len(cached) == len(rows):
            print(f"  [Cache HIT] {out_p.name} ({len(cached)} rows)", flush=True)
            return cached

    reqs = build_full6_reqs(model_key, rows)
    results = []
    t0 = time.time()
    for start in range(0, len(reqs), chunk_size):
        chunk = reqs[start : start + chunk_size]
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as fi, \
             tempfile.NamedTemporaryFile("r", suffix=".jsonl", delete=False, encoding="utf-8") as fo:
            in_p, out_tmp = fi.name, fo.name
            for w in chunk[:3]:
                wc = dict(w)
                wc["sample_id"] = "__WARMUP__"
                fi.write(json.dumps(wc, ensure_ascii=False) + "\n")
            for req in chunk:
                fi.write(json.dumps(req, ensure_ascii=False) + "\n")

        cmd = [
            BIN, "--model", MODELS[model_key]["gguf"],
            "--input", in_p, "--output", out_tmp,
            "--mode", "inject", "--fa", "off", "--ctx", "4096", "--max-digit", "5",
            "--prefix-cache",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"unified_eval failed ({model_key} {split_tag} @{start}): {proc.stderr[-1000:]}")
        raw = load_jsonl(Path(out_tmp))
        Path(in_p).unlink(missing_ok=True)
        Path(out_tmp).unlink(missing_ok=True)
        sub_res = [x for x in raw if x["sample_id"] != "__WARMUP__"]
        assert len(sub_res) == len(chunk), f"len mismatch {len(sub_res)} vs {len(chunk)}"
        for r_out, r_in in zip(sub_res, chunk):
            r_out["sel_idx"] = r_in["sel_idx"]
            r_out["mask"] = r_in["mask"]
        results.extend(sub_res)
        print(f"  [Teacher {model_key} {split_tag}] {len(results)}/{len(reqs)} done ({time.time()-t0:.1f}s)", flush=True)

    with out_p.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return results


def extract_teacher_logits(recs: list[dict]) -> np.ndarray:
    """Return [N, 6, 6] float32 raw digit logits for Full6 records."""
    arr = np.zeros((len(recs), 6, 6), dtype=np.float32)
    for i, r in enumerate(recs):
        ll = r.get("digit_logits", [])
        sel = r.get("sel_idx", [0, 1, 2, 3, 4, 5])
        for li, c in enumerate(sel):
            if li < len(ll):
                arr[i, c, :] = np.asarray(ll[li][:6], dtype=np.float32)
    return arr


def softmax_np_batch(logits: np.ndarray, T: float = 1.0) -> np.ndarray:
    z = logits.astype(np.float64) / max(1e-6, T)
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def compute_reliability_weights(gt: np.ndarray, logits_g4: np.ndarray, logits_mg2: np.ndarray, valid_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Compute per-slot reliability weights w_{i,c,t} in [0, 1]:
      w_{i,c,t} = 1[|E[p^T_{i,c,t}] - y_{i,c}| <= 1.25] * exp(-2.0 * R_{c,t}) * exp(-1.5 * JSD(p_g4, p_mg2))
    """
    bins = np.arange(6, dtype=np.float64)[None, None, :]
    p_g4 = softmax_np_batch(logits_g4, T=1.0)
    p_mg2 = softmax_np_batch(logits_mg2, T=1.0)
    e_g4 = (p_g4 * bins).sum(axis=-1)
    e_mg2 = (p_mg2 * bins).sum(axis=-1)

    v = valid_mask.astype(bool)
    r_c_g4 = np.mean(np.abs(e_g4[v] - gt[v]), axis=0)   # [6]
    r_c_mg2 = np.mean(np.abs(e_mg2[v] - gt[v]), axis=0)  # [6]

    # Jensen-Shannon divergence between G4 and MG2 per (i, c)
    m = 0.5 * (p_g4 + p_mg2)
    kl1 = np.sum(np.clip(p_g4, 1e-8, 1.0) * np.log(np.clip(p_g4, 1e-8, 1.0) / np.clip(m, 1e-8, 1.0)), axis=-1)
    kl2 = np.sum(np.clip(p_mg2, 1e-8, 1.0) * np.log(np.clip(p_mg2, 1e-8, 1.0) / np.clip(m, 1e-8, 1.0)), axis=-1)
    jsd = 0.5 * (kl1 + kl2)

    ok_g4 = (np.abs(e_g4 - gt) <= 1.25).astype(np.float32)
    ok_mg2 = (np.abs(e_mg2 - gt) <= 1.25).astype(np.float32)

    w_g4 = (ok_g4 * np.exp(-2.0 * r_c_g4[None, :]) * np.exp(-1.5 * jsd) * v[:, None]).astype(np.float32)
    w_mg2 = (ok_mg2 * np.exp(-2.0 * r_c_mg2[None, :]) * np.exp(-1.5 * jsd) * v[:, None]).astype(np.float32)
    # Normalize sum per slot when both active
    w_sum = w_g4 + w_mg2
    scale = np.where(w_sum > 1.0, 1.0 / w_sum, 1.0)
    w_g4 = (w_g4 * scale).astype(np.float32)
    w_mg2 = (w_mg2 * scale).astype(np.float32)

    stats = {
        "teacher_cat_mae_g4": [round(float(x), 4) for x in r_c_g4],
        "teacher_cat_mae_mg2": [round(float(x), 4) for x in r_c_mg2],
        "mean_jsd": round(float(jsd[v].mean()), 4),
        "active_slot_rate_g4": round(float((w_g4[v] > 0).mean()), 4),
        "active_slot_rate_mg2": round(float((w_mg2[v] > 0).mean()), 4),
    }
    return w_g4, w_mg2, stats


class HybridKDDataset(Dataset):
    def __init__(self, rows, orig_preds, lg_g4, lg_mg2, w_g4, w_mg2):
        self.rows = rows
        self.orig = orig_preds
        self.lg_g4 = lg_g4
        self.lg_mg2 = lg_mg2
        self.w_g4 = w_g4
        self.w_mg2 = w_mg2

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        gt = r.get("gt_counts", r.get("gt_err6"))
        return {
            "ref": r["reference_report"],
            "cand": r["candidate_report"],
            "gt": np.clip(np.asarray(gt, dtype=np.float32), 0.0, 5.0),
            "orig": self.orig[i],
            "lg_g4": self.lg_g4[i],
            "lg_mg2": self.lg_mg2[i],
            "w_g4": self.w_g4[i],
            "w_mg2": self.w_mg2[i],
        }


def make_kd_collate(tok, max_len: int = 384):
    def collate(batch):
        enc = tok(
            [b["ref"] for b in batch],
            [b["cand"] for b in batch],
            padding=True, truncation=True, max_length=max_len, return_tensors="pt",
        )
        for k in ("gt", "orig", "lg_g4", "lg_mg2", "w_g4", "w_mg2"):
            enc[k] = torch.tensor(np.stack([b[k] for b in batch]), dtype=torch.float32)
        return enc
    return collate


def train_kd_model(
    tag: str,
    ds: HybridKDDataset,
    dev_rows: list[dict],
    dev_gt: np.ndarray,
    tok,
    kd_mode: str,  # "none" | "single_g4" | "dual_rel"
    gamma_kd: float = 0.30,
    T_d: float = 1.8,
    epochs: int = 3,
    batch_size: int = 16,
    grad_accum: int = 2,
    seed: int = 42,
):
    seed_all(seed)
    t0 = time.time()
    base = BertForCategoryErrorRegression.from_pretrained("gihuncho/crepe-biomedbert", local_files_only=True)
    model = DistributionalCREPE(base.bert, hidden_size=base.config.hidden_size).to(DEVICE)
    del base

    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True, collate_fn=make_kd_collate(tok))
    enc_params = list(model.bert.parameters())
    head_params = list(model.count_dist_head.parameters()) + list(model.exist_head.parameters()) + list(model.risk_head.parameters())
    opt = torch.optim.AdamW([{"params": enc_params, "lr": 2e-5}, {"params": head_params, "lr": 1e-4}], weight_decay=0.01)
    total_steps = max(1, (len(dl) // grad_accum) * epochs)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=int(0.08 * total_steps), num_training_steps=total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=True)

    best_mae = 999.0
    best_state = None
    history = []

    for ep in range(1, epochs + 1):
        model.train()
        run_loss = 0.0
        opt.zero_grad(set_to_none=True)
        for step, b in enumerate(dl, 1):
            inp = b["input_ids"].to(DEVICE, non_blocking=True)
            att = b["attention_mask"].to(DEVICE, non_blocking=True)
            tti = b.get("token_type_ids")
            if tti is not None:
                tti = tti.to(DEVICE, non_blocking=True)
            gt_b = b["gt"].to(DEVICE, non_blocking=True)
            orig_b = b["orig"].to(DEVICE, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=True):
                dl_o, el_o, rp_o = model(inp, att, tti)
            loss_sup = compute_dist_loss(dl_o, el_o, rp_o, gt_b, orig_b, alpha_ord=0.3, beta_ex=0.5, zeta_ret=0.12)

            loss_kd = torch.tensor(0.0, device=DEVICE)
            if kd_mode != "none":
                s_logp = F.log_softmax(dl_o.float() / T_d, dim=-1)  # [B, 6, 6]
                lg_g4 = b["lg_g4"].to(DEVICE, non_blocking=True)
                w_g4 = b["w_g4"].to(DEVICE, non_blocking=True)
                p_t_g4 = F.softmax(lg_g4 / T_d, dim=-1)
                kl_g4 = F.kl_div(s_logp, p_t_g4, reduction="none").sum(dim=-1)  # [B, 6]

                if kd_mode == "single_g4":
                    mask_g4 = (w_g4 > 0).float()
                    loss_kd = (T_d * T_d) * (kl_g4 * mask_g4).sum() / mask_g4.sum().clamp(min=1.0)
                elif kd_mode == "dual_rel":
                    lg_mg2 = b["lg_mg2"].to(DEVICE, non_blocking=True)
                    w_mg2 = b["w_mg2"].to(DEVICE, non_blocking=True)
                    p_t_mg2 = F.softmax(lg_mg2 / T_d, dim=-1)
                    kl_mg2 = F.kl_div(s_logp, p_t_mg2, reduction="none").sum(dim=-1)
                    w_tot = (w_g4 + w_mg2).sum().clamp(min=1.0)
                    loss_kd = (T_d * T_d) * ((w_g4 * kl_g4) + (w_mg2 * kl_mg2)).sum() / w_tot

            loss = (loss_sup + gamma_kd * loss_kd) / grad_accum
            scaler.scale(loss).backward()
            run_loss += loss.item() * grad_accum

            if step % grad_accum == 0 or step == len(dl):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()

        dev_out = infer_dist_crepe(model, tok, dev_rows, batch_size=32, max_len=384)
        m = eval_metrics(dev_gt, dev_out)
        ep_l = run_loss / max(1, len(dl))
        history.append({"epoch": ep, "loss": round(ep_l, 4), "dev_mae_med": m["mae_med"], "dev_mae_mean": m["mae_mean"], "dev_macro_ap": m["macro_ap"]})
        print(f"  [{tag}] ep {ep}/{epochs} loss={ep_l:.4f} | dev MAE(med/mean)={m['mae_med']:.4f}/{m['mae_mean']:.4f} MacroAP={m['macro_ap']:.4f}", flush=True)
        if m["mae_mean"] < best_mae:
            best_mae = m["mae_mean"]
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})

    model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    torch.save(best_state, CKPT_DIR / f"{tag}.pt")
    return model, history, time.time() - t0


def main():
    t0 = time.time()
    print("=== Stage 2B: Dual-Teacher Full6 Logits Caching & Reliability-Weighted KD ===", flush=True)

    train_20k = load_jsonl(DATA_A / "train_20k.jsonl")
    dev_1200 = load_jsonl(DATA_A / "dev_1200.jsonl")
    cal_prob_600 = load_jsonl(DATA_A / "cal_prob_600.jsonl")
    cal_risk_600 = load_jsonl(DATA_A / "cal_risk_600.jsonl")
    locked_1200 = load_jsonl(DATA_A / "locked_test_1200.jsonl")

    # 1. Cache Dual-Teacher Full6 Hot logits on train[:4000] + dev/cal/locked_test (7,600 pairs x 2 models)
    for mk in ["gemma4_e4b", "medgemma2_e4b"]:
        run_teacher_full6_cached(mk, "train4k", train_20k[:4000], chunk_size=1000)
        run_teacher_full6_cached(mk, "dev1200", dev_1200, chunk_size=600)
        run_teacher_full6_cached(mk, "cal_prob600", cal_prob_600, chunk_size=600)
        run_teacher_full6_cached(mk, "cal_risk600", cal_risk_600, chunk_size=600)
        run_teacher_full6_cached(mk, "locked1200", locked_1200, chunk_size=600)

    # 2. Load IU-Xray train_1500 + its ALREADY CACHED dual-teacher Full6 logits!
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

    # Assemble 21,500 hybrid training rows: [train_20k (first 4k have KD), iu_train_1500 (all 1.5k have KD)]
    all_train = train_20k + iu_train_1500
    n_tot = len(all_train)
    gt_all = np.array([r.get("gt_counts", r.get("gt_err6")) for r in all_train], dtype=np.float32)

    lg_g4 = np.zeros((n_tot, 6, 6), dtype=np.float32)
    lg_mg2 = np.zeros((n_tot, 6, 6), dtype=np.float32)
    valid_kd = np.zeros(n_tot, dtype=bool)
    lg_g4[:4000] = g4_m4k
    lg_mg2[:4000] = mg2_m4k
    valid_kd[:4000] = True
    lg_g4[20000:] = g4_iu
    lg_mg2[20000:] = mg2_iu
    valid_kd[20000:] = True

    w_g4, w_mg2, rel_stats = compute_reliability_weights(gt_all, lg_g4, lg_mg2, valid_kd)
    print(f"[Reliability Stats] {json.dumps(rel_stats)}", flush=True)

    # Original CREPE anchor on all_train (21.5k)
    tok = AutoTokenizer.from_pretrained("gihuncho/crepe-biomedbert", local_files_only=True)
    orig_crepe = BertForCategoryErrorRegression.from_pretrained("gihuncho/crepe-biomedbert", local_files_only=True).to(DEVICE).eval()
    orig_preds = infer_orig_crepe(orig_crepe, tok, all_train, batch_size=64, max_len=384)["cnt_mean"].astype(np.float32)
    del orig_crepe
    gc.collect()
    torch.cuda.empty_cache()

    ds = HybridKDDataset(all_train, orig_preds, lg_g4, lg_mg2, w_g4, w_mg2)

    # Load eval splits
    dev500_rows, _, _ = load_dev_500_all()
    rad_rows, _, _ = load_rad_100()
    mimic300_rows = json.loads((MIMIC_CACHE / "mimic_ext_300_prepped.json").read_text(encoding="utf-8"))
    for r in dev500_rows + rad_rows:
        if "reference_report" not in r:
            r["reference_report"] = r.get("ref_report", r.get("gt_report", r.get("reference", "")))
        if "candidate_report" not in r:
            r["candidate_report"] = r.get("cand_report", r.get("pred_report", r.get("candidate", "")))

    dev1200_gt = np.array([r["gt_counts"] for r in dev_1200], dtype=np.float64)
    bank_a_idx = [i for i, r in enumerate(dev_1200) if r["gen_family"] == "bank_A"]
    bank_b_idx = [i for i, r in enumerate(dev_1200) if r["gen_family"] == "bank_B"]
    rad_gt = np.array([r["gt_err6"] for r in rad_rows], dtype=np.float64)
    rad_gt_sig = np.array([r["gt_err6_sig"] for r in rad_rows], dtype=np.float64)
    mimic300_gt = np.array([r["gt_err6"] for r in mimic300_rows], dtype=np.float64)
    dev500_gt = np.array([r["gt_err6"] for r in dev500_rows], dtype=np.float64)

    summary = {"reliability_stats": rel_stats, "models": {}}

    for tag, mode in [
        ("Sup_Hybrid_21.5k", "none"),
        ("KD_Single_G4_21.5k", "single_g4"),
        ("KD_Dual_Rel_21.5k", "dual_rel"),
    ]:
        print(f"\n[Training {tag} (mode={mode})]...", flush=True)
        model, hist, elap = train_kd_model(tag, ds, dev_1200, dev1200_gt, tok, kd_mode=mode, gamma_kd=0.30, T_d=1.8, epochs=3)

        o_dev = infer_dist_crepe(model, tok, dev_1200, batch_size=32)
        o_cp = infer_dist_crepe(model, tok, cal_prob_600, batch_size=32)
        o_cr = infer_dist_crepe(model, tok, cal_risk_600, batch_size=32)
        o_lk = infer_dist_crepe(model, tok, locked_1200, batch_size=32)
        o_rad = infer_dist_crepe(model, tok, rad_rows, batch_size=32)
        o_m3 = infer_dist_crepe(model, tok, mimic300_rows, batch_size=32)
        o_d5 = infer_dist_crepe(model, tok, dev500_rows, batch_size=32)

        def sl(o, idxs):
            return {k: (v[idxs] if isinstance(v, np.ndarray) else v) for k, v in o.items()}

        res = {
            "train_sec": round(elap, 1),
            "history": hist,
            "dev_1200_all": eval_metrics(dev1200_gt, o_dev),
            "dev_1200_bankA": eval_metrics(dev1200_gt[bank_a_idx], sl(o_dev, bank_a_idx)),
            "dev_1200_bankB_isolated": eval_metrics(dev1200_gt[bank_b_idx], sl(o_dev, bank_b_idx)),
            "radevalx_100": eval_metrics(rad_gt, o_rad, gt_sig=rad_gt_sig),
            "mimic_300": eval_metrics(mimic300_gt, o_m3),
            "dev_500_iuxray": eval_metrics(dev500_gt, o_d5),
        }
        summary["models"][tag] = res
        print(
            f"  >>> [{tag}] dev1200 MAE={res['dev_1200_all']['mae_mean']:.4f}(med {res['dev_1200_all']['mae_med']:.4f}, BankB={res['dev_1200_bankB_isolated']['mae_mean']:.4f}) AP={res['dev_1200_all']['macro_ap']:.4f} | "
            f"Rad100 MAE={res['radevalx_100']['mae_mean']:.4f} tau={res['radevalx_100']['tau_b']:.4f} AP={res['radevalx_100']['macro_ap']:.4f} Cost5(m/q)={res['radevalx_100']['om_cost5_mean']:.3f}/{res['radevalx_100']['om_cost5_q833']:.3f} | "
            f"M300 MAE={res['mimic_300']['mae_mean']:.4f} AP={res['mimic_300']['macro_ap']:.4f} | d500 MAE={res['dev_500_iuxray']['mae_mean']:.4f}",
            flush=True,
        )

        # Save prediction pack for Stage 2C risk-controlled cascade
        pack = {}
        for sp_k, sp_o in [
            ("dev_1200", o_dev), ("cal_prob_600", o_cp), ("cal_risk_600", o_cr),
            ("locked_test_1200", o_lk), ("radevalx_100", o_rad), ("mimic_300", o_m3), ("dev_500", o_d5),
        ]:
            for ak in ("cnt_med", "cnt_mean", "cnt_q833", "prob_exist", "risk_pred", "probs", "entropy"):
                if ak in sp_o and isinstance(sp_o[ak], np.ndarray):
                    pack[f"{sp_k}__{ak}"] = sp_o[ak].astype(np.float32)
        np.savez_compressed(OUT_RES / f"preds_{tag}.npz", **pack)

        del model
        gc.collect()
        torch.cuda.empty_cache()

    summary["total_elapsed_sec"] = round(time.time() - t0, 1)
    out_p = OUT_RES / "stage2_kd_ablation.json"
    out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== STAGE 2B COMPLETE in {summary['total_elapsed_sec']}s -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
