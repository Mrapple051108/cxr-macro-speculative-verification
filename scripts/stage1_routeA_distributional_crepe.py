#!/usr/bin/env python3
"""
Stage 1 & 2A (Route A): Large-Scale Distributional CREPE-BiomedBERT Fine-Tuning & Anti-Shortcut Suite.
Runs on single V100-16GB (~20 min total):
  - Baseline A0: Frozen original gihuncho/crepe-biomedbert across dev_1200 (Bank A/B), RadEvalX 100, MIMIC-300, dev_500.
  - Anti-Shortcut Control: Cand-Only BiomedBERT (8k) -> computes exact neural Delta_pair = AP(Ref,Cand) - AP(Cand-only).
  - Scaling Curve: Multi-Task Distributional CREPE-v2 (6x6 discrete count logits + 6-cat presence + 6-cat risk head)
      trained on nested 2,000 -> 8,000 -> 20,000 MIMIC patient-disjoint pairs (Bank A ONLY!),
      with old-domain anchor retention loss (0.1 * L_retain) against frozen CREPE predictions.
  - Evaluates ALL 3 single-forward decisions:
      1. Standard Count (MedianDisc & Expected Value) -> MAE, OM MAE
      2. Continuous Ranking (Expected Value sum) -> Kendall tau_b, Spearman rho
      3. Asymmetric Risk Quantile F^{-1}(w/(1+w)) for w=2,5 -> Clinical OM Cost(1/2/5) & Report-level sigOM F1/Spec!
  - Saves full predictions + checkpoints for Stage 2 KD comparison & Risk-Controlled Cascade routing.

Output: results/v2_routeA/stage1_supervised_scaling.json
"""
from __future__ import annotations

import copy
import gc
import json
import math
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
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

sys.path.insert(0, str(PROJ / "repos" / "crepe"))
sys.path.insert(0, str(PROJ / "src"))
sys.path.insert(0, str(PROJ / "scripts"))

from crepe.models import BertForCategoryErrorRegression
from p2_round3_final_audit import report_level_om_detection
from run_unified_3models_suite import load_dev_500_all, load_rad_100

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_A = PROJ / "data" / "v2_large_scale" / "routeA"
MIMIC_CACHE = PROJ / "data" / "cache" / "mimic_ext"
OUT_RES = PROJ / "results" / "v2_routeA"
CKPT_DIR = PROJ / "models" / "checkpoints" / "v2_routeA"
OUT_RES.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)

CATS = ["FP", "OM", "LOC", "SEV", "FC", "OC"]


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def seed_all(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class PairDataset(Dataset):
    def __init__(self, rows: list[dict], orig_crepe_preds: np.ndarray | None = None, cand_only: bool = False):
        self.rows = rows
        self.orig = orig_crepe_preds
        self.cand_only = cand_only

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        ref = "" if self.cand_only else r["reference_report"]
        cand = r["candidate_report"]
        gt = r.get("gt_counts", r.get("gt_err6"))
        item = {
            "ref": ref,
            "cand": cand,
            "gt": np.clip(np.asarray(gt, dtype=np.float32), 0.0, 5.0),
        }
        if self.orig is not None:
            item["orig_pred"] = np.asarray(self.orig[idx], dtype=np.float32)
        return item


def make_collate(tok, max_len: int = 384, cand_only: bool = False):
    def collate(batch):
        cands = [b["cand"] for b in batch]
        if cand_only:
            enc = tok(cands, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        else:
            refs = [b["ref"] for b in batch]
            enc = tok(refs, cands, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        enc["gt"] = torch.tensor(np.stack([b["gt"] for b in batch]), dtype=torch.float32)
        if "orig_pred" in batch[0]:
            enc["orig_pred"] = torch.tensor(np.stack([b["orig_pred"] for b in batch]), dtype=torch.float32)
        return enc
    return collate


class DistributionalCREPE(nn.Module):
    """Multi-Task Distributional System-1 upgraded from gihuncho/crepe-biomedbert (110M)."""

    def __init__(self, bert_encoder: nn.Module, hidden_size: int = 768, dropout: float = 0.1):
        super().__init__()
        self.bert = bert_encoder
        self.drop = nn.Dropout(dropout)
        self.count_dist_head = nn.Linear(hidden_size, 6 * 6)  # 6 categories x 6 bins (0..5)
        self.exist_head = nn.Linear(hidden_size, 6)           # direct existence logits
        self.risk_head = nn.Linear(hidden_size, 6)            # predicted per-cat error magnitude (uncertainty)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids
        out = self.bert(**kwargs)
        pooled = out.pooler_output if getattr(out, "pooler_output", None) is not None else out.last_hidden_state[:, 0]
        h = self.drop(pooled)
        dist_logits = self.count_dist_head(h).view(-1, 6, 6)
        exist_logits = self.exist_head(h)
        risk_pred = F.softplus(self.risk_head(h))
        return dist_logits, exist_logits, risk_pred


def compute_dist_loss(dist_logits, exist_logits, risk_pred, gt, orig_pred=None, alpha_ord=0.3, beta_ex=0.5, zeta_ret=0.1):
    # All loss calculations in FP32 for numerical stability on V100
    dl = dist_logits.float()
    el = exist_logits.float()
    rp = risk_pred.float()
    y_int = gt.long().clamp(0, 5)
    y_flt = gt.float()

    # 1. Discrete cross-entropy count loss
    l_count = F.cross_entropy(dl.reshape(-1, 6), y_int.reshape(-1))

    # 2. Ordinal CDF squared error loss (preserves count ordering!)
    probs = F.softmax(dl, dim=-1)  # [B, 6, 6]
    cdf = torch.cumsum(probs, dim=-1)[:, :, :5]  # [B, 6, 5] for k=0..4
    ks = torch.arange(5, device=dl.device).view(1, 1, 5)
    target_cdf = (y_int.unsqueeze(-1) <= ks).float()
    l_ord = F.mse_loss(cdf, target_cdf)

    # 3. Existence BCE + consistency with 1 - p(k=0)
    y_bin = (y_flt > 0).float()
    l_exist = F.binary_cross_entropy_with_logits(el, y_bin)
    p_ex_from_dist = 1.0 - probs[:, :, 0]
    l_consist = F.mse_loss(torch.sigmoid(el), p_ex_from_dist.detach())

    # 4. Calibrated risk head: predict per-cat |E[Y] - y|
    bins = torch.arange(6, device=dl.device, dtype=torch.float32).view(1, 1, 6)
    exp_cnt = (probs * bins).sum(dim=-1)
    abs_err = torch.abs(exp_cnt.detach() - y_flt)
    l_risk = F.smooth_l1_loss(rp, abs_err)

    # 5. Old-domain retention regularizer toward original CREPE on zero-error / low-count regions
    l_ret = torch.tensor(0.0, device=dl.device)
    if orig_pred is not None and zeta_ret > 0:
        l_ret = F.smooth_l1_loss(exp_cnt, orig_pred.float().clamp(0.0, 5.0))

    total = l_count + alpha_ord * l_ord + beta_ex * l_exist + 0.1 * l_consist + 0.2 * l_risk + zeta_ret * l_ret
    return total


@torch.no_grad()
def infer_orig_crepe(crepe_model, tok, rows: list[dict], batch_size: int = 32, max_len: int = 384):
    crepe_model.eval()
    preds_all, pres_all = [], []
    t0 = time.perf_counter()
    for i in range(0, len(rows), batch_size):
        sub = rows[i : i + batch_size]
        enc = tok(
            [r["reference_report"] for r in sub],
            [r["candidate_report"] for r in sub],
            padding=True, truncation=True, max_length=max_len, return_tensors="pt",
        ).to(DEVICE)
        with torch.cuda.amp.autocast(enabled=True):
            o = crepe_model(**enc, output_hidden_states=True)
            preds = torch.cat(o.all_logits, dim=-1).clamp(min=0.0)
            pooled = o.hidden_states[-1][:, 0, :]
            pp = torch.sigmoid(torch.cat([h(pooled) for h in crepe_model.error_presence], dim=-1))
        preds_all.append(preds.float().cpu().numpy())
        pres_all.append(pp.float().cpu().numpy())
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    preds_np = np.vstack(preds_all)
    pres_np = np.vstack(pres_all)
    # Use Poisson existence probability to match paper A0_CREPE baseline cleanly
    pois_p = 1.0 - np.exp(-np.clip(preds_np, 0.0, 10.0))
    return {
        "cnt_med": preds_np,
        "cnt_mean": preds_np,
        "cnt_q833": preds_np,  # scalar model has no quantile head
        "prob_exist": pois_p,
        "prob_head": pres_np,
        "risk_pred": np.abs(preds_np),
        "ms_per_pair": dt_ms / max(1, len(rows)),
    }


@torch.no_grad()
def infer_dist_crepe(model: DistributionalCREPE, tok, rows: list[dict], batch_size: int = 32, max_len: int = 384, cand_only: bool = False, shuffle_ref: bool = False):
    model.eval()
    probs_all, exist_all, risk_all = [], [], []
    refs_list = [r["reference_report"] for r in rows]
    if shuffle_ref:
        rng = np.random.default_rng(999)
        perm = rng.permutation(len(refs_list))
        refs_list = [refs_list[j] for j in perm]

    t0 = time.perf_counter()
    for i in range(0, len(rows), batch_size):
        sub = rows[i : i + batch_size]
        cands = [r["candidate_report"] for r in sub]
        if cand_only:
            enc = tok(cands, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(DEVICE)
        else:
            enc = tok(refs_list[i : i + batch_size], cands, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(DEVICE)
        with torch.cuda.amp.autocast(enabled=True):
            dl, el, rp = model(enc["input_ids"], enc["attention_mask"], enc.get("token_type_ids"))
        probs_all.append(F.softmax(dl.float(), dim=-1).cpu().numpy())
        exist_all.append(torch.sigmoid(el.float()).cpu().numpy())
        risk_all.append(rp.float().cpu().numpy())
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt_ms = (time.perf_counter() - t0) * 1000.0

    probs = np.vstack(probs_all)  # [N, 6, 6]
    exist_head = np.vstack(exist_all)
    risk = np.vstack(risk_all)
    cdf = np.cumsum(probs, axis=-1)
    bins = np.arange(6, dtype=np.float64)[None, None, :]

    cnt_mean = (probs * bins).sum(axis=-1)
    cnt_med = (cdf < 0.5).sum(axis=-1).astype(np.float64)
    cnt_q667 = (cdf < (2.0 / 3.0)).sum(axis=-1).astype(np.float64)
    cnt_q833 = (cdf < (5.0 / 6.0)).sum(axis=-1).astype(np.float64)
    prob_dist = 1.0 - probs[:, :, 0]
    prob_blend = 0.5 * prob_dist + 0.5 * exist_head
    ent = -np.sum(np.clip(probs, 1e-8, 1.0) * np.log(np.clip(probs, 1e-8, 1.0)), axis=-1)

    return {
        "probs": probs,
        "cnt_med": cnt_med,
        "cnt_mean": cnt_mean,
        "cnt_q667": cnt_q667,
        "cnt_q833": cnt_q833,
        "prob_exist": prob_blend,
        "prob_dist": prob_dist,
        "prob_head": exist_head,
        "risk_pred": risk,
        "entropy": ent,
        "ms_per_pair": dt_ms / max(1, len(rows)),
    }


def eval_metrics(gt: np.ndarray, out: dict, gt_sig: np.ndarray | None = None) -> dict:
    gt = np.asarray(gt, dtype=np.float64)
    cnt_med = out["cnt_med"]
    cnt_mean = out["cnt_mean"]
    cnt_q833 = out["cnt_q833"]
    prob = np.clip(out["prob_exist"], 1e-6, 1.0 - 1e-6)

    mae_med = float(np.mean(np.abs(cnt_med - gt)))
    mae_mean = float(np.mean(np.abs(cnt_mean - gt)))
    om_mae_med = float(np.mean(np.abs(cnt_med[:, 1] - gt[:, 1])))
    om_mae_mean = float(np.mean(np.abs(cnt_mean[:, 1] - gt[:, 1])))

    # Asymmetric OM costs: Cost(w) = E[e+] + w * E[e-]
    def asym_cost(pred_om, gt_om, w):
        ep = np.maximum(0.0, pred_om - gt_om)
        em = np.maximum(0.0, gt_om - pred_om)
        return float(np.mean(ep) + w * np.mean(em))

    gt_tot = gt.sum(axis=1)
    rnk_tot = cnt_mean.sum(axis=1)
    tau = float(kendalltau(rnk_tot, gt_tot).statistic) if np.std(rnk_tot) > 1e-9 else 0.0
    rho = float(spearmanr(rnk_tot, gt_tot).statistic) if np.std(rnk_tot) > 1e-9 else 0.0

    y_bin = (gt > 0).astype(int)
    aps, f1s = [], []
    per_cat_ap = {}
    for c, name in enumerate(CATS):
        yc, pc = y_bin[:, c], prob[:, c]
        if 0 < yc.sum() < len(yc):
            ap = float(average_precision_score(yc, pc))
            aps.append(ap)
            per_cat_ap[name] = round(ap, 4)
        else:
            per_cat_ap[name] = None
        f1s.append(float(f1_score(yc, (pc >= 0.5).astype(int), zero_division=0)))

    micro_ap = float(average_precision_score(y_bin.ravel(), prob.ravel()))
    macro_ap = float(np.mean(aps)) if aps else 0.0
    micro_f1 = float(f1_score(y_bin.ravel(), (prob >= 0.5).astype(int).ravel(), zero_division=0))
    macro_f1 = float(np.mean(f1s))
    brier = float(np.mean((prob - y_bin) ** 2))
    nll = float(-np.mean(y_bin * np.log(prob) + (1 - y_bin) * np.log(1 - prob)))

    res = {
        "mae_med": round(mae_med, 5),
        "mae_mean": round(mae_mean, 5),
        "om_mae_med": round(om_mae_med, 5),
        "om_mae_mean": round(om_mae_mean, 5),
        "om_cost5_med": round(asym_cost(cnt_med[:, 1], gt[:, 1], 5.0), 4),
        "om_cost5_mean": round(asym_cost(cnt_mean[:, 1], gt[:, 1], 5.0), 4),
        "om_cost5_q833": round(asym_cost(cnt_q833[:, 1], gt[:, 1], 5.0), 4),
        "tau_b": round(tau, 4),
        "rho": round(rho, 4),
        "macro_ap": round(macro_ap, 4),
        "micro_ap": round(micro_ap, 4),
        "per_cat_ap": per_cat_ap,
        "macro_f1_t05": round(macro_f1, 4),
        "micro_f1_t05": round(micro_f1, 4),
        "brier": round(brier, 5),
        "nll": round(nll, 5),
        "ms_per_pair": round(out["ms_per_pair"], 3),
    }
    if gt_sig is not None:
        res["sig_om_det_cnt"] = report_level_om_detection(gt_sig[:, 1], cnt_mean[:, 1], thresh=0.5)
        res["sig_om_det_prob"] = report_level_om_detection(gt_sig[:, 1], prob[:, 1], thresh=0.5)
    return res


def train_one(
    tag: str,
    train_rows: list[dict],
    train_orig: np.ndarray,
    dev_rows: list[dict],
    dev_gt: np.ndarray,
    tok,
    cand_only: bool = False,
    epochs: int = 3,
    batch_size: int = 16,
    grad_accum: int = 2,
    lr_enc: float = 2e-5,
    lr_head: float = 1e-4,
    zeta_ret: float = 0.1,
    seed: int = 42,
):
    seed_all(seed)
    t_start = time.time()
    base = BertForCategoryErrorRegression.from_pretrained("gihuncho/crepe-biomedbert", local_files_only=True)
    model = DistributionalCREPE(base.bert, hidden_size=base.config.hidden_size).to(DEVICE)
    del base

    ds = PairDataset(train_rows, train_orig, cand_only=cand_only)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True,
                    collate_fn=make_collate(tok, max_len=384, cand_only=cand_only))

    enc_params = list(model.bert.parameters())
    head_params = list(model.count_dist_head.parameters()) + list(model.exist_head.parameters()) + list(model.risk_head.parameters())
    opt = torch.optim.AdamW(
        [{"params": enc_params, "lr": lr_enc}, {"params": head_params, "lr": lr_head}],
        weight_decay=0.01,
    )
    total_steps = max(1, (len(dl) // grad_accum) * epochs)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=int(0.08 * total_steps), num_training_steps=total_steps)
    scaler = torch.cuda.amp.GradScaler(enabled=True)

    best_mae = 999.0
    best_state = None
    history = []

    for ep in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        opt.zero_grad(set_to_none=True)
        for step, batch in enumerate(dl, 1):
            inp = batch["input_ids"].to(DEVICE, non_blocking=True)
            att = batch["attention_mask"].to(DEVICE, non_blocking=True)
            tti = batch.get("token_type_ids")
            if tti is not None:
                tti = tti.to(DEVICE, non_blocking=True)
            gt_b = batch["gt"].to(DEVICE, non_blocking=True)
            orig_b = batch["orig_pred"].to(DEVICE, non_blocking=True) if "orig_pred" in batch else None

            with torch.cuda.amp.autocast(enabled=True):
                dl_o, el_o, rp_o = model(inp, att, tti)
            loss = compute_dist_loss(dl_o, el_o, rp_o, gt_b, orig_b, zeta_ret=0.0 if cand_only else zeta_ret) / grad_accum
            scaler.scale(loss).backward()
            running_loss += loss.item() * grad_accum

            if step % grad_accum == 0 or step == len(dl):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()

        # Evaluate on dev_1200 after each epoch
        dev_out = infer_dist_crepe(model, tok, dev_rows, batch_size=32, max_len=384, cand_only=cand_only)
        m = eval_metrics(dev_gt, dev_out)
        ep_loss = running_loss / max(1, len(dl))
        history.append({"epoch": ep, "loss": round(ep_loss, 4), "dev_mae_med": m["mae_med"], "dev_mae_mean": m["mae_mean"], "dev_macro_ap": m["macro_ap"]})
        print(f"  [{tag}] ep {ep}/{epochs} loss={ep_loss:.4f} | dev MAE(med/mean)={m['mae_med']:.4f}/{m['mae_mean']:.4f} MacroAP={m['macro_ap']:.4f} MicroAP={m['micro_ap']:.4f}", flush=True)
        if m["mae_mean"] < best_mae:
            best_mae = m["mae_mean"]
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})

    model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    ckpt_p = CKPT_DIR / f"{tag}.pt"
    torch.save(best_state, ckpt_p)
    elapsed = time.time() - t_start
    print(f"  [{tag}] Done in {elapsed:.1f}s -> best dev MAE(mean)={best_mae:.4f} saved to {ckpt_p.name}", flush=True)
    return model, history, elapsed


def main():
    t0 = time.time()
    print(f"=== Stage 1 & 2A: Route A Distributional CREPE Scaling on {DEVICE} ===", flush=True)
    tok = AutoTokenizer.from_pretrained("gihuncho/crepe-biomedbert", local_files_only=True)

    # Load all datasets
    train_20k = load_jsonl(DATA_A / "train_20k.jsonl")
    dev_1200 = load_jsonl(DATA_A / "dev_1200.jsonl")
    cal_prob_600 = load_jsonl(DATA_A / "cal_prob_600.jsonl")
    cal_risk_600 = load_jsonl(DATA_A / "cal_risk_600.jsonl")
    locked_1200 = load_jsonl(DATA_A / "locked_test_1200.jsonl")

    dev500_rows, _, _ = load_dev_500_all()
    rad_rows, _, _ = load_rad_100()
    mimic300_rows = json.loads((MIMIC_CACHE / "mimic_ext_300_prepped.json").read_text(encoding="utf-8"))

    # Normalize text field names for dev_500 and rad_100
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

    # Step 0: Frozen original CREPE baseline + cache orig predictions on train_20k for retention regularizer!
    print("\n[Step 0] Running frozen original CREPE-BiomedBERT across all splits & train_20k...", flush=True)
    orig_crepe = BertForCategoryErrorRegression.from_pretrained("gihuncho/crepe-biomedbert", local_files_only=True).to(DEVICE).eval()
    tr20k_orig_out = infer_orig_crepe(orig_crepe, tok, train_20k, batch_size=64, max_len=384)
    tr20k_orig_preds = tr20k_orig_out["cnt_mean"]

    def eval_all_splits(model_obj, is_orig=False, cand_only=False, tag=""):
        fn = (lambda rs, **kw: infer_orig_crepe(model_obj, tok, rs, batch_size=32, max_len=384)) if is_orig else \
             (lambda rs, **kw: infer_dist_crepe(model_obj, tok, rs, batch_size=32, max_len=384, cand_only=cand_only, **kw))

        o_dev = fn(dev_1200)
        o_rad = fn(rad_rows)
        o_m300 = fn(mimic300_rows)
        o_d500 = fn(dev500_rows)

        # Bank A vs Bank B generator isolation on dev_1200!
        def slice_out(o, idxs):
            return {k: (v[idxs] if isinstance(v, np.ndarray) else v) for k, v in o.items()}

        res = {
            "dev_1200_all": eval_metrics(dev1200_gt, o_dev),
            "dev_1200_bankA": eval_metrics(dev1200_gt[bank_a_idx], slice_out(o_dev, bank_a_idx)),
            "dev_1200_bankB_isolated": eval_metrics(dev1200_gt[bank_b_idx], slice_out(o_dev, bank_b_idx)),
            "radevalx_100": eval_metrics(rad_gt, o_rad, gt_sig=rad_gt_sig),
            "mimic_300": eval_metrics(mimic300_gt, o_m300),
            "dev_500_iuxray": eval_metrics(dev500_gt, o_d500),
        }
        # Save predictions on cal_prob_600, cal_risk_600, dev_1200, rad_100, mimic_300, locked_1200 for Stage 2 routing!
        if tag in ("A0_OrigCREPE", "Sup_8k", "Sup_20k"):
            o_cp = fn(cal_prob_600)
            o_cr = fn(cal_risk_600)
            o_lk = fn(locked_1200)
            save_pack = {}
            for sp_k, sp_o in [
                ("dev_1200", o_dev), ("cal_prob_600", o_cp), ("cal_risk_600", o_cr),
                ("locked_test_1200", o_lk), ("radevalx_100", o_rad), ("mimic_300", o_m300), ("dev_500", o_d500),
            ]:
                for arr_k in ("cnt_med", "cnt_mean", "cnt_q833", "prob_exist", "risk_pred", "probs", "entropy"):
                    if arr_k in sp_o and isinstance(sp_o[arr_k], np.ndarray):
                        save_pack[f"{sp_k}__{arr_k}"] = sp_o[arr_k].astype(np.float32)
            np.savez_compressed(OUT_RES / f"preds_{tag}.npz", **save_pack)
            if not is_orig and not cand_only and tag == "Sup_20k":
                o_shuf = infer_dist_crepe(model_obj, tok, dev_1200, batch_size=32, max_len=384, shuffle_ref=True)
                res["dev_1200_ref_shuffled_control"] = eval_metrics(dev1200_gt, o_shuf)
        return res

    summary = {"models": {}}
    summary["models"]["A0_OrigCREPE"] = eval_all_splits(orig_crepe, is_orig=True, tag="A0_OrigCREPE")
    del orig_crepe
    gc.collect()
    torch.cuda.empty_cache()

    a0 = summary["models"]["A0_OrigCREPE"]
    print(f"  [A0_OrigCREPE] dev1200 MAE={a0['dev_1200_all']['mae_mean']:.4f} (BankB={a0['dev_1200_bankB_isolated']['mae_mean']:.4f}) AP={a0['dev_1200_all']['macro_ap']:.4f} | Rad100 MAE={a0['radevalx_100']['mae_mean']:.4f} Cost5={a0['radevalx_100']['om_cost5_mean']:.3f} | MIMIC300 MAE={a0['mimic_300']['mae_mean']:.4f}", flush=True)

    # Step 1: Anti-shortcut Cand-only neural control (8k)
    print("\n[Step 1] Training Anti-Shortcut Cand-Only Neural Control (8k)...", flush=True)
    m_cand, hist_cand, t_cand = train_one("CandOnly_8k", train_20k[:8000], tr20k_orig_preds[:8000], dev_1200, dev1200_gt, tok, cand_only=True, epochs=3)
    summary["models"]["CandOnly_8k"] = eval_all_splits(m_cand, cand_only=True, tag="CandOnly_8k")
    summary["models"]["CandOnly_8k"]["train_sec"] = round(t_cand, 1)
    del m_cand
    gc.collect()
    torch.cuda.empty_cache()

    # Step 2: Nested Scaling Curve (2k -> 8k -> 20k)
    for tag, n_tr in [("Sup_2k", 2000), ("Sup_8k", 8000), ("Sup_20k", 20000)]:
        print(f"\n[Scaling {tag}] Training Distributional CREPE-v2 on {n_tr} MIMIC pairs...", flush=True)
        model, hist, elapsed = train_one(tag, train_20k[:n_tr], tr20k_orig_preds[:n_tr], dev_1200, dev1200_gt, tok, cand_only=False, epochs=3)
        res = eval_all_splits(model, cand_only=False, tag=tag)
        res["train_sec"] = round(elapsed, 1)
        res["history"] = hist
        summary["models"][tag] = res
        print(
            f"  >>> [{tag}] dev1200 MAE(med/mean)={res['dev_1200_all']['mae_med']:.4f}/{res['dev_1200_all']['mae_mean']:.4f} "
            f"(BankB={res['dev_1200_bankB_isolated']['mae_mean']:.4f}) MacroAP={res['dev_1200_all']['macro_ap']:.4f} | "
            f"Rad100 MAE={res['radevalx_100']['mae_mean']:.4f} OM_Cost5(med/q833)={res['radevalx_100']['om_cost5_med']:.3f}/{res['radevalx_100']['om_cost5_q833']:.3f} | "
            f"MIMIC300 MAE={res['mimic_300']['mae_mean']:.4f} AP={res['mimic_300']['macro_ap']:.4f} | "
            f"dev500 MAE={res['dev_500_iuxray']['mae_mean']:.4f}",
            flush=True,
        )
        del model
        gc.collect()
        torch.cuda.empty_cache()

    # Compute exact neural Delta_pair = AP(Ref,Cand) - AP(Cand-only) at 8k
    ap_pair = summary["models"]["Sup_8k"]["dev_1200_all"]["macro_ap"]
    ap_cand = summary["models"]["CandOnly_8k"]["dev_1200_all"]["macro_ap"]
    summary["anti_shortcut_delta_pair_8k"] = {
        "pair_macro_ap": ap_pair,
        "cand_only_macro_ap": ap_cand,
        "delta_pair_macro_ap": round(ap_pair - ap_cand, 4),
        "pair_micro_ap": summary["models"]["Sup_8k"]["dev_1200_all"]["micro_ap"],
        "cand_only_micro_ap": summary["models"]["CandOnly_8k"]["dev_1200_all"]["micro_ap"],
        "delta_pair_micro_ap": round(summary["models"]["Sup_8k"]["dev_1200_all"]["micro_ap"] - summary["models"]["CandOnly_8k"]["dev_1200_all"]["micro_ap"], 4),
    }
    summary["total_elapsed_sec"] = round(time.time() - t0, 1)

    out_p = OUT_RES / "stage1_supervised_scaling.json"
    out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== ALL STAGE 1 & 2A COMPLETE in {summary['total_elapsed_sec']}s -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
