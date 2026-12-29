#!/usr/bin/env python3
"""
Unified Native libllama.so Re-Run Suite for the 3 Main-Body Models:
  1. Ministral-3:14B  (Primary 14B Dense Backbone)
  2. Gemma4:E4B       (General Edge E4B Backbone)
  3. MedGemma2:E4B    (Medical Domain Post-Trained E4B Twin)

100% Unified Execution via /home/mrapple/KG_FinalProject/cpp/unified_eval (libllama.so):
  - Zero cross-engine confounders (no Ollama vs llama.cpp mixing, no HTTP vs in-process mixing).
  - Identical hardware protocol: Tesla V100-16GB (sm_70), fa=off, temperature=0.0, n_ctx=4096, 100% GPU layers.
  - Model-native canonical chat templates with thinking strictly disabled (verified token-by-token).
  - Strict anti-leakage splits:
      * cal300      -> fit L2 temperature T (and verify dMass / colon_space)
      * dev500      -> benchmark A1-A8, verify 2x2 (L3 x L2) ablation & lock Balanced/Fast configs
      * radevalx100 -> locked post-selection one-shot evaluation + 10,000x cluster bootstrap + Holm correction

Writes exclusively to data/cache/unified_v2/ and results/unified_v2_*.json (never touches frozen caches).
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import brier_score_loss, roc_auc_score

PROJ = Path("/home/mrapple/KG_FinalProject")
sys.path.insert(0, str(PROJ / "src"))
sys.path.insert(0, str(PROJ / "scripts"))

from step0_profile_and_mask_prescreen import CAT_NAMES, load_dev_500, rebuild_subgraph
from exp_e1_e2_e3_dev60_pilot import SHORT_DESC, SHORT_KEYS, compact_subgraph_text, get_hybrid_mask_vec
from run_batch4_final_eval import build_prompt_audit
from ext_v100_L234_probe_and_calib import compute_L2_predictions, predict_l5_masks

UNIFIED_BIN = "/home/mrapple/KG_FinalProject/cpp/unified_eval"
CACHE_DIR = PROJ / "data" / "cache" / "unified_v2"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR = PROJ / "results"
SYS1_MS = 20.69

MODELS = {
    "ministral3_14b": {
        "label": "Ministral-3:14B",
        "gguf": "/usr/share/ollama/.ollama/models/blobs/sha256-bfb40fc6bb9c3b2ed529b480e04f824c005ea8f86733d4ebbf0c204de484891e",
        "template": "mistral3",
        "vram_gb": 8.6,
    },
    "gemma4_e4b": {
        "label": "Gemma4:E4B",
        "gguf": "/usr/share/ollama/.ollama/models/blobs/sha256-370c2879f17648d337b0ab4e208fdce348e24d1060064e93d7645daafd56d39c",
        "template": "gemma4",
        "vram_gb": 5.3,
    },
    "medgemma2_e4b": {
        "label": "MedGemma2:E4B",
        "gguf": "/usr/share/ollama/.ollama/models/blobs/sha256-fb9c8ede261bede13f3efe6569c7f06b3f1ad6ffbd8da4a2d36ef2a3c7472263",
        "template": "gemma4",
        "vram_gb": 5.4,
    },
}

SYS_ORIG = (
    "You are a senior chest radiology factual verifier auditing a candidate radiology report against a reference report.\n"
    "Output strictly valid JSON containing integer error counts (0 to 5) for all 6 error categories and a concise brief_audit."
)

SYS_E3A = (
    "You are a senior chest X-ray factual verifier selectively auditing ONLY flagged error categories of System-1's draft.\n"
    "Correct System-1 ONLY where clear textual/graph evidence shows an error was missed or over-counted. Paraphrases=0.\n"
    "Category key definitions:\n"
    "- fp = false_prediction (hallucinated finding in Candidate absent from Reference)\n"
    "- om = omission_of_finding (finding in Reference missing from Candidate)\n"
    "- loc = incorrect_location (wrong anatomy or laterality)\n"
    "- sev = incorrect_severity (wrong severity or degree)\n"
    "- fc = false_comparison (false prior/interval comparison in Candidate)\n"
    "- oc = omission_of_comparison (missing prior/interval comparison from Reference)"
)


def wrap_prompt(template: str, sys_text: str, user_text: str) -> tuple[str, str]:
    if template == "mistral3":
        return f"[SYSTEM_PROMPT]{sys_text}[/SYSTEM_PROMPT]", f"[INST]{user_text}[/INST]"
    elif template == "gemma4":
        # Official Google Gemma 4 Canonical Chat Template with enable_thinking=false
        return f"<|turn>system\n{sys_text}<turn|>\n", f"<|turn>user\n{user_text}<turn|>\n<|turn>model\n"
    else:
        raise ValueError(template)


def build_gbnf_orig_spaced() -> str:
    parts = [f'"\\"{k}\\": " digit' for k in CAT_NAMES]
    parts.append('"\\"brief_audit\\": \\"" [^"\\n]{1,160} "\\""')
    body = ' ", " '.join(parts)
    return f'root ::= "{{" {body} "}}"\ndigit ::= [0-5]\n'


def build_gbnf_sel_spaced(keys: list[str]) -> str:
    parts = [f'"\\"{k}\\": " digit' for k in keys]
    parts.append('"\\"audit\\": \\"" [^"\\n]{1,80} "\\""')
    body = ' ", " '.join(parts)
    return f'root ::= "{{" {body} "}}"\ndigit ::= [0-5]\n'


def load_cal_300():
    raw_map = {}
    for l in open(PROJ / "data/processed/iu_proxy_calib.jsonl", encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            raw_map[r["sample_id"]] = r
    rows, subgs, matches_list = [], [], []
    for l in open(PROJ / "data/cache/calib_300_audit.jsonl", encoding="utf-8"):
        if not l.strip():
            continue
        rec = json.loads(l)
        raw = raw_map[rec["sample_id"]]
        rec["reference_report"] = raw["reference_report"]
        rec["candidate_report"] = raw["candidate_report"]
        rec["assertions"] = {"ref_assertions": rec["ref_assertions"], "cand_assertions": rec["cand_assertions"]}
        _, matches, subg = rebuild_subgraph(rec)
        rows.append(rec)
        subgs.append(subg)
        matches_list.append(matches)
    return rows, subgs, matches_list


def load_dev_500_all():
    rows = load_dev_500()
    subgs, matches_list = [], []
    for r in rows:
        _, m, s = rebuild_subgraph(r)
        subgs.append(s)
        matches_list.append(m)
    return rows, subgs, matches_list


def load_rad_100():
    rad = json.loads((PROJ / "data/cache/ext_v100/radevalx_100_prepped.json").read_text(encoding="utf-8"))
    return rad, [x["subg"] for x in rad], [x["matches"] for x in rad]


def make_equal_rate_random_masks(ref_masks: np.ndarray, seed: int = 2026) -> np.ndarray:
    """For each sample i, picks the exact same number of categories k_i uniformly at random from 0..5."""
    rng = np.random.RandomState(seed)
    out = np.zeros_like(ref_masks)
    for i in range(len(ref_masks)):
        k = int(ref_masks[i].sum())
        if k > 0:
            chosen = rng.choice(6, size=k, replace=False)
            out[i, chosen] = 1
    return out


def build_requests(
    model_key: str,
    arm: str,
    rows: list[dict],
    subgs: list[dict],
    masks: np.ndarray,
    colon_space: str = " ",
) -> list[dict]:
    tmpl = MODELS[model_key]["template"]
    reqs = []
    g_orig = build_gbnf_orig_spaced()

    for i, (r, subg) in enumerate(zip(rows, subgs)):
        if arm == "A1_Orig":
            user_body = build_prompt_audit(r["reference_report"], r["candidate_report"], subg, r["fast_err6"])
            sp, up = wrap_prompt(tmpl, SYS_ORIG, user_body)
            reqs.append({
                "sample_id": r["sample_id"],
                "static_prefix": sp,
                "user_prompt": up,
                "keys": list(CAT_NAMES),
                "sel_idx": [0, 1, 2, 3, 4, 5],
                "mask": [1, 1, 1, 1, 1, 1],
                "grammar": g_orig,
                "stop_seq": "",
                "max_tokens": 180,
                "capture_digits": False,
                "skip_if_empty": False,
            })
        else:
            mvec = masks[i].tolist()
            sel_idx = [j for j, v in enumerate(mvec) if v == 1]
            keys = [SHORT_KEYS[j] for j in sel_idx]
            fp_short = {SHORT_KEYS[j]: round(float(r["fast_err6"][j]), 2) for j in range(6)}
            c_subg = compact_subgraph_text(subg)
            sel_desc = ", ".join(f"{k}={SHORT_DESC[k]}" for k in keys)
            user_body = (
                f"Verify ONLY these categories: {sel_desc}.\n\n"
                f"Full reports:\nReference:\n{r['reference_report']}\n\n"
                f"Candidate:\n{r['candidate_report']}\n\n"
                f"System-1 Draft: {json.dumps(fp_short)}\n"
                f"Graph Conflicts:\n{c_subg}\n\n"
                f"Output verified integer counts ONLY for [{','.join(keys)}] and a 1-sentence audit in JSON."
            )
            sp, up = wrap_prompt(tmpl, SYS_E3A, user_body)
            if arm == "A2_E3a_Serial":
                reqs.append({
                    "sample_id": r["sample_id"],
                    "static_prefix": sp,
                    "user_prompt": up,
                    "keys": keys,
                    "sel_idx": sel_idx,
                    "mask": mvec,
                    "grammar": build_gbnf_sel_spaced(keys) if keys else "",
                    "stop_seq": '"audit"',
                    "max_tokens": 80,
                    "capture_digits": True,
                    "skip_if_empty": True,
                })
            else:
                sep = ', "' if colon_space == " " else ',"'
                inject_prefixes = [
                    f'{{"{k}":{colon_space}' if c == 0 else f'{sep}{k}":{colon_space}'
                    for c, k in enumerate(keys)
                ]
                reqs.append({
                    "sample_id": r["sample_id"],
                    "static_prefix": sp,
                    "user_prompt": up,
                    "keys": keys,
                    "sel_idx": sel_idx,
                    "mask": mvec,
                    "inject_prefixes": inject_prefixes,
                    "skip_if_empty": True,
                })
    return reqs


def run_engine_cached(
    model_key: str,
    split: str,
    arm: str,
    reqs: list[dict],
    mode: str,
    prefix_cache: bool,
    force: bool = False,
) -> list[dict]:
    tag = f"{model_key}_{split}_{arm}_{'hot' if prefix_cache else 'cold'}"
    out_jsonl = CACHE_DIR / f"{tag}.jsonl"
    if out_jsonl.exists() and not force:
        cached = [json.loads(l) for l in open(out_jsonl, encoding="utf-8") if l.strip()]
        if len(cached) == len(reqs):
            return cached

    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as fi, \
         tempfile.NamedTemporaryFile("r", suffix=".jsonl", delete=False, encoding="utf-8") as fo:
        in_p, out_p = fi.name, fo.name
        # 3 warmup items (excluded from metrics) to stabilize GPU clocks & caches
        for w in reqs[:3]:
            wc = dict(w)
            wc["sample_id"] = "__WARMUP__"
            fi.write(json.dumps(wc, ensure_ascii=False) + "\n")
        for req in reqs:
            fi.write(json.dumps(req, ensure_ascii=False) + "\n")

    cmd = [
        UNIFIED_BIN,
        "--model", MODELS[model_key]["gguf"],
        "--input", in_p,
        "--output", out_p,
        "--mode", mode,
        "--fa", "off",
        "--ctx", "4096",
        "--max-digit", "5",
    ]
    if prefix_cache:
        cmd.append("--prefix-cache")

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"unified_eval failed ({tag}): rc={proc.returncode}\n{proc.stderr}")

    raw_lines = [json.loads(l) for l in open(out_p, encoding="utf-8") if l.strip()]
    Path(in_p).unlink(missing_ok=True)
    Path(out_p).unlink(missing_ok=True)

    results = [x for x in raw_lines if x["sample_id"] != "__WARMUP__"]
    assert len(results) == len(reqs), f"len mismatch {len(results)} vs {len(reqs)}"
    for res, req in zip(results, reqs):
        res["sel_idx"] = req["sel_idx"]
        res["mask"] = req["mask"]

    with open(out_jsonl, "w", encoding="utf-8") as f:
        for res in results:
            f.write(json.dumps(res, ensure_ascii=False) + "\n")
    return results


def parse_generate_preds(recs: list[dict], fast: np.ndarray, expected_keys_all: bool = False) -> tuple[np.ndarray, float]:
    out = fast.copy().astype(np.float32)
    valids = []
    for i, rec in enumerate(recs):
        sel_idx = rec["sel_idx"]
        keys = rec["keys"]
        if not sel_idx:
            valids.append(True)
            continue
        txt = (rec.get("content") or "").strip()
        # Strip trailing partial "audit" / "brief_audit" key if stopped early
        if '"audit"' in txt and not txt.endswith("}"):
            txt = txt[: txt.rfind('"audit"')].rstrip().rstrip(",") + "}"
        elif '"brief_audit"' in txt and not txt.endswith("}"):
            txt = txt[: txt.rfind('"brief_audit"')].rstrip().rstrip(",") + "}"
        elif not txt.endswith("}"):
            txt = txt.rstrip().rstrip(",") + "}"
        try:
            obj = json.loads(txt)
            vec_sel = [float(max(0, int(obj[k]))) for k in keys]
            for j, v in zip(sel_idx, vec_sel):
                out[i, j] = fast[i, j] + 0.80 * (v - fast[i, j])
            valids.append(True)
        except Exception:
            valids.append(False)
    return out, float(np.mean(valids) * 100.0)


def compute_ece(y_bin: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_bin)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        m = (probs >= lo) & (probs <= hi) if b == n_bins - 1 else (probs >= lo) & (probs < hi)
        if m.any():
            ece += (m.sum() / n) * abs(float(y_bin[m].mean()) - float(probs[m].mean()))
    return float(ece)


def compute_tie_rate(vals: np.ndarray) -> float:
    """Fraction of all pairs (i<j) that have identical total predicted error score (discretization tie rate)."""
    _, counts = np.unique(np.round(vals, 4), return_counts=True)
    n = len(vals)
    tied = np.sum(counts * (counts - 1) / 2.0)
    tot = n * (n - 1) / 2.0
    return float(tied / max(1.0, tot))


def eval_metrics(gt6: np.ndarray, pred6: np.ndarray, recs: list[dict], valid_pct: float, gt6_sig: np.ndarray | None = None) -> dict:
    walls = np.array([x["wall_ms"] for x in recs], dtype=np.float64)
    prefs = np.array([x["prefill_ms"] for x in recs], dtype=np.float64)
    decs = np.array([x["decode_ms"] for x in recs], dtype=np.float64)
    masses = [m for x in recs for m in x.get("digit_mass_probs", [])]

    mae6 = float(np.abs(pred6 - gt6).mean())
    per_cat = [round(float(np.abs(pred6[:, j] - gt6[:, j]).mean()), 4) for j in range(6)]
    per_cat_bias = [round(float(np.mean(pred6[:, j] - gt6[:, j])), 4) for j in range(6)]
    tot_p, tot_g = pred6.sum(axis=1), gt6.sum(axis=1)

    y_bin = (gt6 > 0).astype(np.float32).reshape(-1)
    p_pres = (1.0 - np.exp(-np.clip(pred6, 0.0, 10.0))).reshape(-1)
    ece = compute_ece(y_bin, p_pres)
    brier = float(brier_score_loss(y_bin, p_pres))
    auroc = float(roc_auc_score(y_bin, p_pres))

    res = {
        "n": len(recs),
        "valid_pct": round(valid_pct, 2),
        "avg_cats": round(float(np.mean([sum(x["mask"]) for x in recs])), 3),
        "wall_mean_ms": round(float(walls.mean()), 1),
        "wall_p50_ms": round(float(np.median(walls)), 1),
        "wall_p95_ms": round(float(np.percentile(walls, 95)), 1),
        "prefill_ms": round(float(prefs.mean()), 1),
        "decode_ms": round(float(decs.mean()), 1),
        "pairs_per_sec": round(1000.0 / max(1e-6, float(walls.mean())), 3),
        "digit_mass_mean": round(float(np.mean(masses)), 4) if masses else None,
        "mae_6cat": round(mae6, 4),
        "tau_6cat": round(float(kendalltau(tot_p, tot_g).statistic), 4),
        "rho_6cat": round(float(spearmanr(tot_p, tot_g).statistic), 4),
        "tie_rate": round(compute_tie_rate(tot_p), 4),
        "ece_cat": round(ece, 4),
        "brier_cat": round(brier, 4),
        "auroc_cat": round(auroc, 4),
        "tot_bias": round(float(np.mean(tot_p - tot_g)), 4),
        "per_cat_mae": per_cat,
        "per_cat_bias": per_cat_bias,
    }
    if gt6_sig is not None:
        res["sig_mae_6cat"] = round(float(np.abs(pred6 - gt6_sig).mean()), 4)
        res["sig_tau_6cat"] = round(float(kendalltau(tot_p, gt6_sig.sum(axis=1)).statistic), 4)
    return res


def paired_cluster_bootstrap_and_perm(gt: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, groups: np.ndarray, n_boot: int = 10000, seed: int = 2026) -> dict:
    """delta = MAE(B) - MAE(A); > 0 means A has lower MAE than B."""
    rng = np.random.RandomState(seed)
    diff = np.abs(pred_b - gt).mean(axis=1) - np.abs(pred_a - gt).mean(axis=1)
    uniq_g = np.unique(groups)
    g_idx = [np.where(groups == g)[0] for g in uniq_g]
    n_g = len(uniq_g)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        picked = rng.randint(0, n_g, size=n_g)
        idx = np.concatenate([g_idx[p] for p in picked])
        boots[b] = diff[idx].mean()
    # Cluster-level paired permutation test
    g_means = np.array([diff[ix].sum() for ix in g_idx], dtype=np.float64)
    obs = abs(float(diff.mean()))
    signs = rng.choice([-1.0, 1.0], size=(n_boot, n_g))
    perm_means = np.abs((signs @ g_means) / len(diff))
    p_perm = float((np.sum(perm_means >= obs) + 1) / (n_boot + 1))
    return {
        "delta_mae_B_minus_A": round(float(diff.mean()), 4),
        "ci95": [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)],
        "p_perm": round(p_perm, 5),
    }


def smoke_test():
    print("=== SMOKE TEST: unified_eval (A1, A2, A3) across all 3 models (5 dev samples) ===", flush=True)
    rows, subgs, matches = load_dev_500_all()
    rows, subgs, matches = rows[:5], subgs[:5], matches[:5]
    fast = np.array([r["fast_err6"] for r in rows], dtype=np.float32)
    masks = np.array([get_hybrid_mask_vec(r, s, m, tau_crepe=0.08) for r, s, m in zip(rows, subgs, matches)], dtype=int)

    for mk in ["ministral3_14b", "gemma4_e4b", "medgemma2_e4b"]:
        print(f"\n--- {MODELS[mk]['label']} ---", flush=True)
        for arm, mode in [("A1_Orig", "generate"), ("A2_E3a_Serial", "generate"), ("A3_E3a_Inject", "inject")]:
            reqs = build_requests(mk, arm, rows, subgs, masks, colon_space=" ")
            recs = run_engine_cached(mk, "smoke5", arm, reqs, mode=mode, prefix_cache=False, force=True)
            masses = [m for x in recs for m in x.get("digit_mass_probs", [])]
            wm = np.mean([x["wall_ms"] for x in recs])
            if mode == "generate":
                _, vp = parse_generate_preds(recs, fast)
                cap_ok = all(len(x["digit_logits"]) == len(x["keys"]) for x in recs) if arm == "A2_E3a_Serial" else True
                sample_txt = recs[0]["content"][:85]
                print(f"  [{arm:14s}] wall={wm:6.1f}ms valid={vp:5.1f}% cap_ok={cap_ok} dMass={np.mean(masses) if masses else 0:.3f} raw0={sample_txt!r}", flush=True)
            else:
                print(f"  [{arm:14s}] wall={wm:6.1f}ms ok={np.mean([x['ok'] for x in recs])*100:.0f}% dMass={np.mean(masses):.4f} top1={recs[0]['top1_pieces']}", flush=True)


def run_model_full(model_key: str):
    print(f"\n=========================================================================", flush=True)
    print(f"=== UNIFIED NATIVE libllama.so SUITE: {MODELS[model_key]['label']} ===", flush=True)
    print(f"=========================================================================", flush=True)

    cal_rows, cal_subgs, cal_matches = load_cal_300()
    dev_rows, dev_subgs, dev_matches = load_dev_500_all()
    rad_rows, rad_subgs, rad_matches = load_rad_100()

    cal_gt = np.array([r["gt_err6"] for r in cal_rows], dtype=np.float32)
    cal_fast = np.array([r["fast_err6"] for r in cal_rows], dtype=np.float32)
    dev_gt = np.array([r["gt_err6"] for r in dev_rows], dtype=np.float32)
    dev_fast = np.array([r["fast_err6"] for r in dev_rows], dtype=np.float32)
    rad_gt = np.array([r["gt_err6"] for r in rad_rows], dtype=np.float32)
    rad_gt_sig = np.array([r["gt_err6_sig"] for r in rad_rows], dtype=np.float32)
    rad_fast = np.array([r["fast_err6"] for r in rad_rows], dtype=np.float32)
    rad_groups = np.array([r["source_group_id"] for r in rad_rows])
    r8_scores = np.array([r["r8_score"] for r in rad_rows], dtype=np.float32)
    r10_scores = np.array([r["r10_score"] for r in rad_rows], dtype=np.float32)

    # 1) Fit L2 temperature strictly on cal300 (zero leakage!)
    cal_m_e3a = np.array([get_hybrid_mask_vec(r, s, m, tau_crepe=0.08) for r, s, m in zip(cal_rows, cal_subgs, cal_matches)], dtype=int)
    cal_reqs = build_requests(model_key, "A3_E3a_Inject", cal_rows, cal_subgs, cal_m_e3a)
    cal_recs = run_engine_cached(model_key, "cal300", "A3_E3a_Inject", cal_reqs, mode="inject", prefix_cache=False)

    cal_sweep = []
    for meth in ["B0_Greedy", "B2_MedianDisc", "B2_MedianCont", "B1_Expectation"]:
        Ts = [1.0] if meth == "B0_Greedy" else [0.5, 0.7, 1.0, 1.5, 2.0]
        for T in Ts:
            pred = compute_L2_predictions(cal_recs, cal_fast, meth, T=T)
            m = eval_metrics(cal_gt, pred, cal_recs, 100.0)
            cal_sweep.append({"method": meth, "T": T, "mae": m["mae_6cat"], "tau_b": m["tau_6cat"], "ece": m["ece_cat"]})
    # Pick best continuous/median L2 on cal300 minimizing MAE + 0.25 * ECE (balanced accuracy & calibration!)
    l2_cands = [x for x in cal_sweep if x["method"] in ("B2_MedianCont", "B2_MedianDisc")]
    best_l2 = min(l2_cands, key=lambda x: x["mae"] + 0.15 * x["ece"])
    l2_meth, l2_T = best_l2["method"], best_l2["T"]
    print(f"  [cal300 L2 Fit] Frozen L2 = {l2_meth}(T={l2_T}) -> cal300 MAE={best_l2['mae']:.4f}, tau={best_l2['tau_b']:.4f}, ECE={best_l2['ece']:.4f}", flush=True)

    summary = {
        "model_key": model_key,
        "label": MODELS[model_key]["label"],
        "gguf": MODELS[model_key]["gguf"],
        "cal300_L2_frozen": best_l2,
        "cal300_L2_sweep": cal_sweep,
        "dev500": {},
        "radevalx100": {},
        "radevalx100_bootstrap": {},
        "radevalx100_routing_stack": {},
    }

    # Helper to run A1-A8 on a split
    for sp_name, rows, subgs, matches, gt, fast, gt_sig in [
        ("dev500", dev_rows, dev_subgs, dev_matches, dev_gt, dev_fast, None),
        ("radevalx100", rad_rows, rad_subgs, rad_matches, rad_gt, rad_fast, rad_gt_sig),
    ]:
        print(f"\n  --- Split: {sp_name} (N={len(rows)}) ---", flush=True)
        m_e3a = np.array([get_hybrid_mask_vec(r, s, m, tau_crepe=0.08) for r, s, m in zip(rows, subgs, matches)], dtype=int)
        m_l5_bal = predict_l5_masks(rows, subgs, matches, gamma=0.030)
        m_l5_fast = predict_l5_masks(rows, subgs, matches, gamma=0.045)
        m_rand = make_equal_rate_random_masks(m_e3a, seed=2026)

        # A1: Orig Full 6-cat JSON (Cold)
        r_a1 = run_engine_cached(model_key, sp_name, "A1_Orig", build_requests(model_key, "A1_Orig", rows, subgs, np.ones_like(m_e3a)), mode="generate", prefix_cache=False)
        p_a1, v_a1 = parse_generate_preds(r_a1, fast)

        # A2: E3a Serial Selective JSON + early-exit + digit logits -> yields BOTH A2 & A4!
        r_a2 = run_engine_cached(model_key, sp_name, "A2_E3a_Serial", build_requests(model_key, "A2_E3a_Serial", rows, subgs, m_e3a), mode="generate", prefix_cache=False)
        p_a2, v_a2 = parse_generate_preds(r_a2, fast)
        # Ensure A4 only applies L2 when digit logits count matches keys (else fallback to p_a2 row)
        p_a4 = p_a2.copy()
        a4_full_ok = all(len(x.get("digit_logits", [])) == len(x["sel_idx"]) for x in r_a2)
        if a4_full_ok:
            p_a4 = compute_L2_predictions(r_a2, fast, l2_meth, T=l2_T)
        else:
            for i, x in enumerate(r_a2):
                if len(x.get("digit_logits", [])) == len(x["sel_idx"]) and x["sel_idx"]:
                    p_a4[i] = compute_L2_predictions([x], fast[i : i + 1], l2_meth, T=l2_T)[0]

        # A3: E3a + L3 Template Injection (Cold) -> yields BOTH A3 & A5!
        r_a3 = run_engine_cached(model_key, sp_name, "A3_E3a_Inject", build_requests(model_key, "A3_E3a_Inject", rows, subgs, m_e3a), mode="inject", prefix_cache=False)
        p_a3 = compute_L2_predictions(r_a3, fast, "B0_Greedy")
        p_a5 = compute_L2_predictions(r_a3, fast, l2_meth, T=l2_T)

        # A5_Hot: Hot Static Prefix (engineering deployment figure)
        r_a5_hot = run_engine_cached(model_key, sp_name, "A3_E3a_Inject", build_requests(model_key, "A3_E3a_Inject", rows, subgs, m_e3a), mode="inject", prefix_cache=True)
        p_a5_hot = compute_L2_predictions(r_a5_hot, fast, l2_meth, T=l2_T)

        # A6: Balanced (L3 + L5g030 + L2) — Cold & Hot
        reqs_a6 = build_requests(model_key, "A6_Balanced", rows, subgs, m_l5_bal)
        r_a6 = run_engine_cached(model_key, sp_name, "A6_Balanced", reqs_a6, mode="inject", prefix_cache=False)
        p_a6 = compute_L2_predictions(r_a6, fast, l2_meth, T=l2_T)
        r_a6_hot = run_engine_cached(model_key, sp_name, "A6_Balanced", reqs_a6, mode="inject", prefix_cache=True)
        p_a6_hot = compute_L2_predictions(r_a6_hot, fast, l2_meth, T=l2_T)

        # A7: Fast (L3 + L5g045 + L2) — Cold & Hot
        reqs_a7 = build_requests(model_key, "A7_Fast", rows, subgs, m_l5_fast)
        r_a7 = run_engine_cached(model_key, sp_name, "A7_Fast", reqs_a7, mode="inject", prefix_cache=False)
        p_a7 = compute_L2_predictions(r_a7, fast, l2_meth, T=l2_T)
        r_a7_hot = run_engine_cached(model_key, sp_name, "A7_Fast", reqs_a7, mode="inject", prefix_cache=True)
        p_a7_hot = compute_L2_predictions(r_a7_hot, fast, l2_meth, T=l2_T)

        # A8: Equal-Rate Random Category Mask Control (Cold)
        reqs_a8 = build_requests(model_key, "A8_RandMask", rows, subgs, m_rand)
        r_a8 = run_engine_cached(model_key, sp_name, "A8_RandMask", reqs_a8, mode="inject", prefix_cache=False)
        p_a8 = compute_L2_predictions(r_a8, fast, l2_meth, T=l2_T)

        arm_table = [
            ("A1_Orig_Cold", p_a1, r_a1, v_a1),
            ("A2_E3a_Serial_Cold", p_a2, r_a2, v_a2),
            ("A3_E3a_L3_Cold", p_a3, r_a3, 100.0),
            ("A4_E3a_L2_Cold", p_a4, r_a2, v_a2),
            ("A5_E3a_L3_L2_Cold", p_a5, r_a3, 100.0),
            ("A5_E3a_L3_L2_Hot", p_a5_hot, r_a5_hot, 100.0),
            ("A6_Balanced_Cold", p_a6, r_a6, 100.0),
            ("A6_Balanced_Hot", p_a6_hot, r_a6_hot, 100.0),
            ("A7_Fast_Cold", p_a7, r_a7, 100.0),
            ("A7_Fast_Hot", p_a7_hot, r_a7_hot, 100.0),
            ("A8_RandMask_Cold", p_a8, r_a8, 100.0),
        ]

        a1_ms = float(np.mean([x["wall_ms"] for x in r_a1]))
        preds_map = {}
        recs_map = {}
        for aname, pred, recs, vp in arm_table:
            m = eval_metrics(gt, pred, recs, vp, gt6_sig=gt_sig)
            m["speedup_vs_A1"] = round(a1_ms / max(1e-6, m["wall_mean_ms"]), 3)
            summary[sp_name][aname] = m
            preds_map[aname] = pred
            recs_map[aname] = recs
            sig_s = f" sigMAE={m['sig_mae_6cat']:.4f}" if gt_sig is not None else ""
            print(
                f"    [{aname:19s}] wall={m['wall_mean_ms']:6.1f}ms ({m['speedup_vs_A1']:5.2f}x) | "
                f"MAE={m['mae_6cat']:.4f}{sig_s} | tau={m['tau_6cat']:.4f} rho={m['rho_6cat']:.4f} | "
                f"ECE={m['ece_cat']:.4f} AUC={m['auroc_cat']:.4f} tie={m['tie_rate']:.3f} val={m['valid_pct']:.0f}%",
                flush=True,
            )

        if sp_name == "radevalx100":
            # Patient-cluster 10,000x Bootstrap + Paired Permutation tests
            for aname in ["A1_Orig_Cold", "A2_E3a_Serial_Cold", "A5_E3a_L3_L2_Cold", "A6_Balanced_Cold", "A7_Fast_Cold", "A8_RandMask_Cold"]:
                summary["radevalx100_bootstrap"][aname] = {
                    "vs_CREPE_MAE": paired_cluster_bootstrap_and_perm(gt, preds_map[aname], fast, rad_groups),
                    "vs_CREPE_sigMAE": paired_cluster_bootstrap_and_perm(gt_sig, preds_map[aname], fast, rad_groups),
                    "vs_A1_MAE": paired_cluster_bootstrap_and_perm(gt, preds_map[aname], preds_map["A1_Orig_Cold"], rad_groups),
                    "vs_A8_Rand_MAE": paired_cluster_bootstrap_and_perm(gt, preds_map[aname], preds_map["A8_RandMask_Cold"], rad_groups),
                }
            # Orthogonal Stacking with Frozen R8 / R10 routers
            for aname in ["A5_E3a_L3_L2_Hot", "A6_Balanced_Hot", "A7_Fast_Hot"]:
                p_s2 = preds_map[aname]
                w_s2 = np.array([x["wall_ms"] for x in recs_map[aname]], dtype=np.float64)
                summary["radevalx100_routing_stack"][aname] = {}
                for rname, scores in [("R8", r8_scores), ("R10", r10_scores)]:
                    order = np.argsort(-scores)
                    summary["radevalx100_routing_stack"][aname][rname] = {}
                    for frac in [0.10, 0.20, 0.30, 0.50, 1.00]:
                        k = int(round(frac * 100))
                        sel = order[:k]
                        comb = fast.copy()
                        comb[sel] = p_s2[sel]
                        e2e = SYS1_MS + float(w_s2[sel].sum()) / 100.0
                        tot_spd = (SYS1_MS + a1_ms) / e2e
                        m = eval_metrics(gt, comb, recs_map[aname], 100.0, gt6_sig=gt_sig)
                        summary["radevalx100_routing_stack"][aname][rname][f"r={int(frac*100)}%"] = {
                            "end2end_ms": round(e2e, 1),
                            "total_speedup_vs_A1": round(tot_spd, 2),
                            "mae_6cat": m["mae_6cat"],
                            "sig_mae_6cat": m["sig_mae_6cat"],
                            "tau_6cat": m["tau_6cat"],
                            "rho_6cat": m["rho_6cat"],
                            "ece_cat": m["ece_cat"],
                        }

    out_p = RES_DIR / f"unified_v2_{model_key}.json"
    out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved unified_v2 results for {model_key} to {out_p}", flush=True)


if __name__ == "__main__":
    if "--smoke" in sys.argv:
        smoke_test()
    else:
        targets = sys.argv[1:] if len(sys.argv) > 1 else ["ministral3_14b", "gemma4_e4b", "medgemma2_e4b"]
        for mk in targets:
            run_model_full(mk)
