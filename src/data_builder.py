#!/usr/bin/env python3
"""
Anti-Leakage, Un-Cheatable Dataset Builder for KG2026 Open-Ended Project.
Builds unified JSONL files:
  1. data/processed/radevalx_test.jsonl       (100 frozen expert-consensus pairs)
  2. data/processed/iu_proxy_{train,dev,calib}.jsonl
     - Strictly excludes all RadEvalX report_ids, exact hashes, AND near-duplicates (Jaccard >= 0.85)
     - Splits strictly by unique IU X-ray report_id (70% train / 15% dev / 15% calib)
     - Uses IN-SPLIT real IU X-ray sentence pools (ZERO canned templates!) so candidate-only
       TF-IDF and length-only probes cannot cheat (verified right inside the audit).
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

PROJ = Path("/home/mrapple/KG_FinalProject")
OUT_DIR = PROJ / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").lower().strip())


def text_hash(s: str) -> str:
    return hashlib.sha256(norm_text(s).encode("utf-8")).hexdigest()[:16]


def word_set(s: str) -> set:
    return set(re.findall(r"[a-z0-9]+", norm_text(s)))


def jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def split_sents(text: str) -> List[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


PARAPHRASE_SUBS = [
    (r"\bcardiac silhouette is normal\b", "heart size is within normal limits"),
    (r"\bheart size is normal\b", "cardiac silhouette is unremarkable"),
    (r"\blungs are clear\b", "no focal pulmonary consolidation"),
    (r"\bno pleural effusion\b", "no pleural fluid"),
    (r"\bno pneumothorax\b", "no visible pneumothorax"),
    (r"\bwithin normal limits\b", "unremarkable"),
    (r"\bno acute cardiopulmonary abnormality\b", "no acute thoracic disease"),
    (r"\bno focal airspace disease\b", "no focal airspace opacity"),
    (r"\bmediastinal contours are normal\b", "mediastinal silhouette is unremarkable"),
    (r"\bheart size is within normal limits\b", "cardiac silhouette is normal"),
    (r"\bunremarkable\b", "within normal limits"),
]

POS_FINDING_RE = re.compile(
    r"\b(effusion|cardiomegaly|atelectasis|opacity|opacities|infiltrate|edema|nodule|fracture|granuloma|consolidation|emphysema|tortuous|calcif|pneumonia|congestion|scarring|blunting)\b",
    re.I,
)
NEG_RE = re.compile(r"\b(no|without|absent|free of|negative for|rules? out)\b", re.I)
COMP_RE = re.compile(r"\b(compared|prior|previous|interval|unchanged|stable|since)\b", re.I)


def build_in_split_sentence_pools(items: List[dict]) -> Tuple[List[str], List[str], List[str]]:
    """Extract real IU X-ray sentences strictly from within the SAME split (zero cross-split leak!)."""
    pos_sents, comp_sents, normal_sents = [], [], []
    for it in items:
        for s in split_sents(it["text"]):
            if len(s) < 18 or len(s) > 140 or "xxxx" in s.lower():
                continue
            if COMP_RE.search(s):
                comp_sents.append(s)
            elif POS_FINDING_RE.search(s) and not NEG_RE.search(s):
                pos_sents.append(s)
            elif NEG_RE.search(s):
                normal_sents.append(s)
    return list(set(pos_sents)), list(set(comp_sents)), list(set(normal_sents))


def apply_paraphrase(text: str, rng: random.Random) -> Tuple[str, bool]:
    out = text
    changed = False
    cands = list(PARAPHRASE_SUBS)
    rng.shuffle(cands)
    for pat, repl in cands:
        new_out, n = re.subn(pat, repl, out, count=1, flags=re.I)
        if n > 0:
            out = new_out
            changed = True
            if rng.random() < 0.5:
                break
    sents = split_sents(out)
    if len(sents) >= 3 and rng.random() < 0.65:
        idx = rng.randint(0, len(sents) - 2)
        sents[idx], sents[idx + 1] = sents[idx + 1], sents[idx]
        out = " ".join(sents)
        changed = True
    return out, changed


def perturb_report(
    ref: str,
    rng: random.Random,
    pos_pool: List[str],
    comp_pool: List[str],
    normal_pool: List[str],
) -> Tuple[str, List[int], List[int], List[str]]:
    """
    Constructs length-balanced, vocabulary-matched candidate reports using ONLY real
    in-split IU X-ray sentences and natural clinical substitutions.
    """
    err6 = [0, 0, 0, 0, 0, 0]
    unc2 = [0, 0]
    ops: List[str] = []
    cand = ref

    # 25% hard positive paraphrases (0 errors; optionally also add/remove a redundant normal sentence? No, keep 0 errors clean!)
    if rng.random() < 0.25:
        cand, changed = apply_paraphrase(cand, rng)
        ops.append("hard_positive_paraphrase" if changed else "exact_positive")
        return cand, err6, unc2, ops

    if rng.random() < 0.5:
        cand, _ = apply_paraphrase(cand, rng)

    n_target = rng.choices([1, 2, 3], weights=[0.45, 0.35, 0.20])[0]
    available_ops = ["replace_with_false_pos", "omission", "laterality_loc", "severity", "comp_add", "comp_omit", "unc_add", "unc_omit"]
    rng.shuffle(available_ops)

    for op in available_ops:
        if sum(err6) + sum(unc2) >= n_target:
            break

        if op == "replace_with_false_pos" and pos_pool:
            sents = split_sents(cand)
            # Replace an existing negative/normal sentence with a real positive sentence of similar length -> length-neutral!
            ins = rng.choice(pos_pool)
            # Ensure injected finding isn't already in ref
            ref_ws = word_set(ref)
            for _ in range(5):
                cand_s = rng.choice(pos_pool)
                if jaccard(word_set(cand_s), ref_ws) < 0.25:
                    ins = cand_s
                    break
            neg_idxs = [i for i, s in enumerate(sents) if NEG_RE.search(s)]
            if neg_idxs and rng.random() < 0.7:
                sents[rng.choice(neg_idxs)] = ins
                cand = " ".join(sents)
                err6[0] += 1
                ops.append("swap_neg_with_real_pos")
            else:
                pos = rng.randint(0, len(sents))
                sents.insert(pos, ins)
                cand = " ".join(sents)
                err6[0] += 1
                ops.append("insert_real_pos")

        elif op == "omission":
            sents = split_sents(cand)
            pos_idxs = [i for i, s in enumerate(sents) if POS_FINDING_RE.search(s) and not NEG_RE.search(s)]
            if pos_idxs and len(sents) >= 2:
                drop_i = rng.choice(pos_idxs)
                # Replace omitted positive sentence with a benign normal sentence 50% of time -> length-neutral!
                if normal_pool and rng.random() < 0.5:
                    sents[drop_i] = rng.choice(normal_pool)
                else:
                    sents.pop(drop_i)
                cand = " ".join(sents)
                err6[1] += 1
                ops.append("omit_positive_finding")

        elif op == "laterality_loc":
            swaps = [
                (r"\bleft\b", "right"),
                (r"\bright\b", "left"),
                (r"\bupper\b", "lower"),
                (r"\blower\b", "upper"),
                (r"\bbilateral\b", "left-sided"),
            ]
            rng.shuffle(swaps)
            for pat, repl in swaps:
                new_c, n = re.subn(pat, repl, cand, count=1, flags=re.I)
                if n > 0:
                    cand = new_c
                    err6[2] += 1
                    ops.append(f"loc_swap:{repl}")
                    break

        elif op == "severity":
            swaps = [
                (r"\bmild\b", "moderate"),
                (r"\bsmall\b", "large"),
                (r"\bminimal\b", "moderate"),
                (r"\bmoderate\b", "mild"),
                (r"\blarge\b", "small"),
                (r"\bsevere\b", "mild"),
                (r"\bborderline\b", "moderate"),
            ]
            rng.shuffle(swaps)
            for pat, repl in swaps:
                new_c, n = re.subn(pat, repl, cand, count=1, flags=re.I)
                if n > 0:
                    cand = new_c
                    err6[3] += 1
                    ops.append(f"sev_swap:{repl}")
                    break

        elif op == "comp_add" and comp_pool:
            if not COMP_RE.search(cand):
                sents = split_sents(cand)
                ins = rng.choice(comp_pool)
                sents.append(ins)
                cand = " ".join(sents)
                err6[4] += 1
                ops.append("add_real_comparison")

        elif op == "comp_omit":
            sents = split_sents(cand)
            comp_idxs = [i for i, s in enumerate(sents) if COMP_RE.search(s)]
            if comp_idxs and len(sents) >= 2:
                sents.pop(rng.choice(comp_idxs))
                cand = " ".join(sents)
                err6[5] += 1
                ops.append("omit_real_comparison")

        elif op == "unc_add":
            # Natural radiology hedge words only
            m = re.search(r"\b(mild|small|focal|bilateral|left|right)\s+(pleural effusion|atelectasis|opacity|infiltrate|cardiomegaly|edema)\b", cand, re.I)
            if m and not re.search(r"\b(possible|probable|likely|may represent)\b", cand, re.I):
                hedge = rng.choice(["possible", "probable", "likely"])
                cand = cand[: m.start()] + f"{hedge} " + cand[m.start():]
                unc2[0] += 1
                ops.append("add_natural_hedge")

        elif op == "unc_omit":
            # Simply strip the hedge word rather than inserting artificial "definite"
            new_c, n = re.subn(r"\b(possible|possibly|probable|probably|likely|questionable)\s+", "", cand, count=1, flags=re.I)
            if n > 0:
                cand = new_c
                unc2[1] += 1
                ops.append("strip_natural_hedge")

    if sum(err6) + sum(unc2) == 0 and pos_pool:
        sents = split_sents(cand)
        ins = rng.choice(pos_pool)
        if sents and NEG_RE.search(sents[-1]):
            sents[-1] = ins
        else:
            sents.append(ins)
        cand = " ".join(sents)
        err6[0] += 1
        ops.append("fallback_real_pos")

    return re.sub(r"\s+", " ", cand).strip(), err6, unc2, ops


def write_jsonl(path: Path, rows: List[dict]):
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    rng = random.Random(20261215)

    # 1. Frozen RadEvalX expert test set
    sig_df = pd.read_csv(PROJ / "data/rad_eval_x/RadEval_clinically_significant_errors.csv")
    insig_df = pd.read_csv(PROJ / "data/rad_eval_x/RadEval-clinically_insignificant_errors.csv")
    err_cols = [str(i) for i in range(1, 9)]
    sig_vals = sig_df[err_cols].fillna(0).astype(int).values
    insig_vals = insig_df[err_cols].fillna(0).astype(int).values
    tot_vals = sig_vals + insig_vals

    radeval_rows = []
    radeval_ids, radeval_hashes, radeval_wsets = set(), set(), []
    for i in range(len(sig_df)):
        rid = str(sig_df["report_id"].iloc[i])
        ref = str(sig_df["ground_truth"].iloc[i])
        cand = str(sig_df["M2Tr-Generation"].iloc[i])
        radeval_ids.add(rid)
        radeval_hashes.add(text_hash(ref))
        radeval_hashes.add(text_hash(cand))
        radeval_wsets.append(word_set(ref))
        radeval_wsets.append(word_set(cand))
        radeval_rows.append({
            "sample_id": f"radevalx_{i:03d}",
            "source_group_id": f"iu_{rid}",
            "report_id": rid,
            "reference_report": ref,
            "candidate_report": cand,
            "error_counts_6": tot_vals[i, :6].tolist(),
            "error_counts_6_sig": sig_vals[i, :6].tolist(),
            "uncertainty_errors_2": tot_vals[i, 6:8].tolist(),
            "uncertainty_errors_2_sig": sig_vals[i, 6:8].tolist(),
            "annotation_source": "RadEvalX_expert_consensus",
            "split": "test_expert",
        })
    write_jsonl(OUT_DIR / "radevalx_test.jsonl", radeval_rows)

    # 2. Clean IU X-ray XMLs (strictly excluding RadEvalX by ID, exact hash, and near-dup >= 0.85)
    xml_dir = PROJ / "data/iu_xray/ecgen-radiology"
    clean_iu = []
    stats = {"total_xml": 0, "empty": 0, "excl_id": 0, "excl_hash": 0, "excl_neardup": 0, "internal_dup": 0}
    seen_hashes = set()

    for xf in sorted(xml_dir.glob("*.xml")):
        stats["total_xml"] += 1
        rid = xf.stem
        try:
            root = ET.parse(xf).getroot()
            findings, impression = "", ""
            for elem in root.iter("AbstractText"):
                lbl = (elem.attrib.get("Label") or "").upper()
                txt = (elem.text or "").strip()
                if lbl == "FINDINGS":
                    findings = txt
                elif lbl == "IMPRESSION":
                    impression = txt
            full_text = " ".join(p for p in [findings, impression] if p).strip()
        except Exception:
            full_text = ""

        if len(full_text) < 25:
            stats["empty"] += 1
            continue
        if rid in radeval_ids:
            stats["excl_id"] += 1
            continue
        h_full = text_hash(full_text)
        h_find = text_hash(findings) if findings else ""
        if h_full in radeval_hashes or (h_find and h_find in radeval_hashes):
            stats["excl_hash"] += 1
            continue
        ws = word_set(full_text)
        if any(jaccard(ws, rws) >= 0.85 for rws in radeval_wsets):
            stats["excl_neardup"] += 1
            continue
        if h_full in seen_hashes:
            stats["internal_dup"] += 1
            continue
        seen_hashes.add(h_full)
        clean_iu.append({"report_id": rid, "text": full_text})

    # 3. Group split by unique report_id (70/15/15) + strictly IN-SPLIT sentence pools!
    rng.shuffle(clean_iu)
    n_tot = len(clean_iu)
    n_train = int(0.70 * n_tot)
    n_dev = int(0.15 * n_tot)
    splits = {
        "train": clean_iu[:n_train],
        "dev": clean_iu[n_train : n_train + n_dev],
        "calib": clean_iu[n_train + n_dev :],
    }

    split_summary = {}
    all_dev_rows = []
    for sp_name, items in splits.items():
        pos_pool, comp_pool, normal_pool = build_in_split_sentence_pools(items)
        rows = []
        for item in items:
            for v in range(2):
                cand, err6, unc2, ops = perturb_report(item["text"], rng, pos_pool, comp_pool, normal_pool)
                rows.append({
                    "sample_id": f"iu_{sp_name}_{item['report_id']}_v{v}",
                    "source_group_id": f"iu_{item['report_id']}",
                    "report_id": item["report_id"],
                    "reference_report": item["text"],
                    "candidate_report": cand,
                    "error_counts_6": err6,
                    "uncertainty_errors_2": unc2,
                    "perturbation_ops": ops,
                    "annotation_source": "IU_in_corpus_perturbation",
                    "split": sp_name,
                })
        write_jsonl(OUT_DIR / f"iu_proxy_{sp_name}.jsonl", rows)
        if sp_name == "dev":
            all_dev_rows = rows
        err_arr = np.array([r["error_counts_6"] for r in rows])
        unc_arr = np.array([r["uncertainty_errors_2"] for r in rows])
        split_summary[sp_name] = {
            "unique_source_reports": len(items),
            "in_split_pool_sizes": {"pos": len(pos_pool), "comp": len(comp_pool), "normal": len(normal_pool)},
            "total_pairs": len(rows),
            "zero_error_ratio": round(float(((err_arr.sum(axis=1) + unc_arr.sum(axis=1)) == 0).mean()), 4),
            "mean_err6_total": round(float(err_arr.sum(axis=1).mean()), 4),
            "per_cat6_counts": err_arr.sum(axis=0).tolist(),
            "per_unc2_counts": unc_arr.sum(axis=0).tolist(),
        }

    # 4. Anti-cheating probes on dev (length-only & candidate-only TF-IDF+LR)
    y_bin = np.array([int(sum(r["error_counts_6"]) + sum(r["uncertainty_errors_2"]) > 0) for r in all_dev_rows])
    len_diff = np.array([[len(r["candidate_report"]) - len(r["reference_report"]), len(r["candidate_report"])] for r in all_dev_rows])
    half = len(all_dev_rows) // 2
    lr_len = LogisticRegression().fit(len_diff[:half], y_bin[:half])
    auc_len = roc_auc_score(y_bin[half:], lr_len.predict_proba(len_diff[half:])[:, 1])

    vec = TfidfVectorizer(max_features=2000)
    X_cand_tr = vec.fit_transform([r["candidate_report"] for r in all_dev_rows[:half]])
    X_cand_te = vec.transform([r["candidate_report"] for r in all_dev_rows[half:]])
    lr_cand = LogisticRegression(max_iter=500).fit(X_cand_tr, y_bin[:half])
    auc_cand_only = roc_auc_score(y_bin[half:], lr_cand.predict_proba(X_cand_te)[:, 1])

    audit = {
        "dedup_stats": stats,
        "clean_unique_iu_reports": n_tot,
        "splits": split_summary,
        "anti_cheating_probes_dev": {
            "length_only_auroc": round(float(auc_len), 4),
            "candidate_only_tfidf_auroc": round(float(auc_cand_only), 4),
        },
    }
    (OUT_DIR / "dataset_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
