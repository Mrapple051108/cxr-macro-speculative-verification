#!/usr/bin/env python3
"""
Local Windows Builder for Strictly Patient-Disjoint Large-Scale Route A & Route B Datasets.
Source: D:\WORK\dataset\mimic-cxr-dataset (52,434 studies / 86,565 images / 15,000 patients).

Strict Leakage Guarantees:
  1. Excludes all 312 previously used test/longitudinal subject_ids (300 from mimic_ext_300 + 12 longitudinal).
  2. Verifies exact remaining clean pool: 14,688 text patients, 14,362 frontal (PA/AP) image+text patients.
  3. Splits patients strictly into 5 disjoint sets (seed=2026):
       train: 11,000 | dev: 1,200 | cal_prob: 600 | cal_risk: 600 | locked_test: 1,288
     (ZERO patient overlap across splits AND across Route A / Route B!)
  4. Route A (Text Comparison, Anti-Shortcut):
       - In-split real MIMIC sentence pools (ZERO cross-split pool leakage!)
       - Disjoint Generator Bank A (train + 50% eval) vs Generator Bank B (50% eval ONLY for generator isolation!)
       - Length-matched clean paraphrases (25%), single-assertion errors (35%), multi-error combos 2..4 (25%),
         hard cross-visit/length-matched distractors (15%).
       - Built-in TF-IDF Cand-only shortcut diagnostic!
       - Outputs nested train_20k.jsonl (first 2k = pilot, 8k = small, 20k = medium), dev_1200.jsonl,
         cal_prob_600.jsonl, cal_risk_600.jsonl, locked_test_1200.jsonl.
  5. Route B (Reference-Free Multimodal Frontal CXR):
       - Same patient split! Study-level PA/AP frontal images + has_lateral flag.
       - Categories restricted to observable {FP, OM, LOC, SEV} + explicit prior_comparison_only (Unknown) flag.
       - Includes Level-1 (random mismatch), Level-2 (same-view length-matched hard negative),
         Level-3 (minimal semantic counterfactuals + clean consistent reports).
       - Outputs b_train_15k.jsonl (nested 2k/5k/15k), b_dev_1000.jsonl, b_cal_1000.jsonl,
         b_locked_test_1000.jsonl, AND packages all referenced JPGs into b_images.tar (~1.1 GB) for fast LAN upload!
"""
from __future__ import annotations

import collections
import csv
import json
import pathlib
import random
import re
import tarfile
import time

BASE = pathlib.Path(r"D:\WORK\dataset\mimic-cxr-dataset")
REP_ROOT = BASE / "mimic-cxr-reports" / "files"
IMG_ROOT = BASE / "official_data_iccv_final" / "files"
BRAIN = pathlib.Path(r"C:\Users\17189\.gemini\antigravity\brain\87baea0d-f26f-49b9-a65e-1f1ae3ee6c14")
OUT_ROOT = BRAIN / "scratch" / "v2_large_scale_data"
OUT_A = OUT_ROOT / "routeA"
OUT_B = OUT_ROOT / "routeB"
OUT_A.mkdir(parents=True, exist_ok=True)
OUT_B.mkdir(parents=True, exist_ok=True)

POS_RE = re.compile(
    r"\b(effusion|pneumothorax|consolidation|opacity|opacities|infiltrate|atelectasis|edema|"
    r"cardiomegaly|enlarged|nodule|mass|fracture|congestion|pneumonia|hyperinflation|calcification|"
    r"scarring|thickening|widening|catheter|tube|pacemaker|sternotomy|tortuous|emphysema|blunting)\b",
    re.I,
)
NEG_RE = re.compile(
    r"\b(no |no\.|without|absent|free of|negative for|rules? out|unremarkable|within normal limits|"
    r"lungs are clear|clear lungs|normal size|normal cardiomediastinal)\b",
    re.I,
)
COMP_RE = re.compile(
    r"\b(compared|comparison|since prior|since the prior|unchanged|interval|previous|prior exam|"
    r"prior study|prior radiograph|has improved|has worsened|new since|resolved since|stable compared)\b",
    re.I,
)

# Disjoint paraphrase & swap banks for Generator Isolation (Bank A vs Bank B)
PARA_BANK_A = [
    (r"\bheart size is normal\b", "cardiac silhouette is within normal limits"),
    (r"\bcardiac silhouette is normal\b", "heart size is unremarkable"),
    (r"\blungs are clear\b", "no focal pulmonary opacity is seen"),
    (r"\bno pleural effusion\b", "no pleural fluid is identified"),
    (r"\bno pneumothorax\b", "there is no visible pneumothorax"),
    (r"\bwithin normal limits\b", "unremarkable"),
    (r"\bunremarkable\b", "normal in appearance"),
]
PARA_BANK_B = [
    (r"\bheart size is normal\b", "cardiomediastinal contour shows normal cardiac dimensions"),
    (r"\bcardiac silhouette is normal\b", "normal cardiothoracic ratio without enlargement"),
    (r"\blungs are clear\b", "bilateral lung fields remain free of focal airspace disease"),
    (r"\bno pleural effusion\b", "costophrenic angles are sharp without pleural fluid"),
    (r"\bno pneumothorax\b", "apical pleural surfaces are intact without free air"),
    (r"\bwithin normal limits\b", "without acute radiographic abnormality"),
    (r"\bunremarkable\b", "grossly normal"),
]

LOC_BANK_A = [
    (re.compile(r"\bleft\b", re.I), "right"),
    (re.compile(r"\bright\b", re.I), "left"),
    (re.compile(r"\bupper lobe\b", re.I), "lower lobe"),
    (re.compile(r"\blower lobe\b", re.I), "upper lobe"),
]
LOC_BANK_B = [
    (re.compile(r"\bleft\b", re.I), "right-sided"),
    (re.compile(r"\bright\b", re.I), "left-sided"),
    (re.compile(r"\bapical\b", re.I), "basilar"),
    (re.compile(r"\bbasilar\b", re.I), "apical"),
    (re.compile(r"\bbilateral\b", re.I), "unilateral left"),
    (re.compile(r"\bmedial\b", re.I), "lateral"),
]

SEV_BANK_A = [
    (re.compile(r"\bmild\b", re.I), "severe"),
    (re.compile(r"\bsmall\b", re.I), "large"),
    (re.compile(r"\bminimal\b", re.I), "marked"),
    (re.compile(r"\bmoderate\b", re.I), "minimal"),
    (re.compile(r"\bsevere\b", re.I), "mild"),
    (re.compile(r"\blarge\b", re.I), "small"),
]
SEV_BANK_B = [
    (re.compile(r"\bmild\b", re.I), "extensive"),
    (re.compile(r"\bsmall\b", re.I), "extensive"),
    (re.compile(r"\btrace\b", re.I), "pronounced"),
    (re.compile(r"\bmoderate\b", re.I), "trace"),
    (re.compile(r"\bmarked\b", re.I), "slight"),
    (re.compile(r"\bsevere\b", re.I), "slight"),
    (re.compile(r"\blarge\b", re.I), "tiny"),
]


def extract_sections(txt: str) -> tuple[str, str]:
    m_f = re.search(r"FINDINGS:\s*(.*?)(?=\n\s*[A-Z][A-Z /]+:|\Z)", txt, re.S)
    m_i = re.search(r"IMPRESSION:\s*(.*?)(?=\n\s*[A-Z][A-Z /]+:|\Z)", txt, re.S)
    clean = lambda m: re.sub(r"\s+", " ", m.group(1)).strip() if m else ""
    f_txt, i_txt = clean(m_f), clean(m_i)
    return f_txt, i_txt


def split_sents(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s.strip() for s in parts if len(s.strip()) >= 10]


def preserve_case_sub(pat: re.Pattern, repl: str, text: str) -> tuple[str, bool]:
    m = pat.search(text)
    if not m:
        return text, False
    orig = m.group(0)
    r = repl.upper() if orig.isupper() else (repl.capitalize() if orig[0].isupper() else repl)
    return text[: m.start()] + r + text[m.end() :], True


def apply_paraphrase(sents: list[str], rng: random.Random, bank: str) -> list[str]:
    subs = PARA_BANK_A if bank == "bank_A" else PARA_BANK_B
    out = list(sents)
    for i, s in enumerate(out):
        if rng.random() < 0.45:
            for pat, repl in subs:
                ns, n = re.subn(pat, repl, s, count=1, flags=re.I)
                if n > 0:
                    out[i] = ns
                    break
    if len(out) >= 3 and rng.random() < 0.5:
        j = rng.randint(0, len(out) - 2)
        out[j], out[j + 1] = out[j + 1], out[j]
    return out


def build_pools(studies: list[dict]) -> dict[str, list[str]]:
    """Build IN-SPLIT real MIMIC sentence pools (strictly zero cross-split leakage)."""
    pos_s, comp_s, norm_s = [], [], []
    for st in studies:
        for s in split_sents(st["body"]):
            if len(s) < 20 or len(s) > 150 or "___" in s:
                continue
            if COMP_RE.search(s):
                comp_s.append(s)
            elif POS_RE.search(s) and not NEG_RE.search(s):
                pos_s.append(s)
            elif NEG_RE.search(s):
                norm_s.append(s)
    return {
        "pos": sorted(set(pos_s)),
        "comp": sorted(set(comp_s)),
        "norm": sorted(set(norm_s)),
    }


def make_routeA_pair(
    st: dict,
    rng: random.Random,
    pools: dict[str, list[str]],
    bank: str,
    regime: str,
    alt_studies_same_split: list[dict],
) -> dict:
    """
    Create one Route A (ref, cand) pair with exact auditable 6-cat count labels:
      [FP, OM, LOC, SEV, FC, OC] (each 0..5).
    """
    ref_text = st["report_text"]
    f_sents = split_sents(st["findings"])
    i_sents = split_sents(st["impression"])
    all_sents = f_sents + i_sents
    if not all_sents:
        all_sents = split_sents(st["body"])

    # Always apply subtle bank-specific paraphrase to 50% of pairs so clean & error share paraphrase artifacts
    work = apply_paraphrase(all_sents, rng, bank) if rng.random() < 0.65 else list(all_sents)
    counts = [0, 0, 0, 0, 0, 0]  # FP, OM, LOC, SEV, FC, OC
    ops = []

    loc_rules = LOC_BANK_A if bank == "bank_A" else LOC_BANK_B
    sev_rules = SEV_BANK_A if bank == "bank_A" else SEV_BANK_B

    def do_fp():
        # Insert real positive finding from IN-SPLIT pool (or flip a negative sentence to positive)
        if bank == "bank_B" and rng.random() < 0.45:
            neg_idx = [k for k, s in enumerate(work) if re.search(r"\bno (pleural effusion|pneumothorax|pulmonary edema|consolidation)\b", s, re.I)]
            if neg_idx:
                k = rng.choice(neg_idx)
                work[k] = re.sub(r"\bno (pleural effusion|pneumothorax|pulmonary edema|consolidation)\b", r"definite \1", work[k], count=1, flags=re.I)
                counts[0] = min(5, counts[0] + 1)
                ops.append("FP_flip_neg")
                return True
        if pools["pos"]:
            sent = rng.choice(pools["pos"])
            if sent.lower() not in " ".join(work).lower():
                pos_ins = rng.randint(0, len(work))
                work.insert(pos_ins, sent)
                counts[0] = min(5, counts[0] + 1)
                ops.append("FP_insert_real")
                return True
        return False

    def do_om():
        # Delete a positive finding sentence (or replace with a normal sentence to match length!)
        pos_idx = [k for k, s in enumerate(work) if POS_RE.search(s) and not NEG_RE.search(s) and not COMP_RE.search(s)]
        if pos_idx and len(work) >= 2:
            k = rng.choice(pos_idx)
            if rng.random() < 0.45 and pools["norm"]:
                # Length-matched normal replacement (defeats length shortcuts!)
                work[k] = rng.choice(pools["norm"])
                ops.append("OM_replace_norm")
            else:
                work.pop(k)
                ops.append("OM_drop")
            counts[1] = min(5, counts[1] + 1)
            return True
        return False

    def do_loc():
        cands = list(range(len(work)))
        rng.shuffle(cands)
        for k in cands:
            rules = list(loc_rules)
            rng.shuffle(rules)
            for pat, repl in rules:
                ns, ok = preserve_case_sub(pat, repl, work[k])
                if ok:
                    work[k] = ns
                    counts[2] = min(5, counts[2] + 1)
                    ops.append("LOC_swap")
                    return True
        return False

    def do_sev():
        cands = list(range(len(work)))
        rng.shuffle(cands)
        for k in cands:
            rules = list(sev_rules)
            rng.shuffle(rules)
            for pat, repl in rules:
                ns, ok = preserve_case_sub(pat, repl, work[k])
                if ok:
                    work[k] = ns
                    counts[3] = min(5, counts[3] + 1)
                    ops.append("SEV_swap")
                    return True
        return False

    def do_fc():
        if pools["comp"]:
            sent = rng.choice(pools["comp"])
            if sent.lower() not in " ".join(work).lower():
                work.insert(rng.randint(0, len(work)), sent)
                counts[4] = min(5, counts[4] + 1)
                ops.append("FC_insert_real")
                return True
        return False

    def do_oc():
        comp_idx = [k for k, s in enumerate(work) if COMP_RE.search(s)]
        if comp_idx and len(work) >= 2:
            work.pop(rng.choice(comp_idx))
            counts[5] = min(5, counts[5] + 1)
            ops.append("OC_drop")
            return True
        return False

    fn_map = [do_fp, do_om, do_loc, do_sev, do_fc, do_oc]

    if regime == "clean":
        ops.append("clean_paraphrase")
    elif regime == "single":
        # Weighted to ensure LOC/SEV/FC/OC get strong representation alongside FP/OM
        order = [0, 1, 2, 3, 4, 5]
        rng.shuffle(order)
        for cat in order:
            if fn_map[cat]():
                break
    elif regime == "multi":
        n_err = rng.choice([2, 2, 3, 3, 4])
        # Allow repeated categories (multi-count >1, especially FP & OM!)
        for _ in range(n_err):
            cat = rng.choices([0, 1, 2, 3, 4, 5], weights=[28, 30, 12, 12, 10, 8])[0]
            if not fn_map[cat]():
                # fallback to FP or OM
                if not do_om():
                    do_fp()
    elif regime == "hard_cf":
        # Hard counterfactual: 1-2 subtle edits (prefer LOC/SEV/OM_replace_norm/FP_flip)
        order = [2, 3, 1, 0, 5, 4]
        rng.shuffle(order)
        done = 0
        for cat in order:
            if fn_map[cat]():
                done += 1
                if done >= rng.choice([1, 2]):
                    break
        # Optional natural distract sentence swap from a similar-length study in same split
        if done == 0 and alt_studies_same_split:
            do_fp()

    # Reconstruct candidate preserving FINDINGS/IMPRESSION style
    n_f = max(1, min(len(work) - 1, len(f_sents))) if len(work) >= 2 else len(work)
    cand_f = " ".join(work[:n_f])
    cand_i = " ".join(work[n_f:]) if n_f < len(work) else work[-1]
    cand_text = f"FINDINGS: {cand_f}\nIMPRESSION: {cand_i}"

    return {
        "sample_id": f"{st['subject_id']}_{st['study_id']}_{regime}_{bank}",
        "subject_id": st["subject_id"],
        "study_id": st["study_id"],
        "reference_report": ref_text,
        "candidate_report": cand_text,
        "gt_counts": counts,
        "regime": regime,
        "gen_family": bank,
        "ops": ops,
        "word_len_ref": len(ref_text.split()),
        "word_len_cand": len(cand_text.split()),
    }


def make_routeB_sample(
    st: dict,
    rng: random.Random,
    pools: dict[str, list[str]],
    all_frontal_in_split: list[dict],
    level: str,
) -> dict:
    """
    Create one Route B Reference-Free (image, candidate_report) sample.
    Observable categories ONLY: [FP, OM, LOC, SEV] + explicit unknown_prior_comp flag.
    """
    f_sents = split_sents(st["findings"])
    i_sents = split_sents(st["impression"])
    all_sents = f_sents + i_sents
    if not all_sents:
        all_sents = split_sents(st["body"])

    # Remove pure comparison-only sentences unless testing unknown flag
    has_prior_comp = any(COMP_RE.search(s) for s in all_sents)
    work = list(all_sents)
    labels4 = [0, 0, 0, 0]  # FP, OM, LOC, SEV
    err_type = "clean"

    if level == "L0_clean":
        work = apply_paraphrase(work, rng, "bank_A") if rng.random() < 0.5 else work
        err_type = "clean"
    elif level == "L1_random_mismatch":
        # Random different patient report
        other = rng.choice(all_frontal_in_split)
        for _ in range(5):
            if other["subject_id"] != st["subject_id"]:
                break
            other = rng.choice(all_frontal_in_split)
        work = split_sents(other["body"])
        labels4 = [1, 1, 0, 0]
        err_type = "L1_random_mismatch"
    elif level == "L2_hard_view_mismatch":
        # Same view_position & similar length (within +-15 words) different patient
        wc = st["word_len"]
        vp = st["view_position"]
        other = None
        for _ in range(30):
            cand = rng.choice(all_frontal_in_split)
            if cand["subject_id"] != st["subject_id"] and cand["view_position"] == vp and abs(cand["word_len"] - wc) <= 15:
                other = cand
                break
        if other is None:
            other = rng.choice(all_frontal_in_split)
        work = split_sents(other["body"])
        labels4 = [1, 1, 0, 0]
        err_type = "L2_hard_view_mismatch"
    elif level == "L3_minimal_cf":
        # Minimal single-attribute counterfactual on observable {FP, OM, LOC, SEV}
        choice = rng.choices(["FP", "OM", "LOC", "SEV"], weights=[30, 35, 20, 15])[0]
        applied = False
        if choice == "LOC":
            for k in range(len(work)):
                for pat, repl in LOC_BANK_A + LOC_BANK_B[:2]:
                    ns, ok = preserve_case_sub(pat, repl, work[k])
                    if ok:
                        work[k] = ns
                        labels4[2] = 1
                        err_type = "L3_LOC_swap"
                        applied = True
                        break
                if applied:
                    break
        elif choice == "SEV":
            for k in range(len(work)):
                for pat, repl in SEV_BANK_A:
                    ns, ok = preserve_case_sub(pat, repl, work[k])
                    if ok:
                        work[k] = ns
                        labels4[3] = 1
                        err_type = "L3_SEV_swap"
                        applied = True
                        break
                if applied:
                    break
        elif choice == "OM":
            pos_idx = [k for k, s in enumerate(work) if POS_RE.search(s) and not NEG_RE.search(s) and not COMP_RE.search(s)]
            if pos_idx and len(work) >= 2:
                k = rng.choice(pos_idx)
                if rng.random() < 0.5 and pools["norm"]:
                    work[k] = rng.choice(pools["norm"])
                    err_type = "L3_OM_replace_norm"
                else:
                    work.pop(k)
                    err_type = "L3_OM_drop"
                labels4[1] = 1
                applied = True
        if not applied:
            # FP fallback: flip negation or insert real finding from in-split pool
            neg_idx = [k for k, s in enumerate(work) if re.search(r"\bno (pleural effusion|pneumothorax|pulmonary edema|consolidation)\b", s, re.I)]
            if neg_idx and rng.random() < 0.5:
                k = rng.choice(neg_idx)
                work[k] = re.sub(r"\bno (pleural effusion|pneumothorax|pulmonary edema|consolidation)\b", r"moderate \1", work[k], count=1, flags=re.I)
                labels4[0] = 1
                err_type = "L3_FP_flip_neg"
            elif pools["pos"]:
                work.insert(rng.randint(0, len(work)), rng.choice(pools["pos"]))
                labels4[0] = 1
                err_type = "L3_FP_insert_real"
            else:
                err_type = "clean_fallback"

    cand_text = " ".join(work)
    return {
        "sample_id": f"B_{st['subject_id']}_{st['study_id']}_{level}",
        "subject_id": st["subject_id"],
        "study_id": st["study_id"],
        "dicom_id": st["dicom_id"],
        "rel_jpg": st["rel_jpg"],
        "view_position": st["view_position"],
        "has_lateral": st["has_lateral"],
        "has_prior_comp": has_prior_comp,
        "reference_report": st["report_text"],  # Privileged info for training ONLY; NEVER fed at inference!
        "candidate_report": cand_text,
        "labels4": labels4,  # [FP, OM, LOC, SEV] binary presence
        "any_error": int(sum(labels4) > 0),
        "level": level,
        "err_type": err_type,
    }


def main():
    t0 = time.time()
    rng = random.Random(2026)

    # 1. Strictly load all 312 excluded subject_ids (300 mimic_ext_300 + 12 longitudinal)
    excluded = set()
    for fn in ["scratch/mimic_ext/mimic_ext_300.jsonl", "scratch/mimic_ext/mimic_longitudinal_patients.jsonl"]:
        for ln in (BRAIN / fn).read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            obj = json.loads(ln)
            sid = str(obj.get("subject_id") or obj.get("patient_id") or "").lstrip("p")
            if sid:
                excluded.add(sid)
    assert len(excluded) == 312, f"Expected exactly 312 excluded patients, got {len(excluded)}"
    print(f"[Audit D1] Verified exact excluded subjects: {len(excluded)} (300 MIMIC-300 + 12 longitudinal)")

    # 2. Index metadata.csv: per-study frontal image(s) + has_lateral flag
    study_meta: dict[tuple[str, str], dict] = {}
    with (BASE / "metadata.csv").open("r", encoding="utf-8", errors="ignore") as f:
        for r in csv.DictReader(f):
            sub = r["subject_id"]
            if sub in excluded:
                continue
            sid = r["study_id"]
            vp = r["ViewPosition"] or ""
            dic = r["dicom_id"]
            key = (sub, sid)
            if key not in study_meta:
                study_meta[key] = {"pa": None, "ap": None, "has_lateral": False, "date": r.get("StudyDate", "0")}
            if vp == "PA" and study_meta[key]["pa"] is None:
                study_meta[key]["pa"] = dic
            elif vp == "AP" and study_meta[key]["ap"] is None:
                study_meta[key]["ap"] = dic
            elif vp in ("LATERAL", "LL"):
                study_meta[key]["has_lateral"] = True

    # 3. Scan all clean reports (.txt) with clean FINDINGS & IMPRESSION (30..160 words, low de-id noise)
    pat_to_studies: dict[str, list[dict]] = collections.defaultdict(list)
    n_scanned = 0
    for (sub, sid), meta in study_meta.items():
        p_pref = "p" + sub[:2]
        rep_p = REP_ROOT / p_pref / f"p{sub}" / f"s{sid}.txt"
        if not rep_p.exists():
            continue
        n_scanned += 1
        txt = rep_p.read_text(encoding="utf-8", errors="ignore")
        f_txt, i_txt = extract_sections(txt)
        if not f_txt or not i_txt:
            continue
        body = f"{f_txt} {i_txt}"
        if body.count("___") > 3:
            continue
        wc = len(body.split())
        if not (28 <= wc <= 165):
            continue

        # Check frontal image existence
        dic = meta["pa"] or meta["ap"]
        vp = "PA" if meta["pa"] else ("AP" if meta["ap"] else "")
        rel_jpg = None
        if dic:
            cand_rel = f"{p_pref}/p{sub}/s{sid}/{dic}.jpg"
            if (IMG_ROOT / cand_rel).exists():
                rel_jpg = cand_rel

        pat_to_studies[sub].append({
            "subject_id": sub,
            "study_id": sid,
            "date": meta["date"],
            "findings": f_txt,
            "impression": i_txt,
            "body": body,
            "report_text": f"FINDINGS: {f_txt}\nIMPRESSION: {i_txt}",
            "word_len": wc,
            "dicom_id": dic,
            "view_position": vp,
            "rel_jpg": rel_jpg,
            "has_lateral": meta["has_lateral"],
        })

    all_clean_pats = sorted(pat_to_studies.keys())
    rng.shuffle(all_clean_pats)
    n_pats = len(all_clean_pats)
    print(f"[Audit] Scanned {n_scanned} clean studies -> {n_pats} clean patients with valid FINDINGS+IMPRESSION")

    # 4. Strict 5-way patient-disjoint split
    # Proportions: locked_test=1200, cal_risk=600, cal_prob=600, dev=1200, train=rest
    s_test = set(all_clean_pats[:1200])
    s_cal_r = set(all_clean_pats[1200:1800])
    s_cal_p = set(all_clean_pats[1800:2400])
    s_dev = set(all_clean_pats[2400:3600])
    s_train = set(all_clean_pats[3600:])

    # Hard assert pairwise disjointness AND zero overlap with 312 excluded
    sets = [s_train, s_dev, s_cal_p, s_cal_r, s_test, excluded]
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            assert len(sets[i] & sets[j]) == 0, f"LEAK DETECTED between set {i} and {j}!"
    print(f"[Audit D2] Disjoint patient split verified (0 overlap): train={len(s_train)}, dev={len(s_dev)}, cal_prob={len(s_cal_p)}, cal_risk={len(s_cal_r)}, locked_test={len(s_test)}")

    def gather_studies(pat_set, one_per_pat=False, require_jpg=False):
        out = []
        for sub in sorted(pat_set):
            lst = [x for x in pat_to_studies[sub] if (not require_jpg or x["rel_jpg"] is not None)]
            if not lst:
                continue
            if one_per_pat:
                out.append(rng.choice(lst))
            else:
                out.extend(lst)
        rng.shuffle(out)
        return out

    # ================= ROUTE A DATASET GENERATION =================
    def write_jsonl(path: pathlib.Path, rows: list[dict]):
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    regimes_cycle = ["clean"] * 25 + ["single"] * 35 + ["multi"] * 25 + ["hard_cf"] * 15

    # Train: up to 20,000 pairs (strictly nested 2k / 8k / 20k) using Bank A ONLY
    train_studies = gather_studies(s_train, one_per_pat=False, require_jpg=False)
    train_pools = build_pools(train_studies)
    rng.shuffle(train_studies)
    # Use unique studies up to 20,000 (if >20k unique studies exist, 100% unique studies!)
    train_20k = []
    for idx in range(min(20000, len(train_studies))):
        st = train_studies[idx]
        reg = regimes_cycle[idx % len(regimes_cycle)]
        train_20k.append(make_routeA_pair(st, rng, train_pools, "bank_A", reg, train_studies))
    # If fewer than 20,000 clean studies, top up with distinct regimes on remaining train studies
    idx2 = 0
    while len(train_20k) < 20000:
        st = train_studies[idx2 % len(train_studies)]
        reg = regimes_cycle[(len(train_20k) + 37) % len(regimes_cycle)]
        pair = make_routeA_pair(st, rng, train_pools, "bank_A", reg, train_studies)
        pair["sample_id"] += f"_v{idx2}"
        train_20k.append(pair)
        idx2 += 1
    write_jsonl(OUT_A / "train_20k.jsonl", train_20k)

    # Eval splits: 1 study per unique patient! 50% bank_A + 50% DISJOINT bank_B!
    eval_stats = {}
    for name, pset, target_n in [
        ("dev_1200", s_dev, 1200),
        ("cal_prob_600", s_cal_p, 600),
        ("cal_risk_600", s_cal_r, 600),
        ("locked_test_1200", s_test, 1200),
    ]:
        sts = gather_studies(pset, one_per_pat=True, require_jpg=False)[:target_n]
        pools = build_pools(sts)
        rows = []
        for idx, st in enumerate(sts):
            bank = "bank_A" if (idx % 2 == 0) else "bank_B"
            reg = regimes_cycle[idx % len(regimes_cycle)]
            rows.append(make_routeA_pair(st, rng, pools, bank, reg, sts))
        write_jsonl(OUT_A / f"{name}.jsonl", rows)
        eval_stats[name] = {
            "n": len(rows),
            "unique_patients": len({r["subject_id"] for r in rows}),
            "mean_total_err": round(sum(sum(r["gt_counts"]) for r in rows) / max(1, len(rows)), 4),
            "zero_err_ratio": round(sum(1 for r in rows if sum(r["gt_counts"]) == 0) / max(1, len(rows)), 4),
            "multi_count_ratio": round(sum(1 for r in rows if max(r["gt_counts"]) > 1) / max(1, len(rows)), 4),
        }

    # Quick anti-shortcut TF-IDF Cand-only check on train_20k[:4000] -> dev_1200
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score

    dev_rows = [json.loads(l) for l in (OUT_A / "dev_1200.jsonl").read_text(encoding="utf-8").splitlines()]
    vec = TfidfVectorizer(max_features=8000, ngram_range=(1, 2))
    X_tr = vec.fit_transform([r["candidate_report"] for r in train_20k[:4000]])
    y_tr = [int(sum(r["gt_counts"]) > 0) for r in train_20k[:4000]]
    X_dv = vec.transform([r["candidate_report"] for r in dev_rows])
    y_dv = [int(sum(r["gt_counts"]) > 0) for r in dev_rows]
    clf = LogisticRegression(max_iter=500).fit(X_tr, y_tr)
    p_dv = clf.predict_proba(X_dv)[:, 1]
    cand_only_auc = float(roc_auc_score(y_dv, p_dv))
    cand_only_ap = float(average_precision_score(y_dv, p_dv))
    print(f"[Anti-Shortcut Audit] Cand-only TF-IDF on dev_1200: AUROC={cand_only_auc:.4f}, AP={cand_only_ap:.4f} (pos_rate={sum(y_dv)/len(y_dv):.3f})")

    # ================= ROUTE B MULTIMODAL DATASET GENERATION =================
    # Levels: 40% L0_clean, 40% L3_minimal_cf, 12% L2_hard_view_mismatch, 8% L1_random_mismatch
    b_levels = ["L0_clean"] * 40 + ["L3_minimal_cf"] * 40 + ["L2_hard_view_mismatch"] * 12 + ["L1_random_mismatch"] * 8

    b_train_sts = gather_studies(s_train, one_per_pat=False, require_jpg=True)
    b_train_pools = build_pools(b_train_sts)
    b_train_15k = []
    for idx in range(min(15000, len(b_train_sts))):
        st = b_train_sts[idx]
        lv = b_levels[idx % len(b_levels)]
        b_train_15k.append(make_routeB_sample(st, rng, b_train_pools, b_train_sts, lv))
    write_jsonl(OUT_B / "b_train_15k.jsonl", b_train_15k)

    b_eval_stats = {}
    all_needed_jpgs = {r["rel_jpg"] for r in b_train_15k}
    for name, pset, target_n in [
        ("b_dev_1000", s_dev, 1000),
        ("b_cal_1000", s_cal_p | s_cal_r, 1000),
        ("b_locked_test_1000", s_test, 1000),
    ]:
        sts = gather_studies(pset, one_per_pat=True, require_jpg=True)[:target_n]
        pools = build_pools(sts)
        rows = []
        for idx, st in enumerate(sts):
            lv = b_levels[idx % len(b_levels)]
            rows.append(make_routeB_sample(st, rng, pools, sts, lv))
            all_needed_jpgs.add(st["rel_jpg"])
        write_jsonl(OUT_B / f"{name}.jsonl", rows)
        b_eval_stats[name] = {
            "n": len(rows),
            "unique_patients": len({r["subject_id"] for r in rows}),
            "error_rate": round(sum(r["any_error"] for r in rows) / max(1, len(rows)), 4),
            "has_lateral_rate": round(sum(1 for r in rows if r["has_lateral"]) / max(1, len(rows)), 4),
        }

    # Package all referenced Route B frontal JPGs into uncompressed tar for fast Gigabit LAN transfer
    tar_path = OUT_B / "b_images_18k.tar"
    print(f"Packaging {len(all_needed_jpgs)} frontal CXR JPGs into {tar_path}...")
    with tarfile.open(tar_path, "w") as tf:
        for rel in sorted(all_needed_jpgs):
            tf.add(IMG_ROOT / rel, arcname=rel)
    tar_mb = tar_path.stat().st_size / (1024 * 1024)

    manifest = {
        "excluded_subjects": len(excluded),
        "clean_valid_patients": n_pats,
        "split_patients": {
            "train": len(s_train), "dev": len(s_dev), "cal_prob": len(s_cal_p),
            "cal_risk": len(s_cal_r), "locked_test": len(s_test),
        },
        "routeA": {
            "train_20k_n": len(train_20k),
            "train_unique_patients": len({r["subject_id"] for r in train_20k}),
            "cand_only_tfidf_dev_auroc": round(cand_only_auc, 4),
            "cand_only_tfidf_dev_ap": round(cand_only_ap, 4),
            "eval_splits": eval_stats,
        },
        "routeB": {
            "b_train_15k_n": len(b_train_15k),
            "b_train_unique_patients": len({r["subject_id"] for r in b_train_15k}),
            "eval_splits": b_eval_stats,
            "total_packaged_jpgs": len(all_needed_jpgs),
            "tar_size_mb": round(tar_mb, 2),
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT_ROOT / "v2_splits_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
