#!/usr/bin/env python3
"""
Upgraded RadGraph Assertion Graph Engine for KG2026 Open-Ended Project.
Key improvements verified after smoke testing:
  1. Modifier-chain merging: attaches `modify`-linked adjectives/qualifiers onto head
     observation nodes instead of emitting standalone modifier assertions.
  2. Sentence-local attribute scoping: extracts laterality, severity, uncertainty,
     and temporal change strictly from the assertion + its containing sentence.
  3. Clinical synonym canonicalization for chest X-ray core findings.
  4. Separated Hungarian Algorithm alignment (concept + anatomy ONLY during matching;
     polarity/laterality/severity/temporal/uncertainty scored AFTER alignment).
  5. SynapseDock-derived 5-state fact_key audit + compact 1-2 hop conflict subgraph builder.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

# Canonical synonym normalization for core CXR concepts
CONCEPT_SYNONYMS = {
    "cardiac silhouette": "cardiomegaly",
    "heart size": "cardiomegaly",
    "heart": "cardiomegaly",
    "cardiomediastinal silhouette": "cardiomegaly",
    "pleural fluid": "pleural effusion",
    "effusions": "pleural effusion",
    "effusion": "pleural effusion",
    "infiltrate": "opacity",
    "infiltrates": "opacity",
    "airspace disease": "opacity",
    "airspace opacity": "opacity",
    "consolidation": "opacity",
    "opacities": "opacity",
    "atelectatic": "atelectasis",
    "vascular congestion": "edema",
    "pulmonary edema": "edema",
    "interstitial edema": "edema",
    "pneumothoraces": "pneumothorax",
    "nodules": "nodule",
    "masses": "mass",
    "fractures": "fracture",
    "granulomas": "granuloma",
}

STOP_STANDALONE_OBS = {
    "normal", "unremarkable", "clear", "within", "limits", "acute", "focal",
    "significant", "grossly", "visible", "evidence", "change", "changes",
    "abnormality", "abnormalities", "findings", "finding", "disease", "process",
    "size", "contour", "contours", "bilateral", "bilaterally", "mild", "moderate",
    "severe", "small", "large", "borderline", "stable", "unchanged", "new",
    "prior", "previous", "exam", "examination", "study", "comparison",
}

LAT_PAT = {
    "bilateral": re.compile(r"\b(bilateral|bilaterally|both\s+lungs?|both\s+bases?)\b", re.I),
    "left": re.compile(r"\b(left|left-sided|leftward|lul|lll)\b", re.I),
    "right": re.compile(r"\b(right|right-sided|rightward|rul|rml|rll)\b", re.I),
}

SEV_PAT = {
    "severe": re.compile(r"\b(severe|large|marked|extensive|massive|prominent)\b", re.I),
    "moderate": re.compile(r"\b(moderate|moderately)\b", re.I),
    "mild": re.compile(r"\b(mild|mildly|small|minimal|minimally|trace|tiny|slight|subtle|minor)\b", re.I),
    "borderline": re.compile(r"\b(borderline|top normal|upper limits?)\b", re.I),
}

TEMP_PAT = {
    "improved": re.compile(r"\b(resolv\w*|improv\w*|decreas\w*|diminish\w*|smaller\s+compared|less\s+prominent)\b", re.I),
    "worsened": re.compile(r"\b(worsen\w*|increas\w*|new\s+\w+|newly\s+developed|progress\w*|more\s+prominent)\b", re.I),
    "unchanged": re.compile(r"\b(unchanged|stable|no\s+significant\s+change|no\s+interval\s+change|since\s+(?:the\s+)?(?:prior|previous)|compared\s+to\s+(?:the\s+)?(?:prior|previous)|persistent)\b", re.I),
}

UNCERT_PAT = re.compile(
    r"\b(possible|possibly|probable|probably|may\s+represent|could\s+represent|likely|suggest\w*|suspicious|cannot\s+exclude|questionable|equivocal|versus|vs\.?)\b",
    re.I,
)


def split_sentences(text: str) -> List[str]:
    sents = re.split(r"(?<=[.!?])\s+|\n+", (text or "").strip())
    return [s.strip() for s in sents if s.strip()]


def find_containing_sentence(text: str, token_str: str) -> str:
    sents = split_sentences(text)
    tok_l = token_str.lower().strip()
    for s in sents:
        if tok_l and tok_l in s.lower():
            return s
    return text


def canonicalize_concept(raw_phrase: str) -> str:
    p = re.sub(r"\s+", " ", (raw_phrase or "").lower().strip())
    for k, v in CONCEPT_SYNONYMS.items():
        if p == k or k in p:
            return v
    return p


def token_jaccard(a: str, b: str) -> float:
    sa, sb = set(re.findall(r"[a-z0-9]+", a.lower())), set(re.findall(r"[a-z0-9]+", b.lower()))
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


@dataclass
class MedicalAssertion:
    id: str
    raw_concept: str
    concept: str
    anatomy: str
    laterality: str
    polarity: str      # present / absent / uncertain
    severity: str      # none / borderline / mild / moderate / severe
    uncertainty: int   # 0 / 1
    temporal: str      # current / improved / worsened / unchanged
    modifiers: List[str]
    sentence: str
    fact_key: str


def extract_merged_assertions(rg_item: dict, raw_text: str) -> List[MedicalAssertion]:
    """
    Merge `modify`-linked children onto their head OBS node and extract sentence-local attributes.
    """
    entities = rg_item.get("entities", {})
    if not entities:
        return []

    # Track incoming `modify` edges: child --modify--> head
    modified_by: Dict[str, List[str]] = {}
    is_pure_modifier = set()
    for eid, ent in entities.items():
        lbl = ent.get("label", "")
        for rel_type, tgt_id in ent.get("relations", []):
            if rel_type == "modify" and tgt_id in entities:
                modified_by.setdefault(tgt_id, []).append(eid)
                # If a node's ONLY role is modifying another OBS node (e.g. "small" -> "effusion")
                tgt_lbl = entities[tgt_id].get("label", "")
                if lbl.startswith("OBS") and tgt_lbl.startswith("OBS"):
                    is_pure_modifier.add(eid)

    assertions: List[MedicalAssertion] = []
    for eid, ent in entities.items():
        lbl = ent.get("label", "")
        if not lbl.startswith("OBS"):
            continue
        if eid in is_pure_modifier:
            continue

        tok = ent.get("tokens", "").lower().strip()
        if not tok:
            continue

        # Collect modifiers (both outgoing and incoming `modify` edges) & anatomy (`located_at`)
        anats: List[str] = []
        mods: List[str] = []
        for rel_type, tgt_id in ent.get("relations", []):
            tgt = entities.get(tgt_id, {})
            t_tok = tgt.get("tokens", "").lower().strip()
            if not t_tok:
                continue
            if rel_type == "located_at":
                anats.append(t_tok)
                # Also grab anatomy's own modifiers (e.g. "left" -> "lower lobe")
                for mod_id in modified_by.get(tgt_id, []):
                    mt = entities.get(mod_id, {}).get("tokens", "").lower().strip()
                    if mt:
                        anats.append(mt)
            elif rel_type == "modify":
                mods.append(t_tok)

        for mod_id in modified_by.get(eid, []):
            mt = entities.get(mod_id, {}).get("tokens", "").lower().strip()
            if mt:
                mods.append(mt)

        # Build head concept phrase (combine multi-word clinical compound if helpful)
        raw_phrase = tok
        if tok in STOP_STANDALONE_OBS:
            # Skip unanchored generic adjectives unless attached to a meaningful anatomy (e.g. "normal" + "heart")
            if not anats:
                continue
            raw_phrase = f"{' '.join(sorted(set(anats)))} {tok}"

        canon = canonicalize_concept(raw_phrase)
        # If concept is still generic like "enlarged" and anatomy is "heart/cardiac", map to cardiomegaly
        anat_str = " ".join(sorted(set(anats))) if anats else "unspecified"
        if any(w in raw_phrase for w in ("enlarg", "cardiomeg")) or (
            any(w in anat_str for w in ("cardiac", "heart")) and any(w in (raw_phrase + " " + " ".join(mods)) for w in ("enlarg", "borderline", "prominent", "normal", "unremarkable"))
        ):
            canon = "cardiomegaly"

        sent = find_containing_sentence(raw_text, tok)
        local_ctx = " ".join([raw_phrase, anat_str, " ".join(mods), sent])

        # Polarity
        pol = "present" if lbl == "OBS-DP" else ("absent" if lbl == "OBS-DA" else "uncertain")
        # Handle "heart size is normal" -> cardiomegaly absent!
        if canon == "cardiomegaly" and re.search(r"\b(normal|unremarkable|within\s+normal\s+limits)\b", " ".join([raw_phrase] + mods + [sent]), re.I):
            pol = "absent"

        # Laterality (prioritize anatomy/modifier context, then sentence)
        lat = "none"
        lat_ctx = " ".join([anat_str, " ".join(mods), sent])
        for k, pat in LAT_PAT.items():
            if pat.search(lat_ctx):
                lat = k
                break

        # Severity
        sev = "none"
        sev_ctx = " ".join([raw_phrase, " ".join(mods), sent])
        for k, pat in SEV_PAT.items():
            if pat.search(sev_ctx):
                sev = k
                break

        # Temporal (strictly sentence-local!)
        temp = "current"
        for k, pat in TEMP_PAT.items():
            if pat.search(sent):
                temp = k
                break

        # Uncertainty
        unc = 1 if (lbl == "OBS-U" or UNCERT_PAT.search(sent)) else 0
        if unc == 1 and pol == "present":
            pol = "uncertain"

        fact_key = f"{canon}|{anat_str}|{lat}|{temp}"
        assertions.append(
            MedicalAssertion(
                id=eid,
                raw_concept=raw_phrase,
                concept=canon,
                anatomy=anat_str,
                laterality=lat,
                polarity=pol,
                severity=sev,
                uncertainty=unc,
                temporal=temp,
                modifiers=sorted(set(mods)),
                sentence=sent,
                fact_key=fact_key,
            )
        )

    # Deduplicate identical (concept, anatomy, laterality, polarity) inside the same report
    deduped: List[MedicalAssertion] = []
    seen = set()
    for a in assertions:
        sig = (a.concept, a.anatomy, a.laterality, a.polarity, a.temporal)
        if sig not in seen:
            seen.add(sig)
            deduped.append(a)
    return deduped


def align_and_extract_features(
    ref_asserts: List[MedicalAssertion],
    cand_asserts: List[MedicalAssertion],
    match_thresh: float = 0.65,
) -> Tuple[np.ndarray, List[dict], dict]:
    """
    Separated concept+anatomy alignment via Hungarian Algorithm, followed by
    5-dim conflict analysis, 10-dim cheap feature vector g, SynapseDock 5-state audit,
    and compact conflict subgraph for System-2 Graph-LLM.
    """
    n_r, n_c = len(ref_asserts), len(cand_asserts)
    if n_r == 0 and n_c == 0:
        return np.zeros(10, dtype=np.float32), [], {
            "conflicts": [],
            "unmatched_ref_positive": [],
            "unmatched_cand_positive": [],
            "stats": {"n_ref_assertions": 0, "n_cand_assertions": 0, "n_matched": 0, "n_conflicts": 0},
        }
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
        missing_attr = sum(1 for a in (ref_asserts + cand_asserts) if a.anatomy == "unspecified") / max(1, n_r + n_c)
        g = np.array([
            0.0,
            len(ur_pos) / max(1, n_r) if n_r > 0 else 0.0,
            len(uc_pos) / max(1, n_c) if n_c > 0 else 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, float(missing_attr),
        ], dtype=np.float32)
        subg = {
            "conflicts": [],
            "unmatched_ref_positive": ur_pos[:5],
            "unmatched_cand_positive": uc_pos[:5],
            "stats": {"n_ref_assertions": n_r, "n_cand_assertions": n_c, "n_matched": 0, "n_conflicts": 0},
        }
        return g, [], subg

    # Step 1: Separated concept + anatomy cost matrix (NO polarity/laterality/severity penalty!)
    cost = np.ones((n_r, n_c), dtype=np.float32)
    for i, r in enumerate(ref_asserts):
        for j, c in enumerate(cand_asserts):
            d_con = 0.0 if r.concept == c.concept else (1.0 - token_jaccard(r.concept, c.concept))
            if r.anatomy == "unspecified" or c.anatomy == "unspecified":
                d_anat = 0.35
            else:
                d_anat = 0.0 if r.anatomy == c.anatomy else (1.0 - token_jaccard(r.anatomy, c.anatomy))
            cost[i, j] = 0.80 * d_con + 0.20 * d_anat

    # Pad for dummy unmatched assignments
    size = n_r + n_c
    padded = np.full((size, size), match_thresh, dtype=np.float32)
    padded[:n_r, :n_c] = cost
    row_ind, col_ind = linear_sum_assignment(padded)

    matches = []
    conflicts_subg = []
    matched_r, matched_c = set(), set()
    pol_conf = lat_conf = temp_conf = unc_conf = sev_conf = anat_mis = ambig = 0

    for r_idx, c_idx in zip(row_ind, col_ind):
        if r_idx < n_r and c_idx < n_c and cost[r_idx, c_idx] < match_thresh:
            matched_r.add(r_idx)
            matched_c.add(c_idx)
            ra, ca = ref_asserts[r_idx], cand_asserts[c_idx]

            both_absent = (ra.polarity == "absent" and ca.polarity == "absent")
            p_err = int(ra.polarity != ca.polarity)
            l_err = 0 if both_absent else int(ra.laterality != ca.laterality and (ra.laterality != "none" or ca.laterality != "none"))
            t_err = int(ra.temporal != ca.temporal)
            u_err = int(ra.uncertainty != ca.uncertainty)
            s_err = 0 if both_absent else int(ra.severity != ca.severity and ra.severity != "none" and ca.severity != "none")
            a_err = 0 if both_absent else int(ra.anatomy != ca.anatomy and ra.anatomy != "unspecified" and ca.anatomy != "unspecified")
            close_cands = int((cost[r_idx] <= cost[r_idx, c_idx] + 0.15).sum()) - 1

            pol_conf += p_err
            lat_conf += l_err
            temp_conf += t_err
            unc_conf += u_err
            sev_conf += s_err
            anat_mis += a_err
            ambig += int(close_cands > 0)

            n_flags = p_err + l_err + t_err + u_err + s_err + a_err
            if n_flags == 0:
                event = "Skip"
            elif p_err or l_err or u_err or s_err or a_err:
                event = "Conflict"
            else:
                event = "TemporalTransition"

            rec = {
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
                "cost": round(float(cost[r_idx, c_idx]), 3),
                "event": event,
                "flags": {"pol": p_err, "lat": l_err, "temp": t_err, "unc": u_err, "sev": s_err, "anat": a_err},
            }
            matches.append(rec)
            if event != "Skip":
                conflicts_subg.append({
                    **rec,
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

    # Count only present/uncertain unmatched assertions as potential omissions/hallucinations
    unmatched_ref_pos = sum(1 for u in unmatched_ref if u["polarity"] != "absent")
    unmatched_cand_pos = sum(1 for u in unmatched_cand if u["polarity"] != "absent")
    missing_attr = sum(1 for a in (ref_asserts + cand_asserts) if a.anatomy == "unspecified") / max(1, n_r + n_c)

    g = np.array([
        len(matched_r) / max(1, n_r),                             # g1: concept match coverage
        unmatched_ref_pos / max(1, n_r),                          # g2: unmatched positive ref ratio (omission signal)
        unmatched_cand_pos / max(1, n_c),                         # g3: unmatched positive cand ratio (hallucination signal)
        float(pol_conf),                                          # g4: polarity conflicts
        float(lat_conf + sev_conf),                               # g5: laterality + severity conflicts
        float(temp_conf),                                         # g6: temporal comparison conflicts
        float(unc_conf),                                          # g7: uncertainty conflicts
        float(anat_mis) / max(1, len(matches)),                   # g8: anatomy path mismatch
        float(ambig) / max(1, len(matches)),                      # g9: match ambiguity
        float(missing_attr),                                      # g10: missing attribute ratio
    ], dtype=np.float32)

    compact_subgraph = {
        "conflicts": conflicts_subg[:6],
        "unmatched_ref_positive": [u for u in unmatched_ref if u["polarity"] != "absent"][:5],
        "unmatched_cand_positive": [u for u in unmatched_cand if u["polarity"] != "absent"][:5],
        "stats": {
            "n_ref_assertions": n_r,
            "n_cand_assertions": n_c,
            "n_matched": len(matches),
            "n_conflicts": len(conflicts_subg),
        },
    }
    return g, matches, compact_subgraph
