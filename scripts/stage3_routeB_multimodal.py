#!/usr/bin/env python3
"""
Stage 3 (Route B): Reference-Free Multimodal Frontal CXR Verification & Selective VLM Cascade.
Follows all Astra Go/No-Go gates:
  1. Gate B1-B2: Verify MedGemma2:E4B + 991MB mmproj (and Gemma4:E4B + mmproj) with --reasoning-budget 0
     on 120 stratified frontal CXRs (L0_clean / L3_minimal_cf / L2_hard / L1_random), measuring
     exact VLM latency T_VLM, VRAM, vision sensitivity, and VLM AP/F1.
  2. Vision Backbone Caching (ALL 18,000 clean frontal CXRs):
       - Medical ViT: BiomedCLIP (ViT-B/16, PMC-15M pretrained via open_clip)
       - High-Res CNN Control: ConvNeXt-Tiny (384x384 via timm)
     Measures exact single-image latency T_vis -> exact cost ratio r = T_small / T_VLM!
  3. Reference-Free Cross-Modal Fusion Training (2k -> 5k -> 15k) on {FP, OM, LOC, SEV} + any_error
     + explicit prior_comparison_unknown flag, using BiomedBERT text encoder + projected visual features.
  4. Strict Negative Controls across Level 1 / Level 2 / Level 3 on b_dev_1000 & b_locked_test_1000:
       - Cand-Only (text-only BiomedBERT)
       - Image-Only (visual-only linear/MLP probe)
       - Image-Shuffled Negative Control -> exact Delta_vis = AP(Image,Cand) - AP(Shuffled,Cand)!
       - Multimodal Cascade (Small Multimodal -> MedGemma2:E4B VLM) cost/AP tradeoff!

Output: results/v2_routeB/stage3_routeB_multimodal.json
"""
from __future__ import annotations

import base64
import copy
import gc
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

PROJ = Path("/home/mrapple/KG_FinalProject")
os.environ["HF_HOME"] = str(PROJ / "models" / "hf_cache")
os.environ["HUGGINGFACE_HUB_CACHE"] = str(PROJ / "models" / "hf_cache" / "hub")
os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

sys.path.insert(0, str(PROJ / "repos" / "crepe"))
from crepe.models import BertForCategoryErrorRegression

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_B = PROJ / "data" / "v2_large_scale" / "routeB"
IMG_DIR = DATA_B / "images"
FEAT_DIR = PROJ / "data" / "cache" / "v2_routeB_feats"
OUT_RES = PROJ / "results" / "v2_routeB"
CKPT_DIR = PROJ / "models" / "checkpoints" / "v2_routeB"
FEAT_DIR.mkdir(parents=True, exist_ok=True)
OUT_RES.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)

LLAMA_SERVER = "/home/mrapple/llama.cpp/build/bin/llama-server"
VLM_BLOBS = {
    "medgemma2_e4b": (
        "/usr/share/ollama/.ollama/models/blobs/sha256-fb9c8ede261bede13f3efe6569c7f06b3f1ad6ffbd8da4a2d36ef2a3c7472263",
        "/usr/share/ollama/.ollama/models/blobs/sha256-995f29c8222ca5fe3ebd5306bb733338d4da515a1059f301b999625a4dcb47fb",
    ),
    "gemma4_e4b": (
        "/usr/share/ollama/.ollama/models/blobs/sha256-370c2879f17648d337b0ab4e208fdce348e24d1060064e93d7645daafd56d39c",
        "/usr/share/ollama/.ollama/models/blobs/sha256-4cb21b935cd7e79daed76f3154e82f2f160ad7a9d8d22cb5f14c7b93d5fb38ba",
    ),
}
CATS4 = ["FP", "OM", "LOC", "SEV"]


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def seed_all(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def query_vram_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return -1


# ================= 1. GATE B1-B2: VLM MULTIMODAL TEACHER BENCHMARK =================
def run_vlm_eval_slice(vlm_key: str, rows_slice: list[dict], port: int = 18092) -> dict:
    cache_p = FEAT_DIR / f"vlm_{vlm_key}_dev120.json"
    if cache_p.exists():
        print(f"  [Cache HIT] {cache_p.name}", flush=True)
        return json.loads(cache_p.read_text(encoding="utf-8"))

    model_blob, mmproj_blob = VLM_BLOBS[vlm_key]
    cmd = [
        LLAMA_SERVER, "-m", model_blob, "--mmproj", mmproj_blob,
        "--port", str(port), "-ngl", "99", "-c", "4096", "-fa", "off",
        "--reasoning-budget", "0", "--log-disable",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        ready = False
        for _ in range(90):
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server failed for {vlm_key}: {proc.stderr.read()[-1000:]}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(1.0)
        if not ready:
            raise RuntimeError(f"Timeout starting {vlm_key}")

        vram_mib = query_vram_mib()
        preds_rec = []
        lats = []

        gbnf_vlm = (
            'root ::= "{\\"any_err\\":" num ",\\"fp\\":" num ",\\"om\\":" num ",\\"loc\\":" num ",\\"sev\\":" num "}"\n'
            'num ::= "100" | [1-9] [0-9] | [0-9]\n'
        )

        def call_vlm(img_path: Path, cand_report: str) -> tuple[str, float, dict]:
            b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
            prompt = (
                "You are a board-certified chest radiologist auditing a candidate report directly against the attached frontal chest X-ray.\n"
                f"Candidate Report:\n{cand_report}\n\n"
                "Check ONLY observable visual facts on this frontal image (ignore prior comparison statements). "
                "Output ONLY compact JSON with integer scores 0-100 for probability of error:\n"
                '{"any_err":0-100,"fp":0-100,"om":0-100,"loc":0-100,"sev":0-100}'
            )
            payload = {
                "model": vlm_key,
                "temperature": 0.0,
                "max_tokens": 48,
                "grammar": gbnf_vlm,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                        {"type": "text", "text": prompt},
                    ],
                }],
            }
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            t0 = time.perf_counter()
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            dt = (time.perf_counter() - t0) * 1000.0
            msg = data["choices"][0]["message"]
            txt = (msg.get("content") or msg.get("reasoning_content") or "").strip()
            return txt, dt, data.get("timings", {})

        # Warmup 2 calls + vision sensitivity check (same report, matched vs swapped image!)
        for i in range(2):
            call_vlm(IMG_DIR / rows_slice[i]["rel_jpg"], rows_slice[i]["candidate_report"])

        sens_diffs = 0
        for i in range(10):
            r = rows_slice[i]
            other = rows_slice[(i + 50) % len(rows_slice)]
            t_m, _, _ = call_vlm(IMG_DIR / r["rel_jpg"], r["candidate_report"])
            t_s, _, _ = call_vlm(IMG_DIR / other["rel_jpg"], r["candidate_report"])
            if t_m != t_s:
                sens_diffs += 1

        json_re = re.compile(r"\{.*?\}", re.S)
        valid_json = 0
        for idx, r in enumerate(rows_slice):
            txt, dt, tm = call_vlm(IMG_DIR / r["rel_jpg"], r["candidate_report"])
            lats.append(dt)
            parsed = {"any_err": 50.0, "fp": 50.0, "om": 50.0, "loc": 50.0, "sev": 50.0}
            m = json_re.search(txt)
            if m:
                try:
                    obj = json.loads(m.group(0))
                    for k in parsed:
                        if k in obj:
                            parsed[k] = float(np.clip(float(obj[k]), 0.0, 100.0))
                    valid_json += 1
                except Exception:
                    pass
            preds_rec.append({
                "sample_id": r["sample_id"],
                "level": r["level"],
                "any_error": r["any_error"],
                "labels4": r["labels4"],
                "prob_any": parsed["any_err"] / 100.0,
                "probs4": [parsed[k] / 100.0 for k in ("fp", "om", "loc", "sev")],
                "raw": txt[:140],
                "lat_ms": round(dt, 2),
                "prompt_n": tm.get("prompt_n"),
            })
            if (idx + 1) % 30 == 0:
                print(f"  [VLM {vlm_key}] {idx+1}/{len(rows_slice)} done | mean_ms={np.mean(lats):.1f} valid={valid_json}/{idx+1}", flush=True)

        y_any = np.array([x["any_error"] for x in preds_rec])
        p_any = np.array([x["prob_any"] for x in preds_rec])
        res = {
            "vlm_key": vlm_key,
            "n": len(preds_rec),
            "vram_mib": vram_mib,
            "vision_sensitivity_10pairs": sens_diffs,
            "valid_json_rate": round(valid_json / len(preds_rec), 4),
            "mean_lat_ms": round(float(np.mean(lats)), 2),
            "p95_lat_ms": round(float(np.percentile(lats, 95)), 2),
            "overall_any_ap": round(float(average_precision_score(y_any, p_any)), 4),
            "overall_any_auroc": round(float(roc_auc_score(y_any, p_any)), 4),
            "overall_any_f1_05": round(float(f1_score(y_any, (p_any >= 0.5).astype(int), zero_division=0)), 4),
            "by_level": {},
            "records": preds_rec,
        }
        for lv in ["L1_random_mismatch", "L2_hard_view_mismatch", "L3_minimal_cf"]:
            sub = [x for x in preds_rec if x["level"] in ("L0_clean", lv)]
            ys = np.array([x["any_error"] for x in sub])
            ps = np.array([x["prob_any"] for x in sub])
            res["by_level"][lv] = {
                "n": len(sub),
                "ap": round(float(average_precision_score(ys, ps)), 4),
                "auroc": round(float(roc_auc_score(ys, ps)), 4),
            }
        cache_p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  >>> [VLM {vlm_key}] VRAM={vram_mib}MiB lat={res['mean_lat_ms']}ms sens={sens_diffs}/10 AP={res['overall_any_ap']:.4f} AUROC={res['overall_any_auroc']:.4f} L1/L2/L3 AUROC={res['by_level']['L1_random_mismatch']['auroc']:.3f}/{res['by_level']['L2_hard_view_mismatch']['auroc']:.3f}/{res['by_level']['L3_minimal_cf']['auroc']:.3f}", flush=True)
        return res
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        time.sleep(2.0)


# ================= 2. VISION FEATURE CACHING (ALL 18,000 FRONTAL CXRs) =================
class ImgListDS(Dataset):
    def __init__(self, rel_paths: list[str], tfm):
        self.paths = rel_paths
        self.tfm = tfm

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(IMG_DIR / self.paths[i]).convert("RGB")
        return self.tfm(img)


def cache_vision_features(backbone_name: str, all_rel_paths: list[str]) -> tuple[dict[str, int], np.ndarray, float]:
    idx_p = FEAT_DIR / f"{backbone_name}_index.json"
    arr_p = FEAT_DIR / f"{backbone_name}_feats.npy"
    meta_p = FEAT_DIR / f"{backbone_name}_meta.json"
    if idx_p.exists() and arr_p.exists() and meta_p.exists():
        idx_map = json.loads(idx_p.read_text(encoding="utf-8"))
        feats = np.load(arr_p)
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if len(idx_map) == len(all_rel_paths):
            print(f"  [Feat Cache HIT] {backbone_name}: shape={feats.shape}, single_ms={meta['bs1_ms']}", flush=True)
            return idx_map, feats, meta["bs1_ms"]

    print(f"  [Caching Vision Features] {backbone_name} across {len(all_rel_paths)} frontal CXRs...", flush=True)
    vis_dir = PROJ / "models" / "routeB_vision"
    if backbone_name == "biomedclip":
        import timm
        # Load exact BiomedCLIP ViT-B/16 visual tower offline from downloaded open_clip_pytorch_model.bin!
        cfg_json = json.loads((vis_dir / "biomedclip" / "open_clip_config.json").read_text(encoding="utf-8"))
        sd_full = torch.load(vis_dir / "biomedclip" / "open_clip_pytorch_model.bin", map_location="cpu", weights_only=True)
        # Extract visual.trunk.* and visual.head.proj.* cleanly
        trunk = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=0)
        trunk_sd = {k[len("visual.trunk."):]: v for k, v in sd_full.items() if k.startswith("visual.trunk.")}
        miss, unexp = trunk.load_state_dict(trunk_sd, strict=False)
        print(f"  [BiomedCLIP offline visual trunk] loaded={len(trunk_sd)} missing={len(miss)} unexpected={len(unexp)}", flush=True)
        proj_w = sd_full.get("visual.head.proj.weight")
        class BiomedCLIPVisual(nn.Module):
            def __init__(self, t, pw):
                super().__init__()
                self.trunk = t
                self.proj = nn.Linear(pw.shape[1], pw.shape[0], bias=False) if pw is not None else nn.Identity()
                if pw is not None:
                    self.proj.weight.data.copy_(pw)
            def forward(self, x):
                return self.proj(self.trunk(x))
        visual = BiomedCLIPVisual(trunk, proj_w).to(DEVICE).eval()
        del sd_full
        preprocess = transforms.Compose([
            transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073], std=[0.26862954, 0.26130258, 0.27577711]),
        ])
        encode_fn = lambda x: visual(x)
    elif backbone_name == "convnext_tiny_384":
        import timm
        from safetensors.torch import load_file as st_load
        visual = timm.create_model("convnext_tiny.fb_in22k_ft_in1k_384", pretrained=False, num_classes=0)
        sd_cn = st_load(str(vis_dir / "convnext384" / "model.safetensors"))
        sd_cn = {k: v for k, v in sd_cn.items() if not k.startswith("head.fc.")}
        miss, unexp = visual.load_state_dict(sd_cn, strict=False)
        print(f"  [ConvNeXt-Tiny-384 offline] loaded={len(sd_cn)} missing={len(miss)} unexpected={len(unexp)}", flush=True)
        visual = visual.to(DEVICE).eval()
        preprocess = transforms.Compose([
            transforms.Resize((384, 384), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        encode_fn = lambda x: visual(x)
    else:
        raise ValueError(backbone_name)

    # Measure exact bs=1 latency (after 5 warmups, 100 images)
    ds = ImgListDS(all_rel_paths, preprocess)
    with torch.no_grad():
        for i in range(5):
            x1 = ds[i].unsqueeze(0).to(DEVICE)
            with torch.amp.autocast("cuda", enabled=True):
                _ = encode_fn(x1)
        torch.cuda.synchronize()
        t_b1 = time.perf_counter()
        for i in range(100):
            x1 = ds[i].unsqueeze(0).to(DEVICE)
            with torch.amp.autocast("cuda", enabled=True):
                _ = encode_fn(x1)
        torch.cuda.synchronize()
        bs1_ms = (time.perf_counter() - t_b1) * 1000.0 / 100.0

    # Batch extract all 18,000 images cleanly
    dl = DataLoader(ds, batch_size=128, shuffle=False, num_workers=4, pin_memory=True)
    chunks = []
    t0 = time.time()
    with torch.no_grad():
        for xb in dl:
            xb = xb.to(DEVICE, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=True):
                fb = encode_fn(xb)
            fb = F.normalize(fb.float(), dim=-1)
            chunks.append(fb.cpu().numpy().astype(np.float16))
    feats = np.vstack(chunks)
    idx_map = {p: i for i, p in enumerate(all_rel_paths)}
    np.save(arr_p, feats)
    idx_p.write_text(json.dumps(idx_map), encoding="utf-8")
    meta_p.write_text(json.dumps({"bs1_ms": round(bs1_ms, 3), "shape": list(feats.shape), "extract_sec": round(time.time() - t0, 1)}), encoding="utf-8")
    print(f"  [Cached {backbone_name}] shape={feats.shape} ({feats.nbytes/1048576:.1f} MiB) in {time.time()-t0:.1f}s | bs=1 lat={bs1_ms:.2f}ms", flush=True)

    del visual
    gc.collect()
    torch.cuda.empty_cache()
    return idx_map, feats, bs1_ms


# ================= 3. CROSS-MODAL FUSION MODEL & TRAINING =================
class RouteBDataset(Dataset):
    def __init__(self, rows: list[dict], idx_map: dict[str, int], feats: np.ndarray, shuffle_img: bool = False):
        self.rows = rows
        self.idx_map = idx_map
        self.feats = feats
        self.perm = np.random.default_rng(777).permutation(len(rows)) if shuffle_img else None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img_row = self.rows[self.perm[i]] if self.perm is not None else r
        v = self.feats[self.idx_map[img_row["rel_jpg"]]].astype(np.float32)
        return {
            "cand": r["candidate_report"],
            "vis": v,
            "any_err": float(r["any_error"]),
            "labels4": np.asarray(r["labels4"], dtype=np.float32),
            "prior_unk": float(r["has_prior_comp"]),
        }


def make_b_collate(tok, max_len: int = 256):
    def collate(batch):
        enc = tok([b["cand"] for b in batch], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        enc["vis"] = torch.tensor(np.stack([b["vis"] for b in batch]), dtype=torch.float32)
        enc["any_err"] = torch.tensor([b["any_err"] for b in batch], dtype=torch.float32)
        enc["labels4"] = torch.tensor(np.stack([b["labels4"] for b in batch]), dtype=torch.float32)
        enc["prior_unk"] = torch.tensor([b["prior_unk"] for b in batch], dtype=torch.float32)
        return enc
    return collate


class CrossModalVerifier(nn.Module):
    """
    Reference-Free Multimodal System-1:
      mode='fusion'    : Frozen visual tower projection + BiomedBERT text + symmetric cross-modal interaction
      mode='cand_only' : Text-only BiomedBERT control (ZERO visual input)
      mode='img_only'  : Vision-only MLP control (ZERO text input)
    Outputs: any_err logit, 4-cat {FP, OM, LOC, SEV} logits, and explicit prior_comp_unknown logit.
    """

    def __init__(self, bert_encoder: nn.Module | None, vis_dim: int, mode: str = "fusion", proj_dim: int = 384):
        super().__init__()
        self.mode = mode
        self.bert = bert_encoder
        if mode in ("fusion", "img_only"):
            self.vis_proj = nn.Sequential(nn.Linear(vis_dim, proj_dim), nn.LayerNorm(proj_dim), nn.GELU())
        if mode in ("fusion", "cand_only"):
            self.txt_proj = nn.Sequential(nn.Linear(768, proj_dim), nn.LayerNorm(proj_dim), nn.GELU())

        in_dim = proj_dim * 4 if mode == "fusion" else proj_dim
        self.head = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(in_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        self.any_head = nn.Linear(proj_dim, 1)
        self.cat4_head = nn.Linear(proj_dim, 4)
        self.unk_head = nn.Linear(proj_dim, 1)

    def forward(self, input_ids, attention_mask, vis, token_type_ids=None):
        if self.mode == "img_only":
            z = self.vis_proj(vis)
        else:
            kw = {"input_ids": input_ids, "attention_mask": attention_mask}
            if token_type_ids is not None:
                kw["token_type_ids"] = token_type_ids
            out = self.bert(**kw)
            pooled = out.pooler_output if getattr(out, "pooler_output", None) is not None else out.last_hidden_state[:, 0]
            ht = self.txt_proj(pooled)
            if self.mode == "cand_only":
                z = ht
            else:
                hv = self.vis_proj(vis)
                z = torch.cat([hv, ht, hv * ht, torch.abs(hv - ht)], dim=-1)
        h = self.head(z)
        return self.any_head(h).squeeze(-1), self.cat4_head(h), self.unk_head(h).squeeze(-1)


@torch.no_grad()
def eval_routeB(model: CrossModalVerifier, tok, rows: list[dict], idx_map, feats, shuffle_img: bool = False) -> tuple[dict, np.ndarray, np.ndarray]:
    model.eval()
    ds = RouteBDataset(rows, idx_map, feats, shuffle_img=shuffle_img)
    dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=2, collate_fn=make_b_collate(tok))
    p_any_l, p4_l, p_unk_l = [], [], []
    for b in dl:
        inp = b["input_ids"].to(DEVICE)
        att = b["attention_mask"].to(DEVICE)
        vis = b["vis"].to(DEVICE)
        tti = b.get("token_type_ids")
        if tti is not None:
            tti = tti.to(DEVICE)
        with torch.amp.autocast("cuda", enabled=True):
            la, l4, lu = model(inp, att, vis, tti)
        p_any_l.append(torch.sigmoid(la.float()).cpu().numpy())
        p4_l.append(torch.sigmoid(l4.float()).cpu().numpy())
        p_unk_l.append(torch.sigmoid(lu.float()).cpu().numpy())
    p_any = np.concatenate(p_any_l)
    p4 = np.vstack(p4_l)
    p_unk = np.concatenate(p_unk_l)

    y_any = np.array([r["any_error"] for r in rows])
    y4 = np.array([r["labels4"] for r in rows])
    y_unk = np.array([int(r["has_prior_comp"]) for r in rows])

    per_cat_ap = {}
    aps = []
    f1s = []
    for c, name in enumerate(CATS4):
        yc = y4[:, c]
        pc = p4[:, c]
        if 0 < yc.sum() < len(yc):
            ap = float(average_precision_score(yc, pc))
            per_cat_ap[name] = round(ap, 4)
            aps.append(ap)
        f1s.append(float(f1_score(yc, (pc >= 0.5).astype(int), zero_division=0)))

    res = {
        "n": len(rows),
        "any_ap": round(float(average_precision_score(y_any, p_any)), 4),
        "any_auroc": round(float(roc_auc_score(y_any, p_any)), 4),
        "any_f1_05": round(float(f1_score(y_any, (p_any >= 0.5).astype(int), zero_division=0)), 4),
        "cat4_macro_ap": round(float(np.mean(aps)), 4),
        "cat4_micro_ap": round(float(average_precision_score(y4.ravel(), p4.ravel())), 4),
        "cat4_macro_f1_05": round(float(np.mean(f1s)), 4),
        "cat4_per_cat_ap": per_cat_ap,
        "prior_unknown_auroc": round(float(roc_auc_score(y_unk, p_unk)), 4) if 0 < y_unk.sum() < len(y_unk) else None,
        "by_level": {},
    }
    for lv in ["L1_random_mismatch", "L2_hard_view_mismatch", "L3_minimal_cf"]:
        idxs = [i for i, r in enumerate(rows) if r["level"] in ("L0_clean", lv)]
        ys, ps = y_any[idxs], p_any[idxs]
        res["by_level"][lv] = {
            "n": len(idxs),
            "ap": round(float(average_precision_score(ys, ps)), 4),
            "auroc": round(float(roc_auc_score(ys, ps)), 4),
            "f1_05": round(float(f1_score(ys, (ps >= 0.5).astype(int), zero_division=0)), 4),
        }
    return res, p_any, p4


def train_routeB_model(tag: str, mode: str, train_rows: list[dict], dev_rows: list[dict], idx_map, feats, tok, epochs: int = 4, batch_size: int = 32, seed: int = 42):
    seed_all(seed)
    t0 = time.time()
    bert = None
    if mode in ("fusion", "cand_only"):
        base = BertForCategoryErrorRegression.from_pretrained("gihuncho/crepe-biomedbert", local_files_only=True)
        bert = base.bert
        del base
    model = CrossModalVerifier(bert, vis_dim=feats.shape[1], mode=mode).to(DEVICE)

    ds = RouteBDataset(train_rows, idx_map, feats, shuffle_img=False)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True, collate_fn=make_b_collate(tok))

    param_groups = []
    if bert is not None:
        param_groups.append({"params": list(model.bert.parameters()), "lr": 2e-5})
    head_params = [p for n, p in model.named_parameters() if not n.startswith("bert.")]
    param_groups.append({"params": head_params, "lr": 3e-4})
    opt = torch.optim.AdamW(param_groups, weight_decay=0.01)
    total_steps = max(1, len(dl) * epochs)
    sched = get_cosine_schedule_with_warmup(opt, int(0.08 * total_steps), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=True)

    best_ap = -1.0
    best_state = None
    for ep in range(1, epochs + 1):
        model.train()
        tot_l = 0.0
        for b in dl:
            inp = b["input_ids"].to(DEVICE, non_blocking=True)
            att = b["attention_mask"].to(DEVICE, non_blocking=True)
            vis = b["vis"].to(DEVICE, non_blocking=True)
            tti = b.get("token_type_ids")
            if tti is not None:
                tti = tti.to(DEVICE, non_blocking=True)
            ya = b["any_err"].to(DEVICE, non_blocking=True)
            y4 = b["labels4"].to(DEVICE, non_blocking=True)
            yu = b["prior_unk"].to(DEVICE, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=True):
                la, l4, lu = model(inp, att, vis, tti)
            loss = (
                F.binary_cross_entropy_with_logits(la.float(), ya)
                + 0.7 * F.binary_cross_entropy_with_logits(l4.float(), y4)
                + 0.2 * F.binary_cross_entropy_with_logits(lu.float(), yu)
            )
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot_l += loss.item()

        m, _, _ = eval_routeB(model, tok, dev_rows, idx_map, feats)
        print(f"  [{tag}] ep {ep}/{epochs} loss={tot_l/len(dl):.4f} | dev anyAP={m['any_ap']:.4f} AUROC={m['any_auroc']:.4f} L1/L2/L3={m['by_level']['L1_random_mismatch']['auroc']:.3f}/{m['by_level']['L2_hard_view_mismatch']['auroc']:.3f}/{m['by_level']['L3_minimal_cf']['auroc']:.3f}", flush=True)
        if m["any_ap"] > best_ap:
            best_ap = m["any_ap"]
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})

    model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    torch.save(best_state, CKPT_DIR / f"{tag}.pt")
    return model, time.time() - t0


def main():
    t0 = time.time()
    print("=== Stage 3 (Route B): Reference-Free Multimodal Frontal CXR Verification ===", flush=True)
    tr_15k = load_jsonl(DATA_B / "b_train_15k.jsonl")
    dev_1000 = load_jsonl(DATA_B / "b_dev_1000.jsonl")
    cal_1000 = load_jsonl(DATA_B / "b_cal_1000.jsonl")
    lk_1000 = load_jsonl(DATA_B / "b_locked_test_1000.jsonl")

    # Stratified 120-study slice from b_dev_1000 for VLM teacher evaluation (40 clean, 40 L3, 20 L2, 20 L1)
    dev_120 = (
        [r for r in dev_1000 if r["level"] == "L0_clean"][:40]
        + [r for r in dev_1000 if r["level"] == "L3_minimal_cf"][:40]
        + [r for r in dev_1000 if r["level"] == "L2_hard_view_mismatch"][:20]
        + [r for r in dev_1000 if r["level"] == "L1_random_mismatch"][:20]
    )

    out = {"gate_b1_b2_vlm": {}, "vision_caching": {}, "models": {}, "multimodal_cascade_dev120": {}}

    # 1. Gate B1-B2: Evaluate MedGemma2:E4B & Gemma4:E4B native multimodal teachers on 120 frontal CXRs!
    for vlm_k in ["medgemma2_e4b", "gemma4_e4b"]:
        out["gate_b1_b2_vlm"][vlm_k] = run_vlm_eval_slice(vlm_k, dev_120)

    # 2. Cache frozen visual features across ALL 18,000 frontal CXRs (BiomedCLIP + ConvNeXt-Tiny-384)
    all_rel = sorted({r["rel_jpg"] for r in (tr_15k + dev_1000 + cal_1000 + lk_1000)})
    tok = AutoTokenizer.from_pretrained("gihuncho/crepe-biomedbert", local_files_only=True)

    # Measure text-only small model bs=1 latency (~3.5ms)
    base_tmp = BertForCategoryErrorRegression.from_pretrained("gihuncho/crepe-biomedbert", local_files_only=True).bert.to(DEVICE).eval()
    with torch.no_grad():
        for i in range(5):
            e1 = tok([dev_1000[i]["candidate_report"]], truncation=True, max_length=256, return_tensors="pt").to(DEVICE)
            with torch.amp.autocast("cuda", enabled=True):
                _ = base_tmp(**e1)
        torch.cuda.synchronize()
        tt0 = time.perf_counter()
        for i in range(100):
            e1 = tok([dev_1000[i]["candidate_report"]], truncation=True, max_length=256, return_tensors="pt").to(DEVICE)
            with torch.amp.autocast("cuda", enabled=True):
                _ = base_tmp(**e1)
        torch.cuda.synchronize()
        txt_bs1_ms = (time.perf_counter() - tt0) * 1000.0 / 100.0
    del base_tmp
    torch.cuda.empty_cache()

    vlm_ms = out["gate_b1_b2_vlm"]["medgemma2_e4b"]["mean_lat_ms"]
    cached_backbones = {}
    for bb in ["biomedclip", "convnext_tiny_384"]:
        idx_map, feats, vis_ms = cache_vision_features(bb, all_rel)
        tot_small_ms = vis_ms + txt_bs1_ms + 0.3
        cached_backbones[bb] = (idx_map, feats, vis_ms, tot_small_ms)
        out["vision_caching"][bb] = {
            "n_images": len(all_rel),
            "feat_dim": int(feats.shape[1]),
            "vis_bs1_ms": round(vis_ms, 2),
            "txt_bs1_ms": round(txt_bs1_ms, 2),
            "small_multimodal_bs1_ms": round(tot_small_ms, 2),
            "cost_ratio_r_vs_medgemma2_vlm": round(tot_small_ms / max(1.0, vlm_ms), 4),
        }

    # 3. Train Controls + Scaling Curve (2k -> 5k -> 15k) on BiomedCLIP, PLUS 15k ConvNeXt-Tiny-384 comparison!
    idx_bc, feat_bc, _, _ = cached_backbones["biomedclip"]

    # Controls (trained on 15k so controls are as strong as possible — maximally honest!)
    for tag, mode in [("Ctrl_CandOnly_15k", "cand_only"), ("Ctrl_ImgOnly_BiomedCLIP_15k", "img_only")]:
        print(f"\n[Training {tag}]...", flush=True)
        m, elap = train_routeB_model(tag, mode, tr_15k, dev_1000, idx_bc, feat_bc, tok, epochs=4)
        ev_dev, _, _ = eval_routeB(m, tok, dev_1000, idx_bc, feat_bc)
        ev_lk, _, _ = eval_routeB(m, tok, lk_1000, idx_bc, feat_bc)
        out["models"][tag] = {"train_sec": round(elap, 1), "dev_1000": ev_dev, "locked_test_1000": ev_lk}
        del m
        gc.collect()
        torch.cuda.empty_cache()

    # Scaling curve: BiomedCLIP 2k -> 5k -> 15k + Image-Shuffled negative control!
    best_bc_p120 = None
    for tag, n_tr in [("Fusion_BiomedCLIP_2k", 2000), ("Fusion_BiomedCLIP_5k", 5000), ("Fusion_BiomedCLIP_15k", 15000)]:
        print(f"\n[Training {tag}]...", flush=True)
        m, elap = train_routeB_model(tag, "fusion", tr_15k[:n_tr], dev_1000, idx_bc, feat_bc, tok, epochs=4)
        ev_dev, _, _ = eval_routeB(m, tok, dev_1000, idx_bc, feat_bc)
        ev_lk, _, _ = eval_routeB(m, tok, lk_1000, idx_bc, feat_bc)
        ev_shuf, _, _ = eval_routeB(m, tok, lk_1000, idx_bc, feat_bc, shuffle_img=True)
        delta_vis = round(ev_lk["any_ap"] - ev_shuf["any_ap"], 4)
        out["models"][tag] = {
            "train_sec": round(elap, 1),
            "dev_1000": ev_dev,
            "locked_test_1000": ev_lk,
            "locked_test_img_shuffled": ev_shuf,
            "delta_vis_ap_normal_minus_shuffled": delta_vis,
        }
        print(
            f"  >>> [{tag}] locked1000 AP={ev_lk['any_ap']:.4f} AUROC={ev_lk['any_auroc']:.4f} (L1/L2/L3={ev_lk['by_level']['L1_random_mismatch']['auroc']:.3f}/{ev_lk['by_level']['L2_hard_view_mismatch']['auroc']:.3f}/{ev_lk['by_level']['L3_minimal_cf']['auroc']:.3f}) | "
            f"Img-Shuffled AP={ev_shuf['any_ap']:.4f} -> Delta_vis={delta_vis:+.4f}",
            flush=True,
        )
        if tag == "Fusion_BiomedCLIP_15k":
            _, best_bc_p120, _ = eval_routeB(m, tok, dev_120, idx_bc, feat_bc)
        del m
        gc.collect()
        torch.cuda.empty_cache()

    # High-Res 384x384 ConvNeXt-Tiny Control (15k)
    idx_cn, feat_cn, _, _ = cached_backbones["convnext_tiny_384"]
    print("\n[Training Fusion_ConvNeXt384_15k]...", flush=True)
    m_cn, elap_cn = train_routeB_model("Fusion_ConvNeXt384_15k", "fusion", tr_15k, dev_1000, idx_cn, feat_cn, tok, epochs=4)
    ev_dev_cn, _, _ = eval_routeB(m_cn, tok, dev_1000, idx_cn, feat_cn)
    ev_lk_cn, _, _ = eval_routeB(m_cn, tok, lk_1000, idx_cn, feat_cn)
    ev_shuf_cn, _, _ = eval_routeB(m_cn, tok, lk_1000, idx_cn, feat_cn, shuffle_img=True)
    out["models"]["Fusion_ConvNeXt384_15k"] = {
        "train_sec": round(elap_cn, 1),
        "dev_1000": ev_dev_cn,
        "locked_test_1000": ev_lk_cn,
        "locked_test_img_shuffled": ev_shuf_cn,
        "delta_vis_ap_normal_minus_shuffled": round(ev_lk_cn["any_ap"] - ev_shuf_cn["any_ap"], 4),
    }
    del m_cn
    gc.collect()
    torch.cuda.empty_cache()

    # 4. Multimodal Selective Cascade on dev_120 (Fusion_BiomedCLIP_15k -> MedGemma2:E4B VLM)
    if best_bc_p120 is not None:
        vlm_recs = out["gate_b1_b2_vlm"]["medgemma2_e4b"]["records"]
        y120 = np.array([x["any_error"] for x in vlm_recs])
        p_vlm = np.array([x["prob_any"] for x in vlm_recs])
        p_s1 = best_bc_p120
        conf = np.abs(p_s1 - 0.5)  # higher distance from 0.5 = higher confidence
        small_ms = out["vision_caching"]["biomedclip"]["small_multimodal_bs1_ms"]
        cas_curve = {}
        for accept_pct in [0, 30, 50, 70, 85, 100]:
            k = int(round(len(y120) * accept_pct / 100.0))
            order = np.argsort(-conf)  # accept most confident first
            acc = np.zeros(len(y120), dtype=bool)
            acc[order[:k]] = True
            p_sys = np.where(acc, p_s1, 0.5 * p_s1 + 0.5 * p_vlm)
            exp_ms = small_ms + (1.0 - acc.mean()) * vlm_ms
            cas_curve[f"accept_{accept_pct:03d}"] = {
                "accept_rate": round(float(acc.mean()), 4),
                "ap": round(float(average_precision_score(y120, p_sys)), 4),
                "auroc": round(float(roc_auc_score(y120, p_sys)), 4),
                "f1_05": round(float(f1_score(y120, (p_sys >= 0.5).astype(int), zero_division=0)), 4),
                "expected_ms": round(exp_ms, 2),
                "expected_q_per_sec": round(1000.0 / exp_ms, 2),
                "speedup_vs_always_vlm": round(vlm_ms / exp_ms, 2),
            }
        out["multimodal_cascade_dev120"] = cas_curve

    out["total_elapsed_sec"] = round(time.time() - t0, 1)
    # Strip verbose per-record arrays before summary print (keep full file on disk!)
    out_p = OUT_RES / "stage3_routeB_multimodal.json"
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== STAGE 3 (ROUTE B) COMPLETE in {out['total_elapsed_sec']}s -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
