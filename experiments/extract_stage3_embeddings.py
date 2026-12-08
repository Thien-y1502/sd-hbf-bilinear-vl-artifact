"""Extract frozen ViT-B-32 and ViT-B-16-SigLIP embeddings for Stage-3 cross-backbone & order/relation evaluation.

Datasets:
1. CLASH (18,097 COCO-ID-disjoint image pairs: 12,667 train / 2,715 val / 2,715 confirm)
   Source: https://raw.githubusercontent.com/tpopordanoska/clash/main/data/filtered_data_finetune.json
   Split IDs: frozen Stage-2 split_manifest.json (split_seed=20260928)
2. Winoground (400 quads = 800 images, 800 captions)
   Source: HuggingFace haideraltahan/wds_winoground (test split, 10 tar shards)
3. ARO Visual Genome Relation (23,937 relation-swap pairs)
   Source: HuggingFace haideraltahan/wds_vg_relation (test/0.tar..9.tar)
4. ARO Visual Genome Attribution (28,748 attribute-swap pairs)
   Source: HuggingFace haideraltahan/wds_vg_attribution (test/0.tar..10.tar)
"""
from __future__ import annotations

import io
import json
import os
import tarfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
import open_clip
import requests
import torch
from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

EXP_DIR = Path(__file__).resolve().parent
CACHE_DIR = EXP_DIR / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

CLASH_JSON_URL = "https://raw.githubusercontent.com/tpopordanoska/clash/main/data/filtered_data_finetune.json"
STAGE2_ZIP = Path(r"<LOCAL_WORKSPACE_REDACTED> COC_COC\SD_HBF_Q1_FAST_CONTINUE_20260929_RESULTS.zip")

BACKBONES = [
    ("ViT-B-32", "laion2b_s34b_b79k", "vitb32"),
    ("ViT-B-16-SigLIP", "webli", "siglip_b16"),
]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_session() -> requests.Session:
    sess = requests.Session()
    retry = Retry(total=4, backoff_factor=0.4, status_forcelist=[429, 500, 502, 503, 504])
    adapter = HTTPAdapter(pool_connections=32, pool_maxsize=32, max_retries=retry)
    sess.mount("http://", adapter)
    sess.mount("https://", adapter)
    sess.headers.update({"User-Agent": "Mozilla/5.0 (SD-HBF-Stage3-Eval)"})
    return sess


def load_models():
    models = {}
    for model_name, pretrained, tag in BACKBONES:
        m, _, preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=DEVICE
        )
        m.eval()
        tok = open_clip.get_tokenizer(model_name)
        models[tag] = {"model": m, "preprocess": preprocess, "tokenizer": tok, "name": model_name, "pretrained": pretrained}
    return models


@torch.no_grad()
def encode_images_both(pil_images: List[Image.Image], models: Dict, batch_size: int = 128) -> Dict[str, np.ndarray]:
    out = {tag: [] for tag in models}
    for start in range(0, len(pil_images), batch_size):
        chunk = pil_images[start : start + batch_size]
        for tag, bundle in models.items():
            prep = bundle["preprocess"]
            x = torch.stack([prep(img) for img in chunk]).to(DEVICE, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                emb = bundle["model"].encode_image(x, normalize=True)
            out[tag].append(emb.float().cpu().numpy())
    return {tag: np.concatenate(chunks, axis=0).astype(np.float32) for tag, chunks in out.items()}


@torch.no_grad()
def encode_texts_both(texts: List[str], models: Dict, batch_size: int = 512) -> Dict[str, np.ndarray]:
    out = {tag: [] for tag in models}
    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
        for tag, bundle in models.items():
            tok = bundle["tokenizer"](chunk).to(DEVICE, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                emb = bundle["model"].encode_text(tok, normalize=True)
            out[tag].append(emb.float().cpu().numpy())
    return {tag: np.concatenate(chunks, axis=0).astype(np.float32) for tag, chunks in out.items()}


def extract_winoground(models: Dict) -> Path:
    out_path = CACHE_DIR / "winoground_embs.npz"
    if out_path.exists():
        print("[Winoground] Already cached:", out_path)
        return out_path
    t0 = time.time()
    ds = load_dataset("haideraltahan/wds_winoground", split="test")
    imgs0, imgs1, caps0, caps1, keys = [], [], [], [], []
    for ex in ds:
        imgs0.append(ex["0.webp"].convert("RGB"))
        imgs1.append(ex["1.webp"].convert("RGB"))
        c0, c1 = str(ex["npy"][0]), str(ex["npy"][1])
        caps0.append(c0)
        caps1.append(c1)
        keys.append(str(ex["__key__"]))
    e_i0 = encode_images_both(imgs0, models, batch_size=64)
    e_i1 = encode_images_both(imgs1, models, batch_size=64)
    e_c0 = encode_texts_both(caps0, models, batch_size=256)
    e_c1 = encode_texts_both(caps1, models, batch_size=256)
    save_dict = {
        "keys": np.array(keys),
        "c0": np.array(caps0),
        "c1": np.array(caps1),
    }
    for tag in models:
        save_dict[f"{tag}_img0"] = e_i0[tag]
        save_dict[f"{tag}_img1"] = e_i1[tag]
        save_dict[f"{tag}_cap0"] = e_c0[tag]
        save_dict[f"{tag}_cap1"] = e_c1[tag]
    tmp = out_path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **save_dict)
    tmp.replace(out_path)
    print(f"[Winoground] Extracted {len(keys)} quads in {time.time()-t0:.1f}s -> {out_path}")
    return out_path


def extract_wds_aro(repo_id: str, out_name: str, models: Dict) -> Path:
    out_path = CACHE_DIR / out_name
    if out_path.exists():
        print(f"[{repo_id}] Already cached:", out_path)
        return out_path
    t0 = time.time()
    api = HfApi()
    info = api.dataset_info(repo_id)
    shards = sorted(
        [s.rfilename for s in info.siblings if s.rfilename.startswith("test/") and s.rfilename.endswith(".tar")],
        key=lambda x: int(Path(x).stem),
    )
    print(f"[{repo_id}] Streaming {len(shards)} shards...")

    all_imgs_emb = {tag: [] for tag in models}
    all_true_caps: List[str] = []
    all_false_caps: List[str] = []
    all_splits: List[str] = []
    all_keys: List[str] = []

    for shard in shards:
        local_tar = hf_hub_download(repo_id=repo_id, filename=shard, repo_type="dataset")
        grouped: Dict[str, Dict[str, bytes]] = {}
        with tarfile.open(local_tar, "r") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                name = member.name
                if "." not in name:
                    continue
                key, ext = name.split(".", 1)
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                grouped.setdefault(key, {})[ext] = fobj.read()
        pil_batch, t_batch, f_batch, sp_batch, k_batch = [], [], [], [], []
        for key in sorted(grouped.keys()):
            rec = grouped[key]
            if "0.webp" not in rec or "npy" not in rec:
                continue
            img = Image.open(io.BytesIO(rec["0.webp"])).convert("RGB")
            arr = np.load(io.BytesIO(rec["npy"]), allow_pickle=False)
            c_true, c_false = str(arr[0]), str(arr[1])
            sp = rec.get("split.txt", b"").decode("utf-8", errors="replace").strip()
            pil_batch.append(img)
            t_batch.append(c_true)
            f_batch.append(c_false)
            sp_batch.append(sp)
            k_batch.append(key)
        e_img = encode_images_both(pil_batch, models, batch_size=128)
        for tag in models:
            all_imgs_emb[tag].append(e_img[tag])
        all_true_caps.extend(t_batch)
        all_false_caps.extend(f_batch)
        all_splits.extend(sp_batch)
        all_keys.extend(k_batch)
        print(f"  [{repo_id}] {shard}: {len(k_batch)} samples (total {len(all_keys)})")

    # Deduplicate captions for fast encoding, then gather
    uniq_caps = list(dict.fromkeys(all_true_caps + all_false_caps))
    cap_to_idx = {c: i for i, c in enumerate(uniq_caps)}
    e_uniq = encode_texts_both(uniq_caps, models, batch_size=512)
    true_idx = np.array([cap_to_idx[c] for c in all_true_caps], dtype=np.int32)
    false_idx = np.array([cap_to_idx[c] for c in all_false_caps], dtype=np.int32)

    save_dict = {
        "keys": np.array(all_keys),
        "splits": np.array(all_splits),
        "true_idx": true_idx,
        "false_idx": false_idx,
        "unique_captions": np.array(uniq_caps),
    }
    for tag in models:
        save_dict[f"{tag}_img"] = np.concatenate(all_imgs_emb[tag], axis=0).astype(np.float16)
        save_dict[f"{tag}_uniq_cap"] = e_uniq[tag].astype(np.float16)
    tmp = out_path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **save_dict)
    tmp.replace(out_path)
    print(f"[{repo_id}] Saved {len(all_keys)} samples in {time.time()-t0:.1f}s -> {out_path}")
    return out_path


def extract_clash(models: Dict) -> Path:
    out_path = CACHE_DIR / "clash_embs.npz"
    if out_path.exists():
        print("[CLASH] Already cached:", out_path)
        return out_path

    meta_path = CACHE_DIR / "filtered_data_finetune.json"
    if not meta_path.exists():
        r = requests.get(CLASH_JSON_URL, timeout=60)
        r.raise_for_status()
        meta_path.write_text(r.text, encoding="utf-8")
    raw = json.loads(meta_path.read_text(encoding="utf-8"))
    samples = raw["samples"] if isinstance(raw, dict) else raw

    split_path = CACHE_DIR / "split_manifest.json"
    if not split_path.exists():
        with zipfile.ZipFile(STAGE2_ZIP) as zf:
            split_path.write_bytes(zf.read("splits/split_manifest.json"))
    sm = json.loads(split_path.read_text(encoding="utf-8"))

    # Unique image_ids in exact deterministic sorted order
    unique_ids = sorted({int(s["image_id"]) for s in samples})
    partial_path = CACHE_DIR / "clash_img_partial.npz"
    done_map: Dict[int, Dict[str, np.ndarray]] = {}
    if partial_path.exists():
        p = np.load(partial_path)
        p_ids = p["image_ids"].tolist()
        for i, iid in enumerate(p_ids):
            done_map[int(iid)] = {tag: p[f"{tag}_img"][i] for tag in models}
        print(f"[CLASH] Resuming image extraction: {len(done_map)}/{len(unique_ids)} cached")

    remaining = [iid for iid in unique_ids if iid not in done_map]
    sess = make_session()

    def fetch_img(iid: int) -> Tuple[int, Image.Image | None]:
        fn = f"{iid:012d}.jpg"
        for url in (
            f"http://images.cocodataset.org/train2017/{fn}",
            f"https://images.cocodataset.org/train2017/{fn}",
        ):
            try:
                resp = sess.get(url, timeout=20)
                if resp.status_code == 200 and len(resp.content) > 500:
                    img = Image.open(io.BytesIO(resp.content)).convert("RGB")
                    return iid, img
            except Exception:
                continue
        return iid, None

    t0 = time.time()
    chunk_size = 512
    failed_ids = []
    for start in range(0, len(remaining), chunk_size):
        batch_ids = remaining[start : start + chunk_size]
        with ThreadPoolExecutor(max_workers=24) as ex:
            results = list(ex.map(fetch_img, batch_ids))
        ok_ids, ok_imgs = [], []
        for iid, img in results:
            if img is not None:
                ok_ids.append(iid)
                ok_imgs.append(img)
            else:
                failed_ids.append(iid)
        if ok_imgs:
            embs = encode_images_both(ok_imgs, models, batch_size=128)
            for idx, iid in enumerate(ok_ids):
                done_map[iid] = {tag: embs[tag][idx].astype(np.float16) for tag in models}
        if (start // chunk_size) % 4 == 3 or (start + chunk_size >= len(remaining)):
            ordered_done = sorted(done_map.keys())
            save_p = {"image_ids": np.array(ordered_done, dtype=np.int64)}
            for tag in models:
                save_p[f"{tag}_img"] = np.stack([done_map[i][tag] for i in ordered_done], axis=0)
            tmp_p = partial_path.with_suffix(".tmp.npz")
            np.savez(tmp_p, **save_p)
            tmp_p.replace(partial_path)
            elapsed = time.time() - t0
            print(f"[CLASH] Images {len(done_map)}/{len(unique_ids)} (failed={len(failed_ids)}) elapsed={elapsed:.1f}s")

    # Encode captions for all valid samples
    valid_samples = [s for s in samples if int(s["image_id"]) in done_map]
    uniq_caps = list(dict.fromkeys(
        [str(s["original_caption"]) for s in valid_samples] + [str(s["conflicting_caption"]) for s in valid_samples]
    ))
    cap_to_idx = {c: i for i, c in enumerate(uniq_caps)}
    e_caps = encode_texts_both(uniq_caps, models, batch_size=512)

    ordered_ids = sorted(done_map.keys())
    id_to_idx = {iid: i for i, iid in enumerate(ordered_ids)}

    train_set = set(int(x) for x in sm["train_image_ids"])
    val_set = set(int(x) for x in sm["val_image_ids"])
    confirm_set = set(int(x) for x in sm["confirm_image_ids"])

    split_code = []
    sample_img_idx = []
    orig_cap_idx = []
    conf_cap_idx = []
    change_types = []
    sample_image_ids = []
    for s in valid_samples:
        iid = int(s["image_id"])
        if iid in train_set:
            sc = 0
        elif iid in val_set:
            sc = 1
        elif iid in confirm_set:
            sc = 2
        else:
            continue
        split_code.append(sc)
        sample_image_ids.append(iid)
        sample_img_idx.append(id_to_idx[iid])
        orig_cap_idx.append(cap_to_idx[str(s["original_caption"])])
        conf_cap_idx.append(cap_to_idx[str(s["conflicting_caption"])])
        change_types.append(str(s.get("change_type", "")))

    save_dict = {
        "image_ids": np.array(ordered_ids, dtype=np.int64),
        "sample_image_ids": np.array(sample_image_ids, dtype=np.int64),
        "sample_img_idx": np.array(sample_img_idx, dtype=np.int32),
        "orig_cap_idx": np.array(orig_cap_idx, dtype=np.int32),
        "conf_cap_idx": np.array(conf_cap_idx, dtype=np.int32),
        "split_code": np.array(split_code, dtype=np.int8),  # 0=train, 1=val, 2=confirm
        "change_types": np.array(change_types),
        "failed_image_ids": np.array(failed_ids, dtype=np.int64),
    }
    for tag in models:
        save_dict[f"{tag}_img"] = np.stack([done_map[i][tag] for i in ordered_ids], axis=0).astype(np.float16)
        save_dict[f"{tag}_cap"] = e_caps[tag].astype(np.float16)
    tmp = out_path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **save_dict)
    tmp.replace(out_path)
    if partial_path.exists():
        partial_path.unlink()
    print(f"[CLASH] Saved {len(sample_image_ids)} valid pairs (failed={len(failed_ids)}) -> {out_path}")
    return out_path


def main():
    models = load_models()
    extract_winoground(models)
    extract_wds_aro("haideraltahan/wds_vg_relation", "vg_relation_embs.npz", models)
    extract_wds_aro("haideraltahan/wds_vg_attribution", "vg_attribution_embs.npz", models)
    extract_clash(models)
    print("ALL STAGE-3 EMBEDDINGS EXTRACTED CLEANLY.")


if __name__ == "__main__":
    main()
