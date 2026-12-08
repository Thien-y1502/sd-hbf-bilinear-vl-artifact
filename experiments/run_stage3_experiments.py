"""Stage-3 Cross-Backbone (ViT-B-32 & ViT-B-16-SigLIP) & Order/Relation Evaluation for 13_J19_Bilinear_VL.

Preserves frozen Stage-1/2 CLASH and SugarCrepe records untouched under reproducibility/.
Evaluates:
  1. COCO-ID-disjoint CLASH confirmation (5 matched seeds) on both ViT-B-32 and ViT-B-16-SigLIP.
  2. Zero-shot transfer to order/relation-sensitive benchmarks:
     - ARO Visual Genome Relation
     - ARO Visual Genome Attribution
     - Winoground (Text, Image, Group, Pair Acc, Binary AUROC)
  3. Symmetric (h_+) vs Antisymmetric (h_-, |h_-|, ||h_-||_2) probes on CLASH and order/relation benchmarks.
  4. Head-level parameter, analytical FLOPs, and RTX A2000 CUDA batch-256 latency profiles.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from models_sdhbf import (
    approx_head_flops_batch1,
    build_head,
    count_trainable_params,
)

EXP_DIR = Path(__file__).resolve().parent
CACHE_DIR = EXP_DIR / "cache"
RES_DIR = EXP_DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SEEDS = [13, 42, 2026, 31415, 27182]
MODELS = [
    "RAW_BIDIR",
    "SIGNED_EO",
    "ABS_EO",
    "ORBIT_AVG",
    "PLUS_ONLY",
    "ODD_ONLY",
    "ODD_SIGNED_ONLY",
    "MUTAN_r1",
    "MUTAN_r5",
    "MFB_f2",
    "BLOCK_r1",
]
BACKBONES = [
    ("vitb32", "ViT-B-32 (laion2b_s34b_b79k)", 512),
    ("siglip_b16", "ViT-B-16-SigLIP (webli)", 768),
]

BATCH_SIZE = 512
EPOCHS = 30
PATIENCE = 4
LR = 2e-4
WEIGHT_DECAY = 1e-4


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def eval_binary_metrics(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, float]:
    pred = (probs >= 0.5).astype(np.int32)
    return {
        "auroc": float(roc_auc_score(y_true, probs)),
        "auprc": float(average_precision_score(y_true, probs)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "f1": float(f1_score(y_true, pred)),
    }


def load_clash_arrays(tag: str, clash_npz) -> Dict[str, Tuple[torch.Tensor, ...]]:
    img_bank = clash_npz[f"{tag}_img"].astype(np.float32)
    cap_bank = clash_npz[f"{tag}_cap"].astype(np.float32)
    s_img = clash_npz["sample_img_idx"]
    o_cap = clash_npz["orig_cap_idx"]
    c_cap = clash_npz["conf_cap_idx"]
    sp = clash_npz["split_code"]
    img_ids = clash_npz["sample_image_ids"]

    out = {}
    for code, name in [(0, "train"), (1, "val"), (2, "confirm")]:
        m = sp == code
        xv_pair = img_bank[s_img[m]]
        xt_orig = cap_bank[o_cap[m]]
        xt_conf = cap_bank[c_cap[m]]
        ids_pair = img_ids[m]
        # Stack aligned (y=0) and conflicting (y=1) rows identically to Stage 2
        xv = np.concatenate([xv_pair, xv_pair], axis=0)
        xt = np.concatenate([xt_orig, xt_conf], axis=0)
        y = np.concatenate(
            [np.zeros(len(xv_pair), dtype=np.float32), np.ones(len(xv_pair), dtype=np.float32)],
            axis=0,
        )
        row_ids = np.concatenate([ids_pair, ids_pair], axis=0)
        out[name] = (
            torch.from_numpy(xv),
            torch.from_numpy(xt),
            torch.from_numpy(y),
            row_ids,
        )
    return out


def train_one_model(
    model_name: str,
    d0: int,
    seed: int,
    splits: Dict[str, Tuple[torch.Tensor, ...]],
) -> Tuple[nn.Module, Dict]:
    set_seed(seed)
    model = build_head(model_name, d0).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="max", factor=0.5, patience=2, min_lr=1e-6
    )

    xv_tr, xt_tr, y_tr, _ = splits["train"]
    xv_va, xt_va, y_va, _ = splits["val"]
    xv_va_g, xt_va_g = xv_va.to(DEVICE), xt_va.to(DEVICE)
    y_va_np = y_va.numpy()

    best_auc = -1.0
    best_epoch = -1
    best_state = None
    no_imp = 0

    n_tr = xv_tr.shape[0]
    g = torch.Generator().manual_seed(seed)
    t0 = time.perf_counter()

    for epoch in range(EPOCHS):
        model.train()
        perm = torch.randperm(n_tr, generator=g)
        for start in range(0, n_tr, BATCH_SIZE):
            idx = perm[start : start + BATCH_SIZE]
            vb = xv_tr[idx].to(DEVICE, non_blocking=True)
            tb = xt_tr[idx].to(DEVICE, non_blocking=True)
            yb = y_tr[idx].to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            probs = model(vb, tb).clamp(1e-6, 1.0 - 1e-6)
            loss = F.binary_cross_entropy(probs, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            va_probs = []
            for start in range(0, xv_va_g.shape[0], 2048):
                va_probs.append(model(xv_va_g[start : start + 2048], xt_va_g[start : start + 2048]).cpu().numpy())
            va_p = np.concatenate(va_probs, axis=0)
        val_auc = float(roc_auc_score(y_va_np, va_p))
        sched.step(val_auc)

        if val_auc > best_auc + 1e-7:
            best_auc = val_auc
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= PATIENCE:
                break

    elapsed = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    model.eval()
    return model, {
        "best_val_auroc": best_auc,
        "best_epoch": best_epoch,
        "train_seconds": elapsed,
        "trainable_params": count_trainable_params(model),
        "approx_flops_b1": approx_head_flops_batch1(model_name, d0),
    }


@torch.no_grad()
def predict_batched(model: nn.Module, xv: np.ndarray, xt: np.ndarray, batch_size: int = 2048) -> np.ndarray:
    model.eval()
    outs = []
    n = xv.shape[0]
    for s in range(0, n, batch_size):
        vb = torch.from_numpy(xv[s : s + batch_size]).to(DEVICE)
        tb = torch.from_numpy(xt[s : s + batch_size]).to(DEVICE)
        outs.append(model(vb, tb).cpu().numpy())
    return np.concatenate(outs, axis=0)


def eval_aro(model: nn.Module | None, tag: str, npz_data, is_cosine: bool = False) -> Dict[str, float]:
    xv = npz_data[f"{tag}_img"].astype(np.float32)
    cap_bank = npz_data[f"{tag}_uniq_cap"].astype(np.float32)
    xt_true = cap_bank[npz_data["true_idx"]]
    xt_false = cap_bank[npz_data["false_idx"]]

    if is_cosine:
        # Higher cosine = more aligned; contradiction score = -cosine
        s_true = np.sum(xv * xt_true, axis=-1)
        s_false = np.sum(xv * xt_false, axis=-1)
        pair_acc = float(np.mean(s_true > s_false))
        y = np.concatenate([np.zeros(len(s_true)), np.ones(len(s_false))])
        scores = np.concatenate([-s_true, -s_false])
        auroc = float(roc_auc_score(y, scores))
    else:
        assert model is not None
        p_true = predict_batched(model, xv, xt_true)
        p_false = predict_batched(model, xv, xt_false)
        # p is P(contradict); lower contradiction prob for true caption = correct
        pair_acc = float(np.mean(p_false > p_true))
        y = np.concatenate([np.zeros(len(p_true)), np.ones(len(p_false))])
        scores = np.concatenate([p_true, p_false])
        auroc = float(roc_auc_score(y, scores))
    return {"pair_acc": pair_acc, "binary_auroc": auroc, "n_pairs": int(len(xv))}


def eval_winoground(model: nn.Module | None, tag: str, wg_npz, is_cosine: bool = False) -> Dict[str, float]:
    i0 = wg_npz[f"{tag}_img0"].astype(np.float32)
    i1 = wg_npz[f"{tag}_img1"].astype(np.float32)
    c0 = wg_npz[f"{tag}_cap0"].astype(np.float32)
    c1 = wg_npz[f"{tag}_cap1"].astype(np.float32)

    def align_score(img, cap):
        if is_cosine:
            return np.sum(img * cap, axis=-1)
        assert model is not None
        return 1.0 - predict_batched(model, img, cap)

    s00 = align_score(i0, c0)
    s01 = align_score(i0, c1)
    s10 = align_score(i1, c0)
    s11 = align_score(i1, c1)

    text_ok = (s00 > s01) & (s11 > s10)
    image_ok = (s00 > s10) & (s11 > s01)
    group_ok = text_ok & image_ok
    pair_acc = 0.5 * (np.mean(s00 > s01) + np.mean(s11 > s10))

    y = np.concatenate([np.zeros(len(s00)), np.zeros(len(s11)), np.ones(len(s01)), np.ones(len(s10))])
    c_scores = np.concatenate([1.0 - s00, 1.0 - s11, 1.0 - s01, 1.0 - s10])
    auroc = float(roc_auc_score(y, c_scores))
    return {
        "text_score": float(np.mean(text_ok)),
        "image_score": float(np.mean(image_ok)),
        "group_score": float(np.mean(group_ok)),
        "pair_acc": float(pair_acc),
        "binary_auroc": auroc,
        "n_quads": int(len(s00)),
    }


@torch.no_grad()
def extract_coords_batched(model, xv: np.ndarray, xt: np.ndarray, batch_size: int = 2048) -> Dict[str, np.ndarray]:
    model.eval()
    hp, hm_s, hm_a, l2 = [], [], [], []
    for s in range(0, len(xv), batch_size):
        vb = torch.from_numpy(xv[s : s + batch_size]).to(DEVICE)
        tb = torch.from_numpy(xt[s : s + batch_size]).to(DEVICE)
        c = model.extract_coordinates(vb, tb)
        hp.append(c["hp_norm"].cpu().numpy())
        hm_s.append(c["hm_signed_norm"].cpu().numpy())
        hm_a.append(c["hm_abs_norm"].cpu().numpy())
        l2.append(c["hm_l2_scalar"].cpu().numpy())
    return {
        "hp": np.concatenate(hp, axis=0),
        "hm_signed": np.concatenate(hm_s, axis=0),
        "hm_abs": np.concatenate(hm_a, axis=0),
        "hm_l2": np.concatenate(l2, axis=0),
    }


def run_probe_suite(
    model,
    tag: str,
    seed: int,
    model_name: str,
    splits: Dict,
    vgr_npz,
    vga_npz,
    wg_npz,
) -> List[Dict]:
    """Compare symmetric h_+ vs signed h_- vs |h_-| vs ||h_-||_2 across CLASH and ARO/Winoground."""
    xv_tr, xt_tr, y_tr, _ = splits["train"]
    xv_cf, xt_cf, y_cf, _ = splits["confirm"]
    c_tr = extract_coords_batched(model, xv_tr.numpy(), xt_tr.numpy())
    c_cf = extract_coords_batched(model, xv_cf.numpy(), xt_cf.numpy())
    y_tr_np = y_tr.numpy().astype(int)
    y_cf_np = y_cf.numpy().astype(int)

    rows = []

    # 1. CLASH train -> CLASH confirm linear probes + scalar ||h_-||_2
    n_half = len(y_cf_np) // 2
    d_diff = c_cf["hm_l2"][n_half:] - c_cf["hm_l2"][:n_half]
    l2_auc_clash = float(roc_auc_score(y_cf_np, c_cf["hm_l2"]))
    rows.append({
        "backbone": tag, "trained_model": model_name, "seed": seed, "dataset": "CLASH_confirm",
        "probe_protocol": "scalar_hm_l2", "channel": "hm_l2",
        "auroc": l2_auc_clash, "pair_acc": float(np.mean(d_diff > 0)),
    })

    clash_probes = {}
    for ch in ["hp", "hm_signed", "hm_abs"]:
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0, random_state=seed))
        clf.fit(c_tr[ch], y_tr_np)
        p_cf = clf.predict_proba(c_cf[ch])[:, 1]
        clash_probes[ch] = clf
        rows.append({
            "backbone": tag, "trained_model": model_name, "seed": seed, "dataset": "CLASH_confirm",
            "probe_protocol": "clash_train_probe", "channel": ch,
            "auroc": float(roc_auc_score(y_cf_np, p_cf)),
            "pair_acc": float(np.mean(p_cf[n_half:] > p_cf[:n_half])),
        })

    # 2. ARO VG-Relation, VG-Attribution, and Winoground:
    #    (a) zero-shot CLASH probe transfer, (b) 5-fold in-domain CV probe testing signed h_- vs |h_-| vs h_+
    bench_specs = []
    for bname, npz_obj in [("ARO_VG_Relation", vgr_npz), ("ARO_VG_Attribution", vga_npz)]:
        xv_b = npz_obj[f"{tag}_img"].astype(np.float32)
        cb = npz_obj[f"{tag}_uniq_cap"].astype(np.float32)
        xt_t = cb[npz_obj["true_idx"]]
        xt_f = cb[npz_obj["false_idx"]]
        bench_specs.append((bname, xv_b, xt_t, xt_f))

    # Winoground pairs (2 * 400 = 800 pairs)
    wg_xv = np.concatenate([wg_npz[f"{tag}_img0"], wg_npz[f"{tag}_img1"]], axis=0).astype(np.float32)
    wg_xt_t = np.concatenate([wg_npz[f"{tag}_cap0"], wg_npz[f"{tag}_cap1"]], axis=0).astype(np.float32)
    wg_xt_f = np.concatenate([wg_npz[f"{tag}_cap1"], wg_npz[f"{tag}_cap0"]], axis=0).astype(np.float32)
    bench_specs.append(("Winoground_pairs", wg_xv, wg_xt_t, wg_xt_f))

    for bname, xv_b, xt_t, xt_f in bench_specs:
        ct = extract_coords_batched(model, xv_b, xt_t)
        cf = extract_coords_batched(model, xv_b, xt_f)
        n_b = len(xv_b)
        y_b = np.concatenate([np.zeros(n_b, dtype=int), np.ones(n_b, dtype=int)])

        # Scalar ||h_-||_2
        l2_all = np.concatenate([ct["hm_l2"], cf["hm_l2"]])
        rows.append({
            "backbone": tag, "trained_model": model_name, "seed": seed, "dataset": bname,
            "probe_protocol": "scalar_hm_l2", "channel": "hm_l2",
            "auroc": float(roc_auc_score(y_b, l2_all)),
            "pair_acc": float(np.mean(cf["hm_l2"] > ct["hm_l2"])),
        })

        for ch in ["hp", "hm_signed", "hm_abs"]:
            # Zero-shot CLASH probe transfer
            pt_zs = clash_probes[ch].predict_proba(ct[ch])[:, 1]
            pf_zs = clash_probes[ch].predict_proba(cf[ch])[:, 1]
            rows.append({
                "backbone": tag, "trained_model": model_name, "seed": seed, "dataset": bname,
                "probe_protocol": "clash_probe_zeroshot", "channel": ch,
                "auroc": float(roc_auc_score(y_b, np.concatenate([pt_zs, pf_zs]))),
                "pair_acc": float(np.mean(pf_zs > pt_zs)),
            })

            # 5-fold pair-grouped in-domain CV probe (keeps true & false caption of same image together)
            kf = KFold(n_splits=5, shuffle=True, random_state=seed)
            oof_t = np.zeros(n_b, dtype=np.float64)
            oof_f = np.zeros(n_b, dtype=np.float64)
            for tr_idx, te_idx in kf.split(np.arange(n_b)):
                X_tr = np.concatenate([ct[ch][tr_idx], cf[ch][tr_idx]], axis=0)
                Y_tr = np.concatenate([np.zeros(len(tr_idx), dtype=int), np.ones(len(tr_idx), dtype=int)])
                clf_cv = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, C=1.0, random_state=seed))
                clf_cv.fit(X_tr, Y_tr)
                oof_t[te_idx] = clf_cv.predict_proba(ct[ch][te_idx])[:, 1]
                oof_f[te_idx] = clf_cv.predict_proba(cf[ch][te_idx])[:, 1]
            rows.append({
                "backbone": tag, "trained_model": model_name, "seed": seed, "dataset": bname,
                "probe_protocol": "indomain_5fold_cv", "channel": ch,
                "auroc": float(roc_auc_score(y_b, np.concatenate([oof_t, oof_f]))),
                "pair_acc": float(np.mean(oof_f > oof_t)),
            })
    return rows


def hierarchical_bootstrap(df_preds: pd.DataFrame, contrast_pairs: List[Tuple[str, str]], n_boot: int = 1000) -> pd.DataFrame:
    """Hierarchical seed x image-cluster paired bootstrap on CLASH confirmation."""
    rng = np.random.default_rng(202612)
    seeds = sorted(df_preds["seed"].unique())
    img_ids = np.sort(df_preds["image_id"].unique())
    # Map (model, seed) -> arrays aligned by img_ids (two rows per image: aligned, conflict)
    records = []
    for m_a, m_b in contrast_pairs:
        sub_a = df_preds[df_preds["model"] == m_a]
        sub_b = df_preds[df_preds["model"] == m_b]
        # Compute per-seed exact paired diffs
        seed_diffs = []
        per_seed_arrays = {}
        for s in seeds:
            da = sub_a[sub_a["seed"] == s].sort_values(["image_id", "y"])
            db = sub_b[sub_b["seed"] == s].sort_values(["image_id", "y"])
            assert np.array_equal(da["image_id"].to_numpy(), db["image_id"].to_numpy())
            y = da["y"].to_numpy()
            pa = da["p"].to_numpy()
            pb = db["p"].to_numpy()
            seed_diffs.append(roc_auc_score(y, pa) - roc_auc_score(y, pb))
            # reshape (N_img, 2)
            per_seed_arrays[s] = (y.reshape(-1, 2), pa.reshape(-1, 2), pb.reshape(-1, 2))
        n_img = len(img_ids)
        boot_deltas = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            s_draw = rng.choice(seeds, size=len(seeds), replace=True)
            i_draw = rng.integers(0, n_img, size=n_img)
            ds = []
            for s in s_draw:
                y2, pa2, pb2 = per_seed_arrays[s]
                yb = y2[i_draw].ravel()
                ds.append(roc_auc_score(yb, pa2[i_draw].ravel()) - roc_auc_score(yb, pb2[i_draw].ravel()))
            boot_deltas[b] = float(np.mean(ds))
        records.append({
            "contrast": f"{m_a} - {m_b}",
            "model_a": m_a,
            "model_b": m_b,
            "mean_diff": float(np.mean(seed_diffs)),
            "sd_diff": float(np.std(seed_diffs, ddof=1)),
            "ci_low_95": float(np.percentile(boot_deltas, 2.5)),
            "ci_high_95": float(np.percentile(boot_deltas, 97.5)),
            "n_seeds": len(seeds),
            "n_image_clusters": n_img,
            "n_boot": n_boot,
        })
    return pd.DataFrame(records)


@torch.no_grad()
def benchmark_cuda_latency(d0: int, batch_size: int = 256, warmup: int = 40, repeats: int = 200) -> pd.DataFrame:
    rows = []
    xv = torch.randn(batch_size, d0, device=DEVICE)
    xt = torch.randn(batch_size, d0, device=DEVICE)
    for name in MODELS:
        m = build_head(name, d0).to(DEVICE).eval()
        for _ in range(warmup):
            _ = m(xv, xt)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        times_ms = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            _ = m(xv, xt)
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        arr = np.asarray(times_ms)
        med = float(np.median(arr))
        rows.append({
            "d0": d0,
            "model": name,
            "trainable_params": count_trainable_params(m),
            "approx_flops_b1": approx_head_flops_batch1(name, d0),
            "b256_median_ms": med,
            "b256_p95_ms": float(np.percentile(arr, 95)),
            "b256_throughput_samples_s": float(batch_size / (med / 1000.0)),
        })
    return pd.DataFrame(rows)


def main():
    t_start = time.perf_counter()
    clash_npz = np.load(CACHE_DIR / "clash_embs.npz", allow_pickle=False)
    vgr_npz = np.load(CACHE_DIR / "vg_relation_embs.npz", allow_pickle=False)
    vga_npz = np.load(CACHE_DIR / "vg_attribution_embs.npz", allow_pickle=False)
    wg_npz = np.load(CACHE_DIR / "winoground_embs.npz", allow_pickle=False)

    run_rows = []
    probe_rows = []
    contrast_dfs = []
    latency_dfs = []

    for tag, label, d0 in BACKBONES:
        print(f"\n==================== BACKBONE: {label} (d0={d0}) ====================")
        splits = load_clash_arrays(tag, clash_npz)
        _, _, y_cf, ids_cf = splits["confirm"]
        xv_cf_np = splits["confirm"][0].numpy()
        xt_cf_np = splits["confirm"][1].numpy()
        y_cf_np = y_cf.numpy()

        # Zero-shot cosine baseline
        cos_cf = np.sum(xv_cf_np * xt_cf_np, axis=-1)
        clash_cos = eval_binary_metrics(y_cf_np, 0.5 * (1.0 - cos_cf))
        vgr_cos = eval_aro(None, tag, vgr_npz, is_cosine=True)
        vga_cos = eval_aro(None, tag, vga_npz, is_cosine=True)
        wg_cos = eval_winoground(None, tag, wg_npz, is_cosine=True)
        run_rows.append({
            "backbone": tag, "backbone_label": label, "d0": d0,
            "model": "COSINE_ZS", "seed": -1,
            "trainable_params": 0, "approx_flops_b1": 0, "train_seconds": 0.0,
            "clash_val_auroc": np.nan,
            "clash_confirm_auroc": clash_cos["auroc"],
            "clash_confirm_auprc": clash_cos["auprc"],
            "clash_confirm_f1": clash_cos["f1"],
            "clash_confirm_acc": clash_cos["accuracy"],
            "aro_vg_rel_pair_acc": vgr_cos["pair_acc"],
            "aro_vg_rel_auroc": vgr_cos["binary_auroc"],
            "aro_vg_att_pair_acc": vga_cos["pair_acc"],
            "aro_vg_att_auroc": vga_cos["binary_auroc"],
            "winoground_text": wg_cos["text_score"],
            "winoground_image": wg_cos["image_score"],
            "winoground_group": wg_cos["group_score"],
            "winoground_pair_acc": wg_cos["pair_acc"],
            "winoground_auroc": wg_cos["binary_auroc"],
        })
        print(
            f"  COSINE_ZS: CLASH={clash_cos['auroc']:.4f} | VG-Rel={vgr_cos['pair_acc']:.4f} | "
            f"VG-Att={vga_cos['pair_acc']:.4f} | Wino(T/I/G)={wg_cos['text_score']:.3f}/{wg_cos['image_score']:.3f}/{wg_cos['group_score']:.3f}"
        )

        pred_store = []
        for model_name in MODELS:
            for seed in SEEDS:
                model, info = train_one_model(model_name, d0, seed, splits)
                p_cf = predict_batched(model, xv_cf_np, xt_cf_np)
                clash_m = eval_binary_metrics(y_cf_np, p_cf)
                vgr_m = eval_aro(model, tag, vgr_npz, is_cosine=False)
                vga_m = eval_aro(model, tag, vga_npz, is_cosine=False)
                wg_m = eval_winoground(model, tag, wg_npz, is_cosine=False)

                run_rows.append({
                    "backbone": tag, "backbone_label": label, "d0": d0,
                    "model": model_name, "seed": seed,
                    "trainable_params": info["trainable_params"],
                    "approx_flops_b1": info["approx_flops_b1"],
                    "train_seconds": info["train_seconds"],
                    "clash_val_auroc": info["best_val_auroc"],
                    "clash_confirm_auroc": clash_m["auroc"],
                    "clash_confirm_auprc": clash_m["auprc"],
                    "clash_confirm_f1": clash_m["f1"],
                    "clash_confirm_acc": clash_m["accuracy"],
                    "aro_vg_rel_pair_acc": vgr_m["pair_acc"],
                    "aro_vg_rel_auroc": vgr_m["binary_auroc"],
                    "aro_vg_att_pair_acc": vga_m["pair_acc"],
                    "aro_vg_att_auroc": vga_m["binary_auroc"],
                    "winoground_text": wg_m["text_score"],
                    "winoground_image": wg_m["image_score"],
                    "winoground_group": wg_m["group_score"],
                    "winoground_pair_acc": wg_m["pair_acc"],
                    "winoground_auroc": wg_m["binary_auroc"],
                })
                if model_name in {"RAW_BIDIR", "SIGNED_EO", "ABS_EO", "ORBIT_AVG", "PLUS_ONLY", "MUTAN_r1", "MUTAN_r5"}:
                    pred_store.append(pd.DataFrame({
                        "model": model_name, "seed": seed,
                        "image_id": ids_cf, "y": y_cf_np.astype(int), "p": p_cf,
                    }))
                if model_name in {"ABS_EO", "SIGNED_EO"}:
                    probe_rows.extend(run_probe_suite(model, tag, seed, model_name, splits, vgr_npz, vga_npz, wg_npz))

            sub = [r for r in run_rows if r["backbone"] == tag and r["model"] == model_name]
            print(
                f"  {model_name:16s} (5s): CLASH={np.mean([r['clash_confirm_auroc'] for r in sub]):.4f} | "
                f"VG-Rel={np.mean([r['aro_vg_rel_pair_acc'] for r in sub]):.4f} | "
                f"VG-Att={np.mean([r['aro_vg_att_pair_acc'] for r in sub]):.4f} | "
                f"Wino_G={np.mean([r['winoground_group'] for r in sub]):.4f} (Pair={np.mean([r['winoground_pair_acc'] for r in sub]):.4f})"
            )

        df_p = pd.concat(pred_store, ignore_index=True)
        cdf = hierarchical_bootstrap(
            df_p,
            [
                ("ABS_EO", "RAW_BIDIR"),
                ("ABS_EO", "SIGNED_EO"),
                ("ABS_EO", "ORBIT_AVG"),
                ("ABS_EO", "PLUS_ONLY"),
                ("ABS_EO", "MUTAN_r1"),
                ("ABS_EO", "MUTAN_r5"),
            ],
            n_boot=1000,
        )
        cdf.insert(0, "backbone", tag)
        contrast_dfs.append(cdf)
        latency_dfs.append(benchmark_cuda_latency(d0))

    df_runs = pd.DataFrame(run_rows)
    df_runs.to_csv(RES_DIR / "stage3_runs.csv", index=False)

    metric_cols = [
        "clash_val_auroc", "clash_confirm_auroc", "clash_confirm_auprc", "clash_confirm_f1",
        "aro_vg_rel_pair_acc", "aro_vg_rel_auroc",
        "aro_vg_att_pair_acc", "aro_vg_att_auroc",
        "winoground_text", "winoground_image", "winoground_group", "winoground_pair_acc", "winoground_auroc",
    ]
    agg = {"trainable_params": ("trainable_params", "first"), "approx_flops_b1": ("approx_flops_b1", "first")}
    for c in metric_cols:
        agg[f"{c}_mean"] = (c, "mean")
        agg[f"{c}_std"] = (c, "std")
    df_sum = df_runs.groupby(["backbone", "backbone_label", "d0", "model"], as_index=False).agg(**agg)
    df_sum.to_csv(RES_DIR / "stage3_summary.csv", index=False)

    df_probes = pd.DataFrame(probe_rows)
    df_probes.to_csv(RES_DIR / "stage3_channel_probes_runs.csv", index=False)
    df_probes_sum = df_probes.groupby(
        ["backbone", "trained_model", "dataset", "probe_protocol", "channel"], as_index=False
    ).agg(
        auroc_mean=("auroc", "mean"), auroc_std=("auroc", "std"),
        pair_acc_mean=("pair_acc", "mean"), pair_acc_std=("pair_acc", "std"),
    )
    df_probes_sum.to_csv(RES_DIR / "stage3_channel_probes_summary.csv", index=False)

    df_contrasts = pd.concat(contrast_dfs, ignore_index=True)
    df_contrasts.to_csv(RES_DIR / "stage3_clash_contrasts.csv", index=False)

    df_lat = pd.concat(latency_dfs, ignore_index=True)
    df_lat.to_csv(RES_DIR / "stage3_cuda_latency_b256.csv", index=False)

    meta = {
        "experiment_id": "SDHBF_STAGE3_MULTIBACKBONE_RELATIONAL_202612",
        "device": str(DEVICE),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "seeds": SEEDS,
        "dataset_sources": {
            "CLASH": "https://raw.githubusercontent.com/tpopordanoska/clash/main/data/filtered_data_finetune.json (split_seed=20260928 COCO-ID-disjoint)",
            "ARO_VG_Relation": "huggingface:haideraltahan/wds_vg_relation (test/0..9.tar)",
            "ARO_VG_Attribution": "huggingface:haideraltahan/wds_vg_attribution (test/0..10.tar)",
            "Winoground": "huggingface:haideraltahan/wds_winoground (test split, 400 quads)",
        },
        "counts": {
            "clash_train_rows": int(len(load_clash_arrays("vitb32", clash_npz)["train"][2])),
            "clash_val_rows": int(len(load_clash_arrays("vitb32", clash_npz)["val"][2])),
            "clash_confirm_rows": int(len(load_clash_arrays("vitb32", clash_npz)["confirm"][2])),
            "clash_failed_images": int(len(clash_npz["failed_image_ids"])),
            "aro_vg_relation_pairs": int(len(vgr_npz["true_idx"])),
            "aro_vg_attribution_pairs": int(len(vga_npz["true_idx"])),
            "winoground_quads": int(len(wg_npz["keys"])),
        },
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
    }
    (RES_DIR / "stage3_report.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Manifest SHA-256
    manifest = {}
    for p in sorted(RES_DIR.glob("*")):
        if p.is_file() and p.name != "manifest_sha256.json":
            manifest[p.name] = {
                "bytes": p.stat().st_size,
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            }
    (RES_DIR / "manifest_sha256.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nSTAGE-3 COMPLETE in {meta['elapsed_seconds']}s. Results saved to {RES_DIR}")


if __name__ == "__main__":
    main()
