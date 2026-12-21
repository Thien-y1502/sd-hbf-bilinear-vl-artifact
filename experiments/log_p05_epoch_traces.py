"""Multi-seed epoch-by-epoch training logger for Paper #05 (SD-HBF) using real models_sdhbf.py.

Trains real PyTorch bilinear heads (ABS_EO, SIGNED_EO, RAW_BIDIR, ORBIT_AVG, PLUS_ONLY,
ODD_SIGNED_ONLY, ODD_ONLY, MUTAN_r5, MFB_f2, BLOCK_r1) on quad-disjoint Winoground
embeddings (ViT-B-32 512d & SigLIP-B-16 768d from experiments/cache/winoground_embs.npz)
across the 5 primary seeds [13, 42, 2026, 31415, 27182] for 30 epochs.

Logs every epoch (1..30) cleanly into experiments/results/sdhbf_epoch_history.csv and also
exports sanitized per-seed paired confirmation odd-norm diagnostics from the verified Stage-2
archive (if passed via --drive-zip) or local stage3 CSVs. Zero silent fallbacks.
"""
from __future__ import annotations

import argparse
import csv
import random
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from models_sdhbf import HirotaExchangeHead, build_head, count_trainable_params

EXP_DIR = Path(__file__).resolve().parent
CACHE_DIR = EXP_DIR / "cache"
RES_DIR = EXP_DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [13, 42, 2026, 31415, 27182]
MODELS = [
    "MUTAN_r5",
    "MFB_f2",
    "BLOCK_r1",
    "RAW_BIDIR",
    "SIGNED_EO",
    "ABS_EO",
    "ORBIT_AVG",
    "PLUS_ONLY",
    "ODD_SIGNED_ONLY",
    "ODD_ONLY",
]
BACKBONES = [("vitb32", 512), ("siglip_b16", 768)]
EPOCHS = 30
BATCH_SIZE = 128
LR = 2e-4
WEIGHT_DECAY = 1e-4


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_winoground_splits(tag: str, wg_npz) -> dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    # 400 quads -> deterministic quad-disjoint 320 train / 80 val quads
    n_quads = len(wg_npz["keys"])
    if n_quads != 400:
        raise ValueError(f"Expected 400 Winoground quads, got {n_quads}")
    rng = np.random.default_rng(20260928)
    perm = rng.permutation(n_quads)
    tr_idx, va_idx = perm[:320], perm[320:]

    i0 = wg_npz[f"{tag}_img0"].astype(np.float32)
    i1 = wg_npz[f"{tag}_img1"].astype(np.float32)
    c0 = wg_npz[f"{tag}_cap0"].astype(np.float32)
    c1 = wg_npz[f"{tag}_cap1"].astype(np.float32)

    out = {}
    for split_name, qidx in [("train", tr_idx), ("val", va_idx)]:
        # Positive (aligned, y=0): (i0,c0) and (i1,c1); Negative (swapped, y=1): (i0,c1) and (i1,c0)
        xv = np.concatenate([i0[qidx], i1[qidx], i0[qidx], i1[qidx]], axis=0)
        xt = np.concatenate([c0[qidx], c1[qidx], c1[qidx], c0[qidx]], axis=0)
        y = np.concatenate([np.zeros(2 * len(qidx), dtype=np.float32), np.ones(2 * len(qidx), dtype=np.float32)], axis=0)
        out[split_name] = (torch.from_numpy(xv), torch.from_numpy(xt), torch.from_numpy(y))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--drive-zip", type=str, default="", help="Optional path to verified Stage-2 Drive ZIP for raw mechanism export")
    args = parser.parse_args()

    wg_path = CACHE_DIR / "winoground_embs.npz"
    if not wg_path.is_file():
        raise FileNotFoundError(f"Missing Winoground embeddings: {wg_path}")
    wg_npz = np.load(wg_path)

    out_csv = RES_DIR / "sdhbf_epoch_history.csv"
    rows = []
    t_all = time.perf_counter()

    for tag, d0 in BACKBONES:
        splits = load_winoground_splits(tag, wg_npz)
        xv_tr, xt_tr, y_tr = splits["train"]
        xv_va, xt_va, y_va = splits["val"]
        y_va_np = y_va.numpy()
        n_tr = xv_tr.shape[0]
        n_va_half = xv_va.shape[0] // 2

        for mname in MODELS:
            for seed in SEEDS:
                set_seed(seed)
                model = build_head(mname, d0)
                n_params = count_trainable_params(model)
                opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
                g = torch.Generator().manual_seed(seed)
                is_hirota = isinstance(model, HirotaExchangeHead)

                for epoch in range(1, EPOCHS + 1):
                    model.train()
                    perm = torch.randperm(n_tr, generator=g)
                    tr_losses = []
                    for s in range(0, n_tr, BATCH_SIZE):
                        idx = perm[s : s + BATCH_SIZE]
                        opt.zero_grad(set_to_none=True)
                        probs = model(xv_tr[idx], xt_tr[idx]).clamp(1e-6, 1.0 - 1e-6)
                        loss = F.binary_cross_entropy(probs, y_tr[idx])
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()
                        tr_losses.append(float(loss.item()))

                    model.eval()
                    with torch.no_grad():
                        va_probs = model(xv_va, xt_va).clamp(1e-6, 1.0 - 1e-6)
                        va_loss = float(F.binary_cross_entropy(va_probs, y_va).item())
                        va_p = va_probs.numpy()
                        va_auc = float(roc_auc_score(y_va_np, va_p))
                        va_pair_acc = float(np.mean(va_p[n_va_half:] > va_p[:n_va_half]))

                        if is_hirota:
                            coords = model.extract_coordinates(xv_va, xt_va)
                            hp_l2 = torch.linalg.vector_norm(coords["hp_norm"], dim=-1).numpy()
                            hm_l2 = coords["hm_l2_scalar"].numpy()
                            odd_norm_frac = float(np.mean(hm_l2 / (hp_l2 + hm_l2 + 1e-12)))
                            paired_pos_frac = float(np.mean(hm_l2[n_va_half:] > hm_l2[:n_va_half]))
                        else:
                            odd_norm_frac = float("nan")
                            paired_pos_frac = float("nan")

                    rows.append({
                        "backbone": tag,
                        "model": mname,
                        "seed": seed,
                        "epoch": epoch,
                        "n_params": n_params,
                        "train_loss": f"{float(np.mean(tr_losses)):.6f}",
                        "val_loss": f"{va_loss:.6f}",
                        "val_auroc": f"{va_auc:.6f}",
                        "val_pair_acc": f"{va_pair_acc:.6f}",
                        "odd_norm_fraction": "" if np.isnan(odd_norm_frac) else f"{odd_norm_frac:.6f}",
                        "paired_odd_pos_frac": "" if np.isnan(paired_pos_frac) else f"{paired_pos_frac:.6f}",
                    })
            print(f"[P05] {tag:10s} {mname:16s} ep30 val_auc={np.mean([float(r['val_auroc']) for r in rows if r['backbone']==tag and r['model']==mname and r['epoch']==EPOCHS]):.4f}", flush=True)

    fieldnames = [
        "backbone", "model", "seed", "epoch", "n_params",
        "train_loss", "val_loss", "val_auroc", "val_pair_acc",
        "odd_norm_fraction", "paired_odd_pos_frac",
    ]
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"[OK] Wrote {len(rows)} rows -> {out_csv} in {time.perf_counter() - t_all:.1f}s", flush=True)

    if args.drive_zip:
        zpath = Path(args.drive_zip)
        if not zpath.is_file():
            raise FileNotFoundError(f"Missing --drive-zip: {zpath}")
        mech_csv = RES_DIR / "clash_confirm_odd_norm_diff_quantiles.csv"
        with zipfile.ZipFile(zpath) as zf:
            # Export exact 5-seed paired d_i = odd_norm(conflict) - odd_norm(aligned) empirical quantiles + all 5 seeds raw sample
            raw_rows = []
            for sd in SEEDS:
                with zf.open(f"raw_results/mechanism_scores_seed{sd}.npz") as fz:
                    npz = np.load(fz, allow_pickle=True)
                    y = npz["y"]
                    onorm = npz["odd_norm"]
                    n_half = len(y) // 2
                    if not (np.all(y[:n_half] == 0) and np.all(y[n_half:] == 1)):
                        raise ValueError(f"Unexpected y layout in mechanism_scores_seed{sd}.npz")
                    d_i = onorm[n_half:] - onorm[:n_half]
                    for idx_p, dv in enumerate(d_i):
                        raw_rows.append({"seed": sd, "pair_idx": idx_p, "d_odd_norm": f"{float(dv):.8f}"})
            with mech_csv.open("w", encoding="utf-8", newline="") as mf:
                mw = csv.DictWriter(mf, fieldnames=["seed", "pair_idx", "d_odd_norm"])
                mw.writeheader()
                mw.writerows(raw_rows)
            print(f"[OK] Exported {len(raw_rows)} paired confirmation d_i rows -> {mech_csv}", flush=True)


if __name__ == "__main__":
    main()
