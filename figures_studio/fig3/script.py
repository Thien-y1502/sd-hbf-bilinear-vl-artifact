from __future__ import annotations

import csv
import math
import shutil
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

for _d in (
    Path(__file__).resolve().parents[1],
    Path(__file__).resolve().parents[3] / "_SHARED_Q1_STUDIO_V2",
):
    if (_d / "q1_figure_kit.py").exists():
        sys.path.insert(0, str(_d))
        break

import q1_figure_kit as qk

OUT_DIR = Path(__file__).resolve().parent
PAPER_DIR = OUT_DIR.parents[1]
RES_DIR = PAPER_DIR / "experiments" / "results"
TARGET_PDFS = [
    OUT_DIR / "fig3.pdf",
    PAPER_DIR / "paper" / "fig3.pdf",
    PAPER_DIR / "overleaf_package" / "fig3.pdf",
    PAPER_DIR.parents[1] / "OVERLEAF_FINAL_26_STRICT_Q1" / PAPER_DIR.name / "fig3.pdf",
]

# Frozen Stage-2 10-seed COCO-ID-disjoint confirmation (ViT-B/32)
STAGE2_MAIN = [
    ("MUTAN-r5", 0.817913, 0.001562),
    ("MUTAN-r1", 0.811935, 0.002000),
    ("MFB-f2", 0.811434, 0.001639),
    ("RAW-BIDIR", 0.811865, 0.002573),
    ("ORBIT-AVG", 0.811020, 0.001282),
    ("ABS-E/O", 0.810196, 0.002001),
    ("PLUS-ONLY", 0.811015, 0.001676),
    ("SIGNED-E/O", 0.809547, 0.002611),
    ("BLOCK-r1", 0.808520, 0.002439),
    ("ODD-ONLY", 0.764791, 0.004544),
]

STAGE2_CONTRASTS = [
    ("vs. RAW-BIDIR", -0.001650, -0.004166, 0.001067),
    ("vs. SIGNED-E/O", 0.000719, -0.002256, 0.003744),
    ("vs. ORBIT-AVG", -0.000830, -0.002667, 0.001042),
    ("vs. MUTAN-r5", -0.007685, -0.010520, -0.004767),
]

MODEL_KEY_MAP = {
    "MUTAN-r5": "MUTAN_r5",
    "MUTAN-r1": "MUTAN_r1",
    "MFB-f2": "MFB_f2",
    "RAW-BIDIR": "RAW_BIDIR",
    "ORBIT-AVG": "ORBIT_AVG",
    "ABS-E/O": "ABS_EO",
    "PLUS-ONLY": "PLUS_ONLY",
    "SIGNED-E/O": "SIGNED_EO",
    "BLOCK-r1": "BLOCK_r1",
    "ODD-SIGNED-ONLY": "ODD_SIGNED_ONLY",
    "ODD-ONLY": "ODD_ONLY",
}

CONTRAST_KEY_MAP = {
    "vs. RAW-BIDIR": ("ABS_EO - RAW_BIDIR", "RAW_BIDIR"),
    "vs. SIGNED-E/O": ("ABS_EO - SIGNED_EO", "SIGNED_EO"),
    "vs. ORBIT-AVG": ("ABS_EO - ORBIT_AVG", "ORBIT_AVG"),
    "vs. MUTAN-r1": ("ABS_EO - MUTAN_r1", "MUTAN_r1"),
    "vs. MUTAN-r5": ("ABS_EO - MUTAN_r5", "MUTAN_r5"),
}


def _require_df(path: Path, cols: list[str]) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required CSV: {path}")
    df = pd.read_csv(path)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"{path.name} missing columns: {missing}")
    if df.empty or df[cols].isna().any().any():
        raise ValueError(f"{path.name} empty or contains NaNs in {cols}")
    return df


def main() -> None:
    preset = qk.apply_style("ieee_journal", base_font=9.3, title_font=9.6, tick_font=8.2, legend_font=7.5)
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    s3_runs_p = RES_DIR / "stage3_runs.csv"
    s3_sum_p = RES_DIR / "stage3_summary.csv"
    s3_con_p = RES_DIR / "stage3_clash_contrasts.csv"
    ep_p = RES_DIR / "sdhbf_epoch_history.csv"

    df_runs = _require_df(s3_runs_p, ["backbone", "model", "seed", "clash_confirm_auroc"])
    df_runs = df_runs[df_runs["seed"] > 0].copy()
    df_sum = _require_df(s3_sum_p, ["backbone", "model", "clash_confirm_auroc_mean"])
    df_con = _require_df(s3_con_p, ["backbone", "contrast", "mean_diff", "ci_low_95", "ci_high_95"])
    df_ep = _require_df(ep_p, ["backbone", "model", "seed", "epoch", "train_loss", "val_loss", "val_auroc"])

    s3_map = {}
    for _, r in df_sum.iterrows():
        std_val = r["clash_confirm_auroc_std"]
        std_f = 0.0 if pd.isna(std_val) else float(std_val)
        s3_map[(str(r["backbone"]), str(r["model"]))] = (float(r["clash_confirm_auroc_mean"]), std_f)

    c3_map = {
        (str(r["backbone"]), str(r["contrast"])): (float(r["mean_diff"]), float(r["ci_low_95"]), float(r["ci_high_95"]))
        for _, r in df_con.iterrows()
    }

    order = [
        "MUTAN-r5", "MUTAN-r1", "MFB-f2", "RAW-BIDIR", "ORBIT-AVG",
        "ABS-E/O", "PLUS-ONLY", "SIGNED-E/O", "BLOCK-r1", "ODD-SIGNED-ONLY", "ODD-ONLY",
    ]
    s2_dict = {k: (m, s) for k, m, s in STAGE2_MAIN}
    s2_cdict = {k: (d, lo, hi) for k, d, lo, hi in STAGE2_CONTRASTS}

    plot_rows = []
    for lbl in order:
        mk = MODEL_KEY_MAP[lbl]
        if lbl in s2_dict:
            m, s = s2_dict[lbl]
            plot_rows.append({"panel": "a", "cohort": "Stage 2 ViT-B/32 (10s)", "label": lbl, "value": m, "low": m - s, "high": m + s})
        for bb, cname in [("vitb32", "Stage 3 ViT-B/32 (5s)"), ("siglip_b16", "Stage 3 SigLIP-B/16 (5s)")]:
            m, s = s3_map[(bb, mk)]
            plot_rows.append({"panel": "a", "cohort": cname, "label": lbl, "value": m, "low": m - s, "high": m + s})

    c_order = ["vs. RAW-BIDIR", "vs. SIGNED-E/O", "vs. ORBIT-AVG", "vs. MUTAN-r1", "vs. MUTAN-r5"]
    for clbl in c_order:
        ck, _ = CONTRAST_KEY_MAP[clbl]
        if clbl in s2_cdict:
            d, lo, hi = s2_cdict[clbl]
            plot_rows.append({"panel": "b", "cohort": "Stage 2 ViT-B/32 (10s)", "label": clbl, "value": d, "low": lo, "high": hi})
        for bb, cname in [("vitb32", "Stage 3 ViT-B/32 (5s)"), ("siglip_b16", "Stage 3 SigLIP-B/16 (5s)")]:
            d, lo, hi = c3_map[(bb, ck)]
            plot_rows.append({"panel": "b", "cohort": cname, "label": clbl, "value": d, "low": lo, "high": hi})

    csv_p = OUT_DIR / "plot_data.csv"
    with csv_p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["panel", "cohort", "label", "value", "low", "high"])
        w.writeheader()
        w.writerows(plot_rows)

    fig = plt.figure(figsize=(7.16, 6.95))
    ax0 = fig.add_axes([0.165, 0.515, 0.375, 0.370])
    ax1 = fig.add_axes([0.660, 0.515, 0.320, 0.370])
    ax2 = fig.add_axes([0.095, 0.068, 0.390, 0.235])
    ax3 = fig.add_axes([0.585, 0.068, 0.395, 0.235])

    seed_jitters = [-0.055, -0.028, 0.0, 0.028, 0.055]

    # Panel (a)
    for idx, lbl in enumerate(order):
        mk = MODEL_KEY_MAP[lbl]
        if lbl in s2_dict:
            m, s = s2_dict[lbl]
            ax0.errorbar(m, idx - 0.23, xerr=s, fmt="o", color=qk.OI["blue"], ecolor=qk.OI["blue"],
                         elinewidth=1.2, capsize=2.3, markersize=4.4, zorder=4)
        for bb, col, shp, yoff in [("vitb32", qk.OI["green"], "s", 0.00), ("siglip_b16", qk.OI["orange"], "D", +0.23)]:
            sub_s = df_runs[(df_runs["backbone"] == bb) & (df_runs["model"] == mk)].sort_values("seed")
            if len(sub_s) != 5:
                raise ValueError(f"Expected 5 raw seeds for ({bb}, {mk}), found {len(sub_s)}")
            vals = sub_s["clash_confirm_auroc"].to_numpy()
            ax0.scatter(vals, np.full(5, idx + yoff) + np.asarray(seed_jitters), color=col, marker=shp, s=10, alpha=0.42, edgecolors="none", zorder=2)
            mv, sv = s3_map[(bb, mk)]
            ax0.errorbar(mv, idx + yoff, xerr=sv, fmt=shp, color=col, ecolor=col, elinewidth=1.3, capsize=2.4, markersize=4.6, zorder=5)

    for idx in range(len(order) - 1):
        ax0.axhline(idx + 0.5, color="#E2E8F0", linewidth=0.55, zorder=0)
    ax0.set_yticks(np.arange(len(order)))
    ax0.set_yticklabels(order, fontsize=7.8)
    ax0.invert_yaxis()
    ax0.set_xlim(0.758, 0.848)
    ax0.set_xlabel(r"CLASH Confirmation AUROC ($\mathrm{mean}\pm 1\,\mathrm{SD}$)", fontsize=8.4)
    ax0.set_title("(a) CLASH Confirmation Across Protocols", fontsize=9.2, fontweight="bold", pad=6)
    qk.style_axes(ax0, grid="")
    ax0.grid(True, axis="x", linestyle=":", linewidth=0.6, alpha=0.45)

    qk.add_clean_lateral_callout(
        ax0,
        xy=(0.8158, 9.0),
        xytext=(0.799, 8.70),
        text=r"Signed $h_-$ avoids" + "\n" + r"$|\cdot|$ drop ($+0.022$)",
        color=qk.OI["green"],
        side="left",
        shrinkB=3.0,
        fontsize=7.6,
        bold=True,
        arrowprops=dict(arrowstyle="-|>", color=qk.OI["green"], lw=1.05, shrinkA=2.0, shrinkB=3.0, mutation_scale=8.8),
    )

    handles_top = [
        Line2D([0], [0], marker="o", color=qk.OI["blue"], linestyle="", markersize=5.0, label="Primary ViT-B/32 (10s)"),
        Line2D([0], [0], marker="s", color=qk.OI["green"], linestyle="", markersize=4.8, label="Transfer ViT-B/32 (5s + raw)"),
        Line2D([0], [0], marker="D", color=qk.OI["orange"], linestyle="", markersize=4.6, label="Transfer SigLIP-B/16 (5s + raw)"),
    ]
    fig.legend(handles=handles_top, loc="upper center", bbox_to_anchor=(0.54, 0.990), ncol=3, frameon=True,
               facecolor="white", edgecolor="#CBD5E1", fontsize=7.6, columnspacing=1.0, borderpad=0.30)

    # Panel (b)
    ax1.axvline(0.0, color=qk.OI["slate"], linestyle="--", linewidth=1.1, zorder=1)
    for idx, clbl in enumerate(c_order):
        ck, comp_m = CONTRAST_KEY_MAP[clbl]
        if clbl in s2_cdict:
            d, lo, hi = s2_cdict[clbl]
            ax1.plot([lo, hi], [idx - 0.23, idx - 0.23], color=qk.OI["blue"], linewidth=1.6, zorder=3)
            ax1.scatter([d], [idx - 0.23], color=qk.OI["blue"], marker="o", s=24, zorder=4)
        for bb, col, shp, off in [("vitb32", qk.OI["green"], "s", 0.00), ("siglip_b16", qk.OI["orange"], "D", +0.23)]:
            d_abs = df_runs[(df_runs["backbone"] == bb) & (df_runs["model"] == "ABS_EO")].set_index("seed")["clash_confirm_auroc"]
            d_cmp = df_runs[(df_runs["backbone"] == bb) & (df_runs["model"] == comp_m)].set_index("seed")["clash_confirm_auroc"]
            raw_diffs = (d_abs - d_cmp).dropna().to_numpy()
            if len(raw_diffs) != 5:
                raise ValueError(f"Expected 5 paired seed diffs for ({bb}, {comp_m})")
            ax1.scatter(raw_diffs, np.full(5, idx + off) + np.asarray(seed_jitters), color=col, marker=shp, s=10, alpha=0.42, edgecolors="none", zorder=2)
            d, lo, hi = c3_map[(bb, ck)]
            ax1.plot([lo, hi], [idx + off, idx + off], color=col, linewidth=1.65, zorder=3)
            ax1.scatter([d], [idx + off], color=col, marker=shp, s=23, zorder=5)

    for idx in range(len(c_order) - 1):
        ax1.axhline(idx + 0.5, color="#E2E8F0", linewidth=0.55, zorder=0)
    ax1.set_yticks(np.arange(len(c_order)))
    ax1.set_yticklabels(c_order, fontsize=7.8)
    ax1.invert_yaxis()
    ax1.set_xlim(-0.0125, 0.0115)
    ax1.set_ylim(4.85, -0.55)
    ax1.set_xticks([-0.012, -0.006, 0.000, 0.006])
    ax1.set_xlabel(r"Paired $\Delta\mathrm{AUROC}$ (ABS-E/O $-$ Comp.)", fontsize=8.4)
    ax1.set_title(r"(b) Paired $95\%$ Bootstrap CIs & Seeds", fontsize=9.2, fontweight="bold", pad=6)
    qk.style_axes(ax1, grid="")
    ax1.grid(True, axis="x", linestyle=":", linewidth=0.6, alpha=0.45)

    qk.add_clean_lateral_callout(
        ax1,
        xy=(-0.0049, 4.23),
        xytext=(0.0012, 4.46),
        text=r"All 3 cohorts $< 0$" + "\n" + r"vs. MUTAN-r5",
        color=qk.OI["orange"],
        side="right",
        shrinkB=3.0,
        fontsize=7.3,
        bold=True,
        arrowprops=dict(arrowstyle="-|>", color=qk.OI["orange"], lw=1.05, shrinkA=2.0, shrinkB=3.0, mutation_scale=8.8),
    )

    # Panel (c) & (d): Real 5-seed 30-epoch models_sdhbf.py training traces on Winoground
    t_crit_4 = 2.7764451051977987
    epochs = np.arange(1, 31, dtype=int)
    trace_specs = [
        ("MUTAN_r5", "MUTAN-r5", qk.OI["blue"], "-"),
        ("SIGNED_EO", "SIGNED-E/O", qk.OI["green"], "-"),
        ("ODD_SIGNED_ONLY", "ODD-SIGNED", qk.OI["sky"], "--"),
        ("ABS_EO", "ABS-E/O", qk.OI["orange"], "-"),
        ("ODD_ONLY", "ODD-ONLY", qk.OI["purple"], "-."),
    ]
    h_bot = []
    for mkey, lbl, col, ls in trace_specs:
        sub_v = df_ep[(df_ep["backbone"] == "vitb32") & (df_ep["model"] == mkey)]
        piv_tr = sub_v.pivot(index="seed", columns="epoch", values="train_loss")
        piv_va = sub_v.pivot(index="seed", columns="epoch", values="val_loss")
        if piv_tr.shape != (5, 30):
            raise ValueError(f"Expected (5, 30) epoch rows for vitb32/{mkey}, got {piv_tr.shape}")
        tr_m = piv_tr.to_numpy(dtype=float).mean(axis=0)
        tr_ci = t_crit_4 * piv_tr.to_numpy(dtype=float).std(axis=0, ddof=1) / math.sqrt(5.0)
        va_m = piv_va.to_numpy(dtype=float).mean(axis=0)
        ax2.fill_between(epochs, tr_m - tr_ci, tr_m + tr_ci, color=col, alpha=0.14)
        ax2.plot(epochs, tr_m, color=col, ls=ls, lw=1.55)
        if mkey in ("MUTAN_r5", "ABS_EO"):
            ax2.plot(epochs, va_m, color=col, ls=":", lw=1.1, alpha=0.85)

        sub_on = df_ep[(df_ep["backbone"] == "vitb32") & (df_ep["model"] == mkey)]
        if mkey != "MUTAN_r5":
            piv_on = sub_on.pivot(index="seed", columns="epoch", values="odd_norm_fraction")
            on_m = piv_on.to_numpy(dtype=float).mean(axis=0)
            on_ci = t_crit_4 * piv_on.to_numpy(dtype=float).std(axis=0, ddof=1) / math.sqrt(5.0)
            ax3.fill_between(epochs, on_m - on_ci, on_m + on_ci, color=col, alpha=0.14)
            ax3.plot(epochs, on_m, color=col, ls=ls, lw=1.55)
        h_bot.append(Line2D([0], [0], color=col, ls=ls, lw=1.55, label=lbl))

    # Add SigLIP ABS-E/O odd-norm fraction trajectory cleanly
    sub_sig = df_ep[(df_ep["backbone"] == "siglip_b16") & (df_ep["model"] == "ABS_EO")]
    piv_son = sub_sig.pivot(index="seed", columns="epoch", values="odd_norm_fraction")
    son_m = piv_son.to_numpy(dtype=float).mean(axis=0)
    son_ci = t_crit_4 * piv_son.to_numpy(dtype=float).std(axis=0, ddof=1) / math.sqrt(5.0)
    ax3.fill_between(epochs, son_m - son_ci, son_m + son_ci, color="#1F2937", alpha=0.12)
    ax3.plot(epochs, son_m, color="#1F2937", ls="--", lw=1.45)

    ax2.axhline(math.log(2.0), color="#64748B", ls=":", lw=0.95)
    ax2.set_xlim(1, 30)
    ax2.set_xticks([1, 10, 20, 30])
    ax2.set_ylim(0.656, 0.700)
    ax2.set_xlabel("Training epoch (5 seeds, Winoground ViT-B/32)", fontsize=8.4)
    ax2.set_ylabel("BCE loss (95% CI)", fontsize=8.4)
    ax2.set_title("(c) 30-Epoch Head Convergence (Train vs. Val)", fontsize=9.0, fontweight="bold", pad=36)
    qk.style_axes(ax2, grid="")
    ax2.grid(True, linestyle=":", linewidth=0.55, alpha=0.45)
    h_c = h_bot + [Line2D([0], [0], color="#475569", ls=":", lw=1.1, label="Dotted: val loss")]
    ax2.legend(handles=h_c, loc="lower center", bbox_to_anchor=(0.50, 1.03), ncol=3, fontsize=6.0,
               frameon=True, facecolor="white", edgecolor="#CBD5E1", columnspacing=0.60, handlelength=1.35, borderpad=0.22)

    ax3.set_xlim(1, 30)
    ax3.set_xticks([1, 10, 20, 30])
    ax3.set_ylim(0.041, 0.061)
    ax3.set_xlabel("Training epoch (5 seeds)", fontsize=8.4)
    ax3.set_ylabel(r"Odd norm frac. $\|h_-\|_2 / (\|h_+\|_2+\|h_-\|_2)$", fontsize=8.1)
    ax3.set_title("(d) Per-Epoch Odd-Subspace Norm Fraction", fontsize=9.0, fontweight="bold", pad=36)
    qk.style_axes(ax3, grid="")
    ax3.grid(True, linestyle=":", linewidth=0.55, alpha=0.45)
    h_d = [
        Line2D([0], [0], color=qk.OI["green"], ls="-", lw=1.55, label="SIGNED-E/O (ViT)"),
        Line2D([0], [0], color=qk.OI["orange"], ls="-", lw=1.55, label="ABS-E/O (ViT)"),
        Line2D([0], [0], color=qk.OI["sky"], ls="--", lw=1.55, label="ODD-SIG (ViT)"),
        Line2D([0], [0], color=qk.OI["purple"], ls="-.", lw=1.55, label="ODD-ONLY (ViT)"),
        Line2D([0], [0], color="#1F2937", ls="--", lw=1.45, label="ABS-E/O (SigLIP)"),
    ]
    ax3.legend(handles=h_d, loc="lower center", bbox_to_anchor=(0.50, 1.03), ncol=3, fontsize=5.6,
               frameon=True, facecolor="white", edgecolor="#CBD5E1", columnspacing=0.45, handlelength=1.2, borderpad=0.22)

    mpl.rcParams["savefig.bbox"] = "standard"
    fig.savefig(TARGET_PDFS[0], format="pdf")
    for dst in TARGET_PDFS[1:]:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(TARGET_PDFS[0], dst)
    fig.savefig(OUT_DIR / "fig3.png", dpi=220)
    plt.close(fig)
    print("[OK] Saved P05 fig3.pdf cleanly across all trees (7.16 in)")


if __name__ == "__main__":
    main()
