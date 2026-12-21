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
FROZEN_DIR = PAPER_DIR / "reproducibility" / "frozen_sdhbf" / "SD_HBF_LOCKED_EXPERIMENT_PACKAGE_2026-09-15" / "tables"
STAGE1_MECH_CSV = FROZEN_DIR / "mechanism_diagnostics_phase1_5.csv"
TARGET_PDFS = [
    OUT_DIR / "fig4.pdf",
    PAPER_DIR / "paper" / "fig4.pdf",
    PAPER_DIR / "overleaf_package" / "fig4.pdf",
    PAPER_DIR.parents[1] / "OVERLEAF_FINAL_26_STRICT_Q1" / PAPER_DIR.name / "fig4.pdf",
]

STAGE2_SEEDS = [
    {"seed": 13, "even_probe_auc": 0.805657, "odd_probe_auc": 0.642183, "odd_norm_auc": 0.522148, "neg_ctrl_auc": 0.514168, "paired_pos_frac": 0.514917},
    {"seed": 42, "even_probe_auc": 0.802990, "odd_probe_auc": 0.655993, "odd_norm_auc": 0.512417, "neg_ctrl_auc": 0.517921, "paired_pos_frac": 0.516022},
    {"seed": 2026, "even_probe_auc": 0.806509, "odd_probe_auc": 0.637126, "odd_norm_auc": 0.539981, "neg_ctrl_auc": 0.494010, "paired_pos_frac": 0.540700},
    {"seed": 31415, "even_probe_auc": 0.806771, "odd_probe_auc": 0.636759, "odd_norm_auc": 0.500070, "neg_ctrl_auc": 0.460446, "paired_pos_frac": 0.496133},
    {"seed": 27182, "even_probe_auc": 0.802864, "odd_probe_auc": 0.647395, "odd_norm_auc": 0.528795, "neg_ctrl_auc": 0.516323, "paired_pos_frac": 0.536648},
]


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
    qk.apply_style("ieee_journal", base_font=9.3, title_font=9.6, tick_font=8.2, legend_font=7.4)
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    if not STAGE1_MECH_CSV.is_file():
        raise FileNotFoundError(f"Missing {STAGE1_MECH_CSV}")
    with STAGE1_MECH_CSV.open(newline="", encoding="utf-8") as f:
        s1 = list(csv.DictReader(f))[0]

    s3_runs_p = RES_DIR / "stage3_channel_probes_runs.csv"
    s3_probe_p = RES_DIR / "stage3_channel_probes_summary.csv"
    diff_csv_p = RES_DIR / "clash_confirm_odd_norm_diff_quantiles.csv"
    ep_p = RES_DIR / "sdhbf_epoch_history.csv"

    df_prb_runs = _require_df(s3_runs_p, ["backbone", "trained_model", "seed", "dataset", "probe_protocol", "channel", "auroc", "pair_acc"])
    df_prb_sum = _require_df(s3_probe_p, ["backbone", "trained_model", "dataset", "probe_protocol", "channel", "auroc_mean", "auroc_std", "pair_acc_mean", "pair_acc_std"])
    df_diff = _require_df(diff_csv_p, ["seed", "pair_idx", "d_odd_norm"])
    df_ep = _require_df(ep_p, ["backbone", "model", "seed", "epoch"])
    if "paired_odd_pos_frac" not in df_ep.columns:
        raise KeyError("Missing column 'paired_odd_pos_frac' in sdhbf_epoch_history.csv")

    if len(df_diff) != 13575:
        raise ValueError(f"Expected 13,575 paired confirmation rows in {diff_csv_p.name}, found {len(df_diff)}")

    p3 = {
        (str(r["backbone"]), str(r["trained_model"]), str(r["dataset"]), str(r["probe_protocol"]), str(r["channel"])): (
            float(r["auroc_mean"]), float(r["auroc_std"]), float(r["pair_acc_mean"]), float(r["pair_acc_std"])
        )
        for _, r in df_prb_sum.iterrows()
    }

    csv_p = OUT_DIR / "plot_data.csv"
    out_rows = []
    for r in STAGE2_SEEDS:
        out_rows.append({
            "stage": "Stage 2 (ABS-E/O, 5s)", "item": str(r["seed"]),
            "even_probe_auc": r["even_probe_auc"], "odd_probe_auc": r["odd_probe_auc"],
            "odd_norm_auc": r["odd_norm_auc"], "neg_ctrl_auc": r["neg_ctrl_auc"], "paired_pos_frac": r["paired_pos_frac"],
        })
    out_rows.append({
        "stage": "Stage 1 (Phase 1.5)", "item": "summary",
        "even_probe_auc": "", "odd_probe_auc": float(s1["hminus_linear_probe_auc"]),
        "odd_norm_auc": float(s1["raw_hminus_norm_auc"]), "neg_ctrl_auc": "", "paired_pos_frac": float(s1["paired_positive_fraction"]),
    })
    for bb in ("vitb32", "siglip_b16"):
        for ch in ("hp", "hm_signed", "hm_abs", "hm_l2"):
            prot = "scalar_hm_l2" if ch == "hm_l2" else "clash_train_probe"
            am, asd, pm, _ = p3[(bb, "SIGNED_EO", "CLASH_confirm", prot, ch)]
            out_rows.append({
                "stage": f"Stage 3 SIGNED_EO ({bb})", "item": ch,
                "even_probe_auc": f"{am:.6f}" if ch == "hp" else "",
                "odd_probe_auc": f"{am:.6f}" if ch in ("hm_signed", "hm_abs") else "",
                "odd_norm_auc": f"{am:.6f}" if ch == "hm_l2" else "",
                "neg_ctrl_auc": f"{asd:.6f}",
                "paired_pos_frac": f"{pm:.6f}" if ch == "hm_l2" else "",
            })
    with csv_p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["stage", "item", "even_probe_auc", "odd_probe_auc", "odd_norm_auc", "neg_ctrl_auc", "paired_pos_frac"])
        w.writeheader()
        w.writerows(out_rows)

    fig = plt.figure(figsize=(7.16, 5.75))
    ax0 = fig.add_axes([0.085, 0.105, 0.415, 0.695])
    ax1 = fig.add_axes([0.595, 0.565, 0.385, 0.235])
    ax2 = fig.add_axes([0.595, 0.105, 0.385, 0.225])

    # Panel (a): Coordinate probes vs scalar odd norm
    ax0.axhline(0.50, color=qk.OI["grey"], linestyle="--", linewidth=1.0, label="Chance (0.50)")
    jit = np.array([-0.036, -0.018, 0.0, 0.018, 0.036])
    s2_cols = ["even_probe_auc", "odd_probe_auc", "odd_norm_auc", "neg_ctrl_auc"]
    s2_xs = [0.0, 2.0, 3.0, 4.0]
    s2_means = [np.mean([r[c] for r in STAGE2_SEEDS]) for c in s2_cols]
    s2_stds = [np.std([r[c] for r in STAGE2_SEEDS], ddof=1) for c in s2_cols]

    for x0, col_k in zip(s2_xs, s2_cols):
        ax0.scatter(np.full(5, x0 - 0.19) + jit, [r[col_k] for r in STAGE2_SEEDS], color=qk.OI["blue"], marker="o", s=13, alpha=0.45, edgecolors="none", zorder=2)
    ax0.errorbar([x - 0.19 for x in s2_xs], s2_means, yerr=s2_stds, fmt="o", color=qk.OI["blue"], ecolor=qk.OI["blue"], capsize=2.8, markersize=5.0, label="Conf. ABS-E/O (5s)", zorder=4)

    s1_p, s1_lo, s1_hi = float(s1["hminus_linear_probe_auc"]), float(s1["probe_ci_low_95"]), float(s1["probe_ci_high_95"])
    ax0.errorbar([2.30], [s1_p], yerr=[[s1_p - s1_lo], [s1_hi - s1_p]], fmt="P", color=qk.OI["purple"], ecolor=qk.OI["purple"], capsize=2.8, markersize=5.2, label=r"Dev. $|h_-|$", zorder=4)

    s3_ch_x = [("hp", 0.0), ("hm_signed", 1.0), ("hm_abs", 2.0), ("hm_l2", 3.0)]
    for bb, lbl, col, mk, dx in [("vitb32", "Transfer ViT-B/32 (5s)", qk.OI["green"], "s", 0.0), ("siglip_b16", "Transfer SigLIP (5s)", qk.OI["orange"], "D", +0.17)]:
        xs, ys, es = [], [], []
        for ch, x0 in s3_ch_x:
            prot = "scalar_hm_l2" if ch == "hm_l2" else "clash_train_probe"
            sub_r = df_prb_runs[(df_prb_runs["backbone"] == bb) & (df_prb_runs["trained_model"] == "SIGNED_EO") & (df_prb_runs["dataset"] == "CLASH_confirm") & (df_prb_runs["probe_protocol"] == prot) & (df_prb_runs["channel"] == ch)].sort_values("seed")
            if len(sub_r) != 5:
                raise ValueError(f"Expected 5 probe seeds for ({bb}, {ch}), got {len(sub_r)}")
            ax0.scatter(np.full(5, x0 + dx) + jit, sub_r["auroc"].to_numpy(), color=col, marker=mk, s=12, alpha=0.45, edgecolors="none", zorder=2)
            am, asd, _, _ = p3[(bb, "SIGNED_EO", "CLASH_confirm", prot, ch)]
            xs.append(x0 + dx)
            ys.append(am)
            es.append(asd)
        ax0.errorbar(xs, ys, yerr=es, fmt=mk, color=col, ecolor=col, capsize=2.8, markersize=4.8, label=lbl, zorder=5)

    ax0.set_xticks([0.0, 1.0, 2.0, 3.0, 4.0])
    ax0.set_xticklabels([r"$h_+$" + "\nprobe", r"$h_-$" + "\nsigned", r"$|h_-|$" + "\nabs.", r"$\|h_-\|_2$" + "\nnorm", "Neg.\nctrl."], fontsize=8.0)
    ax0.set_xlim(-0.65, 4.45)
    ax0.set_ylim(0.43, 0.88)
    ax0.set_ylabel("Linear Probe / Scalar-Norm AUROC", fontsize=8.6)
    ax0.set_title("(a) Coordinate Probes vs. Scalar Odd Norm", fontsize=9.2, fontweight="bold", pad=6)
    qk.style_axes(ax0, grid="")
    ax0.grid(True, axis="y", linestyle=":", linewidth=0.6, alpha=0.45)

    qk.add_clean_lateral_callout(
        ax0,
        xy=(1.22, 0.8221),
        xytext=(2.25, 0.808),
        text=r"Sign retention:" + "\n" + r"$0.805$ / $0.822$",
        color=qk.OI["orange"],
        side="right",
        shrinkB=3.0,
        fontsize=7.8,
        bold=True,
        arrowprops=dict(arrowstyle="-|>", color=qk.OI["orange"], lw=1.05, shrinkA=2.0, shrinkB=3.0, mutation_scale=8.8),
    )

    h0, l0 = ax0.get_legend_handles_labels()
    fig.legend(h0, l0, loc="upper left", bbox_to_anchor=(0.03, 0.990), ncol=2, fontsize=6.9, frameon=True,
               facecolor="white", edgecolor="#CBD5E1", columnspacing=0.80, handlelength=1.4, borderpad=0.28)

    # Panel (b): Per-epoch paired odd-norm positive fraction trajectory (epoch 1..30)
    epochs = np.arange(1, 31, dtype=int)
    t_crit_4 = 2.7764451051977987
    ax1.axhline(0.50, color=qk.OI["grey"], ls="--", lw=1.0, zorder=1)
    ax1.axhline(0.5209, color=qk.OI["orange"], ls="-.", lw=1.25, zorder=2)

    h1 = [
        Line2D([0], [0], color=qk.OI["grey"], ls="--", lw=1.0, label="0.50 parity"),
        Line2D([0], [0], color=qk.OI["orange"], ls="-.", lw=1.25, label="CLASH conf. (0.521)"),
    ]
    for bb, mkey, col, ls, lbl in [
        ("vitb32", "ABS_EO", qk.OI["blue"], "-", "ABS-E/O (ViT)"),
        ("vitb32", "SIGNED_EO", qk.OI["green"], "-", "SIGNED-E/O (ViT)"),
        ("siglip_b16", "ABS_EO", qk.OI["purple"], "--", "ABS-E/O (SigLIP)"),
    ]:
        sub_e = df_ep[(df_ep["backbone"] == bb) & (df_ep["model"] == mkey)]
        if sub_e.empty or sub_e["paired_odd_pos_frac"].isna().any():
            raise ValueError(f"Empty or NaN paired_odd_pos_frac for {bb}/{mkey}")
        piv = sub_e.pivot(index="seed", columns="epoch", values="paired_odd_pos_frac")
        mat = piv.to_numpy(dtype=float)
        mm = mat.mean(axis=0)
        ci = t_crit_4 * mat.std(axis=0, ddof=1) / math.sqrt(5.0)
        ax1.fill_between(epochs, mm - ci, mm + ci, color=col, alpha=0.12)
        ax1.plot(epochs, mm, color=col, ls=ls, lw=1.55)
        h1.append(Line2D([0], [0], color=col, ls=ls, lw=1.55, label=lbl))

    ax1.set_xlim(1, 30)
    ax1.set_xticks([1, 10, 20, 30])
    ax1.set_ylim(0.41, 0.59)
    ax1.set_xlabel("Training epoch (5 seeds)", fontsize=8.3)
    ax1.set_ylabel(r"$P(\|h_-^{\mathrm{swap}}\|_2 > \|h_-^{\mathrm{align}}\|_2)$", fontsize=8.1)
    ax1.set_title("(b) Epoch Trajectory of Odd-Norm Parity", fontsize=9.1, fontweight="bold", pad=6)
    qk.style_axes(ax1, grid="")
    ax1.grid(True, linestyle=":", linewidth=0.55, alpha=0.45)

    fig.legend(handles=h1, loc="upper right", bbox_to_anchor=(0.985, 0.990), ncol=2, fontsize=6.6, frameon=True,
               facecolor="white", edgecolor="#CBD5E1", columnspacing=0.70, handlelength=1.4, borderpad=0.28)

    # Panel (c): Raw empirical ECDF across all 13,575 paired CLASH confirmation image clusters (5 seeds x 2,715 pairs)
    ax2.axvline(0.0, color=qk.OI["slate"], ls="--", lw=1.1, zorder=2)
    ax2.axhline(0.50, color=qk.OI["grey"], ls=":", lw=0.95, zorder=1)
    seed_cols = {
        13: qk.OI["blue"],
        42: qk.OI["green"],
        2026: qk.OI["orange"],
        31415: qk.OI["purple"],
        27182: "#334155",
    }
    h2 = []
    for sd in [13, 42, 2026, 31415, 27182]:
        arr = np.sort(df_diff[df_diff["seed"] == sd]["d_odd_norm"].to_numpy(dtype=float))
        ecdf_y = np.arange(1, len(arr) + 1) / float(len(arr))
        # Downsample uniformly by 15 steps strictly for compact pure-vector PDF size while preserving exact endpoints
        idx_s = np.unique(np.append(np.arange(0, len(arr), 15), len(arr) - 1))
        pf = float(np.mean(arr > 0.0))
        ax2.plot(arr[idx_s], ecdf_y[idx_s], color=seed_cols[sd], lw=1.25, label=f"s{sd} ({pf:.3f})")
        h2.append(Line2D([0], [0], color=seed_cols[sd], lw=1.35, label=f"s{sd} ({pf:.3f})"))

    ax2.annotate(
        "s31415 crosses parity\n(P = 0.496; 13,575 pairs)",
        xy=(0.0, 0.504), xytext=(-0.030, 0.72),
        ha="center", va="center", fontsize=6.9, fontweight="bold", color=qk.OI["purple"], linespacing=1.25,
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=qk.OI["purple"], lw=0.75),
        arrowprops=dict(arrowstyle="-|>", color=qk.OI["purple"], lw=0.95, mutation_scale=8.8, shrinkB=3.0),
        zorder=6,
    )
    ax2.set_xlim(-0.045, 0.045)
    ax2.set_ylim(0.0, 1.02)
    ax2.set_xlabel(r"Paired norm diff. $d_i = \|h_{-,i}^{\mathrm{conflict}}\|_2 - \|h_{-,i}^{\mathrm{aligned}}\|_2$", fontsize=8.0)
    ax2.set_ylabel("Empirical CDF", fontsize=8.4)
    ax2.set_title("(c) Raw Confirmation $d_i$ Distribution ($13{,}575$ Pairs)", fontsize=9.0, fontweight="bold", pad=31)
    qk.style_axes(ax2, grid="")
    ax2.grid(True, linestyle=":", linewidth=0.55, alpha=0.45)
    ax2.legend(handles=h2, loc="lower center", bbox_to_anchor=(0.50, 1.03), ncol=3, fontsize=5.8,
               frameon=True, facecolor="white", edgecolor="#CBD5E1", columnspacing=0.55, handlelength=1.2, borderpad=0.20)

    mpl.rcParams["savefig.bbox"] = "standard"
    fig.savefig(TARGET_PDFS[0], format="pdf")
    for dst in TARGET_PDFS[1:]:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(TARGET_PDFS[0], dst)
    fig.savefig(OUT_DIR / "fig4.png", dpi=220)
    plt.close(fig)
    print("[OK] Saved P05 fig4.pdf cleanly across all trees (7.16 in)")


if __name__ == "__main__":
    main()
