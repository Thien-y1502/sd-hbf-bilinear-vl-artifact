from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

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
FROZEN_DIR = PAPER_DIR / "reproducibility" / "frozen_sdhbf" / "SD_HBF_LOCKED_EXPERIMENT_PACKAGE_2026-09-15" / "tables"
SC_CSV = FROZEN_DIR / "sugarcrepe_external_results.csv"
P2B_CSV = FROZEN_DIR / "phase2b_objective_alignment.csv"
ALPHA_CSV = FROZEN_DIR / "alpha_ablation_phase1_5.csv"
OVERLEAF_PDF = PAPER_DIR / "overleaf_package" / "fig6.pdf"


def main() -> None:
    preset = qk.apply_style("ieee_journal", base_font=9.8, title_font=10.2, tick_font=9.0, legend_font=9.0)

    with SC_CSV.open(newline="", encoding="utf-8") as f:
        sc_rows = list(csv.DictReader(f))
    with P2B_CSV.open(newline="", encoding="utf-8") as f:
        p2b_rows = {r["model"]: r for r in csv.DictReader(f)}
    with ALPHA_CSV.open(newline="", encoding="utf-8") as f:
        alpha_rows = list(csv.DictReader(f))

    csv_p = OUT_DIR / "plot_data.csv"
    out_rows = []
    for r in sc_rows:
        m = r["model"]
        ranked = p2b_rows[m]["ranked_sugar_pair_acc"] if m in p2b_rows else ""
        out_rows.append({
            "panel": "a", "name": m,
            "metric_primary": r["sugarcrepe_pair_acc_mean"], "std_primary": r["sugarcrepe_pair_acc_std"],
            "metric_secondary": ranked, "std_secondary": "",
        })
    for r in alpha_rows:
        out_rows.append({
            "panel": "b", "name": r["variant"],
            "metric_primary": r["val_auc_mean"], "std_primary": r["val_auc_std"],
            "metric_secondary": r["test_auc_mean"], "std_secondary": r["test_auc_std"],
        })
    with csv_p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["panel", "name", "metric_primary", "std_primary", "metric_secondary", "std_secondary"])
        w.writeheader()
        w.writerows(out_rows)

    fig, (ax0, ax1) = plt.subplots(
        1, 2,
        figsize=(preset["width_2col"], 4.30),
        gridspec_kw={"width_ratios": [1.18, 1.0]},
    )
    fig.subplots_adjust(wspace=0.35, top=0.72, bottom=0.14, left=0.125, right=0.985)

    order = ["CLIP-cosine", "MUTAN", "BLOCK", "SD-HBF", "MFB", "MCB", "Text-only control"]
    sc_map = {r["model"]: r for r in sc_rows}
    y_idx = np.arange(len(order))

    for i, m in enumerate(order):
        r = sc_map[m]
        bce_val = float(r["sugarcrepe_pair_acc_mean"])
        bce_std = float(r["sugarcrepe_pair_acc_std"]) if r["sugarcrepe_pair_acc_std"] else 0.0
        col = qk.OI["green"] if m == "CLIP-cosine" else (qk.OI["orange"] if m == "SD-HBF" else (qk.OI["grey"] if "Text" in m else qk.OI["blue"]))
        mk = "^" if m == "CLIP-cosine" else ("D" if m == "SD-HBF" else ("x" if "Text" in m else "o"))

        if bce_std > 0:
            ax0.errorbar(
                bce_val, i - 0.14 if m in p2b_rows else i, xerr=bce_std,
                fmt=mk, color=col, ecolor=col, capsize=3.0, markersize=5.5,
                label="BCE-only (5s)" if m == "MUTAN" else ("SD-HBF BCE" if m == "SD-HBF" else None),
                zorder=3,
            )
        else:
            ax0.scatter([bce_val], [i], color=col, marker=mk, s=46,
                        label="CLIP cosine" if m == "CLIP-cosine" else ("Text-only" if "Text" in m else None),
                        zorder=3)

        if m in p2b_rows:
            rk_val = float(p2b_rows[m]["ranked_sugar_pair_acc"])
            ax0.scatter(
                [rk_val], [i + 0.16], color=qk.OI["purple"], marker="s", s=36,
                label="Ranking-aux. BCE" if m == "MUTAN" else None, zorder=3,
            )
            ax0.plot([bce_val, rk_val], [i - 0.14, i + 0.16], color=qk.OI["purple"], linestyle="--", linewidth=1.0, zorder=2)

    ax0.axvline(0.50, color=qk.OI["grey"], linestyle=":", linewidth=1.0, label="Chance (0.50)")
    ax0.set_yticks(y_idx)
    ax0.set_yticklabels(["CLIP cosine", "MUTAN", "BLOCK", "SD-HBF", "MFB", "MCB", "Text-only"])
    ax0.invert_yaxis()
    ax0.set_xlim(0.47, 0.85)
    ax0.set_xlabel(r"SugarCrepe Pairwise Accuracy ($7{,}511$ pairs)")
    ax0.set_title("(a) SugarCrepe Transfer & Ranking Control")
    qk.style_axes(ax0, grid="")
    ax0.grid(True, axis="x", linestyle=":", linewidth=0.65, alpha=0.45)
    qk.place_panel_top_legend(ax0, ncol=3, fontsize=8.5, pad=6.0, columnspacing=0.55)

    qk.add_clean_lateral_callout(
        ax0,
        xy=(0.6541, 3.16),
        xytext=(0.735, 2.30),
        text=r"Ranking drops all 3" + "\n" + r"($p = 0.969$)",
        color=qk.OI["purple"],
        side="right",
        shrinkB=5.5,
        fontsize=8.6,
        bold=True,
    )

    ya = np.arange(len(alpha_rows))
    val_m = [float(r["val_auc_mean"]) for r in alpha_rows]
    val_s = [float(r["val_auc_std"]) for r in alpha_rows]
    tst_m = [float(r["test_auc_mean"]) for r in alpha_rows]
    tst_s = [float(r["test_auc_std"]) for r in alpha_rows]

    ax1.errorbar(val_m, ya - 0.14, xerr=val_s, fmt="o", color=qk.OI["blue"], ecolor=qk.OI["blue"], capsize=3.0, markersize=5.2, label="Val AUROC (3s)", zorder=3)
    ax1.errorbar(tst_m, ya + 0.14, xerr=tst_s, fmt="s", color=qk.OI["orange"], ecolor=qk.OI["orange"], capsize=3.0, markersize=5.0, label="Dev Test AUROC (3s)", zorder=3)

    ax1.set_yticks(ya)
    ax1.set_yticklabels([r["variant"].replace("alpha", r"$\alpha$") for r in alpha_rows])
    ax1.invert_yaxis()
    ax1.set_xlim(0.766, 0.802)
    ax1.set_ylim(6.45, -1.02)
    ax1.set_xlabel(r"Development Split AUROC ($\mathrm{mean} \pm 1\,\mathrm{SD}$)")
    ax1.set_title(r"(b) Development $\alpha$-Weighting Ablation")
    qk.style_axes(ax1, grid="")
    ax1.grid(True, axis="x", linestyle=":", linewidth=0.65, alpha=0.45)
    qk.place_panel_top_legend(ax1, ncol=2, fontsize=8.5, pad=6.0, columnspacing=0.85)

    qk.add_clean_lateral_callout(
        ax1,
        xy=(0.7938, -0.14),
        xytext=(0.7675, -0.45),
        text=r"Selected $\alpha = 0.25$" + "\n" + r"(Val $0.7938$)",
        color=qk.OI["blue"],
        side="right",
        shrinkB=5.5,
        fontsize=8.6,
        bold=True,
    )

    qk.export_figure(
        fig,
        OUT_DIR,
        "fig6",
        overleaf_pdf=OVERLEAF_PDF,
        source_csvs=[csv_p, SC_CSV, P2B_CSV, ALPHA_CSV],
        preset="ieee_journal",
        dpi=600,
        notes="Stage 1 SugarCrepe external boundary, Phase 2B ranking control, and Phase 1.5 alpha ablation.",
    )


if __name__ == "__main__":
    main()
