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
RES_DIR = PAPER_DIR / "experiments" / "results"
OVERLEAF_PDF = PAPER_DIR / "overleaf_package" / "fig3.pdf"

# Frozen Stage-2 10-seed COCO-ID-disjoint confirmation (ViT-B/32)
STAGE2_MAIN = [
    ("MUTAN-r5", 0.817913, 0.001562),
    ("MUTAN-r1", 0.811935, 0.002000),  # 5-seed capacity sweep reference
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
    "vs. RAW-BIDIR": "ABS_EO - RAW_BIDIR",
    "vs. SIGNED-E/O": "ABS_EO - SIGNED_EO",
    "vs. ORBIT-AVG": "ABS_EO - ORBIT_AVG",
    "vs. MUTAN-r1": "ABS_EO - MUTAN_r1",
    "vs. MUTAN-r5": "ABS_EO - MUTAN_r5",
}


def main() -> None:
    preset = qk.apply_style("ieee_journal", base_font=9.8, title_font=10.2, tick_font=9.0, legend_font=9.0)

    s3_sum_p = RES_DIR / "stage3_summary.csv"
    s3_con_p = RES_DIR / "stage3_clash_contrasts.csv"

    s3_map = {}
    with s3_sum_p.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            s3_map[(r["backbone"], r["model"])] = (
                float(r["clash_confirm_auroc_mean"]),
                float(r["clash_confirm_auroc_std"]) if r["clash_confirm_auroc_std"] else 0.0,
            )

    c3_map = {}
    with s3_con_p.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            c3_map[(r["backbone"], r["contrast"])] = (
                float(r["mean_diff"]),
                float(r["ci_low_95"]),
                float(r["ci_high_95"]),
            )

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
        ck = CONTRAST_KEY_MAP[clbl]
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

    fig, (ax0, ax1) = plt.subplots(
        1, 2,
        figsize=(preset["width_2col"], 4.65),
        gridspec_kw={"width_ratios": [1.28, 1.0]},
    )
    fig.subplots_adjust(wspace=0.40, top=0.83, bottom=0.14, left=0.20, right=0.980)

    cohorts = [
        ("Stage 2 ViT-B/32 (10s)", qk.OI["blue"], "o", -0.22),
        ("Stage 3 ViT-B/32 (5s)", qk.OI["green"], "s", 0.00),
        ("Stage 3 SigLIP-B/16 (5s)", qk.OI["orange"], "D", +0.22),
    ]

    for idx, lbl in enumerate(order):
        mk = MODEL_KEY_MAP[lbl]
        if lbl in s2_dict:
            m, s = s2_dict[lbl]
            # Note MUTAN-r1 in Stage 2 was 5-seed sweep; still plots cleanly
            ax0.errorbar(m, idx - 0.22, xerr=s, fmt="o", color=qk.OI["blue"], ecolor=qk.OI["blue"],
                         elinewidth=1.25, capsize=2.5, markersize=4.8, zorder=3)
        m3v, s3v = s3_map[("vitb32", mk)]
        ax0.errorbar(m3v, idx, xerr=s3v, fmt="s", color=qk.OI["green"], ecolor=qk.OI["green"],
                     elinewidth=1.25, capsize=2.5, markersize=4.6, zorder=3)
        m3s, s3s = s3_map[("siglip_b16", mk)]
        ax0.errorbar(m3s, idx + 0.22, xerr=s3s, fmt="D", color=qk.OI["orange"], ecolor=qk.OI["orange"],
                     elinewidth=1.25, capsize=2.5, markersize=4.5, zorder=3)

    for idx in range(len(order) - 1):
        ax0.axhline(idx + 0.5, color="#E2E8F0", linewidth=0.6, zorder=0)

    ax0.set_yticks(np.arange(len(order)))
    ax0.set_yticklabels(order)
    ax0.invert_yaxis()
    ax0.set_xlim(0.758, 0.848)
    ax0.set_xlabel(r"CLASH Confirmation AUROC ($\mathrm{mean} \pm 1\,\mathrm{SD}$)")
    ax0.set_title("(a) CLASH Confirmation Across Protocols")
    qk.style_axes(ax0, grid="")
    ax0.grid(True, axis="x", linestyle=":", linewidth=0.65, alpha=0.45)

    handles = [
        plt.Line2D([0], [0], marker="o", color=qk.OI["blue"], linestyle="", markersize=5.2, label="Primary ViT-B/32 (10s)"),
        plt.Line2D([0], [0], marker="s", color=qk.OI["green"], linestyle="", markersize=5.0, label="Transfer ViT-B/32 (5s)"),
        plt.Line2D([0], [0], marker="D", color=qk.OI["orange"], linestyle="", markersize=4.8, label="Transfer SigLIP-B/16 (5s)"),
    ]

    qk.add_clean_lateral_callout(
        ax0,
        xy=(0.8158, 9.0),
        xytext=(0.802, 8.70),
        text=r"Signed $h_-$ avoids" + "\n" + r"$|\cdot|$ drop ($+0.022$)",
        color=qk.OI["green"],
        side="left",
        shrinkB=5.5,
        fontsize=8.8,
        bold=True,
    )

    # Panel (b): Hierarchical Bootstrap 95% CIs
    ax1.axvline(0.0, color=qk.OI["slate"], linestyle="--", linewidth=1.2, zorder=1)
    for idx, clbl in enumerate(c_order):
        ck = CONTRAST_KEY_MAP[clbl]
        if clbl in s2_cdict:
            d, lo, hi = s2_cdict[clbl]
            ax1.plot([lo, hi], [idx - 0.22, idx - 0.22], color=qk.OI["blue"], linewidth=1.7, zorder=2)
            ax1.scatter([d], [idx - 0.22], color=qk.OI["blue"], marker="o", s=26, zorder=3)
        for bb, col, mk, off in [
            ("vitb32", qk.OI["green"], "s", 0.00),
            ("siglip_b16", qk.OI["orange"], "D", +0.22),
        ]:
            d, lo, hi = c3_map[(bb, ck)]
            ax1.plot([lo, hi], [idx + off, idx + off], color=col, linewidth=1.7, zorder=2)
            ax1.scatter([d], [idx + off], color=col, marker=mk, s=24, zorder=3)

    for idx in range(len(c_order) - 1):
        ax1.axhline(idx + 0.5, color="#E2E8F0", linewidth=0.6, zorder=0)

    ax1.set_yticks(np.arange(len(c_order)))
    ax1.set_yticklabels(c_order)
    ax1.invert_yaxis()
    ax1.set_xlim(-0.0125, 0.0100)
    ax1.set_ylim(4.85, -0.55)
    ax1.set_xticks([-0.012, -0.006, 0.000, 0.006])
    ax1.set_xlabel(r"Paired $\Delta\mathrm{AUROC}$ (ABS-E/O $-$ Comp.)")
    ax1.set_title(r"(b) Paired $95\%$ Bootstrap CIs")
    qk.style_axes(ax1, grid="")
    ax1.grid(True, axis="x", linestyle=":", linewidth=0.65, alpha=0.45)

    qk.add_clean_lateral_callout(
        ax1,
        xy=(-0.0049, 4.22),
        xytext=(0.0004, 4.46),
        text=r"All 3 cohorts $< 0$" + "\n" + r"vs. MUTAN-r5",
        color=qk.OI["orange"],
        side="right",
        shrinkB=5.5,
        fontsize=8.2,
        bold=True,
    )
    qk.place_top_legend(fig, handles=handles, labels=[h.get_label() for h in handles], ncol=3, fontsize=8.8)

    import matplotlib as mpl
    mpl.rcParams["savefig.bbox"] = "standard"
    qk.export_figure(
        fig,
        OUT_DIR,
        "fig3",
        overleaf_pdf=OVERLEAF_PDF,
        source_csvs=[csv_p, s3_sum_p, s3_con_p],
        preset="ieee_journal",
        dpi=600,
        notes="Stage 2 (10-seed) and Stage 3 (5-seed cross-backbone) CLASH confirmation and hierarchical bootstrap contrasts.",
    )


if __name__ == "__main__":
    main()
