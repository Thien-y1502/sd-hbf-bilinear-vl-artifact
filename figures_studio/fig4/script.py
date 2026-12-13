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
FROZEN_DIR = PAPER_DIR / "reproducibility" / "frozen_sdhbf" / "SD_HBF_LOCKED_EXPERIMENT_PACKAGE_2026-09-15" / "tables"
STAGE1_MECH_CSV = FROZEN_DIR / "mechanism_diagnostics_phase1_5.csv"
OVERLEAF_PDF = PAPER_DIR / "overleaf_package" / "fig4.pdf"

STAGE2_SEEDS = [
    {"seed": 13, "even_probe_auc": 0.805657, "odd_probe_auc": 0.642183, "odd_norm_auc": 0.522148, "neg_ctrl_auc": 0.514168, "paired_pos_frac": 0.514917},
    {"seed": 42, "even_probe_auc": 0.802990, "odd_probe_auc": 0.655993, "odd_norm_auc": 0.512417, "neg_ctrl_auc": 0.517921, "paired_pos_frac": 0.516022},
    {"seed": 2026, "even_probe_auc": 0.806509, "odd_probe_auc": 0.637126, "odd_norm_auc": 0.539981, "neg_ctrl_auc": 0.494010, "paired_pos_frac": 0.540700},
    {"seed": 31415, "even_probe_auc": 0.806771, "odd_probe_auc": 0.636759, "odd_norm_auc": 0.500070, "neg_ctrl_auc": 0.460446, "paired_pos_frac": 0.496133},
    {"seed": 27182, "even_probe_auc": 0.802864, "odd_probe_auc": 0.647395, "odd_norm_auc": 0.528795, "neg_ctrl_auc": 0.516323, "paired_pos_frac": 0.536648},
]


def main() -> None:
    preset = qk.apply_style("ieee_journal", base_font=9.8, title_font=10.2, tick_font=9.0, legend_font=9.0)

    with STAGE1_MECH_CSV.open(newline="", encoding="utf-8") as f:
        s1 = list(csv.DictReader(f))[0]

    s3_probe_p = RES_DIR / "stage3_channel_probes_summary.csv"
    p3 = {}
    with s3_probe_p.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            p3[(r["backbone"], r["trained_model"], r["dataset"], r["probe_protocol"], r["channel"])] = (
                float(r["auroc_mean"]),
                float(r["auroc_std"]),
                float(r["pair_acc_mean"]),
                float(r["pair_acc_std"]),
            )

    csv_p = OUT_DIR / "plot_data.csv"
    out_rows = []
    for r in STAGE2_SEEDS:
        out_rows.append({
            "stage": "Stage 2 (ABS-E/O, 5s)",
            "item": str(r["seed"]),
            "even_probe_auc": r["even_probe_auc"],
            "odd_probe_auc": r["odd_probe_auc"],
            "odd_norm_auc": r["odd_norm_auc"],
            "neg_ctrl_auc": r["neg_ctrl_auc"],
            "paired_pos_frac": r["paired_pos_frac"],
        })
    out_rows.append({
        "stage": "Stage 1 (Phase 1.5)",
        "item": "summary",
        "even_probe_auc": "",
        "odd_probe_auc": float(s1["hminus_linear_probe_auc"]),
        "odd_norm_auc": float(s1["raw_hminus_norm_auc"]),
        "neg_ctrl_auc": "",
        "paired_pos_frac": float(s1["paired_positive_fraction"]),
    })
    for bb in ("vitb32", "siglip_b16"):
        for ch in ("hp", "hm_signed", "hm_abs", "hm_l2"):
            prot = "scalar_hm_l2" if ch == "hm_l2" else "clash_train_probe"
            am, asd, pm, _ = p3[(bb, "SIGNED_EO", "CLASH_confirm", prot, ch)]
            out_rows.append({
                "stage": f"Stage 3 SIGNED_EO ({bb})",
                "item": ch,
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

    fig, (ax0, ax1) = plt.subplots(
        1, 2,
        figsize=(preset["width_2col"], 4.35),
        gridspec_kw={"width_ratios": [1.22, 1.0]},
    )
    fig.subplots_adjust(wspace=0.33, top=0.72, bottom=0.16, left=0.095, right=0.985)

    # Panel (a): Stage 2 ABS-E/O probes + Stage 3 SIGNED_EO probes + Stage 1 probe
    ax0.axhline(0.50, color=qk.OI["grey"], linestyle="--", linewidth=1.0, label="Chance (0.50)")

    # Categories on x: 0 Even, 1 Signed Odd (Stg3), 2 |h_-| Odd, 3 Scalar Norm, 4 Neg Ctrl
    s2_means = [
        np.mean([r["even_probe_auc"] for r in STAGE2_SEEDS]),
        np.mean([r["odd_probe_auc"] for r in STAGE2_SEEDS]),
        np.mean([r["odd_norm_auc"] for r in STAGE2_SEEDS]),
        np.mean([r["neg_ctrl_auc"] for r in STAGE2_SEEDS]),
    ]
    s2_stds = [
        np.std([r["even_probe_auc"] for r in STAGE2_SEEDS], ddof=1),
        np.std([r["odd_probe_auc"] for r in STAGE2_SEEDS], ddof=1),
        np.std([r["odd_norm_auc"] for r in STAGE2_SEEDS], ddof=1),
        np.std([r["neg_ctrl_auc"] for r in STAGE2_SEEDS], ddof=1),
    ]
    s2_xs = [0.0, 2.0, 3.0, 4.0]
    ax0.errorbar(
        [x - 0.18 for x in s2_xs], s2_means, yerr=s2_stds,
        fmt="o", color=qk.OI["blue"], ecolor=qk.OI["blue"],
        capsize=3.0, markersize=5.5, label="Conf. ABS-E/O", zorder=3,
    )

    # Dev |h_-| probe at x=2.0 + 0.25
    s1_p = float(s1["hminus_linear_probe_auc"])
    s1_lo = float(s1["probe_ci_low_95"])
    s1_hi = float(s1["probe_ci_high_95"])
    ax0.errorbar(
        [2.28], [s1_p], yerr=[[s1_p - s1_lo], [s1_hi - s1_p]],
        fmt="P", color=qk.OI["purple"], ecolor=qk.OI["purple"],
        capsize=3.0, markersize=5.8, label=r"Dev. $|h_-|$", zorder=3,
    )

    # Transfer SIGNED_EO probes across all 4 channels (x = 0, 1, 2, 3)
    s3_ch_x = [("hp", 0.0), ("hm_signed", 1.0), ("hm_abs", 2.0), ("hm_l2", 3.0)]
    for bb, lbl, col, mk, dx in [
        ("vitb32", "Transfer ViT-B/32", qk.OI["green"], "s", 0.0),
        ("siglip_b16", "Transfer SigLIP-B/16", qk.OI["orange"], "D", +0.16),
    ]:
        xs, ys, es = [], [], []
        for ch, x0 in s3_ch_x:
            prot = "scalar_hm_l2" if ch == "hm_l2" else "clash_train_probe"
            am, asd, _, _ = p3[(bb, "SIGNED_EO", "CLASH_confirm", prot, ch)]
            xs.append(x0 + dx)
            ys.append(am)
            es.append(asd)
        ax0.errorbar(xs, ys, yerr=es, fmt=mk, color=col, ecolor=col, capsize=3.0, markersize=5.2, label=lbl, zorder=4)

    ax0.set_xticks([0.0, 1.0, 2.0, 3.0, 4.0])
    ax0.set_xticklabels([r"$h_+$" + "\nprobe", r"$h_-$" + "\nsigned", r"$|h_-|$" + "\nabs.", r"$\|h_-\|_2$" + "\nnorm", "Neg.\nctrl."])
    ax0.set_xlim(-0.65, 4.45)
    ax0.set_ylim(0.43, 0.88)
    ax0.set_ylabel("Linear Probe / Scalar-Norm AUROC")
    ax0.set_title("(a) Coordinate Probes vs. Scalar Odd Norm")
    qk.style_axes(ax0, grid="")
    ax0.grid(True, axis="y", linestyle=":", linewidth=0.65, alpha=0.45)

    qk.add_clean_lateral_callout(
        ax0,
        xy=(1.16, 0.8221),
        xytext=(0.86, 0.655),
        text=r"Sign retention:" + "\n" + r"$0.805$ / $0.822$",
        color=qk.OI["orange"],
        side="left",
        shrinkB=5.5,
        fontsize=8.6,
        bold=True,
    )
    qk.place_panel_top_legend(ax0, ncol=2, fontsize=8.4, pad=6.0, columnspacing=0.60)

    # Panel (b): Image-centered paired odd-norm positive fraction
    xs_b = np.arange(len(STAGE2_SEEDS))
    ys_b = [r["paired_pos_frac"] for r in STAGE2_SEEDS]
    ax1.axhline(0.50, color=qk.OI["grey"], linestyle="--", linewidth=1.1, label="0.50 parity")
    ax1.axhline(float(np.mean(ys_b)), color=qk.OI["orange"], linestyle="-.", linewidth=1.3, label=f"Conf. mean ({np.mean(ys_b):.4f})")
    ax1.axhline(float(s1["paired_positive_fraction"]), color=qk.OI["blue"], linestyle=":", linewidth=1.3, label=f"Dev. ref. ({float(s1['paired_positive_fraction']):.4f})")

    # Transfer ABS_EO scalar_hm_l2 pair_acc references
    s3_v_pa = p3[("vitb32", "ABS_EO", "CLASH_confirm", "scalar_hm_l2", "hm_l2")][2]
    s3_s_pa = p3[("siglip_b16", "ABS_EO", "CLASH_confirm", "scalar_hm_l2", "hm_l2")][2]
    ax1.scatter([4.95], [s3_v_pa], color=qk.OI["green"], marker="s", s=38, zorder=4, label=f"Transfer ViT ({s3_v_pa:.3f})")
    ax1.scatter([5.30], [s3_s_pa], color=qk.OI["purple"], marker="D", s=38, zorder=4, label=f"Transfer SigLIP ({s3_s_pa:.3f})")

    ax1.plot(xs_b, ys_b, color=qk.OI["orange"], marker="o", linewidth=1.65, markersize=5.5, label="Conf. per-seed", zorder=3)
    ax1.set_xticks(list(xs_b) + [5.12])
    ax1.set_xticklabels([str(r["seed"]) for r in STAGE2_SEEDS] + ["Transfer"])
    ax1.set_xlim(-0.45, 5.75)
    ax1.set_ylim(0.458, 0.562)
    ax1.set_xlabel("Prespecified Seed / Transfer Cohort")
    ax1.set_ylabel(r"$P(\|h_-^{\mathrm{conflict}}\|_2 > \|h_-^{\mathrm{aligned}}\|_2)$")
    ax1.set_title("(b) Image-Centered Paired Odd-Norm Fraction")
    qk.style_axes(ax1, grid="both")
    qk.place_panel_top_legend(ax1, ncol=2, fontsize=8.5, pad=6.0, columnspacing=0.55)

    qk.add_clean_lateral_callout(
        ax1,
        xy=(3.0, 0.4961),
        xytext=(0.05, 0.474),
        text=r"Seed 31415: $0.496$" + "\n(crosses parity)",
        color=qk.OI["slate"],
        side="right",
        shrinkB=5.5,
        fontsize=8.6,
        bold=True,
    )

    qk.export_figure(
        fig,
        OUT_DIR,
        "fig4",
        overleaf_pdf=OVERLEAF_PDF,
        source_csvs=[csv_p, STAGE1_MECH_CSV, s3_probe_p],
        preset="ieee_journal",
        dpi=600,
        notes="Odd-channel coordinate probes (including Stage 3 signed vs abs probes) and image-centered paired odd-norm fraction.",
    )


if __name__ == "__main__":
    main()
