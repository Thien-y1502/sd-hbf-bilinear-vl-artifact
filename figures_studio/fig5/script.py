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
OVERLEAF_PDF = PAPER_DIR / "overleaf_package" / "fig5.pdf"

SWEEP_ROWS = [
    ("MUTAN (Stg. 2)", 296129, 0.811935),
    ("MUTAN (Stg. 2)", 369857, 0.814401),
    ("MUTAN (Stg. 2)", 443585, 0.816489),
    ("MUTAN (Stg. 2)", 591041, 0.818001),
    ("MFB (Stg. 2)", 295937, 0.808814),
    ("MFB (Stg. 2)", 369665, 0.811592),
    ("MFB (Stg. 2)", 443393, 0.813006),
    ("MFB (Stg. 2)", 590849, 0.814281),
    ("BLOCK (Stg. 2)", 305345, 0.808911),
    ("BLOCK (Stg. 2)", 388289, 0.813184),
    ("BLOCK (Stg. 2)", 471233, 0.811893),
    ("BLOCK (Stg. 2)", 554177, 0.812659),
    ("MCB (Stg. 2)", 295937, 0.806406),
    ("MCB (Stg. 2)", 328705, 0.810006),
    ("MCB (Stg. 2)", 394241, 0.811377),
    ("MCB (Stg. 2)", 459777, 0.813086),
]


def main() -> None:
    preset = qk.apply_style("ieee_journal", base_font=9.8, title_font=10.2, tick_font=9.0, legend_font=9.0)

    s3_sum_p = RES_DIR / "stage3_summary.csv"
    s3_lat_p = RES_DIR / "stage3_cuda_latency_b256.csv"

    s3_rows = list(csv.DictReader(s3_sum_p.open(newline="", encoding="utf-8")))
    lat_rows = list(csv.DictReader(s3_lat_p.open(newline="", encoding="utf-8")))

    csv_p = OUT_DIR / "plot_data.csv"
    out_rows = []
    for s, p, a in SWEEP_ROWS:
        out_rows.append({"panel": "a", "series": s, "params": p, "value": a})
    out_rows.append({"panel": "a", "series": "ABS-E/O (Stg. 2, 10s)", "params": 339137, "value": 0.810196})
    for r in s3_rows:
        if r["model"] in {"MUTAN_r1", "MUTAN_r5", "MFB_f2", "BLOCK_r1", "ABS_EO", "RAW_BIDIR"}:
            out_rows.append({"panel": "a", "series": f"Stg. 3 {r['backbone']} {r['model']}", "params": r["trainable_params"], "value": r["clash_confirm_auroc_mean"]})
    for r in lat_rows:
        out_rows.append({"panel": "b", "series": f"d0={r['d0']} {r['model']}", "params": r["trainable_params"], "value": r["b256_median_ms"]})
    with csv_p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["panel", "series", "params", "value"])
        w.writeheader()
        w.writerows(out_rows)

    fig, (ax0, ax1) = plt.subplots(
        1, 2,
        figsize=(preset["width_2col"], 4.35),
        gridspec_kw={"width_ratios": [1.15, 1.0]},
    )
    fig.subplots_adjust(wspace=0.40, top=0.70, bottom=0.14, left=0.10, right=0.985)

    styles = {
        "MUTAN (Stg. 2)": (qk.OI["blue"], "o", "-"),
        "MFB (Stg. 2)": (qk.OI["green"], "s", "--"),
        "BLOCK (Stg. 2)": (qk.OI["gold"], "^", "-."),
        "MCB (Stg. 2)": (qk.OI["purple"], "D", ":"),
    }
    for ser, (col, mk, ls) in styles.items():
        pts = [(p / 1e3, a) for s, p, a in SWEEP_ROWS if s == ser]
        ax0.plot([x for x, _ in pts], [y for _, y in pts], color=col, marker=mk, linestyle=ls, label=ser, zorder=3)

    ax0.scatter([339.137], [0.810196], color=qk.OI["orange"], marker="*", s=130, zorder=5, label="Stg. 2 ABS-E/O (10s)")

    # Overlay Stage 3 SigLIP-B/16 MUTAN frontier + ABS-E/O (5s)
    sig_map = {r["model"]: (int(r["trainable_params"]) / 1e3, float(r["clash_confirm_auroc_mean"])) for r in s3_rows if r["backbone"] == "siglip_b16"}
    ax0.plot(
        [sig_map["MUTAN_r1"][0], sig_map["MUTAN_r5"][0]],
        [sig_map["MUTAN_r1"][1], sig_map["MUTAN_r5"][1]],
        color=qk.OI["black"], marker="P", linestyle="-", linewidth=1.6, label="Stg. 3 SigLIP MUTAN", zorder=4,
    )
    ax0.scatter([sig_map["ABS_EO"][0]], [sig_map["ABS_EO"][1]], color=qk.OI["orange"], marker="X", s=80, zorder=5, label="Stg. 3 SigLIP ABS-E/O")

    ax0.set_xlim(270, 725)
    ax0.set_ylim(0.804, 0.844)
    ax0.set_xlabel("Trainable Parameters (thousands)")
    ax0.set_ylabel("CLASH Confirmation AUROC")
    ax0.set_title("(a) Parameter\u2013AUROC Pareto Landscape")
    qk.style_axes(ax0, grid="both")
    qk.place_panel_top_legend(ax0, ncol=2, fontsize=8.5, pad=6.0, columnspacing=0.65)

    qk.add_clean_lateral_callout(
        ax0,
        xy=(sig_map["MUTAN_r1"][0], sig_map["MUTAN_r1"][1]),
        xytext=(485.0, 0.832),
        text=r"MUTAN-r1 dominates" + "\n" + r"ABS-E/O ($296\mathrm{k}$ / $394\mathrm{k}$)",
        color=qk.OI["black"],
        side="right",
        shrinkB=5.5,
        fontsize=8.6,
        bold=True,
    )

    # Panel (b): CUDA batch-256 head median latency (d0=512 vs d0=768)
    lat_models = ["MUTAN_r1", "MUTAN_r5", "MFB_f2", "BLOCK_r1", "SIGNED_EO", "ABS_EO", "RAW_BIDIR", "ORBIT_AVG"]
    lat_labels = ["MUTAN-r1", "MUTAN-r5", "MFB-f2", "BLOCK-r1", "SIGNED-E/O", "ABS-E/O", "RAW-BIDIR", "ORBIT-AVG"]
    lat_map = {(int(r["d0"]), r["model"]): float(r["b256_median_ms"]) for r in lat_rows}

    yb = np.arange(len(lat_models))
    h = 0.36
    v512 = [lat_map[(512, m)] for m in lat_models]
    v768 = [lat_map[(768, m)] for m in lat_models]

    ax1.barh(yb - h / 2, v512, height=h, color=qk.OI["blue"], label=r"ViT-B/32 ($d_0=512$)")
    ax1.barh(yb + h / 2, v768, height=h, color=qk.OI["orange"], label=r"SigLIP ($d_0=768$)")
    ax1.set_yticks(yb)
    ax1.set_yticklabels(lat_labels)
    ax1.invert_yaxis()
    ax1.set_xlim(0.0, 2.05)
    ax1.set_xlabel("CUDA Batch-256 Median Latency (ms)")
    ax1.set_title("(b) RTX A2000 Head Latency Profile")
    qk.style_axes(ax1, grid="")
    ax1.grid(True, axis="x", linestyle=":", linewidth=0.65, alpha=0.45)
    qk.place_panel_top_legend(ax1, ncol=2, fontsize=8.5, pad=6.0, columnspacing=0.70)

    qk.add_clean_lateral_callout(
        ax1,
        xy=(lat_map[(768, "ABS_EO")], 5.18),
        xytext=(1.40, 2.30),
        text="2-call heads\n" + r"$1.8$" + "\u2013" + r"$2.4\times$ slower",
        color=qk.OI["orange"],
        side="right",
        ha="center",
        shrinkB=5.5,
        fontsize=8.8,
        bold=True,
    )

    qk.export_figure(
        fig,
        OUT_DIR,
        "fig5",
        overleaf_pdf=OVERLEAF_PDF,
        source_csvs=[csv_p, s3_sum_p, s3_lat_p],
        preset="ieee_journal",
        dpi=600,
        notes="Parameter-AUROC Pareto landscape (Stage 2 + Stage 3) and RTX A2000 CUDA batch-256 head latency.",
    )


if __name__ == "__main__":
    main()
