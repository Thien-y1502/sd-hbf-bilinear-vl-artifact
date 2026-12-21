from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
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
OVERLEAF_PDF = PAPER_DIR / "overleaf_package" / "fig5.pdf"

SWEEP_ROWS = [
    ("MUTAN (ViT-B/32)", 296129, 0.811935),
    ("MUTAN (ViT-B/32)", 369857, 0.814401),
    ("MUTAN (ViT-B/32)", 443585, 0.816489),
    ("MUTAN (ViT-B/32)", 591041, 0.818001),
    ("MFB (ViT-B/32)", 295937, 0.808814),
    ("MFB (ViT-B/32)", 369665, 0.811592),
    ("MFB (ViT-B/32)", 443393, 0.813006),
    ("MFB (ViT-B/32)", 590849, 0.814281),
    ("BLOCK (ViT-B/32)", 305345, 0.808911),
    ("BLOCK (ViT-B/32)", 388289, 0.813184),
    ("BLOCK (ViT-B/32)", 471233, 0.811893),
    ("BLOCK (ViT-B/32)", 554177, 0.812659),
    ("MCB (ViT-B/32)", 295937, 0.806406),
    ("MCB (ViT-B/32)", 328705, 0.810006),
    ("MCB (ViT-B/32)", 394241, 0.811377),
    ("MCB (ViT-B/32)", 459777, 0.813086),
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
    preset = qk.apply_style("ieee_journal", base_font=9.8, title_font=10.2, tick_font=9.0, legend_font=8.6)

    s3_runs_p = RES_DIR / "stage3_runs.csv"
    s3_sum_p = RES_DIR / "stage3_summary.csv"
    s3_lat_p = RES_DIR / "stage3_cuda_latency_b256.csv"

    df_runs = _require_df(s3_runs_p, ["backbone", "model", "seed", "trainable_params", "clash_confirm_auroc"])
    df_runs = df_runs[df_runs["seed"] > 0].copy()
    df_sum = _require_df(s3_sum_p, ["backbone", "model", "trainable_params", "clash_confirm_auroc_mean"])
    df_lat = _require_df(
        s3_lat_p,
        ["d0", "model", "trainable_params", "approx_flops_b1", "b256_median_ms", "b256_p95_ms", "b256_throughput_samples_s"],
    )

    csv_p = OUT_DIR / "plot_data.csv"
    out_rows = []
    for s, p, a in SWEEP_ROWS:
        out_rows.append({"panel": "a", "series": s, "params": p, "value": a, "p95": ""})
    out_rows.append({"panel": "a", "series": "ABS-E/O (Stg. 2, 10s)", "params": 339137, "value": 0.810196, "p95": ""})
    for _, r in df_sum.iterrows():
        if r["model"] in {"MUTAN_r1", "MUTAN_r5", "MFB_f2", "BLOCK_r1", "ABS_EO", "RAW_BIDIR"}:
            out_rows.append({"panel": "a", "series": f"Stg. 3 {r['backbone']} {r['model']}", "params": int(r["trainable_params"]), "value": float(r["clash_confirm_auroc_mean"]), "p95": ""})
    for _, r in df_lat.iterrows():
        out_rows.append({
            "panel": "b",
            "series": f"d0={int(r['d0'])} {r['model']}",
            "params": int(r["trainable_params"]),
            "value": float(r["b256_median_ms"]),
            "p95": float(r["b256_p95_ms"]),
        })
    with csv_p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["panel", "series", "params", "value", "p95"])
        w.writeheader()
        w.writerows(out_rows)

    fig, (ax0, ax1) = plt.subplots(
        1, 2,
        figsize=(preset["width_2col"], 4.05),
        gridspec_kw={"width_ratios": [1.14, 1.0]},
    )
    fig.subplots_adjust(wspace=0.40, top=0.71, bottom=0.14, left=0.10, right=0.958)

    styles = {
        "MUTAN (ViT-B/32)": (qk.OI["blue"], "o", "-"),
        "MFB (ViT-B/32)": (qk.OI["green"], "s", "--"),
        "BLOCK (ViT-B/32)": (qk.OI["gold"], "^", "-."),
        "MCB (ViT-B/32)": (qk.OI["purple"], "D", ":"),
    }
    for ser, (col, mk, ls) in styles.items():
        pts = [(p / 1e3, a) for s, p, a in SWEEP_ROWS if s == ser]
        ax0.plot([x for x, _ in pts], [y for _, y in pts], color=col, marker=mk, linestyle=ls, label=ser, zorder=3)

    ax0.scatter([339.137], [0.810196], color=qk.OI["orange"], marker="*", s=130, zorder=5, label="ABS-E/O (ViT-B/32, 10s)")

    # Overlay raw 5-seed points for SigLIP-B/16 MUTAN & ABS-E/O
    for mkey, col, mk in [("MUTAN_r1", qk.OI["black"], "P"), ("MUTAN_r5", qk.OI["black"], "P"), ("ABS_EO", qk.OI["orange"], "X")]:
        sub_s = df_runs[(df_runs["backbone"] == "siglip_b16") & (df_runs["model"] == mkey)]
        if len(sub_s) != 5:
            raise ValueError(f"Expected 5 seeds for siglip_b16 {mkey}")
        ax0.scatter(sub_s["trainable_params"].to_numpy() / 1e3, sub_s["clash_confirm_auroc"].to_numpy(),
                    color=col, marker=mk, s=16, alpha=0.42, edgecolors="none", zorder=2)

    sig_rows = df_sum[df_sum["backbone"] == "siglip_b16"].set_index("model")
    m1_p = float(sig_rows.loc["MUTAN_r1", "trainable_params"]) / 1e3
    m1_a = float(sig_rows.loc["MUTAN_r1", "clash_confirm_auroc_mean"])
    m5_p = float(sig_rows.loc["MUTAN_r5", "trainable_params"]) / 1e3
    m5_a = float(sig_rows.loc["MUTAN_r5", "clash_confirm_auroc_mean"])
    ae_p = float(sig_rows.loc["ABS_EO", "trainable_params"]) / 1e3
    ae_a = float(sig_rows.loc["ABS_EO", "clash_confirm_auroc_mean"])

    ax0.plot([m1_p, m5_p], [m1_a, m5_a], color=qk.OI["black"], marker="P", linestyle="-", linewidth=1.6, label="MUTAN (SigLIP-B/16)", zorder=4)
    ax0.scatter([ae_p], [ae_a], color=qk.OI["orange"], marker="X", s=80, zorder=5, label="ABS-E/O (SigLIP-B/16)")

    ax0.set_xlim(270, 725)
    ax0.set_ylim(0.804, 0.846)
    ax0.set_xlabel("Trainable Parameters (thousands)")
    ax0.set_ylabel("CLASH Confirmation AUROC")
    ax0.set_title("(a) Parameter\u2013AUROC Pareto Landscape")
    qk.style_axes(ax0, grid="both")
    qk.place_panel_top_legend(ax0, ncol=2, fontsize=8.3, pad=6.0, columnspacing=0.65)

    qk.add_clean_lateral_callout(
        ax0,
        xy=(m1_p, m1_a),
        xytext=(485.0, 0.831),
        text=r"MUTAN-r1 dominates" + "\n" + r"ABS-E/O ($296\mathrm{k}$ / $394\mathrm{k}$)",
        color=qk.OI["black"],
        side="right",
        shrinkB=3.0,
        fontsize=8.4,
        bold=True,
        arrowprops=dict(arrowstyle="-|>", color=qk.OI["black"], lw=1.15, shrinkA=2.0, shrinkB=3.0, mutation_scale=9.0, connectionstyle="arc3,rad=0"),
    )

    # Panel (b): CUDA batch-256 Median-to-P95 Latency Range & Tail Profile (d0=512 vs d0=768)
    lat_models = ["MUTAN_r1", "MUTAN_r5", "MFB_f2", "BLOCK_r1", "SIGNED_EO", "ABS_EO", "RAW_BIDIR", "ORBIT_AVG"]
    lat_labels = ["MUTAN-r1", "MUTAN-r5", "MFB-f2", "BLOCK-r1", "SIGNED-E/O", "ABS-E/O", "RAW-BIDIR", "ORBIT-AVG"]
    lat_map = {
        (int(r["d0"]), str(r["model"])): (float(r["b256_median_ms"]), float(r["b256_p95_ms"]), float(r["b256_throughput_samples_s"]))
        for _, r in df_lat.iterrows()
    }

    yb = np.arange(len(lat_models))
    off = 0.17
    for idx, m in enumerate(lat_models):
        med5, p95_5, _ = lat_map[(512, m)]
        med7, p95_7, _ = lat_map[(768, m)]
        ax1.plot([med5, p95_5], [idx - off, idx - off], color=qk.OI["blue"], linewidth=2.3, zorder=2)
        ax1.scatter([med5], [idx - off], color=qk.OI["blue"], marker="o", s=34, zorder=4,
                    label=r"ViT ($d_0=512$) Med." if idx == 0 else None)
        ax1.scatter([p95_5], [idx - off], facecolor="white", edgecolor=qk.OI["blue"], marker="D", s=26, linewidths=1.3, zorder=4,
                    label=r"ViT ($d_0=512$) P95" if idx == 0 else None)

        ax1.plot([med7, p95_7], [idx + off, idx + off], color=qk.OI["orange"], linewidth=2.3, zorder=2)
        ax1.scatter([med7], [idx + off], color=qk.OI["orange"], marker="s", s=34, zorder=4,
                    label=r"SigLIP ($d_0=768$) Med." if idx == 0 else None)
        ax1.scatter([p95_7], [idx + off], facecolor="white", edgecolor=qk.OI["orange"], marker="^", s=28, linewidths=1.3, zorder=4,
                    label=r"SigLIP ($d_0=768$) P95" if idx == 0 else None)

    for idx in range(len(lat_models) - 1):
        ax1.axhline(idx + 0.5, color="#E2E8F0", linewidth=0.6, zorder=0)

    ax1.set_yticks(yb)
    ax1.set_yticklabels(lat_labels)
    ax1.invert_yaxis()
    ax1.set_xlim(0.25, 4.95)
    ax1.set_xlabel("CUDA Batch-256 Median-to-P95 Latency (ms)")
    ax1.set_title("(b) RTX A2000 Latency & Tail")
    qk.style_axes(ax1, grid="")
    ax1.grid(True, axis="x", linestyle=":", linewidth=0.65, alpha=0.45)
    qk.place_panel_top_legend(ax1, ncol=2, fontsize=7.6, pad=6.0, columnspacing=0.45, handletextpad=0.3)

    qk.add_clean_lateral_callout(
        ax1,
        xy=(lat_map[(768, "ABS_EO")][1], 5.0 + off),
        xytext=(3.45, 2.15),
        text="2-call heads:\n" + r"$1.8$–$2.4\times$ med.," + "\n" + r"$2.2$–$4.6\,$ms P95",
        color=qk.OI["orange"],
        side="right",
        ha="center",
        shrinkB=3.0,
        fontsize=8.2,
        bold=True,
        arrowprops=dict(arrowstyle="-|>", color=qk.OI["orange"], lw=1.15, shrinkA=2.0, shrinkB=3.0, mutation_scale=9.0, connectionstyle="arc3,rad=0"),
    )

    mpl.rcParams["savefig.bbox"] = "standard"
    qk.export_figure(
        fig,
        OUT_DIR,
        "fig5",
        overleaf_pdf=OVERLEAF_PDF,
        source_csvs=[csv_p, s3_runs_p, s3_sum_p, s3_lat_p],
        preset="ieee_journal",
        dpi=600,
        notes="Parameter-AUROC Pareto landscape with raw 5-seed overlays and RTX A2000 CUDA batch-256 median-to-P95 latency range.",
    )


if __name__ == "__main__":
    main()
