from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib as mpl
from matplotlib.patches import FancyBboxPatch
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
OVERLEAF_PDF = PAPER_DIR / "overleaf_package" / "fig7.pdf"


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
    preset = qk.apply_style("ieee_journal", base_font=9.8, title_font=10.2, tick_font=9.0, legend_font=8.5)

    s3_runs_p = RES_DIR / "stage3_runs.csv"
    s3_sum_p = RES_DIR / "stage3_summary.csv"
    s3_prb_runs_p = RES_DIR / "stage3_channel_probes_runs.csv"
    s3_prb_p = RES_DIR / "stage3_channel_probes_summary.csv"

    df_runs = _require_df(
        s3_runs_p,
        ["backbone", "model", "seed", "clash_confirm_auroc", "aro_vg_rel_pair_acc", "aro_vg_att_pair_acc", "winoground_group"],
    )
    df_sum = _require_df(
        s3_sum_p,
        ["backbone", "model", "clash_confirm_auroc_mean", "aro_vg_rel_pair_acc_mean", "aro_vg_att_pair_acc_mean", "winoground_group_mean"],
    )
    df_prb_runs = _require_df(
        s3_prb_runs_p,
        ["backbone", "trained_model", "seed", "dataset", "probe_protocol", "channel", "auroc", "pair_acc"],
    )
    df_prb_sum = _require_df(
        s3_prb_p,
        ["backbone", "trained_model", "dataset", "probe_protocol", "channel", "auroc_mean", "pair_acc_mean"],
    )

    sum_map = {(str(r["backbone"]), str(r["model"])): r for _, r in df_sum.iterrows()}
    prb_map = {
        (str(r["backbone"]), str(r["trained_model"]), str(r["dataset"]), str(r["probe_protocol"]), str(r["channel"])): r
        for _, r in df_prb_sum.iterrows()
    }

    csv_p = OUT_DIR / "plot_data.csv"
    out_rows = []

    a_models = ["COSINE_ZS", "MUTAN_r1", "MUTAN_r5", "ABS_EO", "ORBIT_AVG", "SIGNED_EO"]
    for bb in ("vitb32", "siglip_b16"):
        for m in a_models:
            r = sum_map[(bb, m)]
            for metric_k, metric_lbl in [
                ("aro_vg_rel_pair_acc_mean", "ARO_VG_Rel_Acc"),
                ("aro_vg_att_pair_acc_mean", "ARO_VG_Att_Acc"),
                ("winoground_group_mean", "Winoground_Group"),
            ]:
                out_rows.append({"panel": "a", "backbone": bb, "item": m, "metric": metric_lbl, "value": float(r[metric_k])})

    b_rows = [
        ("CLASH Odd Head (AUROC)", "vitb32", float(sum_map[("vitb32", "ODD_SIGNED_ONLY")]["clash_confirm_auroc_mean"]), float(sum_map[("vitb32", "ODD_ONLY")]["clash_confirm_auroc_mean"])),
        ("CLASH Odd Head (AUROC)", "siglip_b16", float(sum_map[("siglip_b16", "ODD_SIGNED_ONLY")]["clash_confirm_auroc_mean"]), float(sum_map[("siglip_b16", "ODD_ONLY")]["clash_confirm_auroc_mean"])),
        ("SIGNED_EO CLASH Probe", "vitb32", float(prb_map[("vitb32", "SIGNED_EO", "CLASH_confirm", "clash_train_probe", "hm_signed")]["auroc_mean"]), float(prb_map[("vitb32", "SIGNED_EO", "CLASH_confirm", "clash_train_probe", "hm_abs")]["auroc_mean"])),
        ("SIGNED_EO CLASH Probe", "siglip_b16", float(prb_map[("siglip_b16", "SIGNED_EO", "CLASH_confirm", "clash_train_probe", "hm_signed")]["auroc_mean"]), float(prb_map[("siglip_b16", "SIGNED_EO", "CLASH_confirm", "clash_train_probe", "hm_abs")]["auroc_mean"])),
        ("ABS_EO CLASH Probe", "vitb32", float(prb_map[("vitb32", "ABS_EO", "CLASH_confirm", "clash_train_probe", "hm_signed")]["auroc_mean"]), float(prb_map[("vitb32", "ABS_EO", "CLASH_confirm", "clash_train_probe", "hm_abs")]["auroc_mean"])),
        ("ABS_EO CLASH Probe", "siglip_b16", float(prb_map[("siglip_b16", "ABS_EO", "CLASH_confirm", "clash_train_probe", "hm_signed")]["auroc_mean"]), float(prb_map[("siglip_b16", "ABS_EO", "CLASH_confirm", "clash_train_probe", "hm_abs")]["auroc_mean"])),
        ("ARO VG-Att CV Probe", "vitb32", float(prb_map[("vitb32", "SIGNED_EO", "ARO_VG_Attribution", "indomain_5fold_cv", "hm_signed")]["pair_acc_mean"]), float(prb_map[("vitb32", "SIGNED_EO", "ARO_VG_Attribution", "indomain_5fold_cv", "hm_abs")]["pair_acc_mean"])),
        ("ARO VG-Att CV Probe", "siglip_b16", float(prb_map[("siglip_b16", "SIGNED_EO", "ARO_VG_Attribution", "indomain_5fold_cv", "hm_signed")]["pair_acc_mean"]), float(prb_map[("siglip_b16", "SIGNED_EO", "ARO_VG_Attribution", "indomain_5fold_cv", "hm_abs")]["pair_acc_mean"])),
    ]
    for grp, bb, vs, va in b_rows:
        out_rows.append({"panel": "b", "backbone": bb, "item": grp, "metric": "signed_hm", "value": f"{vs:.6f}"})
        out_rows.append({"panel": "b", "backbone": bb, "item": grp, "metric": "abs_hm", "value": f"{va:.6f}"})

    with csv_p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["panel", "backbone", "item", "metric", "value"])
        w.writeheader()
        w.writerows(out_rows)

    fig, (ax0, ax1) = plt.subplots(
        1, 2,
        figsize=(preset["width_2col"], 4.95),
        gridspec_kw={"width_ratios": [1.02, 1.15]},
    )
    fig.subplots_adjust(wspace=0.50, top=0.74, bottom=0.145, left=0.085, right=0.980)

    # Panel (a): Zero-shot transfer + raw 5-seed overlays
    x_bench = np.arange(3)
    bench_mean_keys = ["aro_vg_rel_pair_acc_mean", "aro_vg_att_pair_acc_mean", "winoground_group_mean"]
    bench_raw_keys = ["aro_vg_rel_pair_acc", "aro_vg_att_pair_acc", "winoground_group"]
    plot_models = [
        ("COSINE_ZS", "Zero-shot cosine", qk.OI["slate"], "P"),
        ("ABS_EO", "ABS-E/O", qk.OI["orange"], "D"),
        ("ORBIT_AVG", "ORBIT-AVG", qk.OI["green"], "s"),
        ("MUTAN_r5", "MUTAN-r5", qk.OI["blue"], "o"),
    ]
    dx_map = {"COSINE_ZS": -0.24, "ABS_EO": -0.08, "ORBIT_AVG": 0.08, "MUTAN_r5": 0.24}

    for mk, lbl, col, shp in plot_models:
        dx = dx_map[mk]
        if mk != "COSINE_ZS":
            for b_i, rk in enumerate(bench_raw_keys):
                v_raw = df_runs[(df_runs["backbone"] == "vitb32") & (df_runs["model"] == mk) & (df_runs["seed"] > 0)][rk].to_numpy()
                s_raw = df_runs[(df_runs["backbone"] == "siglip_b16") & (df_runs["model"] == mk) & (df_runs["seed"] > 0)][rk].to_numpy()
                ax0.scatter(np.full(len(v_raw), b_i + dx - 0.03), v_raw, facecolors="white", edgecolors=col, marker=shp, s=13, alpha=0.45, linewidths=0.9, zorder=2)
                ax0.scatter(np.full(len(s_raw), b_i + dx + 0.03), s_raw, facecolors=col, edgecolors="none", marker=shp, s=13, alpha=0.45, zorder=2)

        yv = [float(sum_map[("vitb32", mk)][bk]) for bk in bench_mean_keys]
        ys = [float(sum_map[("siglip_b16", mk)][bk]) for bk in bench_mean_keys]
        ax0.scatter(x_bench + dx - 0.03, yv, facecolors="white", edgecolors=col, marker=shp, s=44, linewidths=1.4, zorder=4)
        ax0.scatter(x_bench + dx + 0.03, ys, facecolors=col, edgecolors=col, marker=shp, s=44, label=lbl, zorder=5)

    ax0.axhline(0.50, color=qk.OI["grey"], linestyle=":", linewidth=1.0)
    ax0.scatter([], [], facecolors="white", edgecolors=qk.OI["slate"], marker="o", s=42, linewidths=1.4, label="Hollow: ViT-B/32")
    ax0.scatter([], [], facecolors=qk.OI["slate"], edgecolors=qk.OI["slate"], marker="o", s=42, label="Filled: SigLIP-B/16")
    ax0.set_xticks(x_bench)
    ax0.set_xticklabels(["ARO VG-Rel\n(Pair Acc.)", "ARO VG-Att\n(Pair Acc.)", "Winoground\n(Group)"])
    ax0.set_xlim(-0.48, 2.48)
    ax0.set_ylim(0.0, 0.87)
    ax0.set_ylabel("Zero-Shot Transfer Score")
    ax0.set_title("(a) ARO Gains vs. Winoground Transfer")
    qk.style_axes(ax0, grid="")
    ax0.grid(True, axis="y", linestyle=":", linewidth=0.65, alpha=0.45)
    qk.place_panel_top_legend(ax0, ncol=3, fontsize=8.3, pad=6.0, columnspacing=0.45, handletextpad=0.22)

    qk.add_clean_lateral_callout(
        ax0,
        xy=(0.95, 0.625),
        xytext=(0.16, 0.785),
        text=r"SigLIP VG-Att:" + "\n" + r"$0.620$ vs. $0.556$",
        color=qk.OI["orange"],
        side="right",
        ha="center",
        shrinkB=3.0,
        fontsize=8.3,
        bold=True,
        arrowprops=dict(arrowstyle="-|>", color=qk.OI["orange"], lw=1.15, shrinkA=2.0, shrinkB=3.0, mutation_scale=9.0, connectionstyle="arc3,rad=0"),
    )
    wino_box = FancyBboxPatch(
        (1.84, 0.008),
        0.48,
        0.057,
        boxstyle="round,pad=0.0,rounding_size=0.025",
        mutation_aspect=0.30,
        facecolor=(0.945, 0.961, 0.976, 0.55),
        edgecolor=qk.OI["slate"],
        linewidth=0.95,
        linestyle="--",
        zorder=1,
    )
    ax0.add_patch(wino_box)
    qk.add_clean_lateral_callout(
        ax0,
        xy=(2.04, 0.065),
        xytext=(1.82, 0.275),
        text="Winoground drop\n(" + r"$0.03$" + "\u2013" + r"$0.04 < 0.10$)",
        color=qk.OI["slate"],
        side="right",
        ha="center",
        shrinkB=2.5,
        fontsize=8.3,
        bold=True,
        arrowprops=dict(arrowstyle="-|>", color=qk.OI["slate"], lw=1.15, shrinkA=2.0, shrinkB=2.5, mutation_scale=9.0, connectionstyle="arc3,rad=0"),
    )

    # Panel (b): Proposition 3 confirmation (Signed h_- vs |h_-|) + raw 5-seed pairs
    b_labels = [
        "CLASH Odd Head\n(ViT-B/32)",
        "CLASH Odd Head\n(SigLIP-B/16)",
        "SIGNED-E/O Probe\n(ViT-B/32)",
        "SIGNED-E/O Probe\n(SigLIP-B/16)",
        "ABS-E/O Probe\n(ViT-B/32)",
        "ABS-E/O Probe\n(SigLIP-B/16)",
        "ARO VG-Att CV\n(ViT-B/32)",
        "ARO VG-Att CV\n(SigLIP-B/16)",
    ]
    yb = np.arange(len(b_rows))
    signed_vals = [r[2] for r in b_rows]
    abs_vals = [r[3] for r in b_rows]

    jit_y = np.array([-0.14, -0.07, 0.0, 0.07, 0.14])
    raw_specs = [
        ("runs", "vitb32", "ODD_SIGNED_ONLY", "ODD_ONLY", "clash_confirm_auroc"),
        ("runs", "siglip_b16", "ODD_SIGNED_ONLY", "ODD_ONLY", "clash_confirm_auroc"),
        ("prb", "vitb32", "SIGNED_EO", "CLASH_confirm", "clash_train_probe", "auroc"),
        ("prb", "siglip_b16", "SIGNED_EO", "CLASH_confirm", "clash_train_probe", "auroc"),
        ("prb", "vitb32", "ABS_EO", "CLASH_confirm", "clash_train_probe", "auroc"),
        ("prb", "siglip_b16", "ABS_EO", "CLASH_confirm", "clash_train_probe", "auroc"),
        ("prb", "vitb32", "SIGNED_EO", "ARO_VG_Attribution", "indomain_5fold_cv", "pair_acc"),
        ("prb", "siglip_b16", "SIGNED_EO", "ARO_VG_Attribution", "indomain_5fold_cv", "pair_acc"),
    ]
    for idx, spec in enumerate(raw_specs):
        if spec[0] == "runs":
            _, bb, m_s, m_a, col_k = spec
            vs_arr = df_runs[(df_runs["backbone"] == bb) & (df_runs["model"] == m_s) & (df_runs["seed"] > 0)].sort_values("seed")[col_k].to_numpy()
            va_arr = df_runs[(df_runs["backbone"] == bb) & (df_runs["model"] == m_a) & (df_runs["seed"] > 0)].sort_values("seed")[col_k].to_numpy()
        else:
            _, bb, tm, ds, prot, col_k = spec
            vs_arr = df_prb_runs[(df_prb_runs["backbone"] == bb) & (df_prb_runs["trained_model"] == tm) & (df_prb_runs["dataset"] == ds) & (df_prb_runs["probe_protocol"] == prot) & (df_prb_runs["channel"] == "hm_signed")].sort_values("seed")[col_k].to_numpy()
            va_arr = df_prb_runs[(df_prb_runs["backbone"] == bb) & (df_prb_runs["trained_model"] == tm) & (df_prb_runs["dataset"] == ds) & (df_prb_runs["probe_protocol"] == prot) & (df_prb_runs["channel"] == "hm_abs")].sort_values("seed")[col_k].to_numpy()
        if len(vs_arr) != 5 or len(va_arr) != 5:
            raise ValueError(f"Expected 5 raw seeds for panel b row {idx}")
        ax1.scatter(va_arr, np.full(5, idx) + jit_y, color=qk.OI["orange"], marker="s", s=11, alpha=0.40, edgecolors="none", zorder=2)
        ax1.scatter(vs_arr, np.full(5, idx) + jit_y, color=qk.OI["blue"], marker="o", s=11, alpha=0.40, edgecolors="none", zorder=2)

    ax1.plot([abs_vals, signed_vals], [yb, yb], color=qk.OI["grey"], linewidth=1.6, zorder=3)
    ax1.scatter(abs_vals, yb, color=qk.OI["orange"], marker="s", s=44, label=r"Absolute $|h_-|$", zorder=4)
    ax1.scatter(signed_vals, yb, color=qk.OI["blue"], marker="o", s=46, label=r"Signed $h_-$", zorder=5)

    for idx, (va, vs) in enumerate(zip(abs_vals, signed_vals)):
        ax1.text(vs + 0.008, idx, f"+{vs - va:.3f}", va="center", ha="left", fontsize=8.8, color=qk.OI["blue"], fontweight="bold")

    ax1.set_yticks(yb)
    ax1.set_yticklabels(b_labels, fontsize=8.1, linespacing=1.12)
    ax1.invert_yaxis()
    ax1.set_xlim(0.585, 0.920)
    ax1.set_xlabel("AUROC (CLASH) / Pair Acc. (ARO VG-Att)")
    ax1.set_title(r"(b) Proposition 3: Signed $h_-$ vs. $|h_-|$")
    qk.style_axes(ax1, grid="")
    ax1.grid(True, axis="x", linestyle=":", linewidth=0.65, alpha=0.45)
    qk.place_panel_top_legend(ax1, ncol=2, fontsize=8.3, pad=6.0, columnspacing=0.80)

    mpl.rcParams["savefig.bbox"] = "standard"
    qk.export_figure(
        fig,
        OUT_DIR,
        "fig7",
        overleaf_pdf=OVERLEAF_PDF,
        source_csvs=[csv_p, s3_runs_p, s3_sum_p, s3_prb_runs_p, s3_prb_p],
        preset="ieee_journal",
        dpi=600,
        notes="Stage 3 zero-shot ARO/Winoground transfer with raw 5-seed overlays and Proposition 3 signed vs absolute odd-channel confirmation.",
    )


if __name__ == "__main__":
    main()
