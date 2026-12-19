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
OVERLEAF_PDF = PAPER_DIR / "overleaf_package" / "fig7.pdf"


def main() -> None:
    preset = qk.apply_style("ieee_journal", base_font=9.8, title_font=10.2, tick_font=9.0, legend_font=9.0)

    s3_sum_p = RES_DIR / "stage3_summary.csv"
    s3_prb_p = RES_DIR / "stage3_channel_probes_summary.csv"

    sum_map = {}
    with s3_sum_p.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            sum_map[(r["backbone"], r["model"])] = r

    prb_map = {}
    with s3_prb_p.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            prb_map[(r["backbone"], r["trained_model"], r["dataset"], r["probe_protocol"], r["channel"])] = r

    csv_p = OUT_DIR / "plot_data.csv"
    out_rows = []

    # Panel (a) data: Zero-shot transfer on ARO VG-Rel, ARO VG-Att, Winoground Group Score
    a_models = ["COSINE_ZS", "MUTAN_r1", "MUTAN_r5", "ABS_EO", "ORBIT_AVG", "SIGNED_EO"]
    for bb in ("vitb32", "siglip_b16"):
        for m in a_models:
            r = sum_map[(bb, m)]
            for metric_k, metric_lbl in [
                ("aro_vg_rel_pair_acc_mean", "ARO_VG_Rel_Acc"),
                ("aro_vg_att_pair_acc_mean", "ARO_VG_Att_Acc"),
                ("winoground_group_mean", "Winoground_Group"),
            ]:
                out_rows.append({"panel": "a", "backbone": bb, "item": m, "metric": metric_lbl, "value": r[metric_k]})

    # Panel (b) data: Proposition 3 signed vs absolute odd channel confirmation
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
        figsize=(preset["width_2col"], 4.45),
        gridspec_kw={"width_ratios": [1.05, 1.15]},
    )
    fig.subplots_adjust(wspace=0.42, top=0.73, bottom=0.14, left=0.09, right=0.985)

    # Panel (a): Zero-shot transfer on ARO VG-Rel, ARO VG-Att, Winoground Group
    x_bench = np.arange(3)
    bench_keys = ["aro_vg_rel_pair_acc_mean", "aro_vg_att_pair_acc_mean", "winoground_group_mean"]
    plot_models = [
        ("COSINE_ZS", "Zero-shot cosine", qk.OI["slate"], "P"),
        ("ABS_EO", "ABS-E/O", qk.OI["orange"], "D"),
        ("ORBIT_AVG", "ORBIT-AVG", qk.OI["green"], "s"),
        ("MUTAN_r5", "MUTAN-r5", qk.OI["blue"], "o"),
    ]
    dx_map = {"COSINE_ZS": -0.24, "ABS_EO": -0.08, "ORBIT_AVG": 0.08, "MUTAN_r5": 0.24}

    for mk, lbl, col, shp in plot_models:
        dx = dx_map[mk]
        # ViT-B/32 (open marker) and SigLIP-B/16 (filled marker)
        yv = [float(sum_map[("vitb32", mk)][bk]) for bk in bench_keys]
        ys = [float(sum_map[("siglip_b16", mk)][bk]) for bk in bench_keys]
        ax0.scatter(x_bench + dx - 0.025, yv, facecolors="white", edgecolors=col, marker=shp, s=46, linewidths=1.4, zorder=3)
        ax0.scatter(x_bench + dx + 0.025, ys, facecolors=col, edgecolors=col, marker=shp, s=46, label=lbl, zorder=4)

    ax0.axhline(0.50, color=qk.OI["grey"], linestyle=":", linewidth=1.0)
    ax0.scatter([], [], facecolors="white", edgecolors=qk.OI["slate"], marker="o", s=44, linewidths=1.4, label="Hollow: ViT-B/32")
    ax0.scatter([], [], facecolors=qk.OI["slate"], edgecolors=qk.OI["slate"], marker="o", s=44, label="Filled: SigLIP-B/16")
    ax0.set_xticks(x_bench)
    ax0.set_xticklabels(["ARO VG-Rel\n(Pair Acc.)", "ARO VG-Att\n(Pair Acc.)", "Winoground\n(Group)"])
    ax0.set_xlim(-0.48, 2.48)
    ax0.set_ylim(0.0, 0.84)
    ax0.set_ylabel("Zero-Shot Transfer Score")
    ax0.set_title("(a) ARO Gains vs. Winoground Transfer")
    qk.style_axes(ax0, grid="")
    ax0.grid(True, axis="y", linestyle=":", linewidth=0.65, alpha=0.45)
    qk.place_panel_top_legend(ax0, ncol=3, fontsize=8.5, pad=6.0, columnspacing=0.50, handletextpad=0.25)

    qk.add_clean_lateral_callout(
        ax0,
        xy=(0.945, 0.6199),
        xytext=(0.22, 0.755),
        text=r"SigLIP VG-Att:" + "\n" + r"$0.620$ vs. $0.556$",
        color=qk.OI["orange"],
        side="right",
        ha="center",
        shrinkB=5.5,
        fontsize=8.6,
        bold=True,
    )
    qk.add_clean_lateral_callout(
        ax0,
        xy=(1.92, 0.040),
        xytext=(1.88, 0.255),
        text="Winoground drop\n(" + r"$0.03$" + "\u2013" + r"$0.04 < 0.10$)",
        color=qk.OI["slate"],
        side="right",
        ha="center",
        shrinkB=5.5,
        fontsize=8.6,
        bold=True,
    )

    # Panel (b): Proposition 3 confirmation (Signed h_- vs |h_-|)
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

    ax1.plot([abs_vals, signed_vals], [yb, yb], color=qk.OI["grey"], linewidth=1.6, zorder=1)
    ax1.scatter(abs_vals, yb, color=qk.OI["orange"], marker="s", s=44, label=r"Absolute $|h_-|$", zorder=3)
    ax1.scatter(signed_vals, yb, color=qk.OI["blue"], marker="o", s=46, label=r"Signed $h_-$", zorder=4)

    for idx, (va, vs) in enumerate(zip(abs_vals, signed_vals)):
        ax1.text(vs + 0.006, idx, f"+{vs - va:.3f}", va="center", ha="left", fontsize=9.0, color=qk.OI["blue"], fontweight="bold")

    ax1.set_yticks(yb)
    ax1.set_yticklabels(b_labels)
    ax1.invert_yaxis()
    ax1.set_xlim(0.59, 0.915)
    ax1.set_xlabel("AUROC (CLASH) / Pair Acc. (ARO VG-Att)")
    ax1.set_title(r"(b) Proposition 3: Signed $h_-$ vs. $|h_-|$")
    qk.style_axes(ax1, grid="")
    ax1.grid(True, axis="x", linestyle=":", linewidth=0.65, alpha=0.45)
    qk.place_panel_top_legend(ax1, ncol=2, fontsize=8.5, pad=6.0, columnspacing=0.80)

    import matplotlib as mpl
    mpl.rcParams["savefig.bbox"] = "standard"
    qk.export_figure(
        fig,
        OUT_DIR,
        "fig7",
        overleaf_pdf=OVERLEAF_PDF,
        source_csvs=[csv_p, s3_sum_p, s3_prb_p],
        preset="ieee_journal",
        dpi=600,
        notes="Stage 3 zero-shot ARO/Winoground transfer (filled=SigLIP, open=ViT-B/32) and Proposition 3 signed vs absolute odd-channel confirmation.",
    )


if __name__ == "__main__":
    main()
