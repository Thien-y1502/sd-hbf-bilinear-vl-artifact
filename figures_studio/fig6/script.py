from __future__ import annotations

import ast
import csv
import json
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
FROZEN_PKG = PAPER_DIR / "reproducibility" / "frozen_sdhbf" / "SD_HBF_LOCKED_EXPERIMENT_PACKAGE_2026-09-15"
FROZEN_DIR = FROZEN_PKG / "tables"
NB_DIR = FROZEN_PKG / "notebooks"
SC_CSV = FROZEN_DIR / "sugarcrepe_external_results.csv"
P2B_CSV = FROZEN_DIR / "phase2b_objective_alignment.csv"
ALPHA_CSV = FROZEN_DIR / "alpha_ablation_phase1_5.csv"
OVERLEAF_PDF = PAPER_DIR / "overleaf_package" / "fig6.pdf"


def _extract_notebook_dicts(nb_path: Path, required_keys: list[str]) -> list[dict]:
    if not nb_path.is_file():
        raise FileNotFoundError(f"Missing locked notebook: {nb_path}")
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    rows = []
    for cell in nb["cells"]:
        for out in cell.get("outputs", []):
            txt = "".join(out.get("text", [])) if "text" in out else ""
            for ln in txt.splitlines():
                s = ln.strip()
                if s.startswith("{") and all(k in s for k in required_keys):
                    d = ast.literal_eval(s)
                    if all(k in d for k in required_keys):
                        rows.append(d)
    if not rows:
        raise ValueError(f"No matching records with {required_keys} found in {nb_path.name}")
    return rows


def main() -> None:
    preset = qk.apply_style("ieee_journal", base_font=9.8, title_font=10.2, tick_font=9.0, legend_font=8.5)

    for p in (SC_CSV, P2B_CSV, ALPHA_CSV):
        if not p.is_file():
            raise FileNotFoundError(f"Missing required table CSV: {p}")

    with SC_CSV.open(newline="", encoding="utf-8") as f:
        sc_rows = list(csv.DictReader(f))
    with P2B_CSV.open(newline="", encoding="utf-8") as f:
        p2b_rows = {r["model"]: r for r in csv.DictReader(f)}
    with ALPHA_CSV.open(newline="", encoding="utf-8") as f:
        alpha_rows = list(csv.DictReader(f))

    # Extract exact per-seed raw observations from locked notebooks
    nb1_raw = _extract_notebook_dicts(NB_DIR / "01_Phase1_5_AdaptiveAlpha_Ranking_LOCKED.ipynb", ["variant", "seed", "val_auc", "test_auc", "alpha_final"])
    df_alpha_raw = pd.DataFrame(nb1_raw).drop_duplicates(subset=["variant", "seed"])
    nb3_raw = _extract_notebook_dicts(NB_DIR / "03_Phase2_SugarCrepe_Efficiency_LOCKED.ipynb", ["model", "seed", "pair_accuracy"])
    df_sc_bce_raw = pd.DataFrame(nb3_raw).drop_duplicates(subset=["model", "seed"])
    nb4_raw = _extract_notebook_dicts(NB_DIR / "04_Phase2B_ObjectiveAlignment_LOCKED.ipynb", ["model", "seed", "sugar_pair_accuracy"])
    df_sc_rk_raw = pd.DataFrame(nb4_raw).drop_duplicates(subset=["model", "seed"])

    csv_p = OUT_DIR / "plot_data.csv"
    out_rows = []
    for r in sc_rows:
        m = r["model"]
        ranked = p2b_rows[m]["ranked_sugar_pair_acc"] if m in p2b_rows else ""
        out_rows.append({
            "panel": "a", "name": m, "seed": "summary",
            "metric_primary": r["sugarcrepe_pair_acc_mean"], "std_primary": r["sugarcrepe_pair_acc_std"],
            "metric_secondary": ranked, "std_secondary": "",
        })
    for _, rr in df_sc_bce_raw.iterrows():
        out_rows.append({
            "panel": "a_raw", "name": rr["model"], "seed": int(rr["seed"]),
            "metric_primary": f"{float(rr['pair_accuracy']):.6f}", "std_primary": "",
            "metric_secondary": "", "std_secondary": "",
        })
    for _, rr in df_sc_rk_raw.iterrows():
        out_rows.append({
            "panel": "a_raw_ranked", "name": rr["model"], "seed": int(rr["seed"]),
            "metric_primary": "", "std_primary": "",
            "metric_secondary": f"{float(rr['sugar_pair_accuracy']):.6f}", "std_secondary": "",
        })
    for r in alpha_rows:
        out_rows.append({
            "panel": "b", "name": r["variant"], "seed": "summary",
            "metric_primary": r["val_auc_mean"], "std_primary": r["val_auc_std"],
            "metric_secondary": r["test_auc_mean"], "std_secondary": r["test_auc_std"],
        })
    for _, rr in df_alpha_raw.iterrows():
        out_rows.append({
            "panel": "b_raw", "name": rr["variant"], "seed": int(rr["seed"]),
            "metric_primary": f"{float(rr['val_auc']):.6f}", "std_primary": f"{float(rr['alpha_final']):.6f}",
            "metric_secondary": f"{float(rr['test_auc']):.6f}", "std_secondary": "",
        })
    with csv_p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["panel", "name", "seed", "metric_primary", "std_primary", "metric_secondary", "std_secondary"])
        w.writeheader()
        w.writerows(out_rows)

    fig, (ax0, ax1) = plt.subplots(
        1, 2,
        figsize=(preset["width_2col"], 4.55),
        gridspec_kw={"width_ratios": [1.15, 1.0]},
    )
    fig.subplots_adjust(wspace=0.37, top=0.72, bottom=0.185, left=0.125, right=0.962)

    # Panel (a): SugarCrepe Transfer & Ranking Control with raw 5-seed overlays
    order = ["CLIP-cosine", "MUTAN", "BLOCK", "SD-HBF", "MFB", "MCB", "Text-only control"]
    sc_map = {r["model"]: r for r in sc_rows}
    y_idx = np.arange(len(order))
    jit5 = np.array([-0.045, -0.022, 0.0, 0.022, 0.045])

    for i, m in enumerate(order):
        r = sc_map[m]
        bce_val = float(r["sugarcrepe_pair_acc_mean"])
        bce_std = float(r["sugarcrepe_pair_acc_std"]) if r["sugarcrepe_pair_acc_std"] else 0.0
        col = qk.OI["green"] if m == "CLIP-cosine" else (qk.OI["orange"] if m == "SD-HBF" else (qk.OI["grey"] if "Text" in m else qk.OI["blue"]))
        mk = "^" if m == "CLIP-cosine" else ("D" if m == "SD-HBF" else ("x" if "Text" in m else "o"))

        if bce_std > 0:
            sub_bce = df_sc_bce_raw[df_sc_bce_raw["model"] == m].sort_values("seed")
            if len(sub_bce) != 5:
                raise ValueError(f"Expected 5 SugarCrepe BCE seeds for {m}, got {len(sub_bce)}")
            y_pos_bce = i - 0.15 if m in p2b_rows else i
            ax0.scatter(sub_bce["pair_accuracy"].to_numpy(), np.full(5, y_pos_bce) + jit5,
                        color=col, marker=mk, s=14, alpha=0.45, edgecolors="none", zorder=2)
            ax0.errorbar(
                bce_val, y_pos_bce, xerr=bce_std,
                fmt=mk, color=col, ecolor=col, capsize=3.0, markersize=5.3,
                label="BCE-only (5s)" if m == "MUTAN" else ("SD-HBF BCE" if m == "SD-HBF" else None),
                zorder=4,
            )
        else:
            ax0.scatter([bce_val], [i], color=col, marker=mk, s=46,
                        label="CLIP cosine" if m == "CLIP-cosine" else ("Text-only" if "Text" in m else None),
                        zorder=4)

        if m in p2b_rows:
            sub_rk = df_sc_rk_raw[df_sc_rk_raw["model"] == m].sort_values("seed")
            if len(sub_rk) != 5:
                raise ValueError(f"Expected 5 SugarCrepe Ranked seeds for {m}, got {len(sub_rk)}")
            rk_vals = sub_rk["sugar_pair_accuracy"].to_numpy()
            rk_val = float(p2b_rows[m]["ranked_sugar_pair_acc"])
            rk_std = float(np.std(rk_vals, ddof=1))
            ax0.scatter(rk_vals, np.full(5, i + 0.16) + jit5,
                        color=qk.OI["purple"], marker="s", s=13, alpha=0.45, edgecolors="none", zorder=2)
            ax0.errorbar(
                rk_val, i + 0.16, xerr=rk_std,
                fmt="s", color=qk.OI["purple"], ecolor=qk.OI["purple"], capsize=2.8, markersize=4.8,
                label="Ranking-aux. BCE" if m == "MUTAN" else None, zorder=4,
            )
            ax0.plot([bce_val, rk_val], [i - 0.15, i + 0.16], color=qk.OI["purple"], linestyle="--", linewidth=1.0, zorder=3)

    ax0.axvline(0.50, color=qk.OI["grey"], linestyle=":", linewidth=1.0, label="Chance (0.50)")
    ax0.set_yticks(y_idx)
    ax0.set_yticklabels(["CLIP cosine", "MUTAN", "BLOCK", "SD-HBF", "MFB", "MCB", "Text-only"])
    ax0.invert_yaxis()
    ax0.set_xlim(0.47, 0.85)
    ax0.set_xlabel(r"SugarCrepe Pairwise Accuracy ($7{,}511$ pairs, 5 seeds)")
    ax0.set_title("(a) SugarCrepe Transfer & Ranking Control")
    qk.style_axes(ax0, grid="")
    ax0.grid(True, axis="x", linestyle=":", linewidth=0.65, alpha=0.45)
    qk.place_panel_top_legend(ax0, ncol=3, fontsize=8.3, pad=6.0, columnspacing=0.55)

    qk.add_clean_lateral_callout(
        ax0,
        xy=(0.6541, 3.16),
        xytext=(0.735, 2.30),
        text=r"Ranking drops all 3" + "\n" + r"($p = 0.969$)",
        color=qk.OI["purple"],
        side="right",
        shrinkB=3.0,
        fontsize=8.4,
        bold=True,
        arrowprops=dict(arrowstyle="-|>", color=qk.OI["purple"], lw=1.15, shrinkA=2.0, shrinkB=3.0, mutation_scale=9.0, connectionstyle="arc3,rad=0"),
    )

    # Panel (b): Continuous alpha-sensitivity curve (alpha in [0, 1]) + raw 3-seed points + B-only baseline
    curve_variants = ["H-only", "H+alphaB", "H+0.25B", "H+0.50B", "H+B"]
    alpha_map = {r["variant"]: r for r in alpha_rows}
    alphas = [float(alpha_map[v]["alpha_final_mean"]) for v in curve_variants]
    val_m = [float(alpha_map[v]["val_auc_mean"]) for v in curve_variants]
    val_s = [float(alpha_map[v]["val_auc_std"]) for v in curve_variants]
    tst_m = [float(alpha_map[v]["test_auc_mean"]) for v in curve_variants]
    tst_s = [float(alpha_map[v]["test_auc_std"]) for v in curve_variants]

    # Plot raw 3-seed points for every curve variant
    for v in curve_variants:
        sub_v = df_alpha_raw[df_alpha_raw["variant"] == v].sort_values("seed")
        if len(sub_v) != 3:
            raise ValueError(f"Expected 3 seeds for alpha variant {v}, got {len(sub_v)}")
        ax1.scatter(sub_v["alpha_final"].to_numpy(), sub_v["val_auc"].to_numpy(),
                    color=qk.OI["blue"], marker="o", s=16, alpha=0.45, edgecolors="none", zorder=2)
        ax1.scatter(sub_v["alpha_final"].to_numpy() + 0.014, sub_v["test_auc"].to_numpy(),
                    color=qk.OI["orange"], marker="s", s=15, alpha=0.45, edgecolors="none", zorder=2)

    ax1.errorbar(alphas, val_m, yerr=val_s, fmt="o-", color=qk.OI["blue"], ecolor=qk.OI["blue"],
                 capsize=3.0, markersize=5.2, linewidth=1.75, label="Val AUROC (3s)", zorder=4)
    ax1.errorbar([a + 0.014 for a in alphas], tst_m, yerr=tst_s, fmt="s--", color=qk.OI["orange"], ecolor=qk.OI["orange"],
                 capsize=3.0, markersize=5.0, linewidth=1.65, label="Dev Test AUROC (3s)", zorder=4)

    # B-only reference line + 3 raw seeds
    b_val = float(alpha_map["B-only"]["val_auc_mean"])
    b_tst = float(alpha_map["B-only"]["test_auc_mean"])
    ax1.axhline(b_val, color=qk.OI["grey"], linestyle=":", linewidth=1.25, label=f"B-only Val ({b_val:.3f})", zorder=1)
    ax1.axhline(b_tst, color=qk.OI["purple"], linestyle="-.", linewidth=1.15, label=f"B-only Test ({b_tst:.3f})", zorder=1)

    ax1.set_xticks([0.0, 0.25, 0.50, 1.0])
    ax1.set_xticklabels(["0.0\n(H-only)", "0.25\n(sel.)", "0.50", "1.0\n(H+B)"], fontsize=8.2)
    ax1.set_xlim(-0.08, 1.10)
    ax1.set_ylim(0.768, 0.8085)
    ax1.set_xlabel(r"Bilinear Weight $\alpha$ in $H + \alpha B$")
    ax1.set_ylabel(r"Dev. AUROC (3s + $\mathrm{mean} \pm 1\,\mathrm{SD}$)")
    ax1.set_title(r"(b) $\alpha$-Sensitivity Trajectory")
    qk.style_axes(ax1, grid="")
    ax1.grid(True, linestyle=":", linewidth=0.65, alpha=0.45)
    qk.place_panel_top_legend(ax1, ncol=2, fontsize=7.9, pad=6.0, columnspacing=0.50)

    qk.add_clean_lateral_callout(
        ax1,
        xy=(0.25, float(alpha_map["H+0.25B"]["val_auc_mean"])),
        xytext=(0.68, 0.8038),
        text=r"Peak at $\alpha = 0.25$" + "\n" + r"(Val $0.7938$; learned $0.107$)",
        color=qk.OI["blue"],
        side="left",
        ha="center",
        shrinkB=3.0,
        fontsize=7.8,
        bold=True,
        arrowprops=dict(arrowstyle="-|>", color=qk.OI["blue"], lw=1.15, shrinkA=2.0, shrinkB=3.0, mutation_scale=9.0, connectionstyle="arc3,rad=0"),
    )

    mpl.rcParams["savefig.bbox"] = "standard"
    qk.export_figure(
        fig,
        OUT_DIR,
        "fig6",
        overleaf_pdf=OVERLEAF_PDF,
        source_csvs=[csv_p, SC_CSV, P2B_CSV, ALPHA_CSV],
        preset="ieee_journal",
        dpi=600,
        notes="Stage 1 SugarCrepe external boundary with raw 5-seed overlays and continuous development alpha-sensitivity trajectory.",
    )


if __name__ == "__main__":
    main()
