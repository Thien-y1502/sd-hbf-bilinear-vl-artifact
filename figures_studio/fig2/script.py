"""Generate Top-Journal Graphic-Rich Figure 2 for 13_J19_Bilinear_VL (IEEE legible scale).

Panel (a): Z2 projectors Pi_+, Pi_- with 2x2 symmetric/skew matrix heatmap glyphs & exact inverse.
Panel (b): Plotted 2D quotient sign collapse (Props. 3 & 4) merging 2^k sign patterns into (|a|,|b|).
Panel (c): Dataset cylinder + proportional COCO-ID-disjoint split bar + excluded legacy shield + external transfer badges.
Zero silent fallbacks.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle

PAPER_DIR = Path(__file__).resolve().parents[2]
STUDIO_DIR = PAPER_DIR.parent / "_SHARED_Q1_STUDIO_V2"
sys.path.insert(0, str(STUDIO_DIR))

from q1_figure_kit import OI, apply_style, export_figure


def rbox(ax, x, y, w, h, fc="white", ec=OI["slate"], lw=1.1, r=0.07, ls="-", zorder=2):
    p = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(p)
    return p


def ortho_arrow(ax, pts, color=OI["slate"], lw=1.30, ls="-", arrow=True, zorder=6):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, ls=ls, solid_capstyle="round", solid_joinstyle="round", zorder=zorder)
    if arrow:
        arr = FancyArrowPatch(
            pts[-2],
            pts[-1],
            arrowstyle="-|>,head_length=5.0,head_width=2.9",
            color=color,
            lw=lw,
            linestyle=ls,
            shrinkA=0,
            shrinkB=0,
            mutation_scale=1.0,
            zorder=zorder + 0.2,
        )
        ax.add_patch(arr)
    else:
        ax.plot(xs[-2:], ys[-2:], color=color, lw=lw, ls=ls, solid_capstyle="round", zorder=zorder)


def draw_matrix_glyph(ax, x0, y0, s=0.30, symmetric=True, ec=OI["green"], zorder=5):
    """2x2 symmetric or skew-symmetric matrix heatmap glyph."""
    half = s / 2.0
    if symmetric:
        cols = [[OI["green"], OI["green_bg"]], [OI["green_bg"], OI["green"]]]
    else:
        cols = [["#F1F5F9", OI["orange"]], [OI["blue_bg"], "#F1F5F9"]]
    for r in range(2):
        for c in range(2):
            ax.add_patch(Rectangle((x0 + c * half, y0 + (1 - r) * half), half, half, fc=cols[r][c], ec=ec, lw=0.75, zorder=zorder))


def draw_db_cylinder(ax, cx, cy, w=0.40, h=0.50, fc=OI["blue_bg"], ec=OI["blue"], zorder=5):
    eh = h * 0.24
    ax.add_patch(Rectangle((cx - w / 2, cy - h / 2 + eh / 2), w, h - eh, fc=fc, ec="none", zorder=zorder))
    ax.add_patch(Ellipse((cx, cy - h / 2 + eh / 2), w, eh, fc=fc, ec=ec, lw=1.0, zorder=zorder + 0.1))
    ax.plot([cx - w / 2, cx - w / 2], [cy - h / 2 + eh / 2, cy + h / 2 - eh / 2], color=ec, lw=1.0, zorder=zorder + 0.2)
    ax.plot([cx + w / 2, cx + w / 2], [cy - h / 2 + eh / 2, cy + h / 2 - eh / 2], color=ec, lw=1.0, zorder=zorder + 0.2)
    ax.add_patch(Ellipse((cx, cy + h / 2 - eh / 2), w, eh, fc="#D6E9FA", ec=ec, lw=1.0, zorder=zorder + 0.3))


def main() -> None:
    apply_style(preset="ieee_journal", base_font=10.5, title_font=11.0, tick_font=10.0, legend_font=10.0)

    # IEEE full-width-matched canvas: 8.10 x 5.35 in -> ~588 pt wide -> 0.865x at 509 pt target -> PrMed ~ 8.5 pt
    W, H = 8.10, 5.35
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 8.35)
    ax.set_ylim(0.0, 5.45)
    ax.axis("off")

    # =========================================================================
    # PANEL (a) TOP LEFT: Z2 PROJECTORS & MATRIX DECOMPOSITION
    # =========================================================================
    rbox(ax, 0.08, 2.34, 4.02, 3.03, fc="#F8FAFC", ec=OI["slate"], lw=1.15, ls="--", r=0.10, zorder=1)
    rbox(ax, 0.18, 5.02, 2.75, 0.27, fc=OI["slate"], ec="none", r=0.06, zorder=3)
    ax.text(1.555, 5.155, r"(a) $\mathbb{Z}_2$ Projectors (Proposition 1)",
            ha="center", va="center", fontsize=10.5, color="white", fontweight="bold", zorder=4)

    # Input card
    rbox(ax, 0.18, 3.44, 1.04, 1.18, fc="white", ec=OI["blue"], lw=1.1, r=0.08, zorder=3)
    ax.text(0.70, 4.24, r"$\mathbf{x}=[\mathbf{B}_{vt};\mathbf{B}_{tv}]$", ha="center", va="center", fontsize=9.8, fontweight="bold", color=OI["blue"], zorder=5)
    ax.text(0.70, 3.80, r"Ordered" + "\n" + r"($\mathbb{R}^{2u}$)", ha="center", va="center", fontsize=9.7, color=OI["slate"], zorder=5)

    # Pi_+ and Pi_- with 2x2 symmetric/skew matrix heatmap glyphs
    rbox(ax, 1.44, 4.14, 1.32, 0.78, fc="white", ec=OI["green"], lw=1.1, r=0.07, zorder=3)
    draw_matrix_glyph(ax, 1.52, 4.38, s=0.28, symmetric=True, ec=OI["green"], zorder=5)
    ax.text(2.26, 4.68, r"$\Pi_+\mathbf{x}\to\mathbf{h}_+$", ha="center", va="center", fontsize=9.9, fontweight="bold", color=OI["green"], zorder=5)
    ax.text(2.26, 4.34, r"$S\mathbf{h}_+=\mathbf{h}_+$", ha="center", va="center", fontsize=9.6, color=OI["slate"], zorder=5)

    rbox(ax, 1.44, 3.18, 1.32, 0.78, fc="white", ec=OI["orange"], lw=1.1, r=0.07, zorder=3)
    draw_matrix_glyph(ax, 1.52, 3.42, s=0.28, symmetric=False, ec=OI["orange"], zorder=5)
    ax.text(2.26, 3.72, r"$\Pi_-\mathbf{x}\to\mathbf{h}_-$", ha="center", va="center", fontsize=9.9, fontweight="bold", color=OI["orange"], zorder=5)
    ax.text(2.26, 3.38, r"$S\mathbf{h}_-=-\mathbf{h}_-$", ha="center", va="center", fontsize=9.6, color=OI["slate"], zorder=5)

    # Exact Inverse
    rbox(ax, 2.98, 3.32, 1.02, 1.42, fc="white", ec=OI["purple"], lw=1.1, r=0.08, zorder=3)
    ax.text(3.49, 4.52, "Exact Inverse", ha="center", va="center", fontsize=10.1, fontweight="bold", color=OI["purple"], zorder=5)
    ax.text(3.49, 4.18, r"$\mathbf{B}_{vt}=\mathbf{h}_+{+}\mathbf{h}_-$", ha="center", va="center", fontsize=9.7, color=OI["slate"], zorder=5)
    ax.text(3.49, 3.84, r"$\mathbf{B}_{tv}=\mathbf{h}_+{-}\mathbf{h}_-$", ha="center", va="center", fontsize=9.7, color=OI["slate"], zorder=5)
    ax.text(3.49, 3.52, r"Symm./skew $A_k$", ha="center", va="center", fontsize=9.5, color=OI["grey"], zorder=5)

    ortho_arrow(ax, [(1.22, 4.03), (1.33, 4.03), (1.33, 4.53), (1.44, 4.53)], color=OI["green"], lw=1.25)
    ortho_arrow(ax, [(1.33, 4.03), (1.33, 3.57), (1.44, 3.57)], color=OI["orange"], lw=1.25)
    ortho_arrow(ax, [(2.76, 4.53), (2.87, 4.53), (2.87, 4.03), (2.98, 4.03)], color=OI["purple"], lw=1.25)
    ortho_arrow(ax, [(2.76, 3.57), (2.87, 3.57), (2.87, 4.03)], color=OI["orange"], lw=1.25, arrow=False)

    # Footer inside Panel (a)
    rbox(ax, 0.18, 2.46, 3.82, 0.58, fc="white", ec=OI["slate"], lw=0.9, r=0.06, zorder=3)
    ax.text(2.09, 2.75, r"Invertible Reparameterization: Zero information loss" + "\n" + r"between $(\mathbf{B}_{vt},\mathbf{B}_{tv})$ and $(\mathbf{h}_+,\mathbf{h}_-)$ before $|\cdot|$ or $\psi$.",
            ha="center", va="center", fontsize=9.6, color=OI["slate"], fontweight="bold", zorder=5)

    # =========================================================================
    # PANEL (b) TOP RIGHT: 2D QUOTIENT SIGN COLLAPSE (PROPS. 3 & 4)
    # =========================================================================
    rbox(ax, 4.25, 2.34, 4.02, 3.03, fc="#F8FAFC", ec=OI["slate"], lw=1.15, ls="--", r=0.10, zorder=1)
    rbox(ax, 4.35, 5.02, 3.05, 0.27, fc=OI["slate"], ec="none", r=0.06, zorder=3)
    ax.text(5.875, 5.155, "(b) Quotient Sign Collapse (Props. 3 & 4)",
            ha="center", va="center", fontsize=10.5, color="white", fontweight="bold", zorder=4)

    # Plotted 2D coordinate plane
    cx_p, cy_p = 6.22, 4.02
    ax.plot([cx_p - 1.62, cx_p + 1.66], [cy_p, cy_p], color=OI["slate"], lw=0.9, zorder=3)
    ax.plot([cx_p, cx_p], [cy_p - 0.78, cy_p + 0.84], color=OI["slate"], lw=0.9, zorder=3)
    ax.text(cx_p + 1.70, cy_p, r"$h_{-,1}$", ha="left", va="center", fontsize=10.1, color=OI["slate"], zorder=5)
    ax.text(cx_p + 0.08, cy_p + 0.85, r"$h_{-,2}$", ha="left", va="center", fontsize=10.1, color=OI["slate"], zorder=5)

    dx_o, dy_o = 0.92, 0.52
    p11 = (cx_p + dx_o, cy_p + dy_o)
    p00 = (cx_p - dx_o, cy_p - dy_o)
    p01 = (cx_p - dx_o, cy_p + dy_o)
    p10 = (cx_p + dx_o, cy_p - dy_o)

    ax.plot([p01[0], p11[0], p10[0], p00[0], p01[0]], [p01[1], p11[1], p10[1], p00[1], p01[1]],
            color="#94A3B8", lw=0.85, ls="--", zorder=3.5)
    ortho_arrow(ax, [p01, (p11[0] - 0.14, p11[1])], color=OI["orange"], lw=1.2, ls="--", zorder=5)
    ortho_arrow(ax, [p10, (p11[0], p11[1] - 0.13)], color=OI["orange"], lw=1.2, ls="--", zorder=5)

    ax.scatter([p11[0], p00[0]], [p11[1], p00[1]], s=38, color=OI["blue"], zorder=6)
    ax.scatter([p01[0], p10[0]], [p01[1], p10[1]], s=36, marker="s", color=OI["orange"], zorder=6)
    ax.scatter([p11[0]], [p11[1]], s=115, marker="D", facecolors="none", edgecolors=OI["green"], linewidths=1.7, zorder=6.5)

    ax.text(p11[0] + 0.12, p11[1] + 0.14, r"$(a,b)\mapsto(|a|,|b|)$", ha="center", va="bottom", fontsize=9.8, color=OI["green"], fontweight="bold", zorder=7)
    ax.text(p00[0], p00[1] - 0.12, r"$(-a,-b)$", ha="center", va="top", fontsize=9.8, color=OI["blue"], fontweight="bold", zorder=7)
    ax.text(p01[0], p01[1] + 0.12, r"$(-a,b)$", ha="center", va="bottom", fontsize=9.8, color=OI["orange"], fontweight="bold", zorder=7)
    ax.text(p10[0], p10[1] - 0.12, r"$(a,-b)$", ha="center", va="top", fontsize=9.8, color=OI["orange"], fontweight="bold", zorder=7)

    rbox(ax, 4.35, 2.46, 3.82, 0.58, fc="white", ec=OI["slate"], lw=0.9, r=0.06, zorder=3)
    ax.text(6.26, 2.75, r"Orbit 1 $\{(a,b),(-a,-b)\}$ & Orbit 2 $\{(-a,b),(a,-b)\}$" + "\n" + r"merge under $|\cdot|$ ($2^{k-1}$ orbits, $k\geq 2$); Orbit-Avg preserves both.",
            ha="center", va="center", fontsize=9.6, color=OI["slate"], fontweight="bold", zorder=5)

    # =========================================================================
    # PANEL (c) BOTTOM: LEAKAGE-RESISTANT & EXTERNAL EVALUATION SPLITS
    # =========================================================================
    rbox(ax, 0.08, 0.08, 8.19, 2.12, fc="#F8FAFC", ec=OI["slate"], lw=1.15, ls="--", r=0.10, zorder=1)
    rbox(ax, 0.18, 1.85, 3.85, 0.27, fc=OI["slate"], ec="none", r=0.06, zorder=3)
    ax.text(2.105, 1.985, "(c) Leakage-Resistant & External Evaluation Splits",
            ha="center", va="center", fontsize=10.5, color="white", fontweight="bold", zorder=4)

    # Left: Dataset Cylinder + Proportional Split Bar (x=0.18..4.76, w=4.58)
    rbox(ax, 0.18, 0.20, 4.58, 1.56, fc="white", ec=OI["blue"], lw=1.1, r=0.08, zorder=3)
    draw_db_cylinder(ax, 0.61, 1.15, w=0.40, h=0.50, fc=OI["blue_bg"], ec=OI["blue"], zorder=5)
    ax.text(0.61, 0.62, "CLASH\n18,097 IDs", ha="center", va="center", fontsize=9.8, fontweight="bold", color=OI["blue"], zorder=5)

    # Stacked proportional bar (70% Train / 15% Val / 15% Confirm — slight visual floor for legible labels)
    bx0, by0, bw, bh = 1.12, 0.94, 3.52, 0.58
    f_tr, f_va, f_co = 0.64, 0.18, 0.18
    rbox(ax, bx0, by0, bw * f_tr, bh, fc=OI["green_bg"], ec=OI["green"], lw=1.05, r=0.03, zorder=4)
    rbox(ax, bx0 + bw * f_tr, by0, bw * f_va, bh, fc=OI["gold_bg"], ec=OI["gold"], lw=1.05, r=0.03, zorder=4)
    rbox(ax, bx0 + bw * (f_tr + f_va), by0, bw * f_co, bh, fc=OI["purple_bg"], ec=OI["purple"], lw=1.05, r=0.03, zorder=4)
    ax.text(bx0 + bw * (f_tr / 2), by0 + bh / 2, "Train (70%): 12,667 imgs\n(25,334 rows)",
            ha="center", va="center", fontsize=9.7, color=OI["green"], fontweight="bold", zorder=5)
    ax.text(bx0 + bw * (f_tr + f_va / 2), by0 + bh / 2, "Val 15%\n2,715",
            ha="center", va="center", fontsize=9.5, color=OI["gold"], fontweight="bold", zorder=5)
    ax.text(bx0 + bw * (f_tr + f_va + f_co / 2), by0 + bh / 2, "Conf. 15%\n2,715",
            ha="center", va="center", fontsize=9.5, color=OI["purple"], fontweight="bold", zorder=5)
    ax.text(2.85, 0.48, "Strict COCO-image-ID disjoint splits (zero ID overlap)",
            ha="center", va="center", fontsize=9.7, color=OI["slate"], zorder=5)

    # Middle: Excluded Diagnostic IDs (x=4.90..6.04, w=1.14)
    rbox(ax, 4.90, 0.20, 1.14, 1.56, fc="white", ec=OI["slate"], lw=1.1, r=0.08, zorder=3)
    ax.text(5.47, 1.48, "Excluded Pool", ha="center", va="center", fontsize=10.1, fontweight="bold", color=OI["slate"], zorder=5)
    ax.text(5.47, 1.06, "1,289 IDs", ha="center", va="center", fontsize=10.6, fontweight="bold", color=OI["orange"], zorder=5)
    ax.text(5.47, 0.56, "Excluded from\nall splits", ha="center", va="center", fontsize=9.7, color=OI["grey"], zorder=5)

    # Right: External Separate Transfer Badges (x=6.18..8.15, w=1.97)
    rbox(ax, 6.18, 0.20, 1.97, 1.56, fc="white", ec=OI["orange"], lw=1.1, r=0.08, zorder=3)
    ax.text(7.165, 1.56, "External Benchmarks", ha="center", va="center", fontsize=10.2, fontweight="bold", color=OI["orange"], zorder=5)
    ext = [
        ("SugarCrepe (7,511)", 1.18, OI["blue_bg"], OI["blue"]),
        ("ARO (52,685)", 0.80, OI["green_bg"], OI["green"]),
        ("Winoground (400)", 0.42, OI["purple_bg"], OI["purple"]),
    ]
    for txt, cy_e, fc_e, ec_e in ext:
        rbox(ax, 6.28, cy_e - 0.15, 1.77, 0.30, fc=fc_e, ec=ec_e, lw=0.8, r=0.04, zorder=4)
        ax.text(7.165, cy_e, txt, ha="center", va="center", fontsize=9.6, color=ec_e, fontweight="bold", zorder=5)

    out_dir = Path(__file__).resolve().parent
    export_figure(
        fig,
        out_dir=out_dir,
        stem="fig2",
        overleaf_pdf=PAPER_DIR / "overleaf_package" / "fig2.pdf",
        preset="ieee_journal",
        dpi=300,
        notes="Legible IEEE-width Graphic-Rich upgrade of 13_J19 fig2 (PrMed >= 8.4 pt).",
    )


if __name__ == "__main__":
    main()
