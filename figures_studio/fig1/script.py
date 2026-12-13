"""Generate Top-Journal Graphic-Rich Figure 1 for 13_J19_Bilinear_VL (IEEE legible scale).

Panel (a): Visual scene glyph (bench + tree) + token chips for aligned vs contradictory captions + fixed encoders.
Panel (b): Neural projections, shared Hirota bilinear cross-node (x), Z2 even/odd split, 4 branches, and MLP + probability histogram.
Zero silent fallbacks.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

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


def draw_bench_scene(ax, x0, y0, w=0.88, h=0.68, zorder=5):
    """Vector visual context glyph: wooden bench beside green tree."""
    rbox(ax, x0, y0, w, h, fc="#F0F9FF", ec=OI["blue"], lw=0.95, r=0.05, zorder=zorder)
    ax.plot([x0 + 0.05, x0 + w - 0.05], [y0 + 0.13, y0 + 0.13], color="#64748B", lw=0.9, zorder=zorder + 0.1)
    tx = x0 + w * 0.74
    ax.add_patch(Rectangle((tx - 0.03, y0 + 0.13), 0.06, 0.22, fc="#92400E", ec="none", zorder=zorder + 0.15))
    ax.add_patch(Circle((tx, y0 + 0.42), 0.145, fc=OI["green"], ec="#065F46", lw=0.8, zorder=zorder + 0.2))
    bx = x0 + 0.10
    ax.add_patch(Rectangle((bx, y0 + 0.23), 0.36, 0.05, fc="#B45309", ec="#78350F", lw=0.6, zorder=zorder + 0.2))
    ax.add_patch(Rectangle((bx + 0.02, y0 + 0.30), 0.32, 0.06, fc="#D97706", ec="#78350F", lw=0.6, zorder=zorder + 0.2))
    ax.plot([bx + 0.05, bx + 0.05], [y0 + 0.13, y0 + 0.23], color="#78350F", lw=1.1, zorder=zorder + 0.2)
    ax.plot([bx + 0.31, bx + 0.31], [y0 + 0.13, y0 + 0.23], color="#78350F", lw=1.1, zorder=zorder + 0.2)


def draw_histogram(ax, x0, y0, w=0.82, h=0.58, vals=(0.18, 0.80, 0.24, 0.64), zorder=5):
    ax.plot([x0, x0 + w], [y0, y0], color=OI["slate"], lw=0.85, zorder=zorder)
    ax.plot([x0, x0], [y0, y0 + h], color=OI["slate"], lw=0.85, zorder=zorder)
    bw = (w * 0.74) / len(vals)
    gap = (w * 0.26) / (len(vals) + 1)
    for i, v in enumerate(vals):
        bx = x0 + gap * (i + 1) + bw * i
        c = OI["orange"] if i == 1 else OI["blue"]
        ax.add_patch(Rectangle((bx, y0), bw, v * h * 0.90, fc=c, ec="white", lw=0.4, zorder=zorder + 0.2))


def main() -> None:
    apply_style(preset="ieee_journal", base_font=10.5, title_font=11.0, tick_font=10.0, legend_font=10.0)

    # IEEE full-width-matched canvas: 8.15 x 5.78 in -> ~592 pt wide -> 0.86x at 509 pt target -> PrMed ~ 8.5 pt
    W, H = 8.15, 5.78
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 8.35)
    ax.set_ylim(0.0, 5.88)
    ax.axis("off")

    # =========================================================================
    # PANEL (a) TOP: MINIMAL ATTRIBUTE-SWAP PAIR & FIXED-ENCODER BOUNDARY
    # =========================================================================
    rbox(ax, 0.08, 3.81, 8.19, 2.00, fc="#F8FAFC", ec=OI["slate"], lw=1.15, ls="--", r=0.10, zorder=1)
    rbox(ax, 0.20, 5.46, 5.55, 0.27, fc=OI["slate"], ec="none", r=0.06, zorder=3)
    ax.text(2.975, 5.595, "(a) Minimal Attribute-Swap Contradiction Pair & Fixed-Encoder Boundary",
            ha="center", va="center", fontsize=10.6, color="white", fontweight="bold", zorder=4)

    # a1: Visual Context I with vector bench+tree glyph
    rbox(ax, 0.20, 3.93, 2.18, 1.44, fc="white", ec=OI["blue"], lw=1.1, r=0.08, zorder=3)
    ax.text(1.29, 5.21, r"Visual Context $I$ (COCO)", ha="center", va="center", fontsize=10.4, fontweight="bold", color=OI["blue"], zorder=5)
    draw_bench_scene(ax, 0.29, 4.25, w=0.88, h=0.76, zorder=5)
    ax.text(1.78, 4.87, "Obj: bench", ha="center", va="center", fontsize=9.8, color=OI["slate"], zorder=5)
    ax.text(1.78, 4.63, "Attr: wooden", ha="center", va="center", fontsize=9.8, color=OI["green"], fontweight="bold", zorder=5)
    ax.text(1.78, 4.39, "Rel: by tree", ha="center", va="center", fontsize=9.8, color=OI["slate"], zorder=5)
    ax.text(1.29, 4.07, "One attribute flipped in caption", ha="center", va="center", fontsize=9.6, color=OI["grey"], zorder=5)

    # a2_top & a2_bot: Token-chip captions T_0 and T_1
    rbox(ax, 2.66, 4.70, 3.04, 0.67, fc="white", ec=OI["green"], lw=1.1, r=0.08, zorder=3)
    ax.text(4.18, 5.21, r"Aligned Caption $T_0$ ($y=0$)", ha="center", va="center", fontsize=10.2, fontweight="bold", color=OI["green"], zorder=5)
    ax.text(2.95, 4.91, "\u201cA", ha="right", va="center", fontsize=9.8, color=OI["slate"], zorder=5)
    rbox(ax, 3.00, 4.78, 0.62, 0.26, fc=OI["green_bg"], ec=OI["green"], lw=0.85, r=0.04, zorder=4)
    ax.text(3.31, 4.91, "wooden", ha="center", va="center", fontsize=9.8, color=OI["green"], fontweight="bold", zorder=5)
    ax.text(3.67, 4.91, "bench sits by a green tree.\u201d", ha="left", va="center", fontsize=9.8, color=OI["slate"], zorder=5)

    rbox(ax, 2.66, 3.93, 3.04, 0.67, fc="white", ec=OI["orange"], lw=1.1, r=0.08, zorder=3)
    ax.text(4.18, 4.44, r"Minimal Contradiction $T_1$ ($y=1$)", ha="center", va="center", fontsize=10.2, fontweight="bold", color=OI["orange"], zorder=5)
    ax.text(2.95, 4.14, "\u201cA", ha="right", va="center", fontsize=9.8, color=OI["slate"], zorder=5)
    rbox(ax, 3.00, 4.01, 0.52, 0.26, fc=OI["orange_bg"], ec=OI["orange"], lw=0.85, r=0.04, zorder=4)
    ax.text(3.26, 4.14, "metal", ha="center", va="center", fontsize=9.8, color=OI["orange"], fontweight="bold", zorder=5)
    ax.text(3.57, 4.14, "bench sits by a green tree.\u201d", ha="left", va="center", fontsize=9.8, color=OI["slate"], zorder=5)

    # a3: Fixed-Weight Encoders
    rbox(ax, 5.98, 3.93, 2.17, 1.44, fc="white", ec=OI["slate"], lw=1.1, r=0.08, zorder=3)
    ax.text(7.065, 5.21, "Fixed-Weight Encoders", ha="center", va="center", fontsize=10.3, fontweight="bold", color=OI["slate"], zorder=5)
    ax.text(7.065, 4.88, r"$E_v(I)\to\mathbf{e}_v,\; E_t(T)\to\mathbf{e}_t$", ha="center", va="center", fontsize=10.0, color=OI["blue"], fontweight="bold", zorder=5)
    ax.text(7.065, 4.57, r"ViT-B/32 ($512$) | SigLIP ($768$)", ha="center", va="center", fontsize=9.7, color=OI["slate"], zorder=5)
    rbox(ax, 6.04, 4.05, 2.05, 0.34, fc=OI["slate_bg"], ec=OI["slate"], lw=0.8, r=0.05, zorder=4)
    ax.text(7.065, 4.22, "Modality-specific; no swap", ha="center", va="center", fontsize=9.8, color=OI["orange"], fontweight="bold", zorder=5)

    ortho_arrow(ax, [(2.38, 4.65), (2.52, 4.65), (2.52, 5.03), (2.66, 5.03)], color=OI["green"], lw=1.3)
    ortho_arrow(ax, [(2.52, 4.65), (2.52, 4.26), (2.66, 4.26)], color=OI["orange"], lw=1.3)
    ortho_arrow(ax, [(5.70, 5.03), (5.84, 5.03), (5.84, 4.65), (5.98, 4.65)], color=OI["green"], lw=1.3)
    ortho_arrow(ax, [(5.70, 4.26), (5.84, 4.26), (5.84, 4.65)], color=OI["orange"], lw=1.3, arrow=False)

    # =========================================================================
    # PANEL (b) BOTTOM: NEURAL PROJECTIONS, BILINEAR NODE, Z2 SPLIT & HEADS
    # =========================================================================
    rbox(ax, 0.08, 0.08, 8.19, 3.24, fc="#F8FAFC", ec=OI["slate"], lw=1.15, ls="--", r=0.10, zorder=1)
    rbox(ax, 1.48, 2.97, 5.45, 0.27, fc=OI["slate"], ec="none", r=0.06, zorder=3)
    ax.text(4.205, 3.105, r"(b) Shared Hirota Bilinear Operator, $\mathbb{Z}_2$ Exchange Split & Heads",
            ha="center", va="center", fontsize=10.6, color="white", fontweight="bold", zorder=4)

    # Col 1: Common Latent Space (x=0.20..1.44, w=1.24)
    rbox(ax, 0.20, 2.02, 1.24, 0.84, fc="white", ec=OI["blue"], lw=1.1, r=0.08, zorder=3)
    ax.add_patch(Circle((0.43, 2.44), 0.145, fc=OI["blue_bg"], ec=OI["blue"], lw=1.05, zorder=5))
    ax.text(0.43, 2.44, r"$\mathbf{v}$", ha="center", va="center", fontsize=10.4, color=OI["blue"], fontweight="bold", zorder=6)
    ax.text(0.99, 2.60, r"$\mathcal{N}(P_v\mathbf{e}_v)$", ha="center", va="center", fontsize=10.0, color=OI["blue"], fontweight="bold", zorder=5)
    ax.text(0.99, 2.26, r"$\in \mathbb{R}^{192}$", ha="center", va="center", fontsize=9.8, color=OI["slate"], zorder=5)

    rbox(ax, 0.20, 0.68, 1.24, 0.84, fc="white", ec=OI["blue"], lw=1.1, r=0.08, zorder=3)
    ax.add_patch(Circle((0.43, 1.10), 0.145, fc=OI["blue_bg"], ec=OI["blue"], lw=1.05, zorder=5))
    ax.text(0.43, 1.10, r"$\mathbf{t}$", ha="center", va="center", fontsize=10.4, color=OI["blue"], fontweight="bold", zorder=6)
    ax.text(0.99, 1.26, r"$\mathcal{N}(P_t\mathbf{e}_t)$", ha="center", va="center", fontsize=10.0, color=OI["blue"], fontweight="bold", zorder=5)
    ax.text(0.99, 0.92, r"$\in \mathbb{R}^{192}$", ha="center", va="center", fontsize=9.8, color=OI["slate"], zorder=5)

    arr_ex = FancyArrowPatch((0.50, 2.02), (0.50, 1.52),
                             arrowstyle="<|-|>,head_length=4.5,head_width=2.6",
                             color=OI["purple"], lw=1.15, ls="--", mutation_scale=1.0, zorder=6)
    ax.add_patch(arr_ex)
    ax.text(0.60, 1.77, r"$\tau(\mathbf{v},\mathbf{t})=(\mathbf{t},\mathbf{v})$",
            ha="left", va="center", fontsize=9.6, color=OI["purple"], fontweight="bold", zorder=6)

    # Col 2: Shared Hirota Operator (x=1.68..3.24, w=1.56)
    rbox(ax, 1.68, 2.02, 1.56, 0.84, fc="white", ec=OI["purple"], lw=1.1, r=0.08, zorder=3)
    ax.add_patch(Circle((1.91, 2.44), 0.145, fc=OI["purple_bg"], ec=OI["purple"], lw=1.1, zorder=5))
    ax.text(1.91, 2.44, r"$\otimes$", ha="center", va="center", fontsize=12.0, color=OI["purple"], fontweight="bold", zorder=6)
    ax.text(2.65, 2.60, r"$\mathbf{B}_{vt}=\mathcal{B}_\alpha(\mathbf{v},\mathbf{t})$", ha="center", va="center", fontsize=9.9, color=OI["purple"], fontweight="bold", zorder=5)
    ax.text(2.65, 2.26, r"Forward ($\mathbb{R}^{192}$)", ha="center", va="center", fontsize=9.7, color=OI["slate"], zorder=5)

    rbox(ax, 1.68, 0.68, 1.56, 0.84, fc="white", ec=OI["purple"], lw=1.1, r=0.08, zorder=3)
    ax.add_patch(Circle((1.91, 1.10), 0.145, fc=OI["purple_bg"], ec=OI["purple"], lw=1.1, zorder=5))
    ax.text(1.91, 1.10, r"$\otimes$", ha="center", va="center", fontsize=12.0, color=OI["purple"], fontweight="bold", zorder=6)
    ax.text(2.65, 1.26, r"$\mathbf{B}_{tv}=\mathcal{B}_\alpha(\mathbf{t},\mathbf{v})$", ha="center", va="center", fontsize=9.9, color=OI["purple"], fontweight="bold", zorder=5)
    ax.text(2.65, 0.92, r"Swapped ($\mathbb{R}^{192}$)", ha="center", va="center", fontsize=9.7, color=OI["slate"], zorder=5)
    ax.text(2.46, 1.77, "Shared (92,352 params)", ha="center", va="center", fontsize=9.6, color=OI["purple"], fontweight="bold", zorder=5)

    # Col 1 -> Col 2 orthogonal bus
    ortho_arrow(ax, [(1.44, 2.44), (1.68, 2.44)], color=OI["purple"], lw=1.25)
    ortho_arrow(ax, [(1.44, 1.10), (1.68, 1.10)], color=OI["purple"], lw=1.25)
    ax.plot([1.56, 1.56], [1.10, 2.44], color=OI["blue"], lw=1.2, zorder=5)

    # Col 3: Z2 Exchange Split (x=3.48..5.08, w=1.60)
    rbox(ax, 3.48, 2.02, 1.60, 0.84, fc="white", ec=OI["green"], lw=1.1, r=0.08, zorder=3)
    ax.text(4.28, 2.60, r"Even: $\mathbf{h}_+ = \frac{1}{2}(\mathbf{B}_{vt}{+}\mathbf{B}_{tv})$", ha="center", va="center", fontsize=9.8, color=OI["green"], fontweight="bold", zorder=5)
    ax.text(4.28, 2.26, r"$\mathbb{Z}_2$-inv. (symm. $A_k$)", ha="center", va="center", fontsize=9.7, color=OI["slate"], zorder=5)

    rbox(ax, 3.48, 0.68, 1.60, 0.84, fc="white", ec=OI["orange"], lw=1.1, r=0.08, zorder=3)
    ax.text(4.28, 1.26, r"Odd: $\mathbf{h}_- = \frac{1}{2}(\mathbf{B}_{vt}{-}\mathbf{B}_{tv})$", ha="center", va="center", fontsize=9.8, color=OI["orange"], fontweight="bold", zorder=5)
    ax.text(4.28, 0.92, r"Sign-flip (skew $A_k$)", ha="center", va="center", fontsize=9.7, color=OI["slate"], zorder=5)
    ax.text(4.28, 1.77, "Invertible (Prop. 1: 0 loss)", ha="center", va="center", fontsize=9.8, color=OI["green"], fontweight="bold", zorder=5)

    # Col 2 -> Col 3 orthogonal sum/diff spine
    ax.plot([3.24, 3.36], [2.44, 2.44], color=OI["purple"], lw=1.2, zorder=5)
    ax.plot([3.24, 3.36], [1.10, 1.10], color=OI["purple"], lw=1.2, zorder=5)
    ax.plot([3.36, 3.36], [1.10, 2.44], color=OI["purple"], lw=1.2, zorder=5)
    ortho_arrow(ax, [(3.36, 2.44), (3.48, 2.44)], color=OI["green"], lw=1.25)
    ortho_arrow(ax, [(3.36, 1.10), (3.48, 1.10)], color=OI["orange"], lw=1.25)

    # Col 4: Four Matched Readout Branches (x=5.32..6.86, w=1.54)
    branches = [
        (2.38, OI["blue"], "RAW / SIGNED-E/O", r"Equivariant ($\mathbb{R}^{384}$)"),
        (1.81, OI["gold"], "ABS-E/O", r"$[\psi(\mathbf{h}_+);\psi(|\mathbf{h}_-|)]$"),
        (1.24, OI["green"], "ORBIT-AVG", r"$(g_+ + g_-)/2\;(\mathbb{Z}_2)$"),
        (0.67, OI["slate"], "PLUS / ODD-ONLY", "Single-branch abl."),
    ]
    for by_b, ecol, btit, bsub in branches:
        rbox(ax, 5.32, by_b, 1.54, 0.49, fc="white", ec=ecol, lw=1.05, r=0.06, zorder=3)
        ax.text(6.09, by_b + 0.35, btit, ha="center", va="center", fontsize=9.7, fontweight="bold", color=ecol, zorder=5)
        ax.text(6.09, by_b + 0.155, bsub, ha="center", va="center", fontsize=9.6, color=OI["slate"], zorder=5)

    # Col 3 -> Col 4 fan-out bus
    ax.plot([5.08, 5.20], [2.44, 2.44], color=OI["green"], lw=1.2, zorder=5)
    ax.plot([5.08, 5.20], [1.10, 1.10], color=OI["orange"], lw=1.2, zorder=5)
    ax.plot([5.20, 5.20], [0.915, 2.625], color=OI["slate"], lw=1.2, zorder=5)
    for by_b, ecol, _, _ in branches:
        ortho_arrow(ax, [(5.20, by_b + 0.245), (5.32, by_b + 0.245)], color=ecol, lw=1.2)

    # Col 5: Binary Head + Probability Histogram Glyph (x=7.08..8.15, w=1.07)
    rbox(ax, 7.08, 0.67, 1.07, 2.20, fc="white", ec=OI["slate"], lw=1.15, r=0.08, zorder=3)
    ax.text(7.615, 2.69, "Binary Head", ha="center", va="center", fontsize=10.2, fontweight="bold", color=OI["slate"], zorder=5)
    ax.text(7.615, 2.38, "128-GELU\nMLP", ha="center", va="center", fontsize=9.7, color=OI["slate"], zorder=5)
    draw_histogram(ax, 7.20, 1.38, w=0.83, h=0.62, vals=(0.16, 0.80, 0.24, 0.64), zorder=5)
    ax.text(7.615, 1.12, r"$\hat{p}(y=1)$", ha="center", va="center", fontsize=10.1, color=OI["orange"], fontweight="bold", zorder=5)
    ax.text(7.615, 0.85, "AUROC eval", ha="center", va="center", fontsize=9.6, color=OI["grey"], zorder=5)

    # Col 4 -> Col 5 collector bus
    ax.plot([6.97, 6.97], [0.915, 2.625], color=OI["slate"], lw=1.2, zorder=5)
    for by_b, _, _, _ in branches:
        ax.plot([6.86, 6.97], [by_b + 0.245, by_b + 0.245], color=OI["slate"], lw=1.2, zorder=5)
    ortho_arrow(ax, [(6.97, 1.77), (7.08, 1.77)], color=OI["slate"], lw=1.35)

    # Protocol Footer Strip
    rbox(ax, 0.20, 0.16, 7.95, 0.38, fc="#F1F5F9", ec=OI["slate"], lw=0.9, r=0.05, zorder=3)
    ax.text(
        4.175,
        0.35,
        r"Evaluation Boundary: $(P_v, P_t, \mathcal{B}_{0.25}, \mathrm{Head})$ fit on COCO-ID-disjoint train, selected on val, fixed before confirm & transfer.",
        ha="center",
        va="center",
        fontsize=9.8,
        color=OI["slate"],
        fontweight="bold",
        zorder=5,
    )

    # Cross-panel link cleanly routed left of Panel (b) header pill into Col 1 top, with generous bridge badge!
    ortho_arrow(ax, [(7.065, 3.93), (7.065, 3.565), (0.82, 3.565), (0.82, 2.86)], color=OI["blue"], lw=1.35)
    rbox(ax, 2.50, 3.395, 3.30, 0.34, fc="white", ec=OI["blue"], lw=0.90, r=0.06, zorder=7)
    ax.text(4.15, 3.565, r"Fixed-encoder features $(\mathbf{e}_v, \mathbf{e}_t) \in \mathbb{R}^{d_0} \times \mathbb{R}^{d_0}$",
            ha="center", va="center", fontsize=10.0, color=OI["blue"], fontweight="bold", zorder=8)

    out_dir = Path(__file__).resolve().parent
    export_figure(
        fig,
        out_dir=out_dir,
        stem="fig1",
        overleaf_pdf=PAPER_DIR / "overleaf_package" / "fig1.pdf",
        preset="ieee_journal",
        dpi=300,
        notes="Legible IEEE-width Graphic-Rich upgrade of 13_J19 fig1 (PrMed >= 8.4 pt).",
    )


if __name__ == "__main__":
    main()
