"""Generate PPT-ready, large-font, uncluttered international and domestic research status maps."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D

OUT_DIR = Path(r"e:\DeskTop\毫米波三维重建复现\汇报材料")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "svg.fonttype": "none",
})

C_DARK = "#1E293B"
C_MUTED = "#475569"
C_CONT = "#1E7E5A"      # green solid: 方法延续
C_DATA = "#1D5FA7"      # blue dashed: 数据复用
C_CITE = "#64748B"      # gray dotted: 引用/对照
C_COAU = "#C06C2B"      # amber solid: 共同作者


def draw_card(ax, cx, cy, w, h, title, sub, accent="#1D5FA7"):
    """Ultra-clean 2-line PPT card with large, legible fonts."""
    x0, y0 = cx - w / 2, cy - h / 2
    box = FancyBboxPatch(
        (x0, y0), w, h,
        boxstyle="round,pad=0.01,rounding_size=0.10",
        facecolor="#FFFFFF", edgecolor="#CBD5E1", linewidth=1.1, zorder=3,
    )
    ax.add_patch(box)
    bar = FancyBboxPatch(
        (x0 + 0.03, y0 + 0.06), 0.06, h - 0.12,
        boxstyle="round,pad=0.0,rounding_size=0.02",
        facecolor=accent, edgecolor="none", zorder=4,
    )
    ax.add_patch(bar)
    tx = x0 + 0.16
    ax.text(tx, y0 + h * 0.68, title, fontsize=11.5, fontweight="bold", color=C_DARK, va="center", ha="left", zorder=5)
    ax.text(tx, y0 + h * 0.28, sub, fontsize=8.8, color="#334155", va="center", ha="left", zorder=5)


def draw_arrow(ax, pts, color, ls="-", lw=1.4, label=None, lx=None, ly=None, lha="center"):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=color, linestyle=ls, linewidth=lw, zorder=2)
    ax.annotate(
        "", xy=pts[-1], xytext=pts[-2],
        arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.32", color=color, linestyle=ls, lw=lw, shrinkA=0, shrinkB=0),
        zorder=2,
    )
    if label:
        ax.text(
            lx, ly, label, fontsize=8.5, color=color,
            fontweight="bold" if ls == "--" else "normal",
            ha=lha, va="center", zorder=6,
            bbox=dict(boxstyle="round,pad=0.10", fc="#FFFFFF", ec="none", alpha=0.90),
        )


def draw_international_ppt():
    # Exact PPT content-area proportion (11.5 x 5.2 in) -> fonts stay >= 10pt on slide!
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    ax.set_xlim(0, 11.5)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    # Timeline axis at top
    ty = 4.86
    ax.plot([1.85, 11.20], [ty, ty], color="#94A3B8", lw=1.0, zorder=1)
    for tx, lbl in [(2.65, "2020–23"), (4.45, "2024"), (6.05, "2025.02"), (7.50, "2025.06"),
                    (8.85, "2025.12"), (10.35, "2026.06–10")]:
        ax.scatter([tx], [ty], s=20, color="#475569", zorder=3)
        ax.text(tx, ty + 0.10, lbl, fontsize=9.5, fontweight="bold", color=C_DARK, ha="center", va="bottom")

    # 4 clean compact swimlanes
    lanes = [
        (3.72, 0.90, "#F3F6FA", "UT Dallas\n/ Rice", "#3B6EA5"),
        (2.44, 1.12, "#EFF7F8", "MIT\nSignal Kinetics", "#007782"),
        (1.36, 0.94, "#F6F2F8", "EPFL\nSENS Lab", "#6D3B8E"),
        (0.42, 0.80, "#FAF6EE", "MSU / OSU", "#8C5E1A"),
    ]
    for yb, lh, bg, lbl, acc in lanes:
        ax.add_patch(FancyBboxPatch((0.15, yb), 11.20, lh, boxstyle="round,pad=0.0,rounding_size=0.10",
                                    facecolor=bg, edgecolor="none", zorder=0))
        ax.text(0.32, yb + lh * 0.50, lbl, fontsize=10.5, fontweight="bold", color=acc, ha="left", va="center")

    # Cards (h = 0.72, crisp 2-line text!)
    H = 0.70
    # Lane 1: Pioneers
    draw_card(ax, 2.95, 4.17, 2.25, H, "MIMO-SAR '20 (开源)", "UT Dallas · 纸箱 3D 散射", "#3B6EA5")
    draw_card(ax, 5.55, 4.17, 2.15, H, "CoIR '23 / '25", "Rice · 5.5× 稀疏隐式", "#3B6EA5")

    # Lane 2: MIT
    draw_card(ax, 2.75, 2.94, 1.88, H, "Around Corner", "MobiCom '24 · 共作", C_COAU)
    draw_card(ax, 4.78, 2.94, 1.62, H, "MITO '25", "数据 + 仿真器", "#007782")
    draw_card(ax, 6.60, 2.94, 1.66, H, "mmNorm '25", "法向表面(开源)", "#007782")
    draw_card(ax, 8.60, 2.94, 1.72, H, "Wave-Former", "CVPR '26 · 补全", "#007782")
    draw_card(ax, 10.45, 2.94, 1.50, H, "WiP '26", "UW · 多法向", "#007782")

    # Lane 3: EPFL
    draw_card(ax, 7.65, 1.83, 1.72, H, "GeRaF 1.0", "NeurIPS '25 · 表面", "#6D3B8E")
    draw_card(ax, 9.75, 1.83, 1.78, H, "GeRaF 2.0", "CVPR '26 · 盒内", "#6D3B8E")

    # Lane 4: MSU/OSU
    draw_card(ax, 10.25, 0.82, 1.92, 0.64, "SPIRIT '26", "稀疏孔径表面逆渲染", "#8C5E1A")

    # Edges (clean, zero crowding!)
    draw_arrow(ax, [(4.08, 4.17), (4.47, 4.17)], C_CITE, ":", 1.2)
    draw_arrow(ax, [(2.95, 3.82), (2.95, 3.62), (6.40, 3.62), (6.40, 3.29)], C_CITE, ":", 1.2,
               label="直接引用 UT Dallas 平台", lx=4.68, ly=3.64)
    # Co-author bridge
    draw_arrow(ax, [(2.75, 2.59), (2.75, 1.83), (6.79, 1.83)], C_COAU, "-", 1.5,
               label="跨校共同作者桥梁", lx=4.70, ly=1.96)
    # MIT internal
    draw_arrow(ax, [(6.68, 3.29), (6.68, 3.47), (10.45, 3.47), (10.45, 3.29)], C_CONT, "-", 1.5,
               label="多法向延续", lx=8.55, ly=3.49)
    draw_arrow(ax, [(7.43, 2.94), (7.74, 2.94)], C_CITE, ":", 1.2)
    # MITO data reuse
    draw_arrow(ax, [(4.98, 2.59), (4.98, 2.38), (8.45, 2.38), (8.45, 2.59)], C_DATA, "--", 1.4,
               label="复用 MITO 实测", lx=6.65, ly=2.39)
    draw_arrow(ax, [(4.55, 2.59), (4.55, 0.82), (9.29, 0.82)], C_DATA, "--", 1.4,
               label="复用 MITO 做留出测试", lx=6.85, ly=0.94)
    # EPFL & cross
    draw_arrow(ax, [(8.51, 1.83), (8.86, 1.83)], C_CONT, "-", 1.5)
    draw_arrow(ax, [(6.75, 2.59), (6.75, 2.25), (9.55, 2.25), (9.55, 2.18)], C_CITE, ":", 1.2)
    draw_arrow(ax, [(10.64, 1.83), (10.95, 1.83), (10.95, 2.59)], C_CITE, ":", 1.2,
               label="回引", lx=10.95, ly=2.26)
    draw_arrow(ax, [(7.65, 1.48), (7.65, 1.25), (10.05, 1.25), (10.05, 1.14)], C_CITE, ":", 1.2,
               label="引用", lx=8.85, ly=1.27)

    # Bottom legend
    handles = [
        Line2D([0], [0], color=C_CONT, lw=1.8, ls="-", label="方法延续"),
        Line2D([0], [0], color=C_COAU, lw=1.8, ls="-", label="跨校共同作者"),
        Line2D([0], [0], color=C_DATA, lw=1.8, ls="--", label="实测数据复用"),
        Line2D([0], [0], color=C_CITE, lw=1.6, ls=":", label="引用 / 对照"),
    ]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.01, -0.01), ncol=4, frameon=False, fontsize=9.8)

    plt.subplots_adjust(left=0.005, right=0.995, top=0.98, bottom=0.03)
    fig.savefig(OUT_DIR / "国外毫米波三维成像研究现状与演化脉络.png", dpi=300)
    fig.savefig(OUT_DIR / "国外毫米波三维成像研究现状与演化脉络.svg")
    plt.close(fig)


def draw_domestic_ppt():
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    ax.set_xlim(0, 11.5)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    # Timeline axis
    ty = 4.86
    ax.plot([1.85, 11.20], [ty, ty], color="#94A3B8", lw=1.0, zorder=1)
    for tx, lbl in [(2.75, "2019"), (4.55, "2021"), (6.50, "2022"), (8.45, "2025"), (10.25, "2026")]:
        ax.scatter([tx], [ty], s=20, color="#475569", zorder=3)
        ax.text(tx, ty + 0.10, lbl, fontsize=9.5, fontweight="bold", color=C_DARK, ha="center", va="bottom")

    # 3 clean compact swimlanes (big readable cards!)
    lanes = [
        (2.88, 1.72, "#EFF6FC", "电子科大\n3DRIED 生态", "#1D5FA7"),
        (1.68, 1.06, "#EFF8F7", "近场 SAR /\n穿遮挡超分", "#007782"),
        (0.42, 1.12, "#F6F2F8", "分层介质 /\nRDA 测深", "#6D3B8E"),
    ]
    for yb, lh, bg, lbl, acc in lanes:
        ax.add_patch(FancyBboxPatch((0.15, yb), 11.20, lh, boxstyle="round,pad=0.0,rounding_size=0.10",
                                    facecolor=bg, edgecolor="none", zorder=0))
        ax.text(0.32, yb + lh * 0.50, lbl, fontsize=10.5, fontweight="bold", color=acc, ha="left", va="center")

    H = 0.68
    # Lane 1: 3DRIED ecosystem
    draw_card(ax, 3.85, 3.74, 1.95, 0.76, "电子科大 · 3DRIED", "2021 · 3D散射(开源)", "#1D5FA7")
    draw_card(ax, 6.65, 4.18, 2.00, 0.66, "电子科大 · RMIST", "TGRS '22 · 被MIT引用", "#1D5FA7")
    draw_card(ax, 6.65, 3.30, 2.00, 0.66, "国防科大 · 方向图", "Sensors '22 · 1843自采", "#1D5FA7")
    draw_card(ax, 10.10, 4.18, 2.10, 0.66, "山东师大 · 稀疏", "RS '26 · 3D 散射", "#1D5FA7")
    draw_card(ax, 10.10, 3.30, 2.10, 0.66, "南京邮电 · 双目标", "2026 · 距离差 125mm", "#1D5FA7")

    draw_arrow(ax, [(4.83, 3.92), (5.20, 3.92), (5.20, 4.18), (5.65, 4.18)], C_CONT, "-", 1.4, label="延续", lx=5.20, ly=4.38)
    draw_arrow(ax, [(4.83, 3.55), (5.20, 3.55), (5.20, 3.30), (5.65, 3.30)], C_DATA, "--", 1.4, label="复用", lx=5.20, ly=3.06)
    draw_arrow(ax, [(4.83, 3.74), (8.30, 3.74), (8.30, 4.18), (9.05, 4.18)], C_DATA, "--", 1.4, label="数据复用", lx=8.32, ly=4.34)
    draw_arrow(ax, [(8.30, 3.74), (8.30, 3.30), (9.05, 3.30)], C_DATA, "--", 1.4)

    # Lane 2: RMA / Cardboard / Fabric super-res
    draw_card(ax, 2.85, 2.21, 1.98, H, "吉大/中科院 RMA", "TMTT '19 · 被MIT引用", "#007782")
    draw_card(ax, 5.10, 2.21, 1.95, H, "北工大 · 纸箱剪刀", "2021 · 2D轮廓+识别", "#007782")
    draw_card(ax, 7.35, 2.21, 1.95, H, "江苏大学 · 鬼影", "2022 · 1843 扫描间隔", "#007782")
    draw_card(ax, 10.10, 2.21, 2.10, H, "西电+电科 · 超分", "Sensors '26 · 织物2D", "#007782")
    draw_arrow(ax, [(8.68, 2.21), (9.05, 2.21)], C_COAU, "-", 1.4, label="续'25", lx=8.68, ly=2.48)

    # Lane 3: Layered media & OUC -> IMU (side by side cleanly!)
    draw_card(ax, 3.15, 0.98, 2.00, 0.72, "国防科大 · 空腔", "JSTARS '22 · 介质3D", "#6D3B8E")
    draw_card(ax, 6.00, 0.98, 2.05, 0.72, "哈工程+国防科大", "TGRS '26* · 多层介质", "#6D3B8E")
    draw_arrow(ax, [(4.15, 0.98), (4.97, 0.98)], C_COAU, "-", 1.5, label="共作+引用", lx=4.56, ly=1.22)

    draw_card(ax, 8.20, 0.98, 1.68, 0.72, "中海大 · RDA", "2025 · 3D散射", "#8C5E1A")
    draw_card(ax, 10.30, 0.98, 1.75, 0.72, "内蒙大 · 缺陷", "2026 · 切面测径", "#8C5E1A")
    draw_arrow(ax, [(9.04, 0.98), (9.42, 0.98)], C_CITE, ":", 1.4, label="引用", lx=9.23, ly=1.22)

    # Bottom legend
    handles = [
        Line2D([0], [0], color=C_CONT, lw=1.8, ls="-", label="同团队延续"),
        Line2D([0], [0], color=C_COAU, lw=1.8, ls="-", label="共同作者+引用"),
        Line2D([0], [0], color=C_DATA, lw=1.8, ls="--", label="3DRIED 数据复用"),
        Line2D([0], [0], color=C_CITE, lw=1.6, ls=":", label="直接引用"),
    ]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.01, -0.01), ncol=4, frameon=False, fontsize=9.8)
    ax.text(11.30, 0.14, "* 2026 TGRS DOI 待核实", fontsize=8.5, color=C_MUTED, ha="right", va="center")

    plt.subplots_adjust(left=0.005, right=0.995, top=0.98, bottom=0.03)
    fig.savefig(OUT_DIR / "国内毫米波三维成像研究现状与团队关系.png", dpi=300)
    fig.savefig(OUT_DIR / "国内毫米波三维成像研究现状与团队关系.svg")
    plt.close(fig)


if __name__ == "__main__":
    draw_international_ppt()
    draw_domestic_ppt()
    print("Generated PPT-ready large-font maps!")
