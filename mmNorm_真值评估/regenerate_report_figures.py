"""Regenerate synced mmNorm baseline figures and assemble the reporting materials bundle."""
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(r"e:\DeskTop\毫米波三维重建复现")
BASELINES = ROOT / "results/baselines"
REPORT_DIR = ROOT / "汇报材料"


def read_ply_xyz(path: Path) -> np.ndarray:
    """Read ASCII PLY vertex coordinates (x, y, z) in meters."""
    with path.open("r", encoding="ascii") as f:
        n_verts = 0
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"Missing end_header in {path}")
            if line.startswith("element vertex "):
                n_verts = int(line.split()[2])
            if line.strip() == "end_header":
                break
        data = np.loadtxt(f, max_rows=n_verts, dtype=float)
    if data.ndim == 1:
        data = data[None, :]
    return data[:, :3]


def setup_rc():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8.5,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
    })


def regenerate_spoon_comparison():
    setup_rc()
    truth = read_ply_xyz(ROOT / "mmNorm_真值评估/spoon_optical_ycb_reference.ply") * 1000.0
    mmnorm = read_ply_xyz(ROOT / "results/nlos/reproduced.ply") * 1000.0
    sar = read_ply_xyz(BASELINES / "spoon/threshold_050.ply") * 1000.0

    clouds = [truth, mmnorm, sar]
    labels = ("Optical/YCB reference (concave-up)", "mmNorm (F15 = 95.7%)", "SAR threshold 50% (F15 = 46.4%)")
    colors = ("#5a6672", "#007782", "#a95b36")
    bounds = np.concatenate(clouds)
    low = bounds.min(axis=0) - 5.0
    high = bounds.max(axis=0) + 5.0

    fig, grid = plt.subplots(
        2, 3, figsize=(8.2, 4.3), sharex=True, sharey="row",
        height_ratios=(max(high[1] - low[1], 30.0), max(high[2] - low[2], 30.0)),
    )
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.13, top=0.83, wspace=0.16, hspace=0.28)
    fig.suptitle("Spoon under occlusion (corrected concave-up YCB reference)", x=0.09, y=0.96, ha="left", fontsize=11, fontweight="bold")
    for col, (pts, lbl, color) in enumerate(zip(clouds, labels, colors)):
        for row, vidx in enumerate((1, 2)):
            ax = grid[row, col]
            ax.scatter(pts[:, 0], pts[:, vidx], s=0.6, alpha=0.5, color=color, linewidths=0, rasterized=True)
            ax.set(xlim=(low[0], high[0]), ylim=(low[vidx], high[vidx]))
            ax.set_aspect("equal", adjustable="box")
            ax.grid(axis="both", color="#e1e5e9", linewidth=0.45)
            ax.set_axisbelow(True)
            if row == 0:
                ax.set_title(lbl, loc="left", pad=5, fontweight="bold", fontsize=8.5)
            if row == 1:
                ax.set_xlabel("x (mm)")
            if col == 0:
                ax.set_ylabel("y (mm)" if row == 0 else "z (mm)")

    out = BASELINES / "spoon"
    fig.savefig(out / "comparison.pdf", dpi=450)
    fig.savefig(out / "comparison.svg", dpi=450)
    fig.savefig(out / "comparison.png", dpi=300)
    plt.close(fig)


def regenerate_three_methods():
    setup_rc()
    cases = [
        (
            "Spoon",
            ROOT / "mmNorm_真值评估/spoon_optical_ycb_reference.ply",
            ROOT / "results/nlos/reproduced.ply",
            BASELINES / "spoon/threshold_050.ply",
            BASELINES / "spoon/interferometric.ply",
            BASELINES / "spoon/three_methods.json",
            (90, 290), (155, 345), [160, 240], [160, 240, 320],
        ),
        (
            "Sugar box",
            ROOT / "mmNorm_真值评估/004_sugar_box/sugar_box_optical_reference.ply",
            ROOT / "results/sugar_box/nlos/reproduced.ply",
            BASELINES / "sugar_box/threshold_050.ply",
            BASELINES / "sugar_box/interferometric.ply",
            BASELINES / "sugar_box/three_methods.json",
            (60, 295), (140, 355), [80, 160, 240], [160, 240, 320],
        ),
        (
            "Mug",
            ROOT / "mmNorm_真值评估/025_mug/mug_optical_reference.ply",
            ROOT / "results/mug/nlos/reproduced.ply",
            BASELINES / "mug/threshold_050.ply",
            BASELINES / "mug/interferometric.ply",
            BASELINES / "mug/three_methods.json",
            (120, 255), (165, 290), [150, 200], [200, 250],
        ),
    ]

    col_titles = ("Optical reference", "mmNorm", "Backprojection", "Frequency interferometry")
    col_colors = ("#5a6672", "#007782", "#8e5b34", "#9c6690")

    fig, axes = plt.subplots(3, 4, figsize=(8.8, 8.6))
    fig.subplots_adjust(left=0.11, right=0.98, bottom=0.07, top=0.87, wspace=0.18, hspace=0.42)
    fig.text(0.11, 0.955, "Three-method NLOS reconstruction (synced reference & scores)", fontsize=13, fontweight="bold")
    fig.text(0.11, 0.925, "Top view in radar coordinates. Scores report shape F-score@15 mm.", fontsize=9.5, color="#4a5568")

    for r, (name, p_ref, p_mm, p_bp, p_fi, p_json, xlim, ylim, xticks, yticks) in enumerate(cases):
        meta = json.loads(p_json.read_text(encoding="utf-8"))
        scores = [
            None,
            f"{meta['mmnorm']['shape_fscore_15mm'] * 100:.1f}%",
            f"{meta['backprojection']['shape_fscore_15mm'] * 100:.1f}%",
            f"{meta['interferometric']['shape_fscore_15mm'] * 100:.1f}%",
        ]
        clouds = [read_ply_xyz(p) * 1000.0 for p in (p_ref, p_mm, p_bp, p_fi)]
        for c, (pts, col, score) in enumerate(zip(clouds, col_colors, scores)):
            ax = axes[r, c]
            ax.spines["top"].set_visible(True)
            ax.spines["right"].set_visible(True)
            ax.scatter(pts[:, 0], pts[:, 1], s=1.0, alpha=0.65, color=col, linewidths=0, rasterized=True)
            ax.set(xlim=xlim, ylim=ylim, xticks=xticks, yticks=yticks)
            ax.set_aspect("equal", adjustable="box")
            ax.grid(axis="both", color="#e6eaee", linewidth=0.5)
            ax.set_axisbelow(True)
            if r == 0:
                ax.set_title(col_titles[c], pad=8, fontsize=9.8, fontweight="bold", color=col)
            if c == 0:
                ax.set_ylabel("Y (mm)", fontsize=8.5)
                ax.text(-0.46, 0.5, name, transform=ax.transAxes, rotation=90, va="center", ha="center", fontweight="bold", fontsize=9.8)
            else:
                ax.set_yticklabels([])
            if score is not None:
                ax.text(0.5, -0.27, score, transform=ax.transAxes, ha="center", va="top", fontsize=9.8, fontweight="bold", color=col)
    fig.text(0.545, 0.015, "X (mm)", ha="center", fontsize=9.5)

    fig.savefig(BASELINES / "three_methods_comparison.pdf", dpi=450)
    fig.savefig(BASELINES / "three_methods_comparison.svg", dpi=450)
    fig.savefig(BASELINES / "three_methods_comparison.png", dpi=300)
    plt.close(fig)


def make_master_overview_chart(out_path: Path):
    setup_rc()
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.6), layout="constrained")

    # Panel 1: mmNorm (MobiSys '25) — 3 Real MITO NLOS objects
    ax = axes[0]
    objs = ["Sugar Box", "Spoon\n(Fixed GT)", "Mug"]
    x = np.arange(len(objs))
    w = 0.25
    mm = [99.80, 95.65, 95.02]
    bp = [82.11, 46.42, 68.22]
    fi = [85.40, 43.74, 62.36]
    b1 = ax.bar(x - w, mm, w, label="mmNorm", color="#007782")
    b2 = ax.bar(x, bp, w, label="SAR (50%)", color="#a95b36")
    b3 = ax.bar(x + w, fi, w, label="Freq. Interf.", color="#9c6690")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set(ylim=(0, 125), xticks=x, xticklabels=objs, ylabel="Shape F-score @ 15 mm (%)")
    ax.set_title("1. mmNorm (MobiSys '25)\nReal MITO NLOS (3 Objects)", fontweight="bold", fontsize=10)
    ax.grid(axis="y", color="#e5e9ed", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7.6, loc="upper center", ncol=3, columnspacing=0.9, handlelength=1.2)

    # Panel 2: GeRaF 1.0 (NeurIPS '25) — Real MITO Sugar Box LOS (Direct SDF=0)
    ax = axes[1]
    methods = ["Old GeRaF 1.0\n(8k chirps)", "Full MF+Poisson\n(56k chirps)", "Fixed GeRaF 1.0\n(Ours, 8k chirps)"]
    f15 = [14.3, 45.6, 90.7]
    f10 = [0.0, 26.8, 78.2]
    x2 = np.arange(len(methods))
    w2 = 0.32
    c1 = ax.bar(x2 - w2 / 2, f15, w2, label="F-score @ 15 mm (%)", color="#1f6f8b")
    c2 = ax.bar(x2 + w2 / 2, f10, w2, label="F-score @ 10 mm (%)", color="#72b5a4")
    for bars in (c1, c2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set(ylim=(0, 120), xticks=x2, xticklabels=methods, ylabel="Direct SDF=0 Accuracy (%)")
    ax.set_title("2. GeRaF 1.0 (NeurIPS '25)\nReal MITO Sugar Box (Zero Offset)", fontweight="bold", fontsize=10)
    ax.grid(axis="y", color="#e5e9ed", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7.6, loc="upper center", ncol=2, columnspacing=1.0, handlelength=1.2)

    # Panel 3: GeRaF 2.0 (CVPR '26) — 12-View Nyquist Occluding Shell
    ax = axes[2]
    g2_methods = ["Single-SDF\nGeRaF 2.0\n(Solid Trap)", "Single-SDF\nNo Depth Lock\n(Loses Shell)", "Decoupled\nThin-Shell\n(Ours)"]
    f5 = [0.0, 95.1, 93.8]
    corr = [38.7, 77.3, 78.0]
    x3 = np.arange(len(g2_methods))
    w3 = 0.32
    d1 = ax.bar(x3 - w3 / 2, f5, w3, label="Inner Sphere F5 (%)", color="#2d6a4f")
    d2 = ax.bar(x3 + w3 / 2, corr, w3, label="12-View MF Corr (%)", color="#95d5b2")
    for bars in (d1, d2):
        for bar in bars:
            h = bar.get_height()
            lbl = "FAIL (0)" if h == 0.0 else f"{h:.1f}"
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, lbl, ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set(ylim=(0, 120), xticks=x3, xticklabels=g2_methods, ylabel="Score / Correlation (%)")
    ax.set_title("3. GeRaF 2.0 (CVPR '26)\nOccluding Shell (Zero Inner GT)", fontweight="bold", fontsize=10)
    ax.grid(axis="y", color="#e5e9ed", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7.6, loc="upper center", ncol=2, columnspacing=1.0, handlelength=1.2)

    fig.suptitle("mmWave 3D Reconstruction Reproduction Summary — Quantitative Overview", fontsize=12, fontweight="bold")
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def assemble_report_folder():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    make_master_overview_chart(REPORT_DIR / "00_三篇论文复现量化总览.png")
    copies = [
        (BASELINES / "three_methods_comparison.png", REPORT_DIR / "01_mmNorm_三方法NLOS总览对比.png"),
        (ROOT / "mmNorm_真值评估/spoon_comparison.png", REPORT_DIR / "02_mmNorm_勺子真值修正与深度残差.png"),
        (BASELINES / "spoon/comparison.png", REPORT_DIR / "03_mmNorm_勺子NLOS三视角对比_已修正.png"),
        (BASELINES / "mug/comparison.png", REPORT_DIR / "04_mmNorm_马克杯NLOS对比_含杯柄假岛暴露.png"),
        (BASELINES / "sugar_box/comparison.png", REPORT_DIR / "05_mmNorm_糖盒NLOS对比.png"),
        (ROOT / "GeRaF-5090_结果/GeRaF1_糖盒LOS因果修复定型/visible_surface_comparison.png", REPORT_DIR / "06_GeRaF1_糖盒实测因果修复对比.png"),
        (ROOT / "GeRaF-5090_结果/GeRaF2_薄壳解耦内球验证/geraf2_inner_comparison.png", REPORT_DIR / "07_GeRaF2_薄壳解耦内球与空壳负对照.png"),
    ]
    for src, dst in copies:
        shutil.copy2(src, dst)
    print("Successfully regenerated baseline figures and assembled:", REPORT_DIR)
    for p in sorted(REPORT_DIR.iterdir()):
        print(" -", p.name)


if __name__ == "__main__":
    regenerate_spoon_comparison()
    regenerate_three_methods()
    assemble_report_folder()
