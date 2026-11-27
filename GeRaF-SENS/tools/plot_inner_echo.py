"""Plot matched-filter magnitude and paired changes at two inner-sphere positions."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Circle
import numpy as np

from plot_rf_comparison import audit_alignment as require_matplotlib_panel_alignment


def x_y_extent(x, y):
    dx, dy = x[1] - x[0], y[1] - y[0]
    return [x[0] - dx / 2, x[-1] + dx / 2, y[0] - dy / 2, y[-1] + dy / 2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("diagnostic", type=Path)
    parser.add_argument("--alignment-tool", type=Path)
    args = parser.parse_args()
    folder = args.diagnostic
    report = json.loads((folder / "echo_diagnostic.json").read_text(encoding="utf-8"))
    with np.load(folder / "matched_filter_volumes.npz", allow_pickle=False) as data:
        x, y, z = [1000 * data[key] for key in ("x_m", "y_m", "z_m")]
        slice_id = int(np.argmin(np.abs(z - report["centers_mm"]["a"][2])))
        magnitude = {key: data[key].mean(axis=0)[:, :, slice_id]
                     for key in ("outer", "inner_a", "inner_b", "both_a", "both_b")}
        changes = {key: data[f"paired_abs_{key}"][:, :, slice_id] for key in ("a", "b")}
    extent = x_y_extent(x, y)
    slice_z = z[slice_id]
    shell_center = report["shell_center_mm"]
    shell_radius = np.sqrt(report["shell_radius_mm"]**2 - (slice_z - shell_center[2])**2)
    norms = (Normalize(vmin=0, vmax=max(image.max() for image in magnitude.values())),
             Normalize(vmin=0, vmax=max(image.max() for image in changes.values())))
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
        "axes.linewidth": 0.55, "pdf.fonttype": 42, "svg.fonttype": "none",
    })
    fig = plt.figure(figsize=(7.2, 5.1))
    grid = fig.add_gridspec(3, 4, left=0.09, right=0.975, bottom=0.105, top=0.81,
                            wspace=0.22, hspace=0.36, height_ratios=(1, 1, 0.065))
    titles = ("Shell only", "Inner sphere only", "Shell + inner sphere", "Magnitude change")
    color_sources = []
    for row, key in enumerate(("a", "b")):
        center = report["centers_mm"][key]
        inner_radius = np.sqrt(report["inner_radius_mm"]**2 - (slice_z - center[2])**2)
        panels = (magnitude["outer"], magnitude[f"inner_{key}"], magnitude[f"both_{key}"], changes[key])
        for col, panel in enumerate(panels):
            axis = fig.add_subplot(grid[row, col])
            im = axis.imshow(panel.T, extent=extent, origin="lower", interpolation="nearest",
                             cmap="cividis", norm=norms[int(col == 3)])
            if row == 0 and col in (0, 3):
                color_sources.append(im)
            axis.add_patch(Circle(shell_center[:2], shell_radius, fill=False,
                                  edgecolor="white", linestyle=":", linewidth=0.65))
            if col != 0:
                axis.add_patch(Circle(center[:2], inner_radius, fill=False, edgecolor="white",
                                      linestyle="--", linewidth=0.9))
            axis.set(xlim=(-65, 65), ylim=(-65, 65), xticks=(-50, 0, 50), yticks=(-50, 0, 50))
            axis.tick_params(axis="both", length=2.3, pad=2)
            axis.tick_params(axis="x", labelbottom=row == 1)
            axis.tick_params(axis="y", labelleft=col == 0)
            if col == 0:
                axis.set_ylabel(f"Position {key.upper()}\ny (mm)", labelpad=4)
            if row == 1:
                axis.set_xlabel("x (mm)", labelpad=3)
            if row == 0:
                axis.set_title(titles[col], pad=7)
            axis.text(-0.045, 1.03, "abcdefgh"[row * 4 + col], transform=axis.transAxes,
                      va="bottom", fontweight="bold")

    caxes = (fig.add_subplot(grid[2, :3], label="<colorbar> raw"),
             fig.add_subplot(grid[2, 3], label="<colorbar> change"))
    for im, cax, label in zip(color_sources, caxes, ("Mean magnitude (a.u.)", "Mean change (a.u.)")):
        bar = fig.colorbar(im, cax=cax, orientation="horizontal")
        bar.ax.tick_params(length=2, pad=2)
        bar.set_label(label, labelpad=2)
    fig.text(0.09, 0.955, "Inner-sphere echo after matched filtering",
             fontsize=14, fontweight="bold", va="top")
    fig.text(0.09, 0.904, f"Eight-view mean at z = {slice_z:g} mm with fixed shell and antenna positions",
             fontsize=8, va="top")
    fig.text(0.09, 0.873, "Dotted outline marks the shell. Dashed outline marks the inner sphere.",
             fontsize=8, va="top")
    output = folder / "inner_echo_comparison"
    if args.alignment_tool:
        require_matplotlib_panel_alignment(fig, output, args.alignment_tool)
    fig.savefig(output.with_suffix(".png"), dpi=300)
    fig.savefig(output.with_suffix(".pdf"), dpi=300)
    fig.savefig(output.with_suffix(".svg"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
