"""Plot the matched-ray RF loss and optical geometry error for a completed depth scan."""
import json
from pathlib import Path
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from audit_panel_alignment import require_matplotlib_panel_alignment


def main(folder):
    report = json.loads((folder / "depth_scan_all.json").read_text(encoding="utf-8"))
    if report["state"] != "complete":
        raise ValueError("The scan must be complete.")
    rows = report["offsets"]
    offsets = np.array([row["offset_mm"] for row in rows])
    changes = np.array([[batch["delta_vs_zero"] for batch in row["rf_batches"]] for row in rows])
    optical = np.array([row["geometry"]["bidirectional_mean_mm"] for row in rows])
    depths = np.array([row["absolute_z_median_mm"] for row in rows])

    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 9,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.7,
        "legend.frameon": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    })
    fig, (rf_ax, geom_ax) = plt.subplots(2, 1, figsize=(6.4, 4.5), sharex=True, layout="constrained")
    blue = "#214A72"
    ochre = "#A35424"
    gray = "#6B7078"

    for ax in (rf_ax, geom_ax):
        ax.axvline(0, color="#9AA2AB", linewidth=0.8, linestyle="--", zorder=0)
        ax.set_axisbelow(True)
    rf_ax.axhline(0, color="#9AA2AB", linewidth=0.8, zorder=1)
    rf_ax.fill_between(offsets, changes.min(axis=1), changes.max(axis=1), color=blue, alpha=0.14,
                       linewidth=0, label="Range over six fixed ray batches")
    rf_ax.plot(offsets, changes.mean(axis=1), color=blue, marker="o", linewidth=1.7, markersize=4,
               label="Mean paired change")
    rf_ax.set_ylabel("RF matched-filter L2 change")
    rf_ax.set_title("Radar loss relative to the checkpoint", loc="left", weight="bold", pad=9)
    rf_ax.legend(loc="upper right", fontsize=8)

    geom_ax.plot(offsets, optical, color=ochre, marker="o", linewidth=1.7, markersize=4,
                 label="Bidirectional mean surface distance")
    geom_ax.plot(offsets, depths, color=gray, marker="s", linewidth=1.1, markersize=3.4, linestyle="--",
                 label="Median absolute z error at shared XY cells")
    geom_ax.set_ylabel("Distance (mm)")
    geom_ax.set_title("Surface error against the optical reference", loc="left", weight="bold", pad=9)
    geom_ax.set_xlabel("Translation along radar-frame z (mm)")
    geom_ax.set_xticks(offsets[::2])
    geom_ax.legend(loc="upper right", fontsize=8)
    rf_ax.set_ylim(changes.min() - 0.45, changes.max() + 1.12)
    geom_ax.margins(y=0.16)
    fig.canvas.draw()

    target = folder / "depth_scan"
    require_matplotlib_panel_alignment(fig, json_out=target.with_suffix(".alignment.json"),
                                       tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True)
    fig.savefig(target.with_suffix(".pdf"))
    fig.savefig(target.with_suffix(".svg"))
    fig.savefig(target.with_suffix(".png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

