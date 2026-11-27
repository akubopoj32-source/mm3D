"""Plot GeRaF checkpoints in the same view and world-coordinate slice."""
import argparse
import importlib.util
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import trimesh

ESTIMATE = "#17648B"
REFERENCE = "#AA4C23"
INNER = "#7D558A"


def load_mesh(path):
    mesh = trimesh.load_mesh(path, process=False)
    assert len(mesh.faces) > 0
    mesh.vertices *= 1000
    return mesh


def add_surface(axis, mesh):
    light = np.array([0.2, -0.55, 0.8])
    strength = np.clip(mesh.face_normals @ light, 0, 1)
    color = np.array(to_rgb(ESTIMATE))
    colors = color + (1 - color) * (0.10 + 0.52 * strength[:, None])
    faces = Poly3DCollection(mesh.triangles, facecolors=colors, edgecolors="none",
                             linewidths=0, rasterized=True)
    axis.add_collection3d(faces)


def add_reference_rings(axis, center, radius, color):
    t = np.linspace(0.0, 2 * np.pi, 256)
    for a, b in ((0, 1), (0, 2), (1, 2)):
        ring = np.broadcast_to(center, (len(t), 3)).copy()
        ring[:, a] += radius * np.cos(t)
        ring[:, b] += radius * np.sin(t)
        axis.plot(*ring.T, color=color, linewidth=0.85, linestyle="--")


def add_section(axis, mesh, z, color, linestyle):
    section = mesh.section(plane_origin=[0, 0, z], plane_normal=[0, 0, 1])
    if section is None:
        return
    for line in section.discrete:
        axis.plot(line[:, 0], line[:, 1], color=color, linewidth=1.3, linestyle=linestyle)


def audit_alignment(fig, output, audit_tool):
    spec = importlib.util.spec_from_file_location("figure_alignment", audit_tool)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.require_matplotlib_panel_alignment(
        fig, json_out=output.with_suffix(".alignment.json"), require_panel_labels=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--alignment-tool", type=Path)
    args = parser.parse_args()
    experiment = args.experiment
    report = json.loads((experiment / "experiment_report.json").read_text(encoding="utf-8"))
    with_shell = "inner_target" in report
    reference = load_mesh(experiment / "reference.ply")
    center = 1000 * np.array(report["target_center_m"])
    radius = 1000 * report["target_radius_m"]
    slice_z = center[2]
    refs = [(reference, center, radius, REFERENCE)]
    if with_shell:
        inner = report["inner_target"]
        inner_center = 1000 * np.array(inner["center_m"])
        refs.append((load_mesh(experiment / "reference_inner.ply"), inner_center,
                     1000 * inner["radius_m"], INNER))
        slice_z = inner_center[2]

    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 9, "axes.titlesize": 11, "axes.labelsize": 9,
        "axes.linewidth": 0.65, "pdf.fonttype": 42, "svg.fonttype": "none",
    })
    fig = plt.figure(figsize=(7.2, 5.4))
    gs = fig.add_gridspec(2, 3, left=0.075, right=0.975, bottom=0.145, top=0.795,
                          wspace=0.24, hspace=0.22)
    titles = {"initial": "RF initialization", "stage1": "RF stage 1", "stage2": "RF stage 2"}
    for index, (stage, title) in enumerate(titles.items()):
        predicted = load_mesh(experiment / f"rf_{stage}" / "mesh.ply")
        score = report["geometry_metrics"][stage]
        distance = (score["outer"] if with_shell else score)["bidirectional_mean_mm"]
        surface = fig.add_subplot(gs[0, index], projection="3d")
        surface.set_proj_type("ortho")
        surface.set_box_aspect((1, 1, 1))
        surface.view_init(22, -54)
        surface.set(xlim=(-85, 85), ylim=(-85, 85), zlim=(-85, 85))
        surface.set_axis_off()
        add_surface(surface, predicted)
        for _, ref_center, ref_radius, color in refs:
            add_reference_rings(surface, ref_center, ref_radius, color)
        center_x = (surface.get_position().x0 + surface.get_position().x1) / 2
        fig.text(center_x, 0.873, title, ha="center", va="top", fontsize=11)
        fig.text(center_x, 0.833, f"{distance:.2f} mm", ha="center", va="top")
        surface.text2D(-0.06, 1.26, "abc"[index], transform=surface.transAxes,
                       fontweight="bold", va="top", fontsize=10)

        section = fig.add_subplot(gs[1, index])
        section.set(xlim=(-85, 85), ylim=(-85, 85), aspect="equal",
                    xticks=(-80, -40, 0, 40, 80), yticks=(-80, -40, 0, 40, 80),
                    xlabel="x (mm)", ylabel="y (mm)" if index == 0 else "")
        section.axhline(0, color="#D8DEE2", linewidth=0.65, zorder=0)
        section.axvline(0, color="#D8DEE2", linewidth=0.65, zorder=0)
        for ref_mesh, _, _, color in refs:
            add_section(section, ref_mesh, slice_z, color, "--")
        add_section(section, predicted, slice_z, ESTIMATE, "-")
        section.text(-0.06, 1.13, "def"[index], transform=section.transAxes,
                     fontweight="bold", va="top", fontsize=10)

    subject = "Simplified shell and inner sphere" if with_shell else "Off-center sphere"
    fig.text(0.075, 0.966, f"GeRaF 2.0 | {subject}", fontsize=14, fontweight="bold", va="top")
    metric = "outer reference" if with_shell else "reference"
    fig.text(0.075, 0.913, f"Mean surface distance to {metric}   |   XY sections at z = {slice_z:g} mm",
             fontsize=9, va="top")
    handles = [Line2D([], [], color=ESTIMATE, label="Estimated surface"),
               Line2D([], [], color=REFERENCE, linestyle="--",
                      label="Outer reference" if with_shell else "Reference")]
    if with_shell:
        handles.append(Line2D([], [], color=INNER, linestyle="--", label="Inner reference"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.028),
               ncol=len(handles), frameon=False)
    file = experiment / "rf_surface_comparison"
    if args.alignment_tool is not None:
        audit_alignment(fig, file, args.alignment_tool)
    fig.savefig(file.with_suffix(".pdf"), dpi=300)
    fig.savefig(file.with_suffix(".svg"), dpi=300)
    fig.savefig(file.with_suffix(".png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
