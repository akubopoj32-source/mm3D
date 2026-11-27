"""Run the causally fixed GeRaF 1.0 closeout on real MITO sugar-box LOS data.

Fixes applied relative to the original pilot (all grounded in GeRaF-SENS code):
1. Eikonal gradient regularization: with_grad_regression = 0.1 (was 0.0).
2. Sharp, frozen NeuS variance: init_val = 0.5 (inv_s ~ 148.4), freeze_inv_s_step = steps,
   locking the radar echo surface (alpha * T peak) tightly onto SDF = 0 without sdf_offset hacks.
3. Reduced bank-cache incoherence and denser rays: bank_size = 2, N_aperture = 10.
4. Uniform reflectivity (official Stage-1 FixedPowerNetwork) so background zero-signal
   gradients carve 3D SDF geometry instead of collapsing a spatially-varying reflectivity MLP.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import types

import numpy as np
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes
import torch

# Allow running in the lightweight local CUDA environment without optional deps.
if "einops" not in sys.modules:
    try:
        import einops  # noqa: F401
    except ImportError:
        _e = types.ModuleType("einops")
        _e.rearrange = None
        sys.modules["einops"] = _e

if "trimesh" not in sys.modules:
    try:
        import trimesh  # noqa: F401
    except ImportError:
        sys.modules["trimesh"] = types.ModuleType("trimesh")

from geraf1_offcenter import MODELS, grid_num, load_stages, radar_dataset
from geraf1_sugar_box import optical_surface, surface_score
from geraf.models.rendering.rf_rendering import _compute_transmission


def write_ply_mesh(vertices: np.ndarray, faces: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="ascii", newline="\n") as f:
        f.write(
            "ply\nformat ascii 1.0\n"
            f"element vertex {len(vertices)}\n"
            "property float x\nproperty float y\nproperty float z\n"
            f"element face {len(faces)}\n"
            "property list uchar int vertex_indices\nend_header\n"
        )
        for v in vertices:
            f.write(f"{v[0]:.7f} {v[1]:.7f} {v[2]:.7f}\n")
        for tri in faces:
            f.write(f"3 {int(tri[0])} {int(tri[1])} {int(tri[2])}\n")


def read_ply_vertices(path: Path) -> np.ndarray:
    with path.open("r", encoding="ascii") as f:
        n_verts = 0
        for line in f:
            s = line.strip()
            if s.startswith("element vertex "):
                n_verts = int(s.split()[-1])
            elif s == "end_header":
                break
        verts = np.loadtxt(f, max_rows=n_verts, usecols=(0, 1, 2))
    return verts


def frontmost_on_grid(model, sample, axes, device):
    """Evaluate SDF=0 frontmost surface and volumetric echo depth on the 5 mm XY grid."""
    bounds = np.asarray(sample["bound"]).reshape(3, 2)
    center = bounds.mean(1).astype(np.float32)
    radius = float(sample["radius"])
    gx, gy = np.meshgrid(axes[0], axes[1], indexing="ij")
    n_z = 97  # 2.5 mm z step from -0.30 to -0.54 m
    z_vals_m = np.linspace(axes[2][-1], axes[2][0], n_z, dtype=np.float32)
    dz_norm = abs(float(z_vals_m[1] - z_vals_m[0])) / radius

    xy_flat = np.column_stack([gx.ravel(), gy.ravel()]).astype(np.float32)
    pts_glb = np.zeros((len(xy_flat), n_z, 3), dtype=np.float32)
    pts_glb[:, :, 0] = xy_flat[:, 0:1]
    pts_glb[:, :, 1] = xy_flat[:, 1:2]
    pts_glb[:, :, 2] = z_vals_m[None, :]
    pts_norm = (pts_glb - center) / radius

    sdf_chunks, w_chunks = [], []
    with torch.no_grad():
        for start in range(0, len(xy_flat), 256):
            p = torch.as_tensor(pts_norm[start:start + 256], device=device, dtype=torch.float32)
            d = torch.full((len(p), n_z), dz_norm, device=device, dtype=torch.float32)
            dirs = torch.zeros_like(p)
            dirs[:, :, 2] = -1.0
            alpha, _, _, inv_s, sdf = model.compute_sdf_alpha(p, d, dirs, 1.0, model.step)
            T = _compute_transmission(alpha)
            w_chunks.append((alpha * T).cpu().numpy())
            sdf_chunks.append(sdf.cpu().numpy() * radius)

    sdf_all = np.concatenate(sdf_chunks, axis=0)
    w_all = np.concatenate(w_chunks, axis=0)

    # Sub-grid linear interpolation of first SDF = 0 crossing along -z
    hit = sdf_all <= 0.0
    has_hit = hit.any(axis=1)
    front_pts = []
    for idx in np.flatnonzero(has_hit):
        j = int(np.argmax(hit[idx]))
        if j > 0 and sdf_all[idx, j - 1] > 0.0:
            t = float(sdf_all[idx, j - 1] / (sdf_all[idx, j - 1] - sdf_all[idx, j] + 1e-12))
            z_hit = float(z_vals_m[j - 1] + t * (z_vals_m[j] - z_vals_m[j - 1]))
        else:
            z_hit = float(z_vals_m[j])
        front_pts.append((xy_flat[idx, 0], xy_flat[idx, 1], z_hit))
    front = np.asarray(front_pts, dtype=np.float64) if front_pts else np.empty((0, 3), dtype=np.float64)

    w_sum = w_all.sum(axis=1)
    w_mask = w_sum > 0.5
    if w_mask.any():
        z_exp = (w_all[w_mask] * z_vals_m[None, :]).sum(axis=1) / w_sum[w_mask]
        echo_pts = np.column_stack([xy_flat[w_mask], z_exp]).astype(np.float64)
    else:
        echo_pts = np.empty((0, 3), dtype=np.float64)

    return front, echo_pts, float(inv_s.mean().item()), [float(sdf_all.min()), float(sdf_all.max())]


@torch.no_grad()
def export_mesh(model, sample, out_dir: Path, device) -> dict:
    bounds = np.asarray(sample["bound"]).reshape(3, 2)
    axes = [
        np.linspace(lo, hi, grid_num(hi, lo, res), dtype=np.float32)
        for (lo, hi), res in zip(bounds, sample["sample_res"])
    ]
    xyz = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    pts = torch.as_tensor(
        (xyz.reshape(-1, 3) - bounds.mean(1).astype(np.float32)) / float(sample["radius"]),
        device=device, dtype=torch.float32,
    )
    field = torch.cat([model.sdf_network.sdf(chunk).cpu() for chunk in pts.split(8192)]).numpy()
    field = field.reshape(xyz.shape[:3]) * float(sample["radius"])
    np.save(out_dir / "geraf1/full_box_sdf_m.npy", field)
    verts, faces = 0, 0
    if field.min() < 0 < field.max():
        spacing = tuple(float((axis[-1] - axis[0]) / (len(axis) - 1)) for axis in axes)
        v, f, _, _ = marching_cubes(field, level=0.0, spacing=spacing)
        v = v + bounds[:, 0]
        write_ply_mesh(v, f, out_dir / "geraf1/full_box_mesh.ply")
        verts, faces = len(v), len(f)
    return dict(
        grid=list(field.shape),
        bounds_m=sample["bound"],
        sdf_range_m=[float(field.min()), float(field.max())],
        vertices=verts,
        faces=faces,
    )


def detailed_score(points: np.ndarray, reference: np.ndarray, axes) -> dict:
    base = surface_score(points, reference)
    if base is None:
        return None
    forward = cKDTree(reference).query(points)[0] * 1000.0
    backward = cKDTree(points).query(reference)[0] * 1000.0
    p10 = float((forward <= 10.0).mean())
    r10 = float((backward <= 10.0).mean())
    f10 = 2 * p10 * r10 / (p10 + r10) if (p10 + r10) else 0.0

    # Shared XY signed z bias
    step = np.array([axes[0][1] - axes[0][0], axes[1][1] - axes[1][0]])
    origin = np.array([axes[0][0], axes[1][0]])
    p_xy = np.rint((points[:, :2] - origin) / step).astype(int)
    r_xy = np.rint((reference[:, :2] - origin) / step).astype(int)
    p_key = p_xy[:, 0] * len(axes[1]) + p_xy[:, 1]
    r_key = r_xy[:, 0] * len(axes[1]) + r_xy[:, 1]
    _, p_idx, r_idx = np.intersect1d(p_key, r_key, return_indices=True)
    if len(p_idx):
        dz = (points[p_idx, 2] - reference[r_idx, 2]) * 1000.0
        signed_z_med = float(np.median(dz))
        abs_z_med = float(np.median(np.abs(dz)))
    else:
        signed_z_med = None
        abs_z_med = None

    base.update(
        precision_10mm=p10,
        recall_10mm=r10,
        fscore_10mm=f10,
        shared_xy_cells=int(len(p_idx)),
        signed_z_error_median_mm=signed_z_med,
        abs_z_error_median_mm=abs_z_med,
        mean_z_error_mm=float((points[:, 2].mean() - reference[:, 2].mean()) * 1000.0),
    )
    return base


def plot_closeout(reference, old_front, fixed_front, old_score, fixed_score, axes, out_path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, panels = plt.subplots(2, 3, figsize=(10.6, 6.8), layout="constrained")
    columns = [
        ("Optical reference\n(MITO LOS RGB-D)", reference, None),
        (
            f"Old GeRaF 1.0 (SDF=0)\nF15={old_score['fscore_15mm']:.3f}, Δz={old_score['signed_z_error_median_mm']:+.1f} mm",
            old_front,
            old_score,
        ),
        (
            f"Fixed GeRaF 1.0 (SDF=0)\nF15={fixed_score['fscore_15mm']:.3f}, Δz={fixed_score['signed_z_error_median_mm']:+.1f} mm",
            fixed_front,
            fixed_score,
        ),
    ]
    for col, (title, pts, _) in enumerate(columns):
        panels[0, col].set_title(title, fontsize=10.5, fontweight="bold")
        for row, (dim, label) in enumerate(((1, "y"), (2, "z"))):
            ax = panels[row, col]
            if col > 0:
                ax.scatter(
                    reference[:, 0] * 1000, reference[:, dim] * 1000,
                    s=9, facecolors="none", edgecolors="#946653", linewidths=0.75, label="Optical ref",
                )
            ax.scatter(
                pts[:, 0] * 1000, pts[:, dim] * 1000,
                s=5.5, color="#0c6e8c" if col != 1 else "#c45c36", linewidths=0, alpha=0.75,
            )
            ax.set(
                xlabel="Radar x (mm)",
                ylabel=f"Radar {label} (mm)",
                xlim=1000 * axes[0][[0, -1]],
                ylim=1000 * axes[dim][[0, -1]],
            )
            ax.set_aspect("equal")
            ax.grid(alpha=0.18)
    fig.suptitle("GeRaF 1.0 Real MITO Sugar-Box LOS (Zero Post-hoc Shift, Direct SDF = 0)", fontsize=12, fontweight="bold")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True, help="Prepared sugar-box RF case directory.")
    parser.add_argument("--reference", type=Path, required=True, help="Optical reference PLY.")
    parser.add_argument("--out", type=Path, required=True, help="Output directory.")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--ray-aperture", type=int, default=10)
    parser.add_argument("--bank-size", type=int, default=2)
    parser.add_argument("--init-val", type=float, default=0.5)
    parser.add_argument("--grad-weight", type=float, default=0.1)
    parser.add_argument("--lr-sdf", type=float, default=1.5e-4)
    parser.add_argument("--lr-power", type=float, default=1.0e-2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "geraf1").mkdir(parents=True, exist_ok=True)

    old_ckpt = torch.load(args.case / "geraf1/checkpoint.pth", map_location="cpu", weights_only=True)
    old_cfg = old_ckpt["model_cfg"]
    with np.load(args.case / "selected_matched_filter.npz") as saved:
        axes = tuple(saved[f"{a}_m"] for a in "xyz")
    reference = optical_surface(args.reference, axes)

    # Evaluate old checkpoint frontmost surface with exact same grid evaluator for apples-to-apples plot
    old_model = MODELS.build(old_cfg).to(device).eval()
    old_model.load_state_dict(old_ckpt["model"], strict=True)
    old_model.update_step(old_ckpt["iter"])
    old_front, old_echo, old_inv_s, _ = frontmost_on_grid(old_model, old_cfg["sample_cfg"], axes, device)
    old_score = detailed_score(old_front, reference, axes)
    del old_model, old_ckpt
    torch.cuda.empty_cache()

    # Build causally fixed GeRaF 1.0 model
    sample = dict(
        old_cfg["sample_cfg"],
        N_aperture=args.ray_aperture,
        bank_size=args.bank_size,
        anneal_end=args.steps,
        freeze_inv_s_step=args.steps,
        sdf_offset=0.0,
    )
    mcfg = dict(
        old_cfg,
        sample_cfg=sample,
        with_grad_regression=args.grad_weight,
        deviation_network=dict(old_cfg["deviation_network"], init_val=args.init_val),
        signal_network=dict(
            type="FixedPowerNetwork",
            cfg=dict(refelective_act="sigmoid", light_power=7.5644),
        ),
    )

    stage_cfg = load_stages()["stage1"]
    stage_cfg["radar"] = mcfg["radar_cfg"]
    data = radar_dataset(stage_cfg, sample, args.case / "rf", "004_sugar_box_los")

    model = MODELS.build(mcfg).to(device).train()
    optimizer = torch.optim.AdamW([
        dict(params=model.sdf_network.parameters(), lr=args.lr_sdf),
        dict(params=model.deviation_network.parameters(), lr=1e-3),
        dict(params=model.signal_network.parameters(), lr=args.lr_power),
    ])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=1e-5)

    history = []
    t0 = time.perf_counter()
    for step in range(1, args.steps + 1):
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in data[0].items()}
        batch["loss_mask"] = torch.ones(len(batch["sampled_poses_norm"]), dtype=torch.bool, device=device)
        model.update_step(step)
        optimizer.zero_grad(set_to_none=True)
        losses = model(batch, mode="loss")
        mf_loss = losses["mf_loss"]
        grad_loss = losses.get("grad_loss", torch.zeros_like(mf_loss))
        total_loss = mf_loss + grad_loss
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 35.0)
        optimizer.step()
        schedule.step()

        if step in (1, 100, 200, 300, 400, 500, args.steps) or step % 150 == 0:
            row = dict(
                step=step,
                mf_loss=float(mf_loss.detach()),
                grad_loss=float(grad_loss.detach()),
                light_power=float(model.signal_network.light_power.detach()),
                elapsed_s=round(time.perf_counter() - t0, 1),
            )
            history.append(row)
            print(json.dumps(row), flush=True)

    elapsed_s = time.perf_counter() - t0
    model.eval()
    ckpt_path = args.out / "geraf1/checkpoint.pth"
    torch.save(
        dict(iter=args.steps, model=model.state_dict(), model_cfg=mcfg, radar_cfg=mcfg["radar_cfg"]),
        ckpt_path,
    )
    mesh_info = export_mesh(model, sample, args.out, device)
    fixed_front, fixed_echo, fixed_inv_s, sdf_range_grid = frontmost_on_grid(model, sample, axes, device)
    fixed_score = detailed_score(fixed_front, reference, axes)
    echo_score = detailed_score(fixed_echo, reference, axes)

    plot_closeout(
        reference, old_front, fixed_front, old_score, fixed_score, axes,
        args.out / "visible_surface_comparison.png",
    )

    with ckpt_path.open("rb") as f:
        ckpt_sha = hashlib.file_digest(f, "sha256").hexdigest()

    report = dict(
        state="complete",
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        seed=args.seed,
        source_case=str(args.case.resolve()),
        steps=args.steps,
        elapsed_s=elapsed_s,
        fixes=dict(
            with_grad_regression=args.grad_weight,
            deviation_init_val=args.init_val,
            freeze_inv_s_step=args.steps,
            final_inv_s=fixed_inv_s,
            bank_size=args.bank_size,
            ray_aperture=args.ray_aperture,
            signal_network="FixedPowerNetwork",
            sdf_offset_m=0.0,
        ),
        fitted_log_power=float(model.signal_network.light_power.detach()),
        history=history,
        mesh=mesh_info,
        checkpoint_sha256=ckpt_sha,
        optical_visible_points=len(reference),
        old_baseline_same_evaluator=dict(inv_s=old_inv_s, sdf0=old_score),
        fixed_result=dict(sdf0=fixed_score, volumetric_echo_surface=echo_score),
    )
    (args.out / "closeout_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("\n=== SUMMARY ===")
    print("OLD   SDF=0:", json.dumps(old_score, indent=2))
    print("FIXED SDF=0:", json.dumps(fixed_score, indent=2))
    print("FIXED ECHO :", json.dumps(echo_score, indent=2))


if __name__ == "__main__":
    main()
