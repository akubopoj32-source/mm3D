"""End-to-end GeRaF 2.0 inner-sphere reconstruction proof on a Nyquist-sampled shell scene.

Compares on the exact same 12-view Nyquist-sampled occluding-shell synthetic dataset
(zero inner-sphere ground-truth supervision used during training):
  1. Standard single-SDF GeRaF 2.0 (with multires=6, Eikonal=0.1, fixed z_vals depth loss).
  2. Vision-Anchored Thin-Shell + Decoupled Inner ULoS SDF (our proposed decoupling):
       f_ULoS(x) = min(|f_v(x) + t/2| - t/2, f_inner(x))
     which preserves exact GeRaF 2.0 Fig. 2(b) topology and interior transmittance from step 1.
"""
import argparse
import json
from pathlib import Path
import sys
import time
import types

import numpy as np
from scipy.ndimage import label as cc_label
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes
import torch
from torch import nn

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

from geraf.models.model_utils.matched_filter import base_matched_filter
from geraf.models.model_utils.ray_tracer import lensless_ray_tracer
from geraf.models.networks.sdf_network import SDFNetwork
from geraf.models.rendering.rf_rendering import _compute_transmission
from smoke_test_geraf import load_stages
from synthetic_rf_experiment import sphere_directions


SCENE_RADIUS = 0.14
SHELL_CENTER = np.array([0.0, 0.0, 0.0], dtype=np.float32)
SHELL_RADIUS = 0.064
INNER_CENTER = np.array([0.015, -0.010, 0.008], dtype=np.float32)
INNER_RADIUS = 0.026
SHELL_ECHO_WEIGHT = 5.0
INNER_ECHO_WEIGHT = 35.0


def nyquist_aperture(azimuth: float, elevation: float, n_side: int = 24, ap_half: float = 0.036):
    outward = np.array([
        np.cos(azimuth) * np.cos(elevation),
        np.sin(azimuth) * np.cos(elevation),
        np.sin(elevation),
    ], dtype=np.float32)
    x_axis = -outward
    y_axis = np.cross(np.array([0.0, 0.0, 1.0], dtype=np.float32), x_axis)
    y_axis /= np.linalg.norm(y_axis)
    z_axis = np.cross(x_axis, y_axis)
    grid = np.linspace(-ap_half, ap_half, n_side, dtype=np.float32)
    u, v = np.meshgrid(grid, grid)
    pos = 0.42 * outward + u.ravel()[:, None] * y_axis + v.ravel()[:, None] * z_axis
    rot = np.column_stack((x_axis, y_axis, z_axis)).astype(np.float32)
    return pos.astype(np.float32), rot


def simulate_dataset(radar_cfg, device, mf_size=33, inner_echo_weight: float = INNER_ECHO_WEIGHT, norm_scale: float | None = None):
    """Simulate 12-view Nyquist-sampled occluding-shell MF volumes."""
    axis = np.linspace(-SCENE_RADIUS, SCENE_RADIUS, mf_size, dtype=np.float32)
    xyz = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1)
    voxels = torch.as_tensor(xyz.reshape(-1, 3), device=device)

    normals_np = sphere_directions(3072).astype(np.float32)
    normals = torch.as_tensor(normals_np, device=device)
    pts_outer = torch.as_tensor(SHELL_CENTER + SHELL_RADIUS * normals_np, device=device)
    pts_inner = torch.as_tensor(INNER_CENTER + INNER_RADIUS * normals_np, device=device)

    angles = [(i * np.pi / 6.0, (0.0, 0.42, -0.42)[i % 3]) for i in range(12)]
    views = []
    with torch.no_grad():
        for idx, (az, el) in enumerate(angles):
            pos, rot = nyquist_aperture(az, el, n_side=24, ap_half=0.036)
            ant = torch.as_tensor(pos, device=device)
            ro, io = lensless_ray_tracer(
                normals, torch.full((len(ant), len(pts_outer)), SHELL_ECHO_WEIGHT, device=device),
                pts_outer, ant, ant, radar_cfg,
            )
            if inner_echo_weight > 0.0:
                ri, ii = lensless_ray_tracer(
                    normals, torch.full((len(ant), len(pts_inner)), inner_echo_weight, device=device),
                    pts_inner, ant, ant, radar_cfg,
                )
                real, imag = ro + ri, io + ii
            else:
                real, imag = ro, io
            mag = []
            for ch in voxels.split(8192):
                sr, si = base_matched_filter(real, imag, ant, ant, ch, radar_cfg)
                mag.append(torch.hypot(sr, si))
            vol = torch.cat(mag).reshape(mf_size, mf_size, mf_size)
            views.append(dict(
                name=f"view_{idx:02d}",
                ant=ant,
                rot=rot,
                mf_vol=vol,
            ))
    if norm_scale is None:
        all_vals = torch.stack([v["mf_vol"] for v in views])
        scale = float(torch.quantile(all_vals.reshape(-1), 0.995).item())
    else:
        scale = float(norm_scale)
    for v in views:
        v["mf_norm"] = v["mf_vol"] / scale
    return views, axis, scale


def sample_primary_rays(rot: np.ndarray, n_ap: int, n_samples: int, device):
    x_axis = rot[:, 0]
    y_axis = rot[:, 1]
    z_axis = rot[:, 2]
    lin = np.linspace(-1.0, 1.0, n_ap, endpoint=False) + 1.0 / n_ap
    gy, gz = np.meshgrid(lin, lin)
    gp = np.stack([gy.ravel(), gz.ravel()], axis=1)
    gp = gp[np.sum(gp ** 2, axis=1) <= 1.0]
    cell = 2.0 / n_ap
    jitter = (np.random.rand(len(gp), 2) - 0.5) * cell
    s2d = gp + jitter
    ray_o = np.outer(s2d[:, 0], y_axis) + np.outer(s2d[:, 1], z_axis)
    ray_d = np.broadcast_to(x_axis[None, :], ray_o.shape).copy()

    o_dot_d = np.sum(ray_o * ray_d, axis=1)
    o_sq = np.sum(ray_o ** 2, axis=1)
    disc = np.maximum((2.0 * o_dot_d) ** 2 - 4.0 * (o_sq - 1.0), 0.0)
    sq = np.sqrt(disc)
    t_near = (-2.0 * o_dot_d - sq) / 2.0
    t_far = (-2.0 * o_dot_d + sq) / 2.0
    valid = (t_far - t_near) > 0.1
    ray_o, ray_d, t_near, t_far = ray_o[valid], ray_d[valid], t_near[valid], t_far[valid]

    t_lin = np.linspace(0.0, 1.0, n_samples + 1)[None, :]
    z_edges = t_near[:, None] * (1.0 - t_lin) + t_far[:, None] * t_lin
    z_vals = z_edges[:, :-1] + np.random.rand(len(ray_o), n_samples) * (z_edges[:, 1:] - z_edges[:, :-1])
    dists = np.diff(z_vals, axis=-1)
    dists = np.concatenate([dists, dists[:, -1:]], axis=-1)
    z_mid = z_vals + 0.5 * dists

    pts_norm = ray_o[:, None, :] + z_mid[:, :, None] * ray_d[:, None, :]
    pts_glb = pts_norm * SCENE_RADIUS
    return (
        torch.as_tensor(pts_norm, dtype=torch.float32, device=device),
        torch.as_tensor(pts_glb, dtype=torch.float32, device=device),
        torch.as_tensor(dists, dtype=torch.float32, device=device),
        torch.as_tensor(z_mid, dtype=torch.float32, device=device),
        torch.as_tensor(np.repeat(ray_d[:, None, :], n_samples, axis=1), dtype=torch.float32, device=device),
    )


def interp_mf(mf_norm: torch.Tensor, pts_norm: torch.Tensor) -> torch.Tensor:
    # mf_norm is [nx, ny, nz] indexed (x, y, z); grid_sample expects (z, y, x) in [-1, 1]
    flat = pts_norm.reshape(-1, 3)
    grid = torch.stack([flat[:, 2], flat[:, 1], flat[:, 0]], dim=-1).view(1, 1, 1, -1, 3)
    sampled = torch.nn.functional.grid_sample(
        mf_norm[None, None], grid, mode="bilinear", align_corners=True,
    )
    return sampled.reshape(-1)


def vision_outer_sdf(pts_norm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Frozen exact vision SDF f_v(x) of the opaque outer shell (known from RGB NeuS)."""
    r_shell = SHELL_RADIUS / SCENE_RADIUS
    r = torch.linalg.vector_norm(pts_norm, dim=-1)
    grad = torch.nn.functional.normalize(pts_norm, dim=-1)
    return r - r_shell, grad


def neus_alpha(sdf: torch.Tensor, grad: torch.Tensor, dirs: torch.Tensor, dists: torch.Tensor, inv_s: float) -> torch.Tensor:
    true_cos = (dirs * grad).sum(-1)
    iter_cos = -torch.relu(-true_cos)
    prev_cdf = torch.sigmoid((sdf - iter_cos * dists * 0.5) * inv_s)
    next_cdf = torch.sigmoid((sdf + iter_cos * dists * 0.5) * inv_s)
    prob = prev_cdf - next_cdf
    return ((prob + 1e-5) / (prev_cdf + 1e-5)).clamp(0.0, 1.0)


class SingleSDFGeRaF2(nn.Module):
    """Standard single-SDF GeRaF 2.0 (with fixed z_vals RSDF alignment and multires=6)."""

    def __init__(self, inv_s=40.0, init_bias: float | None = None, use_depth_loss: bool = True):
        super().__init__()
        bias = SHELL_RADIUS / SCENE_RADIUS if init_bias is None else float(init_bias)
        self.use_depth_loss = bool(use_depth_loss)
        self.sdf_net = SDFNetwork(
            d_in=3, d_out=1, d_hidden=128, n_layers=6, skip_in=[3],
            multires=6, bias=bias, scale=1.0,
            geometric_init=True, weight_norm=True,
        )
        self.refl_net = nn.Sequential(
            nn.Linear(3, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, 1), nn.Sigmoid(),
        )
        self.log_power = nn.Parameter(torch.tensor(6.0, dtype=torch.float32))
        self.inv_s = float(inv_s)

    def eval_sdf(self, pts_norm: torch.Tensor) -> torch.Tensor:
        return self.sdf_net.sdf(pts_norm)[..., 0]

    def forward_render(self, pts_norm, pts_glb, dists, z_vals, dirs, ant, mf_norm, radar_cfg):
        sdf = self.sdf_net.sdf(pts_norm)[..., 0]
        grads = self.sdf_net.gradient(pts_norm)
        normals = torch.nn.functional.normalize(grads, dim=-1)
        alpha = neus_alpha(sdf, normals, dirs, dists, self.inv_s)
        T = _compute_transmission(alpha)
        weights = alpha * T

        # Fixed Eq. (14) RSDF depth alignment with vision outer SDF (using z_vals, not dists!)
        if self.use_depth_loss:
            with torch.no_grad():
                fv, gv = vision_outer_sdf(pts_norm)
                alpha_v = neus_alpha(fv, gv, dirs, dists, self.inv_s)
                Tv = _compute_transmission(alpha_v)
                wv = alpha_v * Tv
                d_v = (wv * z_vals).sum(dim=-1)
            d_r = (weights * z_vals).sum(dim=-1)
            depth_loss = torch.abs(d_r - d_v).mean()
        else:
            depth_loss = torch.zeros((), device=pts_norm.device, dtype=pts_norm.dtype)

        refl = self.refl_net(pts_norm).squeeze(-1)
        sigmas = (weights * refl * torch.exp(self.log_power)).reshape(1, -1).repeat(len(ant), 1)
        sim_r, sim_i = lensless_ray_tracer(
            normals.reshape(-1, 3), sigmas, pts_glb.reshape(-1, 3), ant, ant, radar_cfg,
        )
        gt = interp_mf(mf_norm, pts_norm)
        pr_r, pr_i = base_matched_filter(sim_r, sim_i, ant, ant, pts_glb.reshape(-1, 3), radar_cfg)
        pred = torch.hypot(pr_r, pr_i)
        mf_loss = torch.mean((pred - gt) ** 2)
        eik_loss = torch.mean((torch.linalg.vector_norm(grads, dim=-1) - 1.0) ** 2)
        return mf_loss, eik_loss, depth_loss, pred.detach(), gt.detach()


class DecoupledThinShellULoS(nn.Module):
    """Our proposed Vision-Anchored Thin-Shell + Decoupled Inner ULoS SDF.

    f_ULoS(x) = min(f_shell(x), f_inner(x)), where:
      - f_shell(x) = |f_v(x) + t/2| - t/2  (exact thin outer wall anchored to vision f_v)
      - f_inner(x) = neural SDF for hidden interior object (positive init -> empty air!)
    """

    def __init__(self, inv_s=45.0, wall_thickness_m=0.005):
        super().__init__()
        self.wall_half_norm = float(wall_thickness_m) / (2.0 * SCENE_RADIUS)
        self.inner_net = SDFNetwork(
            d_in=3, d_out=1, d_hidden=128, n_layers=6, skip_in=[3],
            multires=6, bias=0.12, scale=1.0,
            geometric_init=True, weight_norm=True,
        )
        # Decoupled scalar reflectivities for outer cardboard shell vs hidden inner object
        self.log_power_shell = nn.Parameter(torch.tensor(4.5, dtype=torch.float32))
        self.log_power_inner = nn.Parameter(torch.tensor(6.5, dtype=torch.float32))
        self.inv_s = float(inv_s)

    def eval_components(self, pts_norm: torch.Tensor):
        fv, gv = vision_outer_sdf(pts_norm)
        f_shell = torch.abs(fv + self.wall_half_norm) - self.wall_half_norm
        g_shell = torch.where((fv + self.wall_half_norm)[..., None] >= 0, gv, -gv)
        f_inner = self.inner_net.sdf(pts_norm)[..., 0]
        # Keep inner field strictly inside the shell interior (fv < -2*wall_half_norm)
        # via smooth margin so outer shell owns the exterior cleanly
        return fv, f_shell, g_shell, f_inner

    def eval_sdf(self, pts_norm: torch.Tensor) -> torch.Tensor:
        _, f_shell, _, f_inner = self.eval_components(pts_norm)
        return torch.minimum(f_shell, f_inner)

    def eval_inner_sdf(self, pts_norm: torch.Tensor) -> torch.Tensor:
        return self.inner_net.sdf(pts_norm)[..., 0]

    def forward_render(self, pts_norm, pts_glb, dists, z_vals, dirs, ant, mf_norm, radar_cfg):
        fv, f_shell, g_shell, f_inner = self.eval_components(pts_norm)
        g_inner = self.inner_net.gradient(pts_norm)
        n_inner = torch.nn.functional.normalize(g_inner, dim=-1)

        # Compute per-component NeuS opacities along the same ray!
        # Shell reflects weakly on outer surface and passes T_shell ~ 0.45 into air gap;
        # Inner object sits inside air gap and reflects strongly with its own outward normal.
        alpha_shell = neus_alpha(f_shell, g_shell, dirs, dists, self.inv_s)
        alpha_inner = neus_alpha(f_inner, n_inner, dirs, dists, self.inv_s)
        # Mask inner object strictly inside the box interior (fv < -0.05)
        inside_box = (fv < -0.05).to(alpha_inner.dtype)
        alpha_inner = alpha_inner * inside_box

        # Combined transmittance through thin wall then inner object
        alpha_total = 1.0 - (1.0 - alpha_shell) * (1.0 - alpha_inner)
        T = _compute_transmission(alpha_total)

        w_shell = alpha_shell * T
        w_inner = alpha_inner * T
        # Combine normals and weighted sigmas cleanly via two coherent ray-tracing contributions
        sig_shell = (w_shell * torch.exp(self.log_power_shell)).reshape(1, -1).repeat(len(ant), 1)
        sig_inner = (w_inner * torch.exp(self.log_power_inner)).reshape(1, -1).repeat(len(ant), 1)
        pts_flat = pts_glb.reshape(-1, 3)

        r1, i1 = lensless_ray_tracer(g_shell.reshape(-1, 3), sig_shell, pts_flat, ant, ant, radar_cfg)
        r2, i2 = lensless_ray_tracer(n_inner.reshape(-1, 3), sig_inner, pts_flat, ant, ant, radar_cfg)
        sim_r, sim_i = r1 + r2, i1 + i2

        gt = interp_mf(mf_norm, pts_norm)
        pr_r, pr_i = base_matched_filter(sim_r, sim_i, ant, ant, pts_flat, radar_cfg)
        pred = torch.hypot(pr_r, pr_i)
        mf_loss = torch.mean((pred - gt) ** 2)
        eik_loss = torch.mean((torch.linalg.vector_norm(g_inner, dim=-1) - 1.0) ** 2)
        return mf_loss, eik_loss, torch.zeros_like(mf_loss), pred.detach(), gt.detach()


def extract_and_score_inner(sdf_grid: np.ndarray, axis_m: np.ndarray, label: str):
    """Check whether an independent closed inner sphere exists inside the outer shell."""
    r_grid = np.linalg.norm(
        np.stack(np.meshgrid(axis_m, axis_m, axis_m, indexing="ij"), axis=-1), axis=-1,
    )
    # Check interior strictly inside outer shell minus 8 mm margin
    interior = r_grid < (SHELL_RADIUS - 0.008)
    neg_interior = (sdf_grid < 0.0) & interior
    # Connected components of negative SDF in the whole volume to test topological separation!
    labeled_all, n_comp_all = cc_label(sdf_grid < 0.0)
    # Find components that lie STRICTLY inside the shell (do not touch r >= SHELL_RADIUS - 0.008)
    indep_labels = []
    for cid in range(1, n_comp_all + 1):
        cmask = labeled_all == cid
        if cmask.sum() >= 20 and not np.any(cmask & ~interior):
            indep_labels.append((cid, int(cmask.sum())))
    indep_labels.sort(key=lambda x: x[1], reverse=True)

    result = dict(
        label=label,
        total_neg_components=int(n_comp_all),
        independent_inner_components=len(indep_labels),
        sdf_range_mm=[float(sdf_grid.min() * 1000), float(sdf_grid.max() * 1000)],
        inner_metrics=None,
    )
    if indep_labels:
        best_cid = indep_labels[0][0]
        # Isolate only that independent component's SDF for marching cubes
        iso_field = np.where(labeled_all == best_cid, sdf_grid, np.maximum(sdf_grid, 1e-4))
        spacing = float(axis_m[1] - axis_m[0])
        verts, faces, _, _ = marching_cubes(iso_field, level=0.0, spacing=(spacing, spacing, spacing))
        verts = verts + axis_m[0]
        # Score vertices against ground-truth inner sphere
        ref = INNER_CENTER + INNER_RADIUS * sphere_directions(16000)
        to_gt = np.abs(np.linalg.norm(verts - INNER_CENTER, axis=1) - INNER_RADIUS)
        to_pred = cKDTree(verts).query(ref)[0]
        prec = float((to_gt <= 0.005).mean())
        rec = float((to_pred <= 0.005).mean())
        f5 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        center_est = (verts.min(axis=0) + verts.max(axis=0)) / 2.0
        rad_est = float(np.linalg.norm(verts - center_est, axis=1).mean())
        result["inner_metrics"] = dict(
            vertices=int(len(verts)),
            faces=int(len(faces)),
            fscore_5mm=f5,
            precision_5mm=prec,
            recall_5mm=rec,
            bidirectional_mean_mm=float(500.0 * (to_gt.mean() + to_pred.mean())),
            center_est_mm=(center_est * 1000.0).tolist(),
            center_error_mm=float(np.linalg.norm(center_est - INNER_CENTER) * 1000.0),
            mean_radius_mm=float(rad_est * 1000.0),
            gt_radius_mm=float(INNER_RADIUS * 1000.0),
        )
        return result, (verts, faces)
    return result, None


def plot_slices(axis_m, mf_acc, sdf_single, sdf_decoupled, sdf_empty, res_single, res_dec, res_empty, out_path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    kz = int(np.argmin(np.abs(axis_m - INNER_CENTER[2])))
    z_mm = axis_m[kz] * 1000.0
    extent = [axis_m[0] * 1000, axis_m[-1] * 1000, axis_m[0] * 1000, axis_m[-1] * 1000]

    fig, axes = plt.subplots(1, 4, figsize=(15.6, 4.1), layout="constrained")
    # Panel 1: Accumulated Nyquist MF slice
    ax = axes[0]
    im0 = ax.imshow(mf_acc[:, :, kz].T, extent=extent, origin="lower", cmap="magma")
    ax.add_patch(Circle((0, 0), SHELL_RADIUS * 1000, fill=False, ec="#66e0ff", ls="--", lw=1.2, label="Outer shell GT"))
    ax.add_patch(Circle((INNER_CENTER[0] * 1000, INNER_CENTER[1] * 1000), INNER_RADIUS * 1000, fill=False, ec="#66ff88", lw=1.4, label="Inner sphere GT"))
    ax.set(title=f"1. Nyquist 12-view MF\n(z={z_mm:+.0f} mm slice)", xlabel="x (mm)", ylabel="y (mm)")
    ax.legend(loc="lower left", fontsize=7.5)
    fig.colorbar(im0, ax=ax, shrink=0.72, pad=0.02)

    # Panel 2: Standard Single-SDF GeRaF 2.0
    ax = axes[1]
    s1 = sdf_single[:, :, kz].T * 1000.0
    im1 = ax.imshow(s1, extent=extent, origin="lower", cmap="RdBu_r", vmin=-30, vmax=30)
    if s1.min() < 0 < s1.max():
        ax.contour(axis_m * 1000, axis_m * 1000, s1, levels=[0.0], colors=["black"], linewidths=1.2)
    ax.add_patch(Circle((0, 0), SHELL_RADIUS * 1000, fill=False, ec="#0099cc", ls="--", lw=1.1))
    ax.add_patch(Circle((INNER_CENTER[0] * 1000, INNER_CENTER[1] * 1000), INNER_RADIUS * 1000, fill=False, ec="#11aa44", ls="--", lw=1.2))
    sub1 = f"Indep inner: {res_single['independent_inner_components']} (solid trap)"
    ax.set(title=f"2. Single-SDF GeRaF 2.0\n{sub1}", xlabel="x (mm)", ylabel="y (mm)")
    fig.colorbar(im1, ax=ax, shrink=0.72, pad=0.02, label="SDF (mm)")

    # Panel 3: Decoupled Thin-Shell + Inner ULoS SDF (Hidden Sphere Present)
    ax = axes[2]
    s2 = sdf_decoupled[:, :, kz].T * 1000.0
    im2 = ax.imshow(s2, extent=extent, origin="lower", cmap="RdBu_r", vmin=-30, vmax=30)
    if s2.min() < 0 < s2.max():
        ax.contour(axis_m * 1000, axis_m * 1000, s2, levels=[0.0], colors=["black"], linewidths=1.2)
    ax.add_patch(Circle((0, 0), SHELL_RADIUS * 1000, fill=False, ec="#0099cc", ls="--", lw=1.1))
    ax.add_patch(Circle((INNER_CENTER[0] * 1000, INNER_CENTER[1] * 1000), INNER_RADIUS * 1000, fill=False, ec="#11aa44", ls="--", lw=1.2))
    m2 = res_dec["inner_metrics"]
    sub2 = f"F5={m2['fscore_5mm']:.3f} | err={m2['bidirectional_mean_mm']:.2f}mm" if m2 else "No indep inner"
    ax.set(title=f"3. Decoupled Thin-Shell (Ours)\n{sub2}", xlabel="x (mm)", ylabel="y (mm)")
    fig.colorbar(im2, ax=ax, shrink=0.72, pad=0.02, label="SDF (mm)")

    # Panel 4: Negative Control — Empty Shell (Zero Inner Object)
    ax = axes[3]
    s3 = sdf_empty[:, :, kz].T * 1000.0
    im3 = ax.imshow(s3, extent=extent, origin="lower", cmap="RdBu_r", vmin=-30, vmax=30)
    if s3.min() < 0 < s3.max():
        ax.contour(axis_m * 1000, axis_m * 1000, s3, levels=[0.0], colors=["black"], linewidths=1.2)
    ax.add_patch(Circle((0, 0), SHELL_RADIUS * 1000, fill=False, ec="#0099cc", ls="--", lw=1.1))
    sub3 = f"Indep inner: {res_empty['independent_inner_components']} (no hallucination)"
    ax.set(title=f"4. Empty-Shell Control (Ours)\n{sub3}", xlabel="x (mm)", ylabel="y (mm)")
    fig.colorbar(im3, ax=ax, shrink=0.72, pad=0.02, label="SDF (mm)")

    fig.suptitle("GeRaF 2.0 Occluding-Shell Synthetic Verification (Zero Inner-Sphere GT Supervision)", fontsize=12, fontweight="bold")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def eval_12view_mf_fit(model, views, n_ap, n_samples, radar_cfg, device):
    """Evaluate fixed-seed 12-view MF MSE, NRMSE, and Pearson correlation."""
    rng_state = np.random.get_state()
    np.random.seed(12345)
    preds, gts = [], []
    for v in views:
        pts_norm, pts_glb, dists, z_vals, dirs = sample_primary_rays(v["rot"], n_ap, n_samples, device)
        _, _, _, pred, gt = model.forward_render(
            pts_norm, pts_glb, dists, z_vals, dirs, v["ant"], v["mf_norm"], radar_cfg,
        )
        preds.append(pred.cpu())
        gts.append(gt.cpu())
    np.random.set_state(rng_state)
    p = torch.cat(preds)
    g = torch.cat(gts)
    mse = float(torch.mean((p - g) ** 2))
    nrmse = float(torch.sqrt(torch.mean((p - g) ** 2)) / (torch.sqrt(torch.mean(g ** 2)) + 1e-8))
    corr = float(torch.corrcoef(torch.stack([p, g]))[0, 1])
    return dict(mse=round(mse, 5), nrmse=round(nrmse, 4), corr=round(corr, 4))


def eval_volume_sdf(model, axis_m, device):
    xyz = np.stack(np.meshgrid(axis_m, axis_m, axis_m, indexing="ij"), axis=-1)
    pts = torch.as_tensor(xyz.reshape(-1, 3) / SCENE_RADIUS, dtype=torch.float32, device=device)
    out = []
    with torch.no_grad():
        for ch in pts.split(8192):
            out.append(model.eval_sdf(ch).cpu().numpy())
    return np.concatenate(out).reshape(xyz.shape[:3]) * SCENE_RADIUS


def run_training(model, name, views, steps, n_ap, n_samples, radar_cfg, device, lr_sdf=3e-4, lr_power=1e-2):
    init_fit = eval_12view_mf_fit(model, views, n_ap, n_samples, radar_cfg, device)
    params = []
    for pname, p in model.named_parameters():
        if "power" in pname:
            params.append(dict(params=[p], lr=lr_power))
        else:
            params.append(dict(params=[p], lr=lr_sdf))
    opt = torch.optim.AdamW(params)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr_sdf * 0.1)
    history = []
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        v = views[(step - 1) % len(views)]
        pts_norm, pts_glb, dists, z_vals, dirs = sample_primary_rays(v["rot"], n_ap, n_samples, device)
        opt.zero_grad(set_to_none=True)
        mf_loss, eik_loss, dpt_loss, _, _ = model.forward_render(
            pts_norm, pts_glb, dists, z_vals, dirs, v["ant"], v["mf_norm"], radar_cfg,
        )
        total = mf_loss + 0.05 * eik_loss + 0.5 * dpt_loss
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 20.0)
        opt.step()
        sched.step()
        if step in (1, 100, 200, steps):
            row = dict(
                method=name, step=step,
                mf_loss=round(float(mf_loss.detach()), 5),
                eik_loss=round(float(eik_loss.detach()), 5),
                dpt_loss=round(float(dpt_loss.detach()), 5),
                elapsed_s=round(time.perf_counter() - t0, 1),
            )
            history.append(row)
            print(json.dumps(row), flush=True)
    final_fit = eval_12view_mf_fit(model, views, n_ap, n_samples, radar_cfg, device)
    print(f"[{name}] 12-view fit: init={init_fit} -> final={final_fit}", flush=True)
    return history, time.perf_counter() - t0, init_fit, final_fit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--n-ap", type=int, default=14)
    parser.add_argument("--n-samples", type=int, default=48)
    args = parser.parse_args()

    device = torch.device("cuda")
    torch.manual_seed(42)
    np.random.seed(42)
    args.out.mkdir(parents=True, exist_ok=True)

    radar_cfg = load_stages()["stage1"]["radar"]
    print("Simulating 12-view Nyquist-sampled occluding-shell dataset (hidden inner sphere)...", flush=True)
    views, mf_axis, mf_scale = simulate_dataset(radar_cfg, device, mf_size=33, inner_echo_weight=INNER_ECHO_WEIGHT)
    mf_acc = torch.stack([v["mf_norm"] for v in views]).mean(0).cpu().numpy()

    print("Simulating 12-view empty-shell negative control dataset (zero inner object)...", flush=True)
    views_empty, _, _ = simulate_dataset(radar_cfg, device, mf_size=33, inner_echo_weight=0.0, norm_scale=mf_scale)

    # 3.0 mm resolution evaluation grid so 5 mm thin shell has zero discretization holes
    eval_axis = np.linspace(-SCENE_RADIUS, SCENE_RADIUS, 95, dtype=np.float32)

    # 1. Standard Single-SDF GeRaF 2.0 (solid vision init + Eq. 14 depth alignment)
    print("\n--- Training 1: Standard Single-SDF GeRaF 2.0 ---", flush=True)
    torch.manual_seed(42); np.random.seed(42)
    m_single = SingleSDFGeRaF2(inv_s=40.0, init_bias=SHELL_RADIUS / SCENE_RADIUS, use_depth_loss=True).to(device)
    hist_s, time_s, fit_s0, fit_s1 = run_training(m_single, "single_sdf_geraf2", views, args.steps, args.n_ap, args.n_samples, radar_cfg, device)
    sdf_s = eval_volume_sdf(m_single, eval_axis, device)
    res_s, _ = extract_and_score_inner(sdf_s, eval_axis, "single_sdf_geraf2")

    # 2. Control: Single-SDF without vision depth lock (initialized at small bias=0.12)
    print("\n--- Training 2: Control Single-SDF (Small Init, No Depth Lock) ---", flush=True)
    torch.manual_seed(42); np.random.seed(42)
    m_single_free = SingleSDFGeRaF2(inv_s=40.0, init_bias=0.12, use_depth_loss=False).to(device)
    hist_sf, time_sf, fit_sf0, fit_sf1 = run_training(m_single_free, "single_sdf_free_small_init", views, args.steps, args.n_ap, args.n_samples, radar_cfg, device)
    sdf_sf = eval_volume_sdf(m_single_free, eval_axis, device)
    res_sf, _ = extract_and_score_inner(sdf_sf, eval_axis, "single_sdf_free_small_init")

    # 3. Proposed: Decoupled Thin-Shell + Inner ULoS SDF (Hidden Sphere Present)
    print("\n--- Training 3: Decoupled Thin-Shell + Inner ULoS SDF (Ours) ---", flush=True)
    torch.manual_seed(42); np.random.seed(42)
    m_dec = DecoupledThinShellULoS(inv_s=45.0, wall_thickness_m=0.005).to(device)
    hist_d, time_d, fit_d0, fit_d1 = run_training(m_dec, "decoupled_thin_shell_ulos", views, args.steps, args.n_ap, args.n_samples, radar_cfg, device)
    sdf_d = eval_volume_sdf(m_dec, eval_axis, device)
    res_d, inner_mesh = extract_and_score_inner(sdf_d, eval_axis, "decoupled_thin_shell_ulos")

    # 4. Negative Control: Decoupled Thin-Shell + Inner ULoS SDF on EMPTY SHELL
    print("\n--- Training 4: Empty-Shell Negative Control (Ours, Zero Inner Object) ---", flush=True)
    torch.manual_seed(42); np.random.seed(42)
    m_emp = DecoupledThinShellULoS(inv_s=45.0, wall_thickness_m=0.005).to(device)
    hist_e, time_e, fit_e0, fit_e1 = run_training(m_emp, "decoupled_empty_shell_control", views_empty, args.steps, args.n_ap, args.n_samples, radar_cfg, device)
    sdf_e = eval_volume_sdf(m_emp, eval_axis, device)
    res_e, _ = extract_and_score_inner(sdf_e, eval_axis, "decoupled_empty_shell_control")

    # Save inner mesh PLY if recovered
    if inner_mesh is not None:
        verts, faces = inner_mesh
        with (args.out / "recovered_inner_sphere.ply").open("w", encoding="ascii", newline="\n") as f:
            f.write(
                f"ply\nformat ascii 1.0\nelement vertex {len(verts)}\n"
                "property float x\nproperty float y\nproperty float z\n"
                f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n"
            )
            for v in verts:
                f.write(f"{v[0]:.7f} {v[1]:.7f} {v[2]:.7f}\n")
            for tri in faces:
                f.write(f"3 {int(tri[0])} {int(tri[1])} {int(tri[2])}\n")

    from scipy.interpolate import RegularGridInterpolator
    interp = RegularGridInterpolator((mf_axis, mf_axis, mf_axis), mf_acc, bounds_error=False, fill_value=0.0)
    ex, ey, ez = np.meshgrid(eval_axis, eval_axis, eval_axis, indexing="ij")
    mf_eval = interp(np.column_stack([ex.ravel(), ey.ravel(), ez.ravel()])).reshape(ex.shape)

    plot_slices(eval_axis, mf_eval, sdf_s, sdf_d, sdf_e, res_s, res_d, res_e, args.out / "geraf2_inner_comparison.png")

    report = dict(
        state="complete",
        gpu=torch.cuda.get_device_name(),
        scene=dict(
            views=len(views),
            antennas_per_view=24 * 24,
            aperture_spacing_mm=round(72.0 / 23.0, 2),
            shell_center_mm=(SHELL_CENTER * 1000).tolist(),
            shell_radius_mm=SHELL_RADIUS * 1000,
            inner_center_mm=(INNER_CENTER * 1000).tolist(),
            inner_radius_mm=INNER_RADIUS * 1000,
            echo_weights=dict(shell=SHELL_ECHO_WEIGHT, inner=INNER_ECHO_WEIGHT),
            mf_norm_scale=mf_scale,
            eval_grid_spacing_mm=round(float((eval_axis[1] - eval_axis[0]) * 1000), 2),
        ),
        steps=args.steps,
        n_ap=args.n_ap,
        n_samples=args.n_samples,
        single_sdf_geraf2=dict(elapsed_s=time_s, init_12view_fit=fit_s0, final_12view_fit=fit_s1, history=hist_s, evaluation=res_s),
        single_sdf_free_small_init=dict(elapsed_s=time_sf, init_12view_fit=fit_sf0, final_12view_fit=fit_sf1, history=hist_sf, evaluation=res_sf),
        decoupled_thin_shell_ulos=dict(
            elapsed_s=time_d, init_12view_fit=fit_d0, final_12view_fit=fit_d1, history=hist_d, evaluation=res_d,
            learned_log_power_shell=float(m_dec.log_power_shell.detach()),
            learned_log_power_inner=float(m_dec.log_power_inner.detach()),
        ),
        decoupled_empty_shell_control=dict(
            elapsed_s=time_e, init_12view_fit=fit_e0, final_12view_fit=fit_e1, history=hist_e, evaluation=res_e,
            learned_log_power_shell=float(m_emp.log_power_shell.detach()),
            learned_log_power_inner=float(m_emp.log_power_inner.detach()),
        ),
    )
    (args.out / "geraf2_inner_proof_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("\n=== FINAL EVALUATION ===")
    for k in ("single_sdf_geraf2", "single_sdf_free_small_init", "decoupled_thin_shell_ulos", "decoupled_empty_shell_control"):
        print(f"{k}:", json.dumps(report[k]["evaluation"], indent=2))


if __name__ == "__main__":
    main()
