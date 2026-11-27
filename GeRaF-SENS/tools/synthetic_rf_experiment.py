"""Reconstruct a known sphere, optionally with a simplified occluding shell."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch
import trimesh

from smoke_test_geraf import DATASETS, ROOT, grid_num, load_stages, train_neus, train_rf
from geraf.models.model_utils.matched_filter import base_matched_filter
from geraf.models.model_utils.ray_tracer import lensless_ray_tracer

SCENE_RADIUS = 0.14
CENTER = np.array([0.033, -0.024, 0.014])
TARGET_RADIUS = 0.042
SHELL_RADIUS = 0.060
INNER_CENTER = np.array([0.019, -0.012, 0.007])
INNER_RADIUS = 0.023


def sphere_directions(count):
    index = np.arange(count) + 0.5
    z = 1 - 2 * index / count
    phase = np.pi * (3 - np.sqrt(5)) * index
    xy = np.sqrt(1 - z*z)
    return np.column_stack((xy * np.cos(phase), xy * np.sin(phase), z))


def antenna_plane(azimuth, elevation):
    outward = np.array([np.cos(azimuth) * np.cos(elevation),
                        np.sin(azimuth) * np.cos(elevation), np.sin(elevation)])
    x_axis = -outward
    y_axis = np.cross([0.0, 0.0, 1.0], x_axis)
    y_axis /= np.linalg.norm(y_axis)
    z_axis = np.cross(x_axis, y_axis)
    aperture = np.linspace(-0.04, 0.04, 8)
    u, v = np.meshgrid(aperture, aperture)
    antenna = 0.42 * outward + u.ravel()[:, None] * y_axis + v.ravel()[:, None] * z_axis
    return antenna.astype(np.float32), np.column_stack((x_axis, y_axis, z_axis))


def simulate_radar(root, config, device, steps, with_shell):
    sample_period = 0.007
    sample_cfg = dict(config["sample_cfg"], bound=[-SCENE_RADIUS, SCENE_RADIUS] * 3,
                      radius=SCENE_RADIUS, sample_res=[0.004] * 3,
                      mf_res=[sample_period] * 3, N_aperture=10, N_samples=24,
                      N_samples_tgt=32, anneal_end=steps, freeze_inv_s_step=0)
    radar_cfg = config["radar"]
    size = grid_num(SCENE_RADIUS, -SCENE_RADIUS, sample_period)
    axis = np.linspace(-SCENE_RADIUS, SCENE_RADIUS, size, dtype=np.float32)
    xyz = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1)
    voxels = torch.as_tensor(xyz.reshape(-1, 3), device=device)
    normals_np = sphere_directions(3072)
    normals = torch.as_tensor(normals_np, dtype=torch.float32, device=device)
    surface_specs = [(CENTER, TARGET_RADIUS, 48.0)]
    if with_shell:
        # Effective echo weights for the opaque-to-RGB shell and the attenuated inner echo.
        surface_specs = [(np.zeros(3), SHELL_RADIUS, 18.0), (INNER_CENTER, INNER_RADIUS, 30.0)]
    surfaces = [
        (torch.as_tensor(center + radius * normals_np, dtype=torch.float32, device=device), weight)
        for center, radius, weight in surface_specs
    ]
    views = [(angle * np.pi / 4, (0.0, 0.45, 0.0, -0.45)[angle % 4])
             for angle in range(8)]
    object_dir = root / "rf" / "process" / "synthetic"
    accumulated = np.zeros((size, size, size), dtype=np.float32)
    with torch.no_grad():
        for index, (azimuth, elevation) in enumerate(views):
            positions, rotation = antenna_plane(azimuth, elevation)
            antenna = torch.as_tensor(positions, device=device)
            echoes = []
            for points, weight in surfaces:
                sigmas = torch.full((len(antenna), len(points)), weight, device=device)
                echoes.append(lensless_ray_tracer(normals, sigmas, points, antenna, antenna, radar_cfg))
            real = sum(echo[0] for echo in echoes)
            imag = sum(echo[1] for echo in echoes)
            sar = []
            for chunk in voxels.split(8192):
                real_image, imag_image = base_matched_filter(real, imag, antenna, antenna, chunk, radar_cfg)
                sar.append(torch.hypot(real_image, imag_image).cpu().numpy())
            volume = np.concatenate(sar).reshape(accumulated.shape)
            volume *= radar_cfg["trans_power"] * radar_cfg["sub_adc"]
            assert np.isfinite(volume).all() and volume.max() > 0
            frame = object_dir / "mf" / f"{index}_{index * 45}_0"
            frame.mkdir(parents=True, exist_ok=True)
            volume.tofile(frame / "sarimage.bin")
            np.save(frame / "tpos.npy", positions)
            np.save(frame / "rpos.npy", positions)
            np.save(frame / "rotation.npy", rotation.astype(np.float32))
            np.save(frame / "adcr.npy", real.cpu().numpy())
            np.save(frame / "adci.npy", imag.cpu().numpy())
            accumulated += volume
            print(f"Simulated RF view {index + 1}/{len(views)}", flush=True)
    np.save(object_dir / "synthetic.npy", accumulated)
    dataset_cfg = dict(config["train_dataloader"]["dataset"], data_root=str(root / "rf"),
                       object_name="synthetic", sample_cfg=sample_cfg)
    return sample_cfg, DATASETS.build(dataset_cfg)


def score_surface(mesh, truth_center, truth_radius):
    predicted, _ = trimesh.sample.sample_surface(mesh, 32000, seed=42)
    reference = truth_center + truth_radius * sphere_directions(32000)
    to_truth = np.abs(np.linalg.norm(predicted - truth_center, axis=1) - truth_radius)
    to_mesh = cKDTree(predicted).query(reference)[0]
    center = mesh.bounds.mean(axis=0)
    precision, recall = [(dist <= 0.005).mean() for dist in (to_truth, to_mesh)]
    return dict(
        predicted_to_gt_mean_mm=float(1000 * to_truth.mean()),
        gt_to_predicted_mean_mm=float(1000 * to_mesh.mean()),
        bidirectional_mean_mm=float(500 * (to_truth.mean() + to_mesh.mean())),
        bbox_center_mm=(1000 * center).tolist(),
        bbox_center_error_mm=float(1000 * np.linalg.norm(center - truth_center)),
        fscore_5mm=float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0,
    )


def score_scene(path, with_shell):
    if not path.is_file():
        return None
    mesh = trimesh.load_mesh(path, process=False)
    if not with_shell:
        return score_surface(mesh, CENTER, TARGET_RADIUS)
    components = sorted(mesh.split(only_watertight=False), key=lambda part: part.area, reverse=True)
    inner = [part for part in components[1:] if part.is_watertight
             and np.linalg.norm(part.vertices, axis=1).max() < SHELL_RADIUS - 0.005]
    return dict(
        components=len(components),
        outer=score_surface(components[0], np.zeros(3), SHELL_RADIUS),
        inner=score_surface(inner[0], INNER_CENTER, INNER_RADIUS) if inner else None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "work_dirs/offcenter_sphere")
    parser.add_argument("--rf-steps", type=int, default=200)
    parser.add_argument("--rgb-steps", type=int, default=250)
    parser.add_argument("--scene", choices=["sphere", "shell"], default="sphere")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("The RF simulator requires a CUDA-enabled PyTorch build and both GeRaF operators.")
    if args.rf_steps < 1 or args.rgb_steps < 1:
        parser.error("Step counts must be positive.")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("Use an empty output directory for a new experiment.")
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_num_threads(2)
    stages = load_stages()
    with_shell = args.scene == "shell"
    sample_cfg, dataset = simulate_radar(args.out, stages["stage1"], device, args.rf_steps, with_shell)
    center, radius = (np.zeros(3), SHELL_RADIUS) if with_shell else (CENTER, TARGET_RADIUS)
    truth = trimesh.creation.icosphere(subdivisions=4, radius=radius)
    truth.apply_translation(center)
    truth.export(args.out / "reference.ply")
    if with_shell:
        inner = trimesh.creation.icosphere(subdivisions=4, radius=INNER_RADIUS)
        inner.apply_translation(INNER_CENTER)
        inner.export(args.out / "reference_inner.ply")
    print("Training the visual SDF", flush=True)
    vision = train_neus(stages["neus"], args.out, device, SCENE_RADIUS, center, radius, args.rgb_steps)
    losses, surfaces = train_rf(stages, sample_cfg, lambda i: dataset[i % len(dataset)],
                                args.out, device, steps=args.rf_steps)
    scores = {name: score_scene(args.out / f"rf_{name}" / "mesh.ply", with_shell) for name in surfaces}
    scores["vision"] = score_scene(args.out / "mesh.ply", with_shell)
    report = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  seed=42, radar_views=len(dataset), antennas_per_view=64,
                  scene="simplified occluding shell" if with_shell else "off-center sphere, no occluder",
                  target_center_m=center.tolist(), target_radius_m=radius,
                  rf_steps_per_stage=args.rf_steps, view_sdf=vision, rf_losses=losses,
                  rf_surfaces=surfaces, geometry_metrics=scores)
    if with_shell:
        report["inner_target"] = dict(center_m=INNER_CENTER.tolist(), radius_m=INNER_RADIUS,
                                      outer_echo_weight=18.0, inner_echo_weight=30.0,
                                      separation_margin_m=0.005)
    output = json.dumps(report, indent=2)
    (args.out / "experiment_report.json").write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
