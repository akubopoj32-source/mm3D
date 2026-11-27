"""Run a single-aperture GeRaF 1.0 pilot on real MITO sugar-box data."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.signal import resample_poly
from scipy.spatial import cKDTree
import torch
import trimesh

from geraf1_offcenter import SEED, export_full_box, make_configuration, mf_baseline, train
from geraf.models.model_utils.matched_filter import base_matched_filter

ADC_STRIDE = 8
ADC_CHUNK_VOXELS = 4096
FSCORE_THRESHOLD_MM = 15


def aperture_subset(positions, aperture_side):
    xy = positions[:, :2]
    low = xy.min(0)
    cell = np.minimum(((xy - low) / (xy.max(0) - low) * aperture_side).astype(int), aperture_side - 1)
    groups = cell[:, 0] * aperture_side + cell[:, 1]
    rng = np.random.default_rng(SEED)
    return np.sort(np.array([rng.choice(np.flatnonzero(groups == k)) for k in np.unique(groups)]))


@torch.no_grad()
def matched_volume(real, imag, tx, rx, axes, radar):
    tensors = [torch.as_tensor(np.ascontiguousarray(data), device="cuda", dtype=torch.float32)
               for data in (real, imag, tx, rx)]
    xyz = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    points = torch.as_tensor(xyz.reshape(-1, 3), device="cuda", dtype=torch.float32)
    volumes = []
    for block in points.split(ADC_CHUNK_VOXELS):
        r, i = base_matched_filter(*tensors, block, radar)
        volumes.append(torch.complex(r, i).cpu().numpy())
    return np.concatenate(volumes).reshape(xyz.shape[:3])


def prepare(input_dir, out, aperture_side, chirp_count=None, augment_from=None):
    source = json.loads((input_dir / "conversion_report.json").read_text(encoding="utf-8"))
    source_frame = input_dir / "rf/process" / source["object_name"] / "mf/0_0_0"
    source_tx = np.load(source_frame / "tpos.npy", mmap_mode="r")
    source_rx = np.load(source_frame / "rpos.npy", mmap_mode="r")
    available = len(source_tx) // 4
    control_power = None
    if augment_from is not None:
        with np.load(augment_from / "selected_matched_filter.npz") as control:
            previous = control["chirps"]
        strata = np.linspace(0, available, len(previous) + 1, dtype=int)
        if (not len(previous) or np.any(np.diff(strata) < 2) or
                np.any(previous < strata[:-1]) or np.any(previous >= strata[1:])):
            raise ValueError("The control must have one chirp per acquisition-order stratum with room to add one.")
        extra = np.random.default_rng(SEED + 1).integers(strata[:-1], strata[1:] - 1)
        extra += extra >= previous
        chirps = np.sort(np.concatenate([previous, extra]))
        control = json.loads((augment_from / "training_report.json").read_text(encoding="utf-8"))
        control_power = control["preparation"]["radar_cfg"]["trans_power"]
        if not np.isfinite(control_power) or control_power <= 0:
            raise ValueError("The control must have a positive, finite amplitude scale.")
        sampling = dict(method="one additional chirp per original acquisition-order stratum",
                        previous_count=len(previous), extra_seed=SEED + 1)
    elif chirp_count is None:
        chirps = aperture_subset(source_tx[::4], aperture_side)
        sampling = dict(method="one random chirp per XY aperture cell", cells_per_side=aperture_side)
    else:
        if not 1 <= chirp_count <= available:
            raise ValueError(f"Chirp count must be between 1 and {available}.")
        strata = np.linspace(0, available, chirp_count + 1, dtype=int)
        chirps = np.random.default_rng(SEED).integers(strata[:-1], strata[1:])
        sampling = dict(method="one random chirp per acquisition-order stratum")
    selection = (4 * chirps[:, None] + np.arange(4)).ravel()
    tx, rx = source_tx[selection], source_rx[selection]
    original = [np.load(source_frame / f"adc{suffix}.npy", mmap_mode="r")[selection] for suffix in ("r", "i")]
    real, imag = [resample_poly(component, 1, ADC_STRIDE, axis=1, padtype="line") for component in original]
    radar = dict(source["radar_cfg"], numADCSample=real.shape[1], sub_adc=1,
                 adcSampleRate=source["radar_cfg"]["adcSampleRate"] / ADC_STRIDE)
    with np.load(input_dir / "matched_filter.npz") as record:
        axes = tuple(record[f"{axis}_m"] for axis in "xyz")
        full_aperture_amplitude = np.abs(record["mf_complex"])
    corners = np.array(np.meshgrid(*[axis[[0, -1]] for axis in axes], indexing="ij")).reshape(3, -1).T
    max_round_trip = np.max(np.linalg.norm(tx[:, None] - corners, axis=-1) +
                            np.linalg.norm(rx[:, None] - corners, axis=-1)) + 0.15
    max_beat = max_round_trip * radar["As_sci"] / 2.9979
    if max_beat >= radar["adcSampleRate"] / 2:
        raise ValueError("The decimated sample rate is too low for these antenna and scene bounds.")
    print(f"Recomputing supervision from {len(chirps)} chirps, {len(tx)} antenna pairs "
          f"and {real.shape[1]} ADC samples per pair", flush=True)
    start = time.perf_counter()
    volume = matched_volume(real, imag, tx, rx, axes, radar)
    amplitude = np.abs(volume)
    measured_p99 = float(np.quantile(amplitude, 0.99))
    assert np.isfinite(amplitude).all() and measured_p99 > 0
    radar["trans_power"] = control_power if control_power is not None else measured_p99

    # Compare decimated samples to the same antennas before decimation on a coarser probe grid.
    probe = tuple(axis[::4] for axis in axes)
    original_amplitude = np.abs(matched_volume(*original, tx, rx, probe, source["radar_cfg"]))
    sparse_amplitude = amplitude[::4, ::4, ::4]
    decimation_corr = np.corrcoef(original_amplitude.ravel(), sparse_amplitude.ravel())[0, 1]
    mf_corr = np.corrcoef(full_aperture_amplitude.ravel(), amplitude.ravel())[0, 1]
    peak = [float(axis[i] * 1000) for axis, i in zip(axes, np.unravel_index(amplitude.argmax(), amplitude.shape))]
    rf_root = out / "rf"
    frame = rf_root / "process" / source["object_name"] / "mf/0_0_0"
    frame.mkdir(parents=True)
    for name, data in (("tpos", tx), ("rpos", rx), ("adcr", real), ("adci", imag),
                       ("rotation", np.load(source_frame / "rotation.npy"))):
        np.save(frame / f"{name}.npy", data)
    amplitude.tofile(frame / "sarimage.bin")
    np.save(frame.parent.parent / f"{source['object_name']}.npy", amplitude)
    np.savez_compressed(out / "selected_matched_filter.npz", chirps=chirps, mf_complex=volume,
                        x_m=axes[0], y_m=axes[1], z_m=axes[2])
    report = dict(
        chirps=len(chirps), antenna_pairs=len(tx), sampling=sampling,
        adc_polyphase_decimation=ADC_STRIDE, max_roi_beat_hz=float(max_beat),
        adc_nyquist_hz=radar["adcSampleRate"] / 2, fc_start_ghz=radar["fc_start"] / 10,
        selected_mf_peak_mm=peak, original_mf_peak_mm=source["metrics"]["mf_peak_mm"],
        decimation_amplitude_correlation_on_probe=float(decimation_corr),
        full_to_sampled_aperture_amplitude_correlation=float(mf_corr),
        mf_seconds=time.perf_counter() - start, radar_cfg=radar, mf_shape=list(amplitude.shape),
        measured_amplitude_p99=measured_p99,
    )
    return rf_root, source, radar, axes, report


def upper_surface(mesh_path, axes):
    import open3d as o3d

    mesh = trimesh.load_mesh(mesh_path, process=False)
    if not len(mesh.faces):
        raise ValueError(f"Expected a triangle mesh at {mesh_path}.")
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.asarray(mesh.vertices), dtype=o3d.core.Dtype.Float32),
                        o3d.core.Tensor(np.asarray(mesh.faces), dtype=o3d.core.Dtype.UInt32))
    x, y = np.meshgrid(*axes[:2], indexing="ij")
    rays = np.zeros((x.size, 6), dtype=np.float32)
    rays[:, 0], rays[:, 1] = x.ravel(), y.ravel()
    rays[:, 2], rays[:, 5] = axes[2][-1] + 0.01, -1.0
    hits = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
    valid = np.isfinite(hits)
    front = rays[valid, :3].copy()
    front[:, 2] -= hits[valid]
    return front


def optical_surface(path, axes):
    points = np.loadtxt(path, skiprows=7, usecols=(0, 1, 2))
    xy = np.rint((points[:, :2] - [axes[0][0], axes[1][0]]) /
                 [axes[0][1] - axes[0][0], axes[1][1] - axes[1][0]]).astype(int)
    height = np.full((len(axes[0]), len(axes[1])), -np.inf)
    np.maximum.at(height, (xy[:, 0], xy[:, 1]), points[:, 2])
    ix, iy = np.where(np.isfinite(height))
    return np.column_stack((axes[0][ix], axes[1][iy], height[ix, iy]))


def surface_score(points, reference):
    if len(points) == 0:
        return None
    forward = cKDTree(reference).query(points)[0] * 1000
    backward = cKDTree(points).query(reference)[0] * 1000
    precision = float((forward <= FSCORE_THRESHOLD_MM).mean())
    recall = float((backward <= FSCORE_THRESHOLD_MM).mean())
    return dict(
        visible_points=len(points), precision_15mm=precision, recall_15mm=recall,
        fscore_15mm=2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        bidirectional_mean_mm=float((forward.mean() + backward.mean()) / 2),
        reference_to_surface_median_mm=float(np.median(backward)),
    )


def plot_surfaces(reference, estimates, scores, axes, path):
    import matplotlib.pyplot as plt

    fig, panels = plt.subplots(2, 3, figsize=(10.3, 6.8), layout="constrained")
    for column, (name, points) in enumerate((("Optical reference", reference), *estimates.items())):
        subtitle = (
            f"F-score @ 15 mm = {scores[name]['fscore_15mm']:.3f}" if scores.get(name)
            else "No visible mesh" if column else ""
        )
        panels[0, column].set_title("\n".join(filter(None, (name, subtitle))), fontsize=11)
        for row, (coordinate, label) in enumerate(((1, "y"), (2, "z"))):
            panel = panels[row, column]
            if column:
                panel.scatter(reference[:, 0] * 1000, reference[:, coordinate] * 1000,
                              s=9, facecolors="none", edgecolors="#946653", linewidths=0.85)
            panel.scatter(points[:, 0] * 1000, points[:, coordinate] * 1000,
                          s=5, color="#13668B", linewidths=0, alpha=0.7)
            panel.set(xlabel="Radar x (mm)", ylabel=f"Radar {label} (mm)",
                      xlim=1000 * axes[0][[0, -1]], ylim=1000 * axes[coordinate][[0, -1]])
            panel.set_aspect("equal")
            panel.grid(alpha=0.18)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--aperture-side", type=int, default=8)
    sampling = parser.add_mutually_exclusive_group()
    sampling.add_argument("--chirps", type=int, help="Stratify this many chirps in acquisition order.")
    sampling.add_argument("--augment-from", type=Path,
                          help="Double a prior stratified sample while retaining its amplitude scale.")
    parser.add_argument("--ray-aperture", type=int, default=10)
    parser.add_argument("--bank-size", type=int, default=2)
    args = parser.parse_args()
    if min(args.aperture_side, args.ray_aperture, args.bank_size) < 2 or args.steps < 1:
        parser.error("Choose at least two cells or banks and a positive training budget.")
    if not torch.cuda.is_available():
        parser.error("CUDA is required.")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("Use a fresh output directory.")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    rf_root, source, radar, axes, preparation = prepare(
        args.input, args.out, args.aperture_side, args.chirps, args.augment_from)
    config, model, scene = make_configuration(args.steps)
    scene.update(source["sample_cfg"])
    scene.update(N_aperture=args.ray_aperture, bank_size=args.bank_size)
    config["radar"] = model["radar_cfg"] = radar
    normalization = ("Measured MF divided by the control run's fixed amplitude scale."
                     if args.augment_from else "Measured MF divided by its 99th percentile before forming training loss.")
    report = dict(gpu=torch.cuda.get_device_name(), steps=args.steps, seed=SEED,
                  data="MITO real sugar-box LOS", training_apertures=1, preparation=preparation,
                  ray_aperture=scene["N_aperture"], antenna_banks=scene["bank_size"],
                  normalization=normalization,
                  comparison="Frontmost z for each 5 mm XY grid cell. No post-hoc registration.")
    report_path = args.out / "training_report.json"
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    report["training"] = train(config, model, scene, rf_root, args.out, args.steps,
                               torch.device("cuda"), source["object_name"])
    report["geraf_mesh"] = export_full_box(args.out, scene)
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    report["mf_baseline"] = mf_baseline(rf_root, scene, args.out, source["object_name"])
    reference = optical_surface(args.reference, axes)
    learn_mesh = args.out / "geraf1/full_box_mesh.ply"
    estimates = {
        "Matched filter + Poisson": upper_surface(args.out / "mf_baseline.ply", axes),
        "GeRaF 1.0 adaptation": upper_surface(learn_mesh, axes) if learn_mesh.is_file() else np.empty((0, 3)),
    }
    report["optical_visible_points"] = len(reference)
    report["metrics"] = {name: surface_score(points, reference) for name, points in estimates.items()}
    payload = json.dumps(report, indent=2, allow_nan=False)
    report_path.write_text(payload + "\n", encoding="utf-8")
    plot_surfaces(reference, estimates, report["metrics"], axes, args.out / "visible_surface_comparison.png")
    print(payload, flush=True)


if __name__ == "__main__":
    main()
