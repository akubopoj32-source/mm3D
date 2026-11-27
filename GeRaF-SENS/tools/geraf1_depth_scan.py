"""Scan a rigid z offset of the learned SDF and reflectivity on the fixed sugar-box aperture."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
import trimesh

from geraf1_offcenter import MODELS, load_stages, radar_dataset
from geraf1_sugar_box import optical_surface, surface_score, upper_surface
from geraf.models.rendering.rf_rendering import GeRaFStage1


OFFSETS_MM = [0, *range(-10, 0, 5), *range(5, 41, 5)]


@torch.no_grad()
def score_rf(model, batch, skip_intermediate=True):
    model.ant_real_list.clear()
    model.ant_imag_list.clear()
    model.ant_chunk_id.clear()
    match = model._matched_filter_prediction
    final = {}

    def cache_only(*args):
        # Each bank updates the simulated ADC cache before matched filtering.
        dummy = batch["sampled_poses_norm"].new_zeros((1, 1))
        return dummy, dummy

    def capture(*args):
        predicted, measured = match(*args)
        final.update(predicted=predicted.cpu().numpy(), measured=measured.cpu().numpy(),
                     inbounds=args[-1].cpu().numpy())
        return predicted, measured

    if skip_intermediate:
        model._matched_filter_prediction = cache_only
    try:
        for _ in range(model.cfg["bank_size"] - 1):
            model(batch, mode="loss")
        model._matched_filter_prediction = capture
        loss = float(model(batch, mode="loss")["mf_loss"])
    finally:
        model._matched_filter_prediction = match

    if not np.isfinite(loss) or not len(final["measured"]):
        raise RuntimeError("Invalid RF loss or empty target samples.")
    return loss, final


def write_report(path, report):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--offsets", type=int, nargs="+", default=OFFSETS_MM,
                        help="Radar-frame z translations in millimetres. Zero is always checked first.")
    parser.add_argument("--ray-grid", type=int,
                        help="Override the ray grid side length for evaluation only.")
    parser.add_argument("--cross-device", action="store_true",
                        help="Record zero-offset drift from the archive when comparing on another GPU.")
    args = parser.parse_args()
    offsets = list(dict.fromkeys([0, *args.offsets]))
    if args.ray_grid is not None and args.ray_grid < 2:
        parser.error("--ray-grid must be at least 2.")
    torch.set_num_threads(2)
    args.out.mkdir(parents=True, exist_ok=True)
    report_path = args.out / "depth_scan.json"
    if report_path.exists():
        parser.error("Use a fresh report directory.")

    start = time.perf_counter()
    training = json.loads((args.case / "training_report.json").read_text(encoding="utf-8"))
    initial_rf = training["initialization_diagnostic"]["repeat_fixed_ray_batches"]
    checkpoint_path = args.case / "geraf1/checkpoint.pth"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    cfg = checkpoint["model_cfg"]
    training_ray_grid = cfg["sample_cfg"]["N_aperture"]
    ray_grid = args.ray_grid if args.ray_grid is not None else training_ray_grid
    sample = dict(cfg["sample_cfg"], N_aperture=ray_grid)
    cfg = dict(cfg, sample_cfg=sample)
    model = MODELS.build(cfg)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.cuda().eval()
    model.update_step(checkpoint["iter"])
    model._stage1_mf_loss = GeRaFStage1._stage1_mf_loss.__get__(model, type(model))

    case_config = load_stages()["stage1"]
    case_config["radar"] = cfg["radar_cfg"]
    frame_names = [path.name for path in (args.case / "rf/process").iterdir() if path.is_dir()]
    if len(frame_names) != 1:
        raise ValueError("The checkpoint must have exactly one RF dataset case.")
    data = radar_dataset(case_config, sample, args.case / "rf", frame_names[0])
    if len(data) != 1:
        raise ValueError("The depth scan expects one aperture.")
    with np.load(args.case / "selected_matched_filter.npz") as saved:
        axes = tuple(saved[f"{axis}_m"] for axis in "xyz")
    reference = optical_surface(args.reference, axes)
    mesh_path = args.case / "geraf1/full_box_mesh.ply"
    mesh = trimesh.load_mesh(mesh_path, process=False)
    if mesh.bounds[1, 2] + max(offsets) / 1000 >= axes[2][-1] + 0.01:
        raise ValueError("The optical evaluation ray origin must be above the translated mesh.")
    front = upper_surface(mesh_path, axes).astype(np.float64)
    shared_xy, front_idx, ref_idx = np.intersect1d(
        xy_indices(front, axes), xy_indices(reference, axes), return_indices=True)
    if not len(shared_xy):
        raise ValueError("Need common XY cells to quantify signed depth bias.")
    depth_mm = 1000 * (front[front_idx, 2] - reference[ref_idx, 2])
    base_geometry = training["metrics"]["GeRaF 1.0 adaptation"]
    np.testing.assert_allclose(surface_score(front, reference)["bidirectional_mean_mm"],
                               base_geometry["bidirectional_mean_mm"], rtol=1e-4 if args.cross_device else 1e-6)

    translation = torch.zeros(3, device="cuda")
    sdf_forward = model.sdf_network.forward
    reflectivity = model.signal_network.get_refelectivness
    model.sdf_network.forward = lambda points: sdf_forward(points - translation)
    model.signal_network.get_refelectivness = lambda points, features: reflectivity(points - translation, features)
    probes = torch.tensor([[-0.12, 0.03, -0.25], [0.04, 0.10, 0.20], [0.13, -0.17, 0.30]], device="cuda")
    with torch.no_grad():
        baseline_sdf = model.sdf_network.sdf(probes)
        baseline_normals = model.sdf_network.gradient(probes).detach()
        baseline_reflectivity = model.signal_network.get_refelectivness(probes, None)
        translation[2] = 0.03 / sample["radius"]
        shifted = probes + translation
        torch.testing.assert_close(model.sdf_network.sdf(shifted), baseline_sdf, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(model.sdf_network.gradient(shifted), baseline_normals, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(model.signal_network.get_refelectivness(shifted, None), baseline_reflectivity)

    report = dict(checkpoint=str(checkpoint_path.resolve()), checkpoint_steps=checkpoint["iter"],
                  reference=str(args.reference.resolve()), chirps=training["preparation"]["chirps"],
                  gpu=torch.cuda.get_device_name(), mask_enabled=False,
                  training_ray_grid=training_ray_grid, evaluation_ray_grid=ray_grid,
                  samples_in_offset_average=len(initial_rf), common_xy_cells=len(shared_xy),
                  rf_recipe="Final bank after a complete simulated ADC refresh on each fixed ray batch",
                  offset_positive="Increasing radar-frame z", geometry_uses_offset_only=True,
                  verified_rigid_sdf_reflectivity_and_gradient=True, state="running", offsets=[])
    write_report(report_path, report)
    unshifted_samples = {}
    archive_drift = []
    for offset in offsets:
        translation[2] = offset / (1000 * sample["radius"])
        rf = []
        for idx, saved_batch in enumerate(initial_rf):
            seed = saved_batch["seed"]
            np.random.seed(seed)
            batch = {key: value.cuda() if torch.is_tensor(value) else value for key, value in data[0].items()}
            batch["loss_mask"] = torch.ones(len(batch["sampled_poses_norm"]), dtype=torch.bool, device="cuda")
            loss, samples = score_rf(model, batch)
            if offset == 0:
                if ray_grid == training_ray_grid:
                    archive_drift.append(dict(seed=seed, loss_delta=loss - saved_batch["after"]))
                    if not args.cross_device:
                        np.testing.assert_allclose(loss, saved_batch["after"], atol=1e-5, rtol=1e-4)
                if idx == 0:
                    full_loss, full = score_rf(model, batch, skip_intermediate=False)
                    np.testing.assert_allclose(loss, full_loss, atol=1e-6, rtol=1e-5)
                    np.testing.assert_allclose(samples["predicted"], full["predicted"], atol=1e-6, rtol=1e-5)
                    report["verified_cache_only_bank_passes"] = True
                unshifted_samples[seed] = (loss, samples)
            zero_loss, base = unshifted_samples[seed]
            np.testing.assert_array_equal(samples["inbounds"], base["inbounds"])
            np.testing.assert_array_equal(samples["measured"], base["measured"])
            rf.append(dict(seed=seed, loss=loss, delta_vs_zero=loss - zero_loss,
                           rays=len(batch["sampled_poses_norm"]),
                           target_points=len(samples["measured"])))

        translated = front + [0, 0, offset / 1000]
        result = dict(offset_mm=offset, mf_l2_mean=float(np.mean([r["loss"] for r in rf])),
                      rf_batches=rf, geometry=surface_score(translated, reference),
                      signed_z_median_mm=float(np.median(depth_mm + offset)),
                      absolute_z_median_mm=float(np.median(np.abs(depth_mm + offset))),
                      mesh_z_bounds_mm=(1000 * mesh.bounds[:, 2] + offset).tolist())
        report["offsets"].append(result)
        report["elapsed_s"] = time.perf_counter() - start
        write_report(report_path, report)
        print(f"{len(report['offsets'])}/{len(offsets)}  z={offset:+3d} mm  "
              f"RF L2={result['mf_l2_mean']:.6f}  F15={result['geometry']['fscore_15mm']:.6f}  "
              f"abs z median={result['absolute_z_median_mm']:.3f} mm", flush=True)

    results = sorted(report["offsets"], key=lambda row: row["offset_mm"])
    report["offsets"] = results
    report["minimizers_mm"] = dict(
        mf_l2=min(results, key=lambda row: row["mf_l2_mean"])["offset_mm"],
        bidirectional_mean=min(results, key=lambda row: row["geometry"]["bidirectional_mean_mm"])["offset_mm"],
        abs_z_median=min(results, key=lambda row: row["absolute_z_median_mm"])["offset_mm"],
        fscore_15mm=max(results, key=lambda row: row["geometry"]["fscore_15mm"])["offset_mm"])
    report["verified_same_targets_and_valid_mask_at_all_offsets"] = True
    if archive_drift:
        report["zero_offset_archive_drift"] = archive_drift
        report["verified_zero_offset_matches_archived_rf_batches"] = all(
            np.isclose(zero[0], archived["after"], rtol=1e-4, atol=1e-5)
            for zero, archived in zip(unshifted_samples.values(), initial_rf, strict=True))
    report["state"] = "complete"
    write_report(report_path, report)
    print(json.dumps(report["minimizers_mm"]), flush=True)


def xy_indices(points, axes):
    step = [axis[1] - axis[0] for axis in axes[:2]]
    x, y = np.rint((points[:, :2] - [axis[0] for axis in axes[:2]]) / step).astype(int).T
    return x * len(axes[1]) + y


if __name__ == "__main__":
    main()
