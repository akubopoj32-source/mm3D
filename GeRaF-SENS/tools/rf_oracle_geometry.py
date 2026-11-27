"""Test fixed analytic shell geometry in the GeRaF stage-2 radar renderer."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from rf_depth_ablation import parameter_digest
from smoke_test_geraf import DATASETS, MODELS, load_stages
from synthetic_rf_experiment import base_matched_filter, grid_num
from geraf.models.rendering.rf_rendering import _compute_transmission


class AnalyticShellSDF(nn.Module):
    """Use an analytic SDF and normals with shared frozen reflection features."""

    def __init__(self, feature_network, geometry, nested, sample_cfg):
        super().__init__()
        self.feature_network = feature_network
        bounds = np.asarray(sample_cfg["bound"]).reshape(3, 2)
        pivot = bounds.mean(axis=1)
        scale = sample_cfg["radius"]
        self.register_buffer("outer_center", torch.tensor(
            (geometry["target_center_m"] - pivot) / scale, dtype=torch.float32))
        self.register_buffer("inner_center", torch.tensor(
            (geometry["inner_target"]["center_m"] - pivot) / scale, dtype=torch.float32))
        self.outer_radius = geometry["target_radius_m"] / scale
        self.inner_radius = geometry["inner_target"]["radius_m"] / scale
        self.nested = nested

    def fields(self, points):
        outer_vec = points - self.outer_center
        inner_vec = points - self.inner_center
        outer = torch.linalg.vector_norm(outer_vec, dim=-1, keepdim=True) - self.outer_radius
        inner = torch.linalg.vector_norm(inner_vec, dim=-1, keepdim=True) - self.inner_radius
        return outer, inner, outer_vec, inner_vec

    def sdf(self, points):
        outer, inner, _, _ = self.fields(points)
        return torch.maximum(outer, -inner) if self.nested else outer

    def forward(self, points):
        features = self.feature_network(points)[..., 1:]
        return torch.cat((self.sdf(points), features), dim=-1)

    def gradient(self, points):
        outer, inner, outer_vec, inner_vec = self.fields(points)
        outer_gradient = torch.nn.functional.normalize(outer_vec, dim=-1)
        if not self.nested:
            return outer_gradient
        inner_gradient = -torch.nn.functional.normalize(inner_vec, dim=-1)
        return torch.where(outer >= -inner, outer_gradient, inner_gradient)


def load_views(run, model_cfg, device, seed):
    cfg = dict(load_stages()["stage1"]["train_dataloader"]["dataset"],
               data_root=str(run / "rf"), object_name="synthetic",
               radar_cfg=model_cfg["radar_cfg"], sample_cfg=model_cfg["sample_cfg"])
    dataset = DATASETS.build(cfg)
    views = []
    np.random.seed(seed)
    for index in range(len(dataset)):
        batch = dataset[index]
        views.append({name: value.to(device) if torch.is_tensor(value) else value
                      for name, value in batch.items()})
    return views


def make_model(config, base_checkpoint, geometry, nested, device, seed):
    torch.manual_seed(seed)
    model = MODELS.build(config)
    model.load_state_dict(deepcopy(base_checkpoint["model"]), strict=False)
    model.ant_real_list.clear()
    model.ant_imag_list.clear()
    model.ant_chunk_id.clear()
    model.sdf_network = AnalyticShellSDF(model.sdf_network, geometry, nested, config["sample_cfg"])
    model.requires_grad_(False)
    model.signal_network.requires_grad_(True)
    model.to(device).train()
    model.update_step(config["sample_cfg"]["anneal_end"])
    return model


def fit_reflection(model, views, train_indices, steps):
    optimizer = torch.optim.Adam(model.signal_network.parameters(), lr=0.003)
    losses = []
    for index in range(steps):
        optimizer.zero_grad(set_to_none=True)
        mf_loss = model(views[train_indices[index % len(train_indices)]], mode="loss")["mf_loss"]
        if not torch.isfinite(mf_loss):
            raise RuntimeError(f"Non-finite reflection-fit loss on update {index + 1}.")
        mf_loss.backward()
        optimizer.step()
        losses.append(float(mf_loss.detach()))
    return losses


@torch.no_grad()
def evaluate(model, views, probe_points):
    model.eval()
    volumes, sampled_losses, waveforms = [], [], []
    for batch in views:
        name = batch["data_name"]
        # Refresh every antenna bank at the final reflection parameters.
        for _ in range(model.cfg["bank_size"]):
            losses = model(batch, mode="loss")
        sampled_losses.append(float(losses["mf_loss"]))
        tx, rx = batch["t_pos"], batch["r_pos"]
        real = torch.empty((len(tx), model.radar_cfg["numADCSample"]), device=tx.device)
        imag = torch.empty_like(real)
        for bank, indices in enumerate(model.generate_series(len(tx), model.cfg["bank_size"])):
            real[indices] = model.ant_real_list[name][bank].to(real)
            imag[indices] = model.ant_imag_list[name][bank].to(imag)
        magnitude = []
        for points in probe_points.split(8192):
            r, i = base_matched_filter(real, imag, tx, rx, points, model.radar_cfg)
            magnitude.append(torch.hypot(r, i).cpu().numpy())
        volumes.append(np.concatenate(magnitude))
        waveforms.append(torch.complex(real, imag).cpu().numpy())
    return np.stack(volumes), sampled_losses, np.stack(waveforms)


def region_metrics(estimate, target, masks, indices):
    estimate, target = estimate[indices], target[indices]
    metrics = {}
    for name, mask in masks.items():
        observed, predicted = target[:, mask], estimate[:, mask]
        error = predicted - observed
        rmse = np.sqrt(np.mean(error**2))
        metrics[name] = dict(
            rmse=float(rmse), nrmse=float(rmse / np.sqrt(np.mean(observed**2))),
            mae=float(np.mean(np.abs(error))), observed_mean=float(observed.mean()),
            predicted_mean=float(predicted.mean()), voxels_per_view=int(mask.sum()),
        )
    return metrics


def metrics_delta(first, second):
    return {region: float(second[region]["nrmse"] - first[region]["nrmse"]) for region in first}


def fit_global_gain(prediction, observation, fit_indices):
    p = prediction[fit_indices].astype(np.float64)
    o = observation[fit_indices].astype(np.float64)
    energy = np.sum(p * p)
    return max(0.0, float(np.sum(p * o) / energy)) if energy else 0.0


@torch.no_grad()
def transmission_profile(model, views, view_indices, band_m):
    result = {"inner_surface_band": [[], []], "outer_surface_band": [[], []]}
    sdf = model.sdf_network
    scale = model.cfg["radius"]
    for index in view_indices:
        batch = views[index]
        frame = model._apply_loss_mask(model._extract_batch_inputs(batch), batch["loss_mask"])
        points = frame["sampled_poses_norm"]
        with torch.amp.autocast("cuda", dtype=torch.float16):
            alpha, _, _, _, _ = model.compute_sdf_alpha(
                sdf, model.deviation_network, points, frame["dists"], frame["dirs"],
                model.get_anneal_val(model.step), model.step,
            )
        trans = _compute_transmission(alpha)
        outer, inner, _, _ = sdf.fields(points)
        masks = (outer.squeeze(-1).abs() * scale <= band_m,
                 inner.squeeze(-1).abs() * scale <= band_m)
        for selected in model.generate_series(frame["n_ant"], model.cfg["bank_size"]):
            previous, current = model._calibrate_transmission(points, selected, frame["r_pos_norm"])
            calibrated = trans - previous + current
            for key, mask in zip(("outer_surface_band", "inner_surface_band"), masks):
                result[key][0].append(calibrated[:, mask].cpu().numpy().ravel())
                result[key][1].append(alpha[mask].cpu().numpy().ravel())
    return {key: dict(
        transmittance_quantiles=np.quantile(np.concatenate(t), [0.1, 0.5, 0.9]).tolist(),
        alpha_quantiles=np.quantile(np.concatenate(a), [0.1, 0.5, 0.9]).tolist(),
        samples=int(sum(len(part) for part in t)),
    ) for key, (t, a) in result.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Saved occluding-shell experiment.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=300,
                        help="Reflection optimizer updates. Use zero to fit only the post-render gain.")
    parser.add_argument("--dense-rays", action="store_true")
    parser.add_argument("--unit-echo-transmission", action="store_true",
                        help="Use T=1 in stage-2 echo amplitudes, including cached antenna banks.")
    args = parser.parse_args()
    if not torch.cuda.is_available() or args.steps < 0:
        parser.error("CUDA and a nonnegative fit budget are required.")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("--out must be an empty or new directory.")

    device = torch.device("cuda")
    torch.set_num_threads(2)
    run = args.run.resolve()
    geometry = json.loads((run / "experiment_report.json").read_text(encoding="utf-8"))
    stage1 = torch.load(run / "rf_stage1/checkpoint.pth", map_location="cpu", weights_only=True)
    stage2 = torch.load(run / "rf_stage2/checkpoint.pth", map_location="cpu", weights_only=True)
    config = deepcopy(stage2["model_cfg"])
    config.update(tgt_sdf_ckpt_path=str(run / "vision_smoke.pth"),
                  with_depth_regression=0.0, with_grad_regression=0.0)
    sample_cfg = config["sample_cfg"]
    if args.dense_rays:
        sample_cfg.update(N_aperture=20, N_samples=48, N_samples_tgt=64)
    radar_cfg = config["radar_cfg"]
    views = load_views(run, config, device, seed=42)
    holdout = [1, 6]
    training = [index for index in range(len(views)) if index not in holdout]
    bound = np.asarray(sample_cfg["bound"]).reshape(3, 2)
    axes = [np.linspace(lo, hi, grid_num(hi, lo, step), dtype=np.float32)
            for (lo, hi), step in zip(bound, sample_cfg["mf_res"])]
    xyz = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    coords = xyz.reshape(-1, 3)
    probe = torch.as_tensor(coords, device=device)
    views_dir = run / "rf/process/synthetic/mf"
    scale = radar_cfg["trans_power"] * radar_cfg["sub_adc"]
    observed = np.stack([np.fromfile(views_dir / v["data_name"] / "sarimage.bin",
                                     dtype=np.float32) / scale for v in views])
    outer_dist = np.linalg.norm(coords - np.array(geometry["target_center_m"]), axis=-1)
    inner = geometry["inner_target"]
    inner_dist = np.linalg.norm(coords - np.array(inner["center_m"]), axis=-1)
    outer = np.abs(outer_dist - geometry["target_radius_m"]) <= 0.007
    masks = dict(
        inner_neighborhood=(inner_dist <= inner["radius_m"] + 0.007) & ~outer,
        inner_surface_band=(np.abs(inner_dist - inner["radius_m"]) <= 0.007) & ~outer,
        outer_surface_band=outer,
        full_field=np.ones(len(coords), dtype=bool),
    )
    args.out.mkdir(parents=True, exist_ok=True)
    results, predictions, waveforms = {}, {}, {}
    for label, nested in (("shell_only", False), ("shell_and_true_inner", True)):
        print(f"Running {label} with {args.steps} reflection updates", flush=True)
        model = make_model(config, stage1, geometry, nested, device, seed=42)
        model._use_unit_echo_transmission = args.unit_echo_transmission
        init_hash = parameter_digest(model.signal_network)
        history = fit_reflection(model, views, training, args.steps) if args.steps else []
        predicted, sampled_losses, adc = evaluate(model, views, probe)
        assert predicted.shape == observed.shape and np.isfinite(predicted).all()
        gain = fit_global_gain(predicted, observed, training)
        results[label] = dict(
            reflection_initial_sha256=init_hash,
            first_30_mean_sampled_mf_loss=float(np.mean(history[:30])) if history else None,
            last_30_mean_sampled_mf_loss=float(np.mean(history[-30:])) if history else None,
            final_sampled_mf_loss_per_view=sampled_losses,
            fit_view_metrics=region_metrics(predicted, observed, masks, training),
            holdout_metrics=region_metrics(predicted, observed, masks, holdout),
            global_gain_fit_on_six_views=gain,
            holdout_metrics_after_global_gain=region_metrics(gain * predicted, observed, masks, holdout),
            per_holdout_view={views[i]["data_name"]: region_metrics(predicted, observed, masks, [i])
                              for i in holdout},
            per_holdout_view_after_global_gain={
                views[i]["data_name"]: region_metrics(gain * predicted, observed, masks, [i])
                for i in holdout
            },
            coarse_ray_profile=transmission_profile(model, views, holdout, 0.007),
        )
        print(json.dumps(results[label]["holdout_metrics"], indent=2), flush=True)
        predictions[label] = predicted.reshape((len(views), *xyz.shape[:3]))
        waveforms[label] = adc
        torch.save(model.signal_network.cpu().state_dict(), args.out / f"{label}_reflection.pth")
    first, second = results.values()
    assert first["reflection_initial_sha256"] == second["reflection_initial_sha256"]
    report = dict(
        gpu=torch.cuda.get_device_name(), fit_steps_per_arm=args.steps, seed=42,
        echo_transmission="unit" if args.unit_echo_transmission else "original",
        coarse_ray_profile_description="SDF-derived transmittance before any echo-amplitude override",
        fixed_geometry="analytic SDF; positive outside outer shell and inside the nested inner sphere",
        trainable="GeRaF reflection MLP and light power" if args.steps else "post-render global gain only",
        fixed="SDF, shared spatial features and deviation network",
        ray_sampling={key: sample_cfg[key] for key in ("N_aperture", "N_samples", "N_samples_tgt")},
        holdout_views=[views[i]["data_name"] for i in holdout],
        fit_views=[views[i]["data_name"] for i in training],
        branches=results,
        holdout_nrmse_delta_nested_minus_shell=metrics_delta(first["holdout_metrics"], second["holdout_metrics"]),
        holdout_nrmse_delta_after_global_gain=metrics_delta(
            first["holdout_metrics_after_global_gain"], second["holdout_metrics_after_global_gain"]),
    )
    np.savez_compressed(args.out / "oracle_predictions.npz", x_m=axes[0], y_m=axes[1], z_m=axes[2],
                        observed=observed.reshape((len(views), *xyz.shape[:3])), **predictions,
                        **{f"{key}_adc": value for key, value in waveforms.items()})
    payload = json.dumps(report, indent=2, allow_nan=False)
    (args.out / "oracle_geometry_report.json").write_text(payload + "\n", encoding="utf-8")
    print(payload, flush=True)


if __name__ == "__main__":
    main()
