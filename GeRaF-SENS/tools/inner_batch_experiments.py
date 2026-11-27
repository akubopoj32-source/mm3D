"""Run a resumable GeRaF shell experiment matrix and summarize matched runs."""
import argparse
from collections import defaultdict
from copy import deepcopy
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from statistics import median
import time
import traceback

import numpy as np
import torch

from inspect_inner_sdf import sdf_near_inner
from rf_depth_ablation import parameter_digest
from rf_inner_weight_experiment import SurfaceBandLoss
from smoke_test_geraf import DATASETS, MODELS, load_stages, rf_mesh_data, save_rf_surface
from synthetic_rf_experiment import score_scene


def write_json(path, payload):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def plan(preset):
    settings = (("uniform", 1), ("echo_ball", 10), ("echo_ball", 50),
                ("truth_band", 50), ("truth_band", 200))
    if preset == "smoke":
        return (42,), (2, 4), [("rf", roi, weight, depth) for roi, weight, depth in
                             [("uniform", 1, 1), ("echo_ball", 10, 1), ("truth_band", 50, 0)]
                             ] + [("geometry", "original", 0, 0), ("geometry", "fourier", 0, 0)]
    runs = [("rf", roi, weight, depth) for (roi, weight), depth in product(settings, (0, 1, 4))]
    runs += [("geometry", "original", 0, 0), ("geometry", "fourier", 0, 0)]
    return (42, 43, 44), (200, 600, 1200), runs


def run_name(setting):
    kind, roi, weight, depth = setting
    return f"{roi}_w{weight}_d{depth}" if kind == "rf" else f"geometry_{roi}"


def estimate_from_radar(run, sample_cfg, outer_center, outer_radius):
    bound = np.asarray(sample_cfg["bound"]).reshape(3, 2)
    volume = np.load(run / "rf/process/synthetic/synthetic.npy", allow_pickle=False)
    axes = [np.linspace(low, high, n) for (low, high), n in zip(bound, volume.shape)]
    xyz = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    inside = np.linalg.norm(xyz - outer_center, axis=-1) <= outer_radius - 0.005
    return xyz[inside][np.argmax(volume[inside])]


def rf_train(model, batches, device, optimizer, step):
    batch = batches[step - 1]
    inputs = {key: value.to(device) if torch.is_tensor(value) else value
              for key, value in batch.items()}
    model.update_step(step)
    losses = model(inputs, mode="loss")
    return sum(losses.values())


def analytic_batches(seed, steps, sample_cfg, outer_center, outer_radius, inner_center, inner_radius):
    generator = np.random.default_rng(seed)
    center = np.asarray(sample_cfg["bound"]).reshape(3, 2).mean(axis=1)
    radius = sample_cfg["radius"]
    for _ in range(steps):
        uniform = generator.uniform(-0.7, 0.7, size=(512, 3))*radius + center
        samples = [uniform]
        for surface_center, surface_radius in ((outer_center, outer_radius), (inner_center, inner_radius)):
            dirs = generator.standard_normal((256, 3))
            dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
            lengths = surface_radius + generator.uniform(-0.012, 0.012, (256, 1))
            samples.append(surface_center + lengths * dirs)
        positions = np.concatenate(samples)
        ds = np.linalg.norm(positions - outer_center, axis=1) - outer_radius
        di = np.linalg.norm(positions - inner_center, axis=1) - inner_radius
        distances = np.minimum(np.abs(ds), np.abs(di))
        distances[(ds < 0) ^ (di < 0)] *= -1
        yield (torch.from_numpy(((positions-center)/radius).astype(np.float32)),
               torch.from_numpy((distances/radius).astype(np.float32)))


def measure(model, config, mesh_batch, mesh_cfg, folder, device, step, inner_center, inner_radius):
    surface = save_rf_surface(model, config, mesh_batch, folder, mesh_cfg, device, step)
    geometry = score_scene(folder / "mesh.ply", with_shell=True)
    inner = geometry["inner"] if geometry else None
    qualifies = bool(inner and inner["fscore_5mm"] >= 0.5
                     and inner["bbox_center_error_mm"] <= 1000 * inner_radius / 2)
    return dict(surface=surface, geometry=geometry, matches_inner_reference=qualifies,
                probe=sdf_near_inner(folder / "sdf_m.npy", mesh_cfg, inner_center, inner_radius, 0.007))


def one_job(common, setting, seed, batches, milestones, folder):
    kind, roi, weight, depth = setting
    device, mesh_cfg = common["device"], common["mesh_cfg"]
    inner_center, inner_radius = common["inner_center"], common["inner_radius"]
    config = deepcopy(common["model_cfg"] if kind == "rf" else common["geometry_cfg"])
    if kind == "rf":
        config["with_depth_regression"] = depth
    if kind == "geometry" and roi == "fourier":
        config["sdf_network"].update(d_hidden=128, multires=4)
    torch.manual_seed(seed)
    model = MODELS.build(config)
    if kind == "rf":
        state = torch.load(common["stage1"], map_location="cpu", weights_only=True)["model"]
        model.load_state_dict(state, strict=False)
    model.to(device).train()
    initial_sha = parameter_digest(model)
    reducer = None
    if kind == "rf" and roi != "uniform":
        if roi == "echo_ball":
            reducer = SurfaceBandLoss(common["echo_center"], 0, 0.030, weight, device)
        else:
            reducer = SurfaceBandLoss(inner_center, inner_radius, 0.0035, weight, device)
        model._reduce_mf_loss = reducer
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4 if kind == "rf" else 1e-3)
    if kind == "geometry":
        points = analytic_batches(seed, milestones[-1], mesh_cfg, common["outer_center"],
                                  common["outer_radius"], inner_center, inner_radius)
    report = {"initial_parameters_sha256": initial_sha, "milestones": {}}
    for step in range(1, milestones[-1] + 1):
        optimizer.zero_grad(set_to_none=True)
        if kind == "rf":
            loss = rf_train(model, batches, device, optimizer, step)
        else:
            inputs, target = next(points)
            predicted = model.sdf_network.sdf(inputs.to(device)).reshape(-1)
            loss = torch.nn.functional.l1_loss(predicted, target.to(device))
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss on step {step}.")
        loss.backward()
        optimizer.step()
        if step in milestones:
            checkpoint_step = common["base_steps"] + step if kind == "rf" else step
            result = measure(model, config, common["mesh_batch"], mesh_cfg, folder / f"step_{step}",
                             device, checkpoint_step, inner_center, inner_radius)
            result["last_batch_loss"] = float(loss.detach())
            report["milestones"][str(step)] = result
            print(f"{folder.parent.name}/{folder.name}: {step} updates, "
                  f"inner match {result['matches_inner_reference']}", flush=True)
    if reducer:
        report["loss_weight_coverage"] = reducer.statistics()
    return report


def summarize(out, successful, milestones, seeds):
    grouped = defaultdict(list)
    for record in successful:
        for step, result in record["result"]["milestones"].items():
            grouped[record["configuration"], int(step)].append(result)
    summary = []
    for (name, step), results in grouped.items():
        geometry = [r["geometry"] for r in results if r["geometry"] is not None]
        inner = [g["inner"] for g in geometry if g["inner"] is not None]
        summary.append(dict(
            configuration=name, steps=step, seeds=len(results),
            matched_inner=sum(r["matches_inner_reference"] for r in results),
            any_inner_component=len(inner), inner_fscore_median=median([g["fscore_5mm"] for g in inner]) if inner else 0,
            outer_error_median_mm=median([g["outer"]["bidirectional_mean_mm"] for g in geometry]) if geometry else None,
            near_inner_probe_median_mm=median(abs(r["probe"]["sdf_on_true_inner_surface_mm"][1]) for r in results),
        ))
    candidates = sorted(
        [r for r in summary if r["seeds"] == len(seeds) and r["steps"] == milestones[-1]
         and not r["configuration"].startswith(("truth_band", "geometry"))
         and r["matched_inner"] >= (len(seeds) + 1) // 2],
        key=lambda r: (-r["matched_inner"], -r["inner_fscore_median"], r["outer_error_median_mm"]),
    )
    write_json(out / "screening.json", dict(ranked_without_inner_labels=candidates, all_conditions=summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--preset", choices=("full", "smoke"), default="full")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA is required.")
    run, out = args.run.resolve(), args.out.resolve()
    seeds, milestones, settings = plan(args.preset)
    source = json.loads((run / "experiment_report.json").read_text(encoding="utf-8"))
    stage1_path = run / "rf_stage1/checkpoint.pth"
    stage1 = torch.load(stage1_path, map_location="cpu", weights_only=True)
    stage2 = torch.load(run / "rf_stage2/checkpoint.pth", map_location="cpu", weights_only=True)
    model_cfg = dict(stage2["model_cfg"], tgt_sdf_ckpt_path=str(run / "vision_smoke.pth"))
    sample_cfg = model_cfg["sample_cfg"]
    data_cfg = load_stages()["stage1"]
    dataset = DATASETS.build(dict(data_cfg["train_dataloader"]["dataset"], data_root=str(run / "rf"),
                                  object_name="synthetic", sample_cfg=sample_cfg, radar_cfg=model_cfg["radar_cfg"]))
    device = torch.device("cuda")
    torch.set_num_threads(2)
    mesh_cfg = dict(sample_cfg, sdf_offset=0.0)
    outer_center, outer_radius = np.asarray(source["target_center_m"]), source["target_radius_m"]
    inner_center, inner_radius = np.asarray(source["inner_target"]["center_m"]), source["inner_target"]["radius_m"]
    echo_center = estimate_from_radar(run, sample_cfg, outer_center, outer_radius)
    common = dict(device=device, mesh_cfg=mesh_cfg, mesh_batch=rf_mesh_data(data_cfg, mesh_cfg, run / "rf", device),
                  model_cfg=model_cfg, geometry_cfg=stage1["model_cfg"], stage1=stage1_path,
                  base_steps=stage1["iter"],
                  outer_center=outer_center, outer_radius=outer_radius, inner_center=inner_center,
                  inner_radius=inner_radius, echo_center=echo_center)
    out.mkdir(parents=True, exist_ok=True)
    manifest = dict(preset=args.preset, seeds=list(seeds), milestones=list(milestones),
                    settings=[list(setting) for setting in settings], echo_center_mm=(1000 * echo_center).tolist(),
                    source_run=str(run), stage1_sha256=sha256(stage1_path.read_bytes()).hexdigest(),
                    gpu=torch.cuda.get_device_name(), torch=torch.__version__)
    manifest_path = out / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        parser.error("This result directory belongs to a different experiment manifest.")
    write_json(manifest_path, manifest)
    total = len(seeds) * len(settings)
    complete, failed = [], []
    start = time.time()
    for seed in seeds:
        np.random.seed(seed)
        batches = [dataset[i % len(dataset)] for i in range(milestones[-1])]
        for setting in settings:
            name = run_name(setting)
            folder = out / f"seed_{seed}" / name
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / "done.json"
            status = dict(state="running", total=total, completed=len(complete), failed=len(failed),
                          current=f"{seed}/{name}", elapsed_s=round(time.time() - start))
            write_json(out / "progress.json", status)
            try:
                if path.exists():
                    record = json.loads(path.read_text(encoding="utf-8"))
                else:
                    record = dict(seed=seed, configuration=name,
                                  result=one_job(common, setting, seed, batches, milestones, folder))
                    write_json(path, record)
                complete.append(record)
            except Exception as exc:
                failure = dict(seed=seed, configuration=name, error=str(exc), traceback=traceback.format_exc())
                failed.append(failure)
                write_json(folder / "failure.json", failure)
                print(f"FAILED {seed}/{name}: {exc}", flush=True)
    summarize(out, complete, milestones, seeds)
    write_json(out / "failures.json", failed)
    write_json(out / "progress.json", dict(
        state="complete" if not failed else "finished_with_failures", total=total,
        completed=len(complete), failed=len(failed), elapsed_s=round(time.time() - start),
    ))
    print(f"Finished: {len(complete)}/{total} successful, {len(failed)} failed.", flush=True)


if __name__ == "__main__":
    main()
