"""Run a fixed-budget, repeated-seed GeRaF 1.0 adaptation using prepared real RF data."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial import cKDTree
import torch

from geraf1_offcenter import export_full_box, load_stages, train
from geraf1_sugar_box import optical_surface, surface_score, upper_surface


def write_report(path, report):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--ray-grid", type=int, choices=(6, 12), required=True)
    parser.add_argument("--steps", type=int, default=2400)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive.")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("Use a fresh job output directory.")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    start = time.perf_counter()
    archive = json.loads((args.case / "training_report.json").read_text(encoding="utf-8"))
    checkpoint = torch.load(args.case / "geraf1/checkpoint.pth", map_location="cpu", weights_only=True)
    model = copy.deepcopy(checkpoint["model_cfg"])
    del checkpoint
    sample = dict(model["sample_cfg"], N_aperture=args.ray_grid, anneal_end=args.steps)
    model["sample_cfg"] = sample
    config = load_stages()["stage1"]
    config["radar"] = model["radar_cfg"]
    frames = [p.name for p in (args.case / "rf/process").iterdir() if p.is_dir()]
    if len(frames) != 1:
        raise ValueError("Expected one prepared RF object.")
    with np.load(args.case / "selected_matched_filter.npz") as saved:
        axes = tuple(saved[f"{axis}_m"] for axis in "xyz")
    reference = optical_surface(args.reference, axes)
    report = dict(
        state="running", seed=args.seed, steps=args.steps, ray_grid=args.ray_grid,
        data="MITO 004_sugar_box LOS single aperture",
        prepared_chirps=archive["preparation"]["chirps"],
        training="Fresh initialization with a cosine schedule over the full requested budget",
        model_cfg=model, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
        score_protocol="Frontmost surface per fixed 5 mm XY cell in the radar frame",
        optical_reference_cells=len(reference), preparation=archive["preparation"],
        prior_240_step_weights_loaded_for_training=False,
    )
    path = args.out / "closeout_report.json"
    write_report(path, report)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    report["training_result"] = train(config, model, sample, args.case / "rf",
                                      args.out, args.steps, torch.device("cuda"), frames[0])
    report["surface"] = export_full_box(args.out, sample)
    mesh_path = args.out / "geraf1/full_box_mesh.ply"
    if mesh_path.is_file():
        points = upper_surface(mesh_path, axes).astype(np.float64)
        report["metrics"] = surface_score(points, reference)
        if len(points):
            forward = cKDTree(reference).query(points)[0] * 1000
            backward = cKDTree(points).query(reference)[0] * 1000
            precision = float((forward < 10).mean())
            recall = float((backward < 10).mean())
            report["metrics"].update(
                fscore_10mm=2 * precision * recall / (precision + recall) if precision + recall else 0.0,
                chamfer_squared_sum_mm2=float(np.mean(forward ** 2) + np.mean(backward ** 2)))
    else:
        report["metrics"] = None
        report["surface_status"] = "No zero-level mesh in the extraction bounds"
    with (args.out / "geraf1/checkpoint.pth").open("rb") as stream:
        report["checkpoint_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    report.update(state="complete", elapsed_s=time.perf_counter() - start)
    write_report(path, report)
    print(json.dumps(dict(state=report["state"], seed=args.seed, ray_grid=args.ray_grid,
                          metrics=report["metrics"], elapsed_s=report["elapsed_s"])), flush=True)


if __name__ == "__main__":
    main()
