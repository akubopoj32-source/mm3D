"""Score interferometry against the same optical point clouds as the other methods."""
import argparse
import json
from pathlib import Path

import numpy as np

from evaluate_sar_threshold import ROOT, evaluate, read_points, sha256, write_ply
from export_mmnorm_sar import TRIAL_PATHS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Folder containing downloaded interferometric NPZ files")
    parser.add_argument("--case", action="append", choices=TRIAL_PATHS)
    args = parser.parse_args()
    cases = args.case or list(TRIAL_PATHS)
    summary = []
    for case in cases:
        folder = ROOT / "results/baselines" / case
        baseline = json.loads((folder / "scores.json").read_text(encoding="utf-8"))
        optical = baseline["sources"]["optical_truth"]
        reference = ROOT / optical["file"]
        if sha256(reference) != optical["sha256"]:
            raise ValueError(f"Optical reference changed: {reference}")
        result = args.input / f"{case}_interferometric.npz"
        with np.load(result, allow_pickle=False) as data:
            metadata = json.loads(data["metadata"].item())
            points = data["points"]
        expected = TRIAL_PATHS[case] + "/nlos"
        if metadata["case"] != case or metadata["trial_path"] != expected:
            raise ValueError(f"Wrong trial in {result}")
        if points.shape != (metadata["point_count"], 3) or len(points) == 0 or not np.isfinite(points).all():
            raise ValueError(f"Invalid point cloud in {result}")
        scores = evaluate(points, read_points(reference), baseline["object_diameter_mm"] / 1000)
        report = {
            "trial": baseline["trial"],
            "scope": "Public NLOS trial, local reimplementation of the interferometric baseline",
            "fscore_threshold_mm": baseline["fscore_threshold_mm"],
            "reference": optical,
            "mmnorm": baseline["mmnorm"],
            "backprojection": baseline["fixed_threshold_result"],
            "interferometric": scores,
            "interferometric_settings": metadata,
            "interferometric_result_sha256": sha256(result),
        }
        write_ply(folder / "interferometric.ply", points)
        (folder / "three_methods.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        summary.append({
            "case": case,
            "trial": report["trial"],
            **{method: report[method]["shape_fscore_15mm"] for method in ("mmnorm", "backprojection", "interferometric")},
        })
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
