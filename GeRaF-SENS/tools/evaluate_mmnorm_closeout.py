"""Recheck all four completed mmNorm reconstructions using the paper's point-cloud metrics."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cases = [
        ("spoon", "mmNorm_真值评估/spoon_optical_ycb_reference.ply", "mmNorm_真值评估/scores.json", "results"),
        ("sugar_box", "mmNorm_真值评估/004_sugar_box/sugar_box_optical_reference.ply",
         "mmNorm_真值评估/004_sugar_box/scores.json", "results/sugar_box"),
    ]
    rows = []
    hashes = {}
    for name, reference_path, saved_path, outputs in cases:
        reference_file = args.root / reference_path
        truth = np.loadtxt(reference_file, skiprows=7, usecols=(0, 1, 2))
        original = json.loads((args.root / saved_path).read_text(encoding="utf-8"))
        truth_tree = cKDTree(truth)
        for mode in ("los", "nlos"):
            path = args.root / outputs / mode / "reproduced.ply"
            points = np.loadtxt(path, skiprows=7, usecols=(0, 1, 2))
            if not len(points) or not np.isfinite(points).all() or not np.isfinite(truth).all():
                raise ValueError(f"Invalid cloud: {path}")
            shift = float(np.percentile(truth[:, 2], 80) - np.percentile(points[:, 2], 80))
            raw = truth_tree.query(points)[0]
            raw_reverse = cKDTree(points).query(truth)[0]
            aligned = points + [0, 0, shift]
            forward = truth_tree.query(aligned)[0]
            reverse = cKDTree(aligned).query(truth)[0]

            def fscore(a, b):
                precision, recall = float((a < 0.015).mean()), float((b < 0.015).mean())
                return 2 * precision * recall / (precision + recall) if precision + recall else 0.0

            row = dict(object=name, condition=mode, reconstructed_points=len(points),
                       reference_points=len(truth), shape_fscore_15mm=fscore(forward, reverse),
                       raw_fscore_15mm=fscore(raw, raw_reverse),
                       position_error_p80_mm=abs(shift) * 1000,
                       signed_shape_compensation_mm=shift * 1000,
                       raw_point_error_median_mm=float(np.median(raw) * 1000),
                       raw_point_error_p90_mm=float(np.percentile(raw, 90) * 1000))
            expected = original["scores"][mode]
            np.testing.assert_allclose(row["shape_fscore_15mm"], expected["shape_fscore_15mm"], atol=1e-10)
            np.testing.assert_allclose(row["raw_point_error_median_mm"],
                                       expected["median_point_error_mm_without_correction"], atol=1e-4)
            rows.append(row)
            for source in (path, reference_file):
                with source.open("rb") as stream:
                    hashes[str(source.relative_to(args.root))] = hashlib.file_digest(stream, "sha256").hexdigest()
    with (args.out / "mmnorm_four_cases.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = dict(
        state="complete", source_files_sha256=hashes, cases=rows,
        metric_source="https://laura-dodds.github.io/papers/mmNorm.pdf",
        paper_protocol="Section 5 metrics and Section 6.2, 15 mm threshold, signed P80 z correction for shape",
        sample_scope="Two objects with paired LOS/NLOS, four reconstructions",
        references="Spoon uses an independently fitted YCB reference; sugar box uses measured LOS depth",
        original_paper_population="61 objects, more than 110 experiments",
        paper_median_shape_fscore=0.96,
    )
    (args.out / "mmnorm_metric_audit.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(dict(state="complete", cases=rows), indent=2))


if __name__ == "__main__":
    main()
