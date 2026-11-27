"""Score the returned mmNorm mug reconstruction against the LOS depth reference."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from build_mug_reference import OUTPUT, ROOT
from evaluate_sar_threshold import plot_comparison
from evaluate_spoon import THRESHOLD_M, evaluate
from evaluate_sugar_box import read_points


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure-tools", type=Path, help="Path to the figure audit scripts to export a comparison.")
    args = parser.parse_args()
    reconstruction = ROOT / "results/mug/nlos/reproduced.ply"
    reference = OUTPUT / "mug_optical_reference.ply"
    dataset = ROOT / "mmNorm/objects.csv"
    with dataset.open(encoding="utf-8-sig", newline="") as stream:
        [row] = [row for row in csv.DictReader(stream) if row["ID Number"] == "25" and row["Object"] == "mug"]
    diameter = float(row["Size (#)"])
    truth = read_points(reference)
    points = read_points(reconstruction)
    report = {
        "trial": "025_mug / 90_180_230 / exp2 / nlos",
        "reference": reference.relative_to(ROOT).as_posix(),
        "reference_points": len(truth),
        "reference_metadata": (OUTPUT / "optical_reference.json").relative_to(ROOT).as_posix(),
        "reconstruction": reconstruction.relative_to(ROOT).as_posix(),
        "reconstruction_sha256": hashlib.sha256(reconstruction.read_bytes()).hexdigest(),
        "object_diameter_mm": diameter * 1000,
        "diameter_source": dataset.relative_to(ROOT).as_posix(),
        "fscore_threshold_mm": THRESHOLD_M * 1000,
        "scores": evaluate(points, truth, diameter),
    }
    result = json.dumps(report, indent=2)
    (OUTPUT / "scores_nlos.json").write_text(result + "\n", encoding="utf-8")
    if args.figure_tools is not None:
        plot_comparison(
            OUTPUT, [truth, points], ("LOS optical reference", "mmNorm NLOS"),
            args.figure_tools, "Mug reconstruction through cardboard",
        )
    print(result)


if __name__ == "__main__":
    main()

