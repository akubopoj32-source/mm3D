"""Export the original 3D SAR magnitude without the normals or ADC arrays."""
import argparse
from pathlib import Path

import numpy as np


TRIAL_PATHS = {
    "spoon": "031_spoon/robot_collected/180_180_180/exp2",
    "sugar_box": "004_sugar_box/robot_collected/0_0_0/exp2",
    "mug": "025_mug/robot_collected/90_180_230/exp2",
}


def export(source, destination):
    with np.load(source, allow_pickle=False) as archive:
        axes = {f"{axis}_locs": archive[f"{axis}_locs"] for axis in "xyz"}
        image = np.abs(archive["sum_img"])
    if image.ndim != 3 or image.shape != tuple(len(axis) for axis in axes.values()):
        raise ValueError(f"SAR image and axes do not agree in {source}")
    if not np.isfinite(image).all() or image.max() <= 0:
        raise ValueError(f"The SAR image is not a finite, nonzero volume: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".npz.part")
    with temporary.open("wb") as file:
        np.savez_compressed(file, sum_img=image, **axes)
    temporary.replace(destination)
    print(f"Exported {image.shape}: {destination} ({destination.stat().st_size:,} bytes)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-data", type=Path, required=True, help="Path to the mmNorm sample_data directory.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", choices=TRIAL_PATHS, action="append", help="Repeat to export selected cases; defaults to all three.")
    args = parser.parse_args()
    cases = args.case or list(TRIAL_PATHS)
    if len(cases) != len(set(cases)):
        parser.error("Specify each case once.")
    sources = {
        case: args.sample_data / TRIAL_PATHS[case] / "nlos/processed/radars/77_ghz/normals/normal_data.npz"
        for case in cases
    }
    missing = [str(source) for source in sources.values() if not source.is_file()]
    if missing:
        parser.error("Missing original SAR intermediates: " + ", ".join(missing))
    for case, source in sources.items():
        export(source, args.output / f"{case}_sar.npz")


if __name__ == "__main__":
    main()

