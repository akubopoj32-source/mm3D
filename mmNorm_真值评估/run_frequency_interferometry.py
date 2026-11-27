"""Run a frequency-interferometry baseline on the three mmNorm NLOS trials."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.constants import c
from scipy.fft import fft

from export_mmnorm_sar import TRIAL_PATHS


BANDS = 8
FFT_SIZE = 4096
POSE_BATCH = 8192
TI_PATH_OFFSET_M = 0.15
ANCHOR_FRACTION = 0.50
PIXEL_FRACTION = 0.50
XY_STRIDE = 2


def radar_geometry(repo):
    with (repo / "src/utils/params.json").open(encoding="utf-8") as file:
        params = json.load(file)["robot_collected"]["77_ghz"]["almost-square"]
    start = params["min_f"]
    offsets = np.zeros((4, 3))
    offsets[:, 0] = -0.005 - np.arange(3, -1, -1) * c / (2 * start)
    return start, params["slope"], params["num_samples"], offsets


def tx_from_phase_centers(centers, offsets, count):
    if centers.shape != (count * len(offsets), 3):
        raise ValueError(f"Unexpected phase-center array shape: {centers.shape}")
    candidates = centers.reshape(count, len(offsets), 3) - offsets / 2
    tx = candidates.mean(axis=1)
    if not np.allclose(candidates, tx[:, None, :], rtol=0, atol=1e-6):
        raise ValueError("Saved phase centers do not match the mmNorm receiver order")
    return tx


def load_inputs(repo, case):
    trial = repo / "sample_data" / TRIAL_PATHS[case]
    with (trial / "experiment_info.json").open(encoding="utf-8") as file:
        if json.load(file)["aperture size"] != "almost-square":
            raise ValueError(f"Unexpected antenna configuration in {trial}")
    source = trial / "nlos/processed/radars/77_ghz/normals/normal_data.npz"
    with np.load(source, allow_pickle=False) as archive:
        axes = tuple(archive[f"{axis}_locs"] for axis in "xyz")
        channels = archive["channels"].astype(np.complex64)
        centers = archive["antenna_locs"]
        amplitude = np.abs(archive["sum_img"])

    start, step, samples, offsets = radar_geometry(repo)
    if channels.ndim != 3 or channels.shape[1:] != (samples, len(offsets)):
        raise ValueError(f"Unexpected complex channel array shape: {channels.shape}")
    if not np.isfinite(channels).all():
        raise ValueError(f"Nonfinite complex channels in {source}")
    tx = tx_from_phase_centers(centers, offsets, len(channels))
    if amplitude.shape != tuple(map(len, axes)) or not np.isfinite(amplitude).all():
        raise ValueError(f"Invalid 3D SAR image in {source}")
    peak = float(amplitude.max())
    if peak <= 0:
        raise ValueError(f"Empty 3D SAR image in {source}")
    counts = np.count_nonzero(amplitude >= peak * ANCHOR_FRACTION, axis=(0, 1))
    z = float(np.average(axes[2], weights=counts))
    return source, axes, z, channels, tx, start, step, offsets


def subband_images(imager, axes, z, channels, tx, start, step, offsets):
    per_band = channels.shape[1] // BANDS
    if per_band * BANDS != channels.shape[1]:
        raise ValueError("Samples must divide evenly into subbands")
    x, y = (axis[::XY_STRIDE] for axis in axes[:2])
    maps = []
    for band in range(BANDS):
        print(f"Subband {band + 1}/{BANDS}", flush=True)
        first = band * per_band
        frequency = start + first * step
        plane = np.zeros((len(x), len(y)), dtype=np.complex128)
        for lo in range(0, len(tx), POSE_BATCH):
            hi = min(lo + POSE_BATCH, len(tx))
            spectrum = fft(channels[lo:hi, first:first + per_band, :], n=FFT_SIZE, axis=1)
            image, _ = imager(
                x, y, np.array([z]), tx[lo:hi], spectrum, offsets,
                step, c / frequency, per_band * step, per_band,
                use_4_rx=True, is_ti_radar=True, use_interpolated_processing=True,
            )
            if not np.isfinite(image).all() or np.max(np.abs(image)) == 0:
                raise RuntimeError(f"SAR imager returned an empty or invalid subband {band + 1}, poses {lo}:{hi}")
            plane += image[:, :, 0] * (hi - lo)
        maps.append(plane / len(tx))
    return x, y, np.asarray(maps), per_band * step


def phase_depth(x, y, images, spacing_hz, focus_z, tx_center, rx_center):
    rms = np.sqrt(np.mean(np.abs(images) ** 2, axis=0))
    peak = float(rms.max())
    if not np.isfinite(peak) or peak <= 0:
        raise ValueError("Subband images are empty or invalid")
    i, j = np.nonzero(rms >= PIXEL_FRACTION * peak)
    pixels = np.column_stack((x[i], y[j], np.full(len(i), focus_z)))
    selected = images[:, i, j]
    adjacent = np.sum(selected[1:] * selected[:-1].conj(), axis=0)
    weights = np.sum(np.abs(selected[1:] * selected[:-1].conj()), axis=0)
    if np.any(weights <= 0):
        raise ValueError("A selected pixel has no adjacent-band phase support")
    residual_path = np.angle(adjacent) * c / (2 * np.pi * spacing_hz)
    # Convert bistatic path length change to vertical depth change near the focus plane.
    from_tx = pixels - tx_center
    from_rx = pixels - rx_center
    sensitivity = from_tx[:, 2] / np.linalg.norm(from_tx, axis=1)
    sensitivity += from_rx[:, 2] / np.linalg.norm(from_rx, axis=1)
    if not np.isfinite(sensitivity).all() or np.any(np.abs(sensitivity) < 0.25):
        raise ValueError("Focus plane is incompatible with vertical phase-depth inversion")
    dz = residual_path / sensitivity
    pixels[:, 2] += dz - dz.mean()
    return pixels, np.abs(adjacent) / weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--case", action="append", choices=TRIAL_PATHS)
    parser.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args()
    repo = args.repo.resolve()
    cases = args.case or list(TRIAL_PATHS)
    if not args.check_inputs:
        sys.path.insert(0, str(repo / "src"))
        from data_processing.cuda.py_image_gpu import drv, image_cuda
        if drv.Device.count() != 1:
            parser.error("Select a single GPU through CUDA_VISIBLE_DEVICES")
        args.output.mkdir(parents=True, exist_ok=True)

    for case in cases:
        print(f"{case}: loading complex channels", flush=True)
        source, axes, z, channels, tx, start, step, offsets = load_inputs(repo, case)
        print(f"{case}: {channels.shape}, full-band depth anchor {z:.6f} m", flush=True)
        if args.check_inputs:
            continue

        x, y, maps, spacing = subband_images(image_cuda, axes, z, channels, tx, start, step, offsets)
        tx_center = tx.mean(axis=0)
        points, coherence = phase_depth(x, y, maps, spacing, z, tx_center, tx_center + offsets.mean(axis=0))
        metadata = {
            "case": case,
            "trial_path": TRIAL_PATHS[case] + "/nlos",
            "source": str(source),
            "method": "Frequency interferometry using mmNorm bistatic subband backprojection",
            "num_bands": BANDS,
            "samples_per_band": channels.shape[1] // BANDS,
            "first_sample_hz": start,
            "adjacent_band_center_spacing_hz": spacing,
            "fft_size": FFT_SIZE,
            "ti_path_offset_m": TI_PATH_OFFSET_M,
            "xy_step_m": [float(np.median(np.diff(axis))) for axis in (x, y)],
            "relative_anchor_amplitude": ANCHOR_FRACTION,
            "relative_pixel_rms_amplitude": PIXEL_FRACTION,
            "depth_anchor_m": z,
            "phase_coherence_median": float(np.median(coherence)),
            "phase_coherence_p10": float(np.percentile(coherence, 10)),
            "point_count": len(points),
        }
        output = args.output / f"{case}_interferometric.npz"
        temporary = output.with_suffix(".npz.part")
        with temporary.open("wb") as file:
            np.savez_compressed(file, points=points, phase_coherence=coherence, metadata=json.dumps(metadata))
        temporary.replace(output)
        print(f"{case}: saved {len(points)} points, {output}", flush=True)


if __name__ == "__main__":
    main()
