"""Convert MITO sugar-box LOS ADC data to a GeRaF-compatible radar volume."""
import argparse
import json
from pathlib import Path
import sys

import cupy as cp
import numpy as np
from scipy.constants import c
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree


OBJECT = "004_sugar_box_los"
TRIAL = "sample_data/004_sugar_box/robot_collected/0_0_0/exp2"
RADAR = "radars/77_ghz"
ROBOT_ORIGIN = np.array([0.42, -0.23, 0.23])
BOUNDS = np.array([[0.060, 0.300], [0.125, 0.365], [-0.540, -0.300]])
GRID_STEP = 0.005
FFT_SIZE = 4096
ADC_RATE = 10_000_000
PATH_OFFSET_M = 0.15
# Columns are the principal, horizontal and vertical axes in MITO's radar frame.
ROTATION = np.array([[0, 1, 0], [0, 0, -1], [-1, 0, 0]], dtype=np.float32)


def read_release(path, reference):
    # Reuse the NumPy-only reader already used for the MITO optical reference.
    folder = next(parent for parent in reference.parents
                  if (parent / "evaluate_spoon.py").is_file())
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
    from evaluate_spoon import CameraReader

    with path.open("rb") as stream:
        return CameraReader(stream).load()


def align_rows(raw, parameters, reference):
    recording = read_release(next(raw.glob("continuous*.pkl")), reference)
    with np.load(next(raw.glob("antenna*.npz")), allow_pickle=False) as pose:
        times = pose["times_77"]
        poses = pose["tx_77_locs"]
    if len(times) != len(poses) or not np.all(np.diff(times) > 0):
        raise ValueError("The expected single, increasing MITO antenna trajectory is missing.")
    indexed = {int(p.name.split("_")[2]): p for p in (raw / "radar_data").glob("*.bin")}
    chirp_times = np.arange(parameters["num_frames"]) * (
        parameters["sweep_time"] + parameters["periodicity"])
    spacing = c / parameters["min_f"] * 3 / 16
    rows = []
    for identifier, start in zip(recording["all_radar_filenames"],
                                 recording["all_radar_created_ts"], strict=True):
        if start == -1:
            continue
        path = indexed.pop(int(identifier))
        tick = start + chirp_times
        valid = np.flatnonzero((tick >= times[0]) & (tick <= times[-1]))
        if not len(valid) or valid[0] != 0:
            raise ValueError(f"Invalid initial robot pose for {path.name}.")
        interpolated = np.column_stack([np.interp(tick[valid], times, axis) for axis in poses.T])
        chosen = np.empty(len(valid), dtype=np.int32)
        count = 0
        for index, point in enumerate(interpolated[:, :3]):
            if count and np.any(np.sum((interpolated[chosen[:count], :3] - point) ** 2, axis=1) < spacing**2):
                continue
            chosen[count] = index
            count += 1
        take = chosen[:count]
        rows.append((path, valid[take], interpolated[take]))
    print(f"Aligned {len(rows)} raw ADC files", flush=True)
    return rows


def export_adc(rows, parameters, frame, reuse=False):
    poses = np.concatenate([row[2] for row in rows])
    tx = (poses[:, :3] - ROBOT_ORIGIN).astype(np.float32)
    samples, rx_count = parameters["num_samples"], parameters["num_rx_antenna"]
    if rx_count != 4 or parameters["num_chirps"] != 1:
        raise ValueError("This conversion expects one TX chirp and four RX channels.")
    offsets = np.zeros((rx_count, 3), dtype=np.float32)
    offsets[:, 0] = -(0.005 + c / parameters["min_f"] * np.arange(rx_count - 1, -1, -1) / 2)
    t_pos = np.repeat(tx, rx_count, axis=0)
    r_pos = (tx[:, None, :] + offsets).reshape(-1, 3)
    shape = (len(t_pos), samples)
    if reuse:
        for name, expected in (("tpos", t_pos), ("rpos", r_pos), ("rotation", ROTATION)):
            np.testing.assert_array_equal(np.load(frame / f"{name}.npy"), expected)
        real, imag = [np.load(frame / f"adc{suffix}.npy", mmap_mode="r") for suffix in ("r", "i")]
        if any(value.shape != shape or value.dtype != np.float32 for value in (real, imag)):
            raise ValueError("The exported ADC arrays do not match the raw input layout.")
        return tx, offsets, real, imag
    np.save(frame / "tpos.npy", t_pos)
    np.save(frame / "rpos.npy", r_pos)
    np.save(frame / "rotation.npy", ROTATION)
    real, imag = [np.lib.format.open_memmap(frame / f"adc{suffix}.npy", mode="w+",
                                           dtype=np.float32, shape=shape) for suffix in ("r", "i")]
    cursor = 0
    for number, (path, chosen, _) in enumerate(rows, 1):
        expected = (parameters["num_frames"], samples, 2 * rx_count)
        data = np.memmap(path, mode="r", dtype="<i2", shape=expected)
        selected = data[chosen]
        count = len(chosen) * rx_count
        real[cursor:cursor + count] = selected[:, :, :rx_count].transpose(0, 2, 1).reshape(-1, samples)
        imag[cursor:cursor + count] = selected[:, :, rx_count:].transpose(0, 2, 1).reshape(-1, samples)
        cursor += count
        if number % 25 == 0 or number == len(rows):
            print(f"Read {number}/{len(rows)} ADC files", flush=True)
    assert cursor == len(t_pos)
    real.flush()
    imag.flush()
    (frame / "adc_export_complete").touch()
    return tx, offsets, real, imag


def load_imager(repo):
    source = (repo / "src/data_processing/cuda/imaging_gpu.cu").read_text(encoding="utf-8")
    kernel_source = source.split("int main()", 1)[0]
    # NVRTC has the device math overloads in the global namespace.
    kernel_source = kernel_source.replace("std::cos(", "cos(").replace("std::sin(", "sin(")
    kernel_source = kernel_source.replace("for (uint ", "for (unsigned int ")
    return cp.RawKernel(kernel_source, "cuda_image", options=("--std=c++11",))


def sar_volume(repo, axes, tx, offsets, real, imag, parameters, group_size):
    kernel = load_imager(repo)
    dims = tuple(len(axis) for axis in axes)
    grid = tuple(cp.asarray(axis, dtype=cp.float32) for axis in axes)
    offsets_gpu = cp.asarray(offsets)
    wavelength = np.float32(c / parameters["min_f"])
    spacing = np.float32(3e8 * parameters["num_samples"] / (2 * parameters["bandwidth"] * FFT_SIZE))
    rx_count = len(offsets)
    result = np.zeros(np.prod(dims), dtype=np.complex128)
    for start in range(0, len(tx), group_size):
        stop = min(start + group_size, len(tx))
        batch = slice(start * rx_count, stop * rx_count)
        adc = cp.asarray(real[batch]) + 1j * cp.asarray(imag[batch])
        spectrum = cp.fft.fft(adc, n=FFT_SIZE, axis=1)
        re = cp.ascontiguousarray(spectrum.real, dtype=cp.float32)
        im = cp.ascontiguousarray(spectrum.imag, dtype=cp.float32)
        positions = cp.asarray(np.repeat(tx[start:stop], rx_count, axis=0))
        out_r, out_i = (cp.zeros(len(result), dtype=cp.float32) for _ in range(2))
        kernel(((len(result) + 255) // 256,), (256,), (out_r, out_i, *grid, positions, re, im, offsets_gpu,
               np.float32(parameters["slope"]), wavelength, spacing,
               *map(np.int32, (*dims, len(positions), rx_count, FFT_SIZE, 0, 1, 1))))
        result += cp.asnumpy(out_r).astype(np.float64) + 1j * cp.asnumpy(out_i).astype(np.float64)
        if start == 0 or stop == len(tx) or stop % (4 * group_size) == 0:
            print(f"Backprojected {stop}/{len(tx)} chirps onto {dims}", flush=True)
    return (result.reshape(dims) / len(tx)).astype(np.complex64)


def measure(axes, predicted, official, reference):
    xyz = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    original_axes = tuple(official[k] for k in ("x_locs", "y_locs", "z_locs"))
    interp = RegularGridInterpolator(original_axes, np.abs(official["image"]), bounds_error=True)
    original_amplitude = interp(xyz)
    amplitude = np.abs(predicted)
    shared_indices = [np.isclose(axis[:, None], original_axis[None, :], atol=1e-7, rtol=0).any(axis=1)
                      for axis, original_axis in zip(axes, original_axes, strict=True)]
    shared = np.ix_(*shared_indices)
    published_complex = RegularGridInterpolator(original_axes, official["image"])(xyz[shared]).ravel()
    rebuilt_complex = predicted[shared].astype(np.complex128).ravel()
    relative_gain = np.vdot(rebuilt_complex, published_complex) / np.vdot(rebuilt_complex, rebuilt_complex).real
    published_norm = np.linalg.norm(published_complex)
    relative_residual = np.linalg.norm(relative_gain * rebuilt_complex - published_complex) / published_norm
    phase_similarity = min(1.0, np.abs(np.vdot(published_complex, rebuilt_complex)) /
                           (published_norm * np.linalg.norm(rebuilt_complex)))
    tree = cKDTree(reference)
    peak = xyz[np.unravel_index(amplitude.argmax(), amplitude.shape)]
    published_peak = xyz[np.unravel_index(original_amplitude.argmax(), amplitude.shape)]
    ref_points = RegularGridInterpolator(axes, amplitude)(reference)
    ref_ranks = np.mean(ref_points[:, None] >= np.quantile(amplitude, [0.5, 0.9, 0.95])[None, :], axis=0)
    return original_amplitude, dict(
        mf_peak_mm=(peak * 1000).tolist(),
        published_mf_resampled_peak_mm=(published_peak * 1000).tolist(),
        peak_position_difference_mm=float(np.linalg.norm(peak - published_peak) * 1000),
        mf_peak_to_optical_mm=float(tree.query(peak)[0] * 1000),
        published_peak_to_optical_mm=float(tree.query(published_peak)[0] * 1000),
        amplitude_pearson=float(np.corrcoef(amplitude.ravel(), original_amplitude.ravel())[0, 1]),
        common_grid_cells_for_phase_check=len(rebuilt_complex),
        complex_correlation_after_global_phase_alignment=float(phase_similarity),
        relative_complex_residual_after_global_gain=float(relative_residual),
        optical_median_amplitude_fraction_of_peak=float(np.median(ref_points) / amplitude.max()),
        optical_fraction_above_volume_quantiles=dict(p50=float(ref_ranks[0]), p90=float(ref_ranks[1]),
                                                    p95=float(ref_ranks[2])),
    )


def plot_overlay(axes, amplitude, original, reference, path):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, panels = plt.subplots(2, 2, figsize=(8, 7.7), layout="constrained")
    ref = reference * 1000
    for column, (volume, title) in enumerate(((amplitude, "Rebuilt from ADC"), (original, "Released radar volume"))):
        peak = np.array([axis[i] for axis, i in zip(axes, np.unravel_index(volume.argmax(), volume.shape))]) * 1000
        for row, (vertical, reduce_axis) in enumerate(((1, 2), (2, 1))):
            panel = panels[row, column]
            image = volume.max(axis=reduce_axis).T / volume.max()
            step = GRID_STEP / 2
            extent = tuple(1000 * edge for dim in (0, vertical)
                           for edge in (axes[dim][0] - step, axes[dim][-1] + step))
            display = panel.imshow(image, extent=extent, origin="lower", cmap="magma", vmin=0, vmax=1,
                                   interpolation="nearest")
            panel.scatter(ref[::8, 0], ref[::8, vertical], s=1, alpha=0.4, color="#64dfed", linewidths=0)
            panel.scatter(peak[0], peak[vertical], marker="+", s=85, facecolors="white", linewidths=1.3)
            panel.set(title=title if row == 0 else None, xlabel="Radar x (mm)",
                      ylabel=f"Radar {'y' if row == 0 else 'z'} (mm)")
    panels[1, 0].legend(handles=[
        Line2D([], [], linestyle="", marker="o", color="#37b7d3", label="Optical reference"),
        Line2D([], [], linestyle="", marker="+", color="#555555", label="Radar peak"),
    ], loc="lower left", framealpha=0.95, fontsize=8)
    fig.colorbar(display, ax=panels, label="Relative radar amplitude", shrink=0.77)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mmnorm", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-chirps", type=int, default=1536)
    parser.add_argument("--reuse-adc", action="store_true", help="Resume after a completed ADC export.")
    args = parser.parse_args()
    if args.batch_chirps < 1 or (args.out.exists() and any(args.out.iterdir()) and not args.reuse_adc):
        parser.error("Use a positive batch size and an empty output directory, or --reuse-adc.")
    ref_path = args.reference.resolve()
    trial = args.mmnorm / TRIAL
    exp = json.loads((trial / "experiment_info.json").read_text(encoding="utf-8"))
    if exp["rx offset"] != "x":
        raise ValueError("This adapter expects the sugar-box x-directed RX offsets.")
    parameters = json.loads((args.mmnorm / "src/utils/params.json").read_text(encoding="utf-8"))
    parameters = parameters["robot_collected"]["77_ghz"][exp["aperture size"]]
    official = read_release(trial / "los/processed" / RADAR / "processed_image.pkl", ref_path)
    reference = np.loadtxt(ref_path, skiprows=7, usecols=(0, 1, 2))
    axes = tuple(np.linspace(lo, hi, round((hi - lo) / GRID_STEP) + 1) for lo, hi in BOUNDS)
    frame = args.out / "rf/process" / OBJECT / "mf/0_0_0"
    if args.reuse_adc and not (frame / "adc_export_complete").is_file():
        parser.error("--reuse-adc requires a completed ADC export.")
    frame.mkdir(parents=True, exist_ok=args.reuse_adc)
    rows = align_rows(trial / "los/unprocessed" / RADAR, parameters, ref_path)
    tx, offsets, real, imag = export_adc(rows, parameters, frame, args.reuse_adc)
    volume = sar_volume(args.mmnorm, axes, tx, offsets, real, imag, parameters, args.batch_chirps)
    amplitude = np.abs(volume)
    amplitude.tofile(frame / "sarimage.bin")
    np.save(frame.parent.parent / f"{OBJECT}.npy", amplitude)
    np.savez_compressed(args.out / "matched_filter.npz", x_m=axes[0], y_m=axes[1], z_m=axes[2],
                        mf_complex=volume)
    original, measures = measure(axes, volume, official, reference)
    phase_center_offset = np.linalg.norm(offsets, axis=1) / 2
    archived_poses = official["antenna_locs"]
    if len(tx) == len(archived_poses):
        pose_difference = float(np.linalg.norm(tx - archived_poses[:, :3], axis=1).max() * 1000)
    else:
        pose_difference = None
    cfg = dict(numADCSample=parameters["num_samples"], adcSampleRate=ADC_RATE, sub_adc=1,
               fc_start=parameters["min_f"] / 1e8, As_sci=parameters["slope"] * ADC_RATE / 1e8,
               trans_power=1.0)
    report = dict(
        object_name=OBJECT, frame_count=1, sample_cfg=dict(bound=BOUNDS.ravel().tolist(), radius=0.120,
                                                         mf_res=[GRID_STEP] * 3),
        radar_cfg=cfg, coordinate_frame="MITO Experiment 2 radar frame",
        raw_files=len(rows), chirps=len(tx), adc_rows=len(real), optical_points=len(reference),
        grid=list(amplitude.shape), rx_offsets_mm=(1000 * offsets).tolist(),
        max_virtual_phase_center_offset_mm=float(1000 * phase_center_offset.max()),
        path_offset_m=PATH_OFFSET_M, wavelength_mm=float(1000 * c / parameters["min_f"]),
        original_pose_count=len(archived_poses), max_difference_to_original_pose_mm=pose_difference,
        normalization="sum of complex returns divided by number of selected TX poses",
        mf_method="MITO 4096-point range FFT, floor-bin lookup and coherent carrier backprojection",
        metrics=measures,
    )
    payload = json.dumps(report, indent=2, allow_nan=False)
    (args.out / "conversion_report.json").write_text(payload + "\n", encoding="utf-8")
    plot_overlay(axes, amplitude, original, reference, args.out / "sugar_box_mf_overlay.png")
    print(payload, flush=True)


if __name__ == "__main__":
    main()
