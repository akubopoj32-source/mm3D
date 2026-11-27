"""Validate the configurable matched-filter carrier against sugar-box ADC."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geraf.models.model_utils.matched_filter import base_matched_filter, faster_matched_filter
from geraf.ops.RFMatchedFilter import _C

LEGACY_FC = 773.704
PATH_BIAS_M = 0.15
SPEED_SCALED = 2.9979
FFT_SIZE = 4096
LIMIT = 0.002


def load_sample(root):
    report = json.loads((root / "conversion_report.json").read_text(encoding="utf-8"))
    frame = root / "rf/process" / report["object_name"] / "mf/0_0_0"
    chirps = np.linspace(0, report["chirps"] - 1, 8, dtype=int)
    rows = (chirps[:, None] * 4 + np.arange(4)).ravel()
    adc_real, adc_imag, tx, rx = [np.load(frame / f"{name}.npy", mmap_mode="r")[rows]
                                 for name in ("adcr", "adci", "tpos", "rpos")]
    center = np.asarray(report["metrics"]["mf_peak_mm"]) / 1000
    grid = np.stack(np.meshgrid(np.arange(-2, 3), np.arange(-2, 3), np.arange(-1, 2),
                                indexing="ij"), axis=-1).reshape(-1, 3)
    points = (center + 0.005 * grid).astype(np.float32)
    adc = adc_real + 1j * adc_imag
    weight = (np.sin(0.19 * np.arange(len(points))) + 1j * np.cos(0.37 * np.arange(len(points)))).astype(
        np.complex64)
    return adc, tx, rx, points, weight, report["radar_cfg"], chirps


def on_gpu(array, requires_grad=False):
    value = torch.as_tensor(np.ascontiguousarray(array), device="cuda", dtype=torch.float32)
    return value.requires_grad_(requires_grad)


def torch_raw(adc, tx, rx, points, weight, cfg, mixed):
    real, imag = on_gpu(adc.real, True), on_gpu(adc.imag, True)
    t_pos, r_pos, xyz = on_gpu(tx), on_gpu(rx), on_gpu(points)
    if mixed:
        half = len(adc) // 2
        output = faster_matched_filter(
            real[:half], imag[:half], real[half:].detach(), imag[half:].detach(),
            t_pos[:half], r_pos[:half], t_pos[half:], r_pos[half:], xyz, cfg,
        )
    else:
        output = base_matched_filter(real, imag, t_pos, r_pos, xyz, cfg)
    torch.autograd.backward(output, (on_gpu(weight.real), on_gpu(weight.imag)))
    values = output[0].detach().cpu().numpy() + 1j * output[1].detach().cpu().numpy()
    gradient = real.grad.cpu().numpy() + 1j * imag.grad.cpu().numpy()
    return values, gradient


def torch_fft(spectrum, tx, rx, points, weight, cfg, spacing, explicit_carrier):
    real, imag = on_gpu(spectrum.real), on_gpu(spectrum.imag)
    voxels = on_gpu(points.T)
    positions = (on_gpu(tx), on_gpu(rx))
    output = (torch.empty(len(points), device="cuda"), torch.empty(len(points), device="cuda"))
    gradient = (torch.empty_like(real), torch.empty_like(imag))
    parameters = (len(tx), spectrum.shape[1], spacing, cfg["adcSampleRate"], cfg["As_sci"], len(points))
    if explicit_carrier:
        parameters += (cfg["fc_start"],)
    _C.MatchedFilter_fft_forward(real, imag, *positions, *output, voxels, *parameters)
    _C.MatchedFilter_fft_backward_realimag(on_gpu(weight.real), on_gpu(weight.imag), real, imag,
                                         *positions, *gradient, voxels, *parameters)
    return tuple(a.cpu().numpy() + 1j * b.cpu().numpy() for a, b in (output, gradient))


def reference_outputs(adc, spectrum, tx, rx, points, weight, cfg, spacing, frequency):
    delta_t = points.astype(np.float64)[:, None, :] - tx.astype(np.float64)[None, :, :]
    delta_r = points.astype(np.float64)[:, None, :] - rx.astype(np.float64)[None, :, :]
    distance = np.linalg.norm(delta_t, axis=-1) + np.linalg.norm(delta_r, axis=-1) + PATH_BIAS_M
    delay = distance / SPEED_SCALED
    samples = np.arange(adc.shape[1]) / cfg["adcSampleRate"]
    frequencies = frequency + cfg["As_sci"] * samples
    basis = np.exp(-2j * np.pi * delay[..., None] * frequencies[None, None, :])
    direct = np.einsum("pan,an->p", basis, adc) / len(adc)
    direct_grad = np.einsum("pan,p->an", basis.conj(), weight) / len(adc)
    indices = np.floor(distance / (2 * spacing)).astype(int)
    assert indices.min() >= 0 and indices.max() < spectrum.shape[1]
    carriers = np.exp(-2j * np.pi * delay * frequency)
    antenna = np.arange(len(adc))[None, :]
    fft_result = (spectrum[antenna, indices] * carriers).mean(axis=1)
    fft_grad = np.zeros_like(spectrum, dtype=np.complex128)
    np.add.at(fft_grad, (np.broadcast_to(antenna, indices.shape), indices),
              carriers.conj() * weight[:, None] / len(adc))
    return (direct, direct_grad), (fft_result, fft_grad)


def relative_error(observed, reference):
    return float(np.linalg.norm(observed - reference) / np.linalg.norm(reference))


def summarize(observed, expected):
    errors = {name: relative_error(value, reference) for name, value, reference in zip(
        ("complex_forward", "complex_gradient"), observed, expected, strict=True)}
    errors["passed"] = all(np.isfinite(error) and error < LIMIT for error in errors.values())
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--legacy", required=True, type=Path,
                        help="Path for the original binary's regression reference.")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--capture-legacy", action="store_true")
    args = parser.parse_args()
    adc, tx, rx, points, weight, config, chirps = load_sample(args.input)
    spectrum = np.fft.fft(adc, n=FFT_SIZE, axis=1).astype(np.complex64)
    spacing = np.float32(SPEED_SCALED * config["adcSampleRate"] / (2 * config["As_sci"] * FFT_SIZE))
    default_config = {k: v for k, v in config.items() if k != "fc_start"}
    if args.capture_legacy:
        evaluations = {
            "direct": torch_raw(adc, tx, rx, points, weight, default_config, False),
            "mixed": torch_raw(adc, tx, rx, points, weight, default_config, True),
            "fft": torch_fft(spectrum, tx, rx, points, weight, default_config, spacing, False),
        }
        np.savez(args.legacy, **{f"{method}_{i}": value for method, pair in evaluations.items()
                                for i, value in enumerate(pair)})
        return
    if args.report is None:
        parser.error("--report is required for validation.")
    report = dict(gpu=torch.cuda.get_device_name(), chirp_indices=chirps.tolist(),
                  antenna_pairs=len(adc), adc_samples=adc.shape[1], voxels=len(points),
                  frequency_scale_hz=100_000_000, relative_error_limit=LIMIT, by_frequency={})
    measured = {}
    with np.load(args.legacy) as legacy:
        for label, frequency in (("legacy", LEGACY_FC), ("sugar_box", config["fc_start"])):
            cfg = dict(config, fc_start=frequency)
            direct, fft = reference_outputs(adc, spectrum, tx, rx, points, weight, cfg, spacing, frequency)
            mixed_grad = direct[1].copy()
            mixed_grad[len(adc) // 2:] = 0
            observed = {
                "direct": torch_raw(adc, tx, rx, points, weight, cfg, False),
                "mixed": torch_raw(adc, tx, rx, points, weight, cfg, True),
                "fft": torch_fft(spectrum, tx, rx, points, weight, cfg, spacing, True),
            }
            measured[label] = observed["direct"][0]
            checks = {method: summarize(observed[method], expected)
                      for method, expected in (("direct", direct), ("mixed", (direct[0], mixed_grad)),
                                                ("fft", fft))}
            report["by_frequency"][label] = dict(fc_start_ghz=frequency / 10, checks=checks)
        default_observations = {
            "direct": torch_raw(adc, tx, rx, points, weight, default_config, False),
            "mixed": torch_raw(adc, tx, rx, points, weight, default_config, True),
            "fft": torch_fft(spectrum, tx, rx, points, weight, default_config, spacing, False),
        }
        report["legacy_default_bitwise_equal"] = {
            method: all(np.array_equal(value, legacy[f"{method}_{i}"]) for i, value in enumerate(pair))
            for method, pair in default_observations.items()
        }
    report["relative_forward_change_when_using_sugar_box_frequency"] = relative_error(
        measured["sugar_box"], measured["legacy"])
    report["passed"] = (all(check["passed"] for group in report["by_frequency"].values()
                            for check in group["checks"].values())
                        and all(report["legacy_default_bitwise_equal"].values())
                        and report["relative_forward_change_when_using_sugar_box_frequency"] > LIMIT)
    payload = json.dumps(report, indent=2, allow_nan=False)
    args.report.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
