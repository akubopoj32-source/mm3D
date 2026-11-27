"""Collect every finished seed and failed job in a server closeout batch."""
import argparse
import csv
import json
from pathlib import Path
import statistics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    args = parser.parse_args()
    planned = [(grid, seed) for grid in (6, 12) for seed in (42, 43, 44)]
    rows = []
    groups = []
    for grid, seed in planned:
        path = args.batch / f"train-grid-{grid}-seed-{seed}" / "closeout_report.json"
        report = json.loads(path.read_text()) if path.is_file() else {}
        exit_path = args.batch / f"train-grid-{grid}-seed-{seed}.exitcode"
        failed = exit_path.is_file() and exit_path.read_text().strip() != "0"
        if report.get("state") == "complete" and not failed:
            if report["seed"] != seed or report["ray_grid"] != grid:
                raise ValueError(f"Run configuration mismatch: {path}")
            metrics = report["metrics"] or {}
            row = dict(ray_grid=grid, seed=seed, state="complete", steps=report["steps"],
                       elapsed_s=report["elapsed_s"], visible_points=metrics.get("visible_points", 0),
                       fscore_15mm=metrics.get("fscore_15mm", 0.0),
                       fscore_10mm=metrics.get("fscore_10mm", 0.0),
                       chamfer_squared_sum_mm2=metrics.get("chamfer_squared_sum_mm2"),
                       bidirectional_mean_mm=metrics.get("bidirectional_mean_mm"),
                       checkpoint_sha256=report["checkpoint_sha256"])
        else:
            row = dict(ray_grid=grid, seed=seed, state="failed" if failed else report.get("state", "missing"))
        rows.append(row)

    for grid in (6, 12):
        finished = [row for row in rows if row["ray_grid"] == grid and row["state"] == "complete"]
        finite_geometry = [row for row in finished if row["bidirectional_mean_mm"] is not None]
        entry = dict(ray_grid=grid, completed=len(finished), expected=3,
                     models_with_visible_geometry=len(finite_geometry))
        for metric in ("fscore_10mm", "fscore_15mm", "bidirectional_mean_mm", "chamfer_squared_sum_mm2"):
            values = [row[metric] for row in finished if row[metric] is not None]
            entry[metric] = dict(n=len(values), mean=statistics.mean(values) if values else None,
                                sample_sd=statistics.stdev(values) if len(values) > 1 else None)
        groups.append(entry)

    scans = []
    for grid in (6, 12):
        path = args.batch / f"eval-grid-{grid}" / "depth_scan.json"
        data = json.loads(path.read_text()) if path.is_file() else {}
        scans.append(dict(ray_grid=grid, state=data.get("state", "missing"), report=str(path.relative_to(args.batch))))
    paired = []
    if all(scan["state"] == "complete" for scan in scans):
        for grid in (6, 12):
            data = json.loads((args.batch / f"eval-grid-{grid}/depth_scan.json").read_text())
            offsets = {row["offset_mm"]: row for row in data["offsets"]}
            for candidate in (-10, 5):
                delta = [a["loss"] - b["loss"] for a, b in
                         zip(offsets[30]["rf_batches"], offsets[candidate]["rf_batches"], strict=True)]
                paired.append(dict(ray_grid=grid, comparison=f"loss_at_30_minus_loss_at_{candidate}",
                                   mean=statistics.mean(delta), by_batch=delta,
                                   batches_preferring_30=sum(value < 0 for value in delta)))
    report = dict(
        state="complete" if len([row for row in rows if row["state"] == "complete"]) == 6
              and all(scan["state"] == "complete" for scan in scans) else "incomplete",
        planned_training_jobs=6, training_jobs=rows, aggregates=groups,
        fixed_checkpoint_scans=scans, fixed_checkpoint_paired_losses=paired,
        scope="Repeated-seed fixed-budget adaptation on one real LOS aperture",
    )
    fields = ("ray_grid", "seed", "state", "steps", "elapsed_s", "visible_points",
              "fscore_10mm", "fscore_15mm", "bidirectional_mean_mm", "chamfer_squared_sum_mm2", "checkpoint_sha256")
    with (args.batch / "training_results.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp = args.batch / "batch_summary.tmp"
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(args.batch / "batch_summary.json")
    print(json.dumps(dict(state=report["state"], aggregates=groups), indent=2))


if __name__ == "__main__":
    main()
