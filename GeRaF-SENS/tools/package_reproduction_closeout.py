"""Package verified real RF inputs and the current closeout source for the RTX 5090."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile


def sha256(content):
    return hashlib.sha256(content).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prefix", default="geraf-reproduction-closeout")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    prefix = Path(args.prefix)
    sources = subprocess.check_output(
        ["git", "-C", str(repo), "ls-files", "-z", "--", "geraf", "configs", "setup.py", "pyproject.toml", "LICENSE"])
    files = {}
    for item in sources.split(b"\0"):
        if item:
            relative = Path(item.decode("utf-8"))
            files[(Path("src") / relative).as_posix()] = (repo / relative).read_bytes()
    for name in ("geraf1_depth_scan.py", "geraf1_offcenter.py", "geraf1_sugar_box.py", "smoke_test_geraf.py",
                 "synthetic_rf_experiment.py", "geraf1_closeout.py", "collect_reproduction_closeout.py",
                 "prepare_paper_alignment.py", "evaluate_geraf_meshes.py", "train.py", "test.py"):
        files[f"src/tools/{name}"] = (repo / "tools" / name).read_bytes()
    files["run_closeout.sh"] = (repo / "tools/run_reproduction_closeout.sh").read_bytes().replace(b"\r\n", b"\n")
    files["prepare_alignment.sh"] = (repo / "tools/prepare_alignment_server.sh").read_bytes().replace(b"\r\n", b"\n")
    for name in ("mmnorm_metric_audit.json", "mmnorm_four_cases.csv"):
        files[f"prior_results/{name}"] = (repo.parent / "GeRaF-5090_结果/复现收尾汇总" / name).read_bytes()
    protocols = {
        "checked_on": "2026-11-23",
        "mmNorm": {
            "source": "https://laura-dodds.github.io/papers/mmNorm.pdf",
            "sections": "5, 6.2 and Fig.12",
            "objects": 61, "fscore_threshold_m": 0.015, "shape_translation": "signed P80 height offset",
            "median_shape_fscore": 0.96, "median_position_error_mm": 6.0,
            "our_cases": 4, "our_objects": 2,
        },
        "GeRaF_1": {
            "source": "https://arxiv.org/html/2605.29097v1",
            "sections": "8, 9 and Appendix C",
            "training_steps": 50000, "mesh_sample_points": 5000, "fscore_threshold_m": 0.01,
            "alignment": "Aligned to camera reference",
            "our_closeout_steps": 2400, "our_closeout_seeds": [42, 43, 44],
            "our_closeout_ray_grids": [6, 12], "our_closeout_apertures": 1,
            "our_closeout_data": "MITO sugar box LOS, 16384 chirps, 4 RX, 64 filtered ADC samples",
            "budget_label": "Fixed-budget adaptation",
        },
        "GeRaF_2": {
            "source": "https://arxiv.org/html/2605.29098v1",
            "sections": "6.1 and Table 1",
            "steps_per_rf_stage": 100000, "mesh_sample_points": 10000, "fscore_threshold_m": 0.015,
            "alignment": "Rigidly aligned to camera reference",
            "object_selection": "Box removed for hidden-object scoring",
            "our_existing_tests": "Synthetic off-center sphere and shell, 51-run screening batch",
            "our_hidden_surface_result": "No independent inner surface in 45 RF-fitted runs",
        },
        "data_access": {
            "source": "https://github.com/VictorLlu/GeRaF-SENS/blob/main/docs/PrepareData.md",
            "dataset_link_status": "Dropbox placeholder in the public data preparation document",
            "needed_for_original_data_comparison": [
                "Multi-view RF data and antenna poses", "Calibrated RGB camera views",
                "Optical reference meshes", "Object crop and evaluation alignment transforms",
            ],
        },
    }
    files["paper_protocols.json"] = (json.dumps(protocols, indent=2) + "\n").encode()
    files["alignment_profile_notes.json"] = json.dumps(dict(
        command="bash prepare_alignment.sh GPU_INDEX",
        action="Compile, export paper-aligned configurations, benchmark 10 steps with the 50000-step schedule",
        geraf1_training_steps=50000, geraf2_steps_per_stage=100000,
        geraf2_architecture=dict(layers=8, width=256, encoding_levels=10),
        remaining="Author multi-view data, complete optical references and alignment parameters are unavailable",
        previous_closeout="run_closeout.sh retains the earlier 2400-step adaptation batch",
    ), indent=2).encode()
    expected = {relative: sha256(content) for relative, content in files.items()}
    temp = args.out.with_name(args.out.name + ".tmp")
    with tarfile.open(args.previous, "r:gz") as previous, tarfile.open(temp, "w:gz", compresslevel=4) as archive:
        manifest = previous.extractfile("geraf-ray-density/inputs.sha256").read().decode("ascii")
        old_hashes = dict(line.split("  ", 1)[::-1] for line in manifest.splitlines())
        for entry in previous:
            relative = Path(entry.name).relative_to("geraf-ray-density").as_posix()
            if not (relative.startswith("case/") or relative == "reference.ply"):
                continue
            content = previous.extractfile(entry).read()
            if sha256(content) != old_hashes[relative]:
                raise ValueError(f"Prior archive checksum mismatch: {relative}")
            expected[relative] = sha256(content)
            files[relative] = content
        checksum = "".join(f"{expected[name]}  {name}\n" for name in sorted(expected)).encode("ascii")
        files["inputs.sha256"] = checksum
        for name, content in sorted(files.items()):
            entry = tarfile.TarInfo((prefix / name).as_posix())
            entry.size = len(content)
            entry.mode = 0o755 if name.endswith(".sh") else 0o644
            archive.addfile(entry, io.BytesIO(content))
    with tarfile.open(temp, "r:gz") as verify:
        for name, checksum in expected.items():
            if sha256(verify.extractfile((prefix / name).as_posix()).read()) != checksum:
                raise ValueError(f"Packaged checksum mismatch: {name}")
    temp.replace(args.out)
    checksum = sha256(args.out.read_bytes())
    args.out.with_name(args.out.name + ".sha256").write_text(f"{checksum}  {args.out.name}\n", encoding="ascii")
    print(json.dumps(dict(archive=str(args.out.resolve()), bytes=args.out.stat().st_size,
                          verified_files=len(expected), sha256=checksum), indent=2))


if __name__ == "__main__":
    main()
