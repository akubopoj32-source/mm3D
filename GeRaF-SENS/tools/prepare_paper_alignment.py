"""Export explicit GeRaF training profiles and an audit of remaining protocol differences."""
import argparse
import copy
import json
import math
from pathlib import Path
import pprint

import numpy as np
import torch

from geraf1_offcenter import load_stages


RUNTIME_KEYS = (
    "model", "sample_cfg", "radar", "train_dataloader", "val_dataloader",
    "test_dataloader", "train_cfg", "optim_wrapper", "param_scheduler",
    "default_hooks", "custom_hooks", "randomness",
)


def write_config(path, cfg, adaptation=False):
    imports = "from geraf1_offcenter import GeRaF1Radar, GeRaF1Reflectivity\n\n" if adaptation else ""
    body = "\n\n".join(f"{key} = {pprint.pformat(value, width=100, sort_dicts=False)}"
                         for key, value in cfg.items())
    path.write_text(imports + body + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    stages = load_stages()
    archived = torch.load(args.case / "geraf1/checkpoint.pth", map_location="cpu", weights_only=True)
    model = copy.deepcopy(archived["model_cfg"])
    tx_files = list((args.case / "rf/process").glob("*/mf/*/tpos.npy"))
    if len(tx_files) != 1:
        raise ValueError("Expected one prepared single-aperture case.")
    pair_count = len(np.load(tx_files[0], mmap_mode="r"))
    object_name = tx_files[0].parents[2].name
    # The paper reports a nominal 1024-ray configuration. The released sampler
    # retains the circular subset of a 32-by-32 grid, so record the actual count.
    sample = dict(model["sample_cfg"], N_aperture=32, N_samples=32, N_samples_tgt=64,
                  bank_size=math.ceil(pair_count / 3200), anneal_end=50000)
    model["sample_cfg"] = sample
    model["sdf_network"].update(n_layers=8, d_hidden=256, multires=10)
    one = {key: copy.deepcopy(stages["stage1"][key]) for key in RUNTIME_KEYS if key in stages["stage1"]}
    one.update(model=model, sample_cfg=sample, radar=model["radar_cfg"], randomness=dict(seed=42),
               train_cfg=dict(max_iters=50000, val_interval=50001),
               optim_wrapper=dict(optimizer=dict(type="AdamW", lr=1e-3, weight_decay=0.0),
                                  paramwise_cfg=dict(custom_keys={"sdf_network": dict(lr_mult=0.1)}),
                                  clip_grad=dict(max_norm=35, norm_type=2)),
               param_scheduler=[dict(type="CosineAnnealingLR", begin=0, end=50000,
                                     by_epoch=False, eta_min=0.0)])
    for split in ("train", "val", "test"):
        loader = one[f"{split}_dataloader"]
        loader["num_workers"] = 0
        loader["persistent_workers"] = False
        ds = loader["dataset"]
        ds.update(data_root=str((args.case / "rf").resolve()), object_name=object_name,
                  sample_cfg=sample, radar_cfg=one["radar"])
        if split == "train":
            ds["pipeline"] = [step for step in ds["pipeline"] if step["type"] != "DynamicLossMask"]
    one["default_hooks"]["checkpoint"]["interval"] = 1000
    one["default_hooks"]["logger"]["interval"] = 20
    write_config(args.out / "geraf1_real_aligned.py", one, adaptation=True)

    vision = {key: copy.deepcopy(stages["neus"][key]) for key in RUNTIME_KEYS if key in stages["neus"]}
    vision["randomness"] = dict(seed=42)
    write_config(args.out / "neus_aligned.py", vision)

    for stage in ("stage1", "stage2"):
        cfg = {key: copy.deepcopy(stages[stage][key]) for key in RUNTIME_KEYS if key in stages[stage]}
        cfg["model"]["sdf_network"].update(n_layers=8, d_hidden=256, multires=10)
        cfg["sample_cfg"].update(N_aperture=32, N_samples=32, N_samples_tgt=64)
        cfg["model"]["sample_cfg"] = cfg["sample_cfg"]
        cfg["train_cfg"].update(max_iters=100000, val_interval=100001)
        cfg["randomness"] = dict(seed=42)
        cfg["default_hooks"]["checkpoint"]["interval"] = 1000
        cfg["default_hooks"]["logger"]["interval"] = 20
        cfg["model"]["loss_mode"] = "l2"
        if stage == "stage2":
            cfg["model"]["tgt_sdf_ckpt_path"] = "work_dirs/paper_aligned/neus/latest.pth"
            cfg["model"]["tgt_sdf_network_cfg"] = copy.deepcopy(vision["model"]["sdf_network"])
            cfg["model"]["init_cfg"]["checkpoint"] = "work_dirs/paper_aligned/stage1/latest.pth"
        write_config(args.out / f"geraf2_{stage}_aligned.py", cfg)

    audit = dict(
        geraf1=dict(
            paper="https://arxiv.org/html/2605.29097v1",
            steps=50000, sdf_layers=8, sdf_width=256, encoding_levels=10,
            adc_samples=model["radar_cfg"]["numADCSample"],
            adc_rate_hz=model["radar_cfg"]["adcSampleRate"],
            ray_grid_side=32, coarse_samples=32, target_samples=64,
            antenna_pairs=pair_count, banks=sample["bank_size"],
            largest_bank_pairs=math.ceil(pair_count / sample["bank_size"]),
            source_of_weight_decay_and_clipping="Released GeRaF configuration; unspecified in the 1.0 paper",
            cosine_minimum_lr="0 chosen explicitly; the 1.0 paper states cosine scheduling without its endpoint",
            remaining=[
                "MITO sugar box with one aperture instead of the authors' multi-view data",
                "Circular ray mask makes the effective count lower than nominal 1024",
                "Historical mask thresholds and voxel cache are adaptation choices",
                "Start frequency and other radar calibration follow MITO measurements",
                "5 mm MF target grid and 4 mm extraction grid",
                "Zero isosurface used; the author-selected 1.0 surface level is unavailable",
                "Full-mesh camera reference and author alignment transform are unavailable",
            ]),
        geraf2=dict(
            paper="https://arxiv.org/html/2605.29098v1",
            steps_per_stage=100000, sdf_layers=8, sdf_width=256, encoding_levels=10,
            previous_main_experiment=dict(sdf_layers=4, sdf_width=64, encoding_levels=0),
            loss_choice="L2 following the inherited MF objective described in the papers",
            published_config_difference="Released configs use multires=6, charbonier, and 50000 steps",
            remaining=[
                "Author multi-view RF, calibrated RGB, and optical reference data are required",
                "Vision SDF must be retrained at full capacity before RF stages",
                "Published camera and robot transforms apply to the author data",
                "10000 mesh points, 15 mm F1, declared rigid alignment, and box crop are required",
            ]),
        mmnorm=dict(
            paper="https://laura-dodds.github.io/papers/mmNorm.pdf",
            aligned=["Released reconstruction stages", "15 mm F-score", "P80 height compensation"],
            remaining=["Two objects only", "Spoon camera-to-mesh fit differs from author ICP transform"]),
        launch_status="Profiles exported; full-budget server experiments have not been launched",
    )
    (args.out / "settings_alignment.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
