"""Validate the batch records and write a human-readable screening report."""
import argparse
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def display(name):
    if name.startswith("geometry_"):
        return {"geometry_original": "真值 SDF · 原网络",
                "geometry_fourier": "真值 SDF · 增宽＋位置编码"}[name]
    roi, weight, depth = name.rsplit("_", 2)
    label = {"uniform": "等权", "echo_ball": "回波峰值邻域", "truth_band": "内球真值表面带"}[roi]
    return f"{label} · 权重 {weight[1:]}× · 深度系数 {depth[1:]}"


def rank_key(row):
    outer = row["outer_error_median_mm"]
    return -row["matched_inner"], -row["inner_fscore_median"], float("inf") if outer is None else outer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    folder = args.results
    manifest, status, screening = [read(folder / f"{name}.json")
                                   for name in ("manifest", "progress", "screening")]
    if status["state"] not in ("complete", "finished_with_failures"):
        parser.error("The batch has not reached a final state.")
    seeds = manifest["seeds"]
    steps = manifest["milestones"]
    done = [read(path) for path in folder.glob("seed_*/*/done.json")]
    failures = read(folder / "failures.json")
    assert len(done) == status["completed"] and len(failures) == status["failed"]
    assert len({(row["seed"], row["configuration"]) for row in done}) == len(done)
    for row in done:
        assert set(row["result"]["milestones"]) == set(map(str, steps))
        for step, result in row["result"]["milestones"].items():
            work = folder / f"seed_{row['seed']}" / row["configuration"] / f"step_{step}"
            assert result["surface"]["checkpoint_reload"]
            for filename in ("checkpoint.pth", "sdf_m.npy"):
                assert (work / filename).stat().st_size > 0
            if result["surface"]["faces"] > 0:
                assert (work / "mesh.ply").stat().st_size > 0
    final = [r for r in screening["all_conditions"] if r["steps"] == steps[-1]]
    normal = [r for r in final if r["configuration"].startswith(("uniform", "echo_ball"))]
    controls = [r for r in final if r not in normal]
    ranked = screening["ranked_without_inner_labels"]
    lines = [
        "# GeRaF 球壳批量实验筛选",
        "",
        f"工作站 {manifest['gpu']}，PyTorch {manifest['torch']}。"
        f"成功 {status['completed']}/{status['total']} 组，失败 {status['failed']} 组。"
        f"每组检查 {', '.join(map(str, steps))} 步的保存结果。",
        "",
        "筛选要求输出有独立闭合内表面，内球 F-score @ 5 mm 不低于 0.50，"
        "中心误差不超过内球半径的一半，且在完整的种子组中至少半数满足条件。",
        "",
    ]
    if ranked:
        lines.append("通过筛选的条件按命中种子数、内表面 F-score 和外壳误差排序。")
        lines.extend(f"- {display(row['configuration'])} · 命中 {row['matched_inner']}/{row['seeds']}"
                     for row in ranked)
    else:
        lines.append("本批不使用内球真值训练的配置中，达到筛选标准的条件为 0。")
    lines.extend(["", f"## {steps[-1]} 步结果", "",
                  "| 条件 | 达标种子 | 有独立内表面的种子 | 内表面 F-score 中位数¹ | 外壳误差中位数（mm） |",
                  "| --- | ---: | ---: | ---: | ---: |"])
    for row in [*sorted(normal, key=rank_key), *sorted(controls, key=rank_key)]:
        fscore = f"{row['inner_fscore_median']:.3f}" if row["any_inner_component"] else "—"
        outer = row["outer_error_median_mm"]
        error = f"{outer:.2f}" if outer is not None else "—"
        lines.append(f"| {display(row['configuration'])} | {row['matched_inner']}/{row['seeds']} "
                     f"| {row['any_inner_component']} | {fscore} | {error} |")
    lines += ["", "¹ 仅在产出独立内表面的种子中统计。", "",
              "## 随训练步数变化", "",
              "| 条件 | " + " | ".join(f"{step} 步达标种子" for step in steps) + " |",
              "| --- | " + " | ".join("---:" for _ in steps) + " |"]
    lookup = {(r["configuration"], r["steps"]): r for r in screening["all_conditions"]}
    for row in [*sorted(normal, key=rank_key), *sorted(controls, key=rank_key)]:
        key = row["configuration"]
        hits = []
        for step in steps:
            score = lookup.get((key, step))
            hits.append(f"{score['matched_inner']}/{score['seeds']}" if score else "—")
        lines.append(f"| {display(key)} | " + " | ".join(hits) + " |")
    lines += ["", "内球真值加权与直接 SDF 监督用于诊断。"
              "雷达配置复用同一个阶段 1 检查点，三个种子检验阶段 2 的初始化和采样波动。"
              "数据来自同一个简化合成场景。"]
    if failures:
        lines += ["", "## 未完成配置", ""]
        lines += [f"- 种子 {row['seed']} · {display(row['configuration'])} · {row['error']}" for row in failures]
    args.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(args.report)


if __name__ == "__main__":
    main()
