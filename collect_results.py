#!/usr/bin/env python3
"""
收集所有实验的训练日志，合并为 CSV 文件供画图使用。
每个实验的 logdir 下会有多个 seed 子目录，内含 train.csv 或 eval logs。

CSV 格式: env, seed, step, episode_reward, method
"""

import os
import re
import csv
import argparse
from pathlib import Path
from collections import defaultdict


def parse_logdir(logdir: str, method_name: str) -> list:
    """
    扫描 logdir 目录，找到所有 task/seed 的结果。
    返回 [(env, seed, step, episode_reward, method_name), ...]
    """
    results = []
    root = Path(logdir)

    if not root.exists():
        print(f"  [WARN] 目录不存在: {logdir}")
        return results

    # 尝试多种目录结构
    # 结构1: logdir/task/seed/eval.csv 或 log.csv
    # 结构2: logdir/task_seed/eval.csv

    for subdir in root.iterdir():
        if not subdir.is_dir():
            continue

        # 找 seed 子目录
        seed_dirs = []
        for item in subdir.iterdir():
            if item.is_dir() and item.name.isdigit():
                seed_dirs.append(item.name)

        if seed_dirs:
            task = subdir.name
            for seed_str in seed_dirs:
                seed_dir = subdir / seed_str
                rows = read_eval_logs(seed_dir)
                for env, seed, step, reward in rows:
                    results.append((env or task, seed_str, step, reward, method_name))
        else:
            # 可能是 task=subdir.name, 直接在里面找 CSV
            rows = read_eval_logs(subdir)
            task = subdir.name
            for env, seed, step, reward in rows:
                results.append((env or task, seed or "0", step, reward, method_name))

    return results


def read_eval_logs(directory: Path) -> list:
    """从目录中读取所有可能的评估日志文件"""
    rows = []
    for csv_file in directory.glob("*.csv"):
        try:
            rows.extend(parse_csv(csv_file, directory.name))
        except Exception as e:
            print(f"  [SKIP] {csv_file}: {e}")
    return rows


def parse_csv(filepath: Path, fallback_seed: str = "0") -> list:
    """解析 CSV 文件, 提取 step / episode_reward"""
    rows = []
    with open(filepath, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            # 尝试匹配列名
            env = row.get('env', row.get('environment', ''))
            seed = row.get('seed', fallback_seed)
            step = row.get('step', row.get('env_step', row.get('total_steps', '0')))
            reward = row.get('episode_reward', row.get('eval_reward',
                              row.get('reward', row.get('avg_reward', '0'))))
            try:
                step = float(step)
                reward = float(reward)
                rows.append((env, seed, step, reward))
            except (ValueError, TypeError):
                continue
    return rows


def main():
    parser = argparse.ArgumentParser(description='收集 RE3 实验结果到 CSV')
    parser.add_argument('--logdir', type=str, default='runs',
                        help='训练日志根目录')
    parser.add_argument('--output', type=str, default='results_all.csv',
                        help='输出 CSV 文件路径')
    args = parser.parse_args()

    # 定义方法名映射
    method_map = defaultdict(lambda: "unknown")
    method_map["fig4_rad"] = "RAD"
    method_map["fig4_re3"] = "RAD+RE3"
    method_map["fig6_rad"] = "RAD"
    method_map["fig6_rnd"] = "RAD+RND"
    method_map["fig6_icm"] = "RAD+ICM"
    method_map["fig6_re3"] = "RAD+RE3"
    method_map["fig9_pretrain"] = "RE3 Pretrain"
    method_map["fig9_finetune"] = "RAD+RE3+PT"
    method_map["fig10_k"] = "RE3 Ablation"
    method_map["fig10_init"] = "RE3 Ablation"

    all_rows = []
    logdir_path = Path(args.logdir)

    if not logdir_path.exists():
        print(f"错误: 目录 {args.logdir} 不存在!")
        return

    for exp_dir in logdir_path.iterdir():
        if exp_dir.is_dir():
            print(f"处理: {exp_dir.name}")
            method = method_map.get(exp_dir.name, exp_dir.name)
            rows = parse_logdir(str(exp_dir), method)
            print(f"  找到 {len(rows)} 条记录")
            all_rows.extend(rows)

    if not all_rows:
        print("\n未找到任何结果!")
        return

    # 写入 CSV
    with open(args.output, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['env', 'seed', 'step', 'episode_reward', 'method'])
        writer.writerows(all_rows)

    print(f"\n总计 {len(all_rows)} 条记录 → 保存到 {args.output}")


if __name__ == '__main__':
    main()
