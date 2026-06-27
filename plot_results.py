#!/usr/bin/env python3
"""
RE3 核心实验画图脚本
从 CSV 文件生成论文风格的 Figure 4 / 6 / 9 / 10 学习曲线图
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import argparse
import warnings
warnings.filterwarnings('ignore')

# ========== 论文风格设置 ==========
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['mathtext.fontset'] = 'dejavusans'
plt.rcParams['axes.linewidth'] = 0.5
plt.rcParams['xtick.major.width'] = 0.5
plt.rcParams['xtick.minor.width'] = 0.5
plt.rcParams['ytick.major.width'] = 0.5
plt.rcParams['ytick.minor.width'] = 0.5

# 颜色
COLORS = {
    'RAD+RE3':     (247/255, 112/255, 136/255),  # 红色
    'Dreamer+RE3': (128/255, 150/255, 244/255),  # 蓝色
    'RAD':         (112/255, 112/255, 112/255),  # 灰色
    'DrQ':         (130/255, 180/255, 130/255),  # 绿色
    'Dreamer':     (180/255, 180/255, 80/255),   # 黄色
    'RAD+RND':     (255/255, 165/255, 0/255),    # 橙色
    'RAD+ICM':     (128/255, 0/255, 128/255),    # 紫色
    'RAD+RE3+PT':  (220/255, 50/255, 50/255),    # 深红
}

# 每个任务的值域
YLIMS = {
    'hopper_hop':              (-7, 350),
    'walker_run_sparse':       (-11, 550),
    'cheetah_run_sparse':      (-14, 700),
    'quadruped_run':           (-10, 500),
    'cartpole_swingup_sparse': (-20, 1000),
    'pendulum_swingup':        (-20, 1000),
    'hopper_stand':            (-20, 1000),
    'acrobot_swingup':         (-4, 200),
    'walker_run':              (-12, 600),
    'cartpole_balance':        (400, 1000),
}

# 名字美化
def env_label(env: str) -> str:
    return ' '.join(w.capitalize() for w in env.split('_'))


def smooth(arr, window=5):
    """简单滑动平均"""
    if len(arr) < window:
        return arr
    return np.convolve(arr, np.ones(window)/window, mode='valid')


def plot_learning_curve(ax, df, env, method, linewidth=2.5):
    """在 ax 上画一条学习曲线 (mean ± std)"""
    env_df = df[df['env'] == env]
    if len(env_df) == 0:
        return

    seeds = env_df['seed'].unique()
    returns_list = []
    for s in seeds:
        r = env_df[env_df['seed'] == s]['episode_reward'].values
        if len(r) > 0:
            returns_list.append(r)

    if not returns_list:
        return

    # 对齐长度
    min_len = min(len(r) for r in returns_list)
    returns_aligned = [r[:min_len] for r in returns_list]

    step = env_df[env_df['seed'] == seeds[0]]['step'].values[:min_len] / 1e6

    avg = np.mean(returns_aligned, axis=0)
    std = np.std(returns_aligned, axis=0)

    color = COLORS.get(method, (100/255, 100/255, 100/255))
    ax.plot(step, avg, color=color, label=method, linewidth=linewidth)
    ax.fill_between(step, avg-std, avg+std,
                    facecolor=(*color, 0.15), edgecolor=(0,0,0,0))


def fig4_rad_re3(df, save_dir='plots'):
    """Figure 4: RAD vs RAD+RE3 核心3任务"""
    tasks = ['walker_run_sparse', 'hopper_hop', 'cheetah_run_sparse']
    ncol = 3
    fig, axs = plt.subplots(1, ncol, figsize=(5*ncol, 4), dpi=150)

    for idx, env in enumerate(tasks):
        ax = axs[idx]
        for method in ['RAD', 'RAD+RE3']:
            plot_learning_curve(ax, df, env, method)
        ax.set_xlabel('Environment Steps ($\\times 10^6$)', fontsize=14)
        ax.set_ylabel('Episode Return', fontsize=14)
        ax.tick_params(labelsize=12)
        ax.set_title(env_label(env), fontsize=14)
        ax.grid(alpha=0.5, linestyle=':', linewidth=0.25)
        ax.set_xlim(0, 0.5)
        ax.set_ylim(*YLIMS.get(env, (-20, 1000)))
        ax.legend(fontsize=12, edgecolor='black', borderaxespad=0.1, handlelength=1.25)

    plt.tight_layout()
    fig.savefig(f'{save_dir}/fig4_core.pdf', dpi=200, bbox_inches='tight')
    fig.savefig(f'{save_dir}/fig4_core.png', dpi=200, bbox_inches='tight')
    print(f"  → {save_dir}/fig4_core.pdf")


def fig6_comparison(df, save_dir='plots'):
    """Figure 6: RAD vs RND vs ICM vs RE3"""
    tasks = ['walker_run_sparse', 'hopper_hop', 'cheetah_run_sparse']
    ncol = 3
    fig, axs = plt.subplots(1, ncol, figsize=(5*ncol, 4), dpi=150)

    for idx, env in enumerate(tasks):
        ax = axs[idx]
        for method in ['RAD', 'RAD+RND', 'RAD+ICM', 'RAD+RE3']:
            plot_learning_curve(ax, df, env, method)
        ax.set_xlabel('Environment Steps ($\\times 10^6$)', fontsize=14)
        ax.set_ylabel('Episode Return', fontsize=14)
        ax.tick_params(labelsize=12)
        ax.set_title(env_label(env), fontsize=14)
        ax.grid(alpha=0.5, linestyle=':', linewidth=0.25)
        ax.set_xlim(0, 0.5)
        ax.set_ylim(*YLIMS.get(env, (-20, 1000)))
        ax.legend(fontsize=10, edgecolor='black', borderaxespad=0.1, handlelength=1.25)

    plt.tight_layout()
    fig.savefig(f'{save_dir}/fig6_exploration.pdf', dpi=200, bbox_inches='tight')
    fig.savefig(f'{save_dir}/fig6_exploration.png', dpi=200, bbox_inches='tight')
    print(f"  → {save_dir}/fig6_exploration.pdf")


def fig9_finetune(df, save_dir='plots'):
    """Figure 9: 预训练后微调 Hopper Hop + Hopper Stand"""
    tasks = ['hopper_hop', 'hopper_stand']
    ncol = 2
    fig, axs = plt.subplots(1, ncol, figsize=(5*ncol, 4), dpi=150)

    for idx, env in enumerate(tasks):
        ax = axs[idx]
        for method in ['RAD+RE3', 'RAD+RE3+PT']:
            plot_learning_curve(ax, df, env, method)
        ax.set_xlabel('Environment Steps ($\\times 10^6$)', fontsize=14)
        ax.set_ylabel('Episode Return', fontsize=14)
        ax.tick_params(labelsize=12)
        ax.set_title(env_label(env), fontsize=14)
        ax.grid(alpha=0.5, linestyle=':', linewidth=0.25)
        ax.set_xlim(0, 0.5)
        ax.set_ylim(*YLIMS.get(env, (-20, 1000)))
        ax.legend(fontsize=12, edgecolor='black', borderaxespad=0.1, handlelength=1.25)

    plt.tight_layout()
    fig.savefig(f'{save_dir}/fig9_finetune.pdf', dpi=200, bbox_inches='tight')
    fig.savefig(f'{save_dir}/fig9_finetune.png', dpi=200, bbox_inches='tight')
    print(f"  → {save_dir}/fig9_finetune.pdf")


def fig10_ablation(df, save_dir='plots'):
    """Figure 10: 消融实验 — k值 + 初始化"""
    task = 'hopper_hop'

    # 检查数据中是否有 k 和 init 信息
    ab_df = df[(df['env'] == task) & (df['method'] == 'RE3 Ablation')]

    fig, axs = plt.subplots(1, 2, figsize=(10, 4), dpi=150)

    # ------ (c) k 值 ------
    ax = axs[0]
    k_colors = {1: '#1f77b4', 3: '#ff7f0e', 5: '#2ca02c', 7: '#d62728', 9: '#9467bd'}
    # 如果 ablation 数据有 k 列，按 k 分组; 否则按 seed 简单区分
    k_vals = ab_df['k'].unique() if 'k' in ab_df.columns else [3]
    if len(k_vals) <= 1:
        # 无法区分的 fallback
        ax.text(0.5, 0.5, 'Need k-column in CSV', transform=ax.transAxes, ha='center')
    else:
        for k in sorted(k_vals):
            k_df = ab_df[ab_df['k'] == k]
            seeds = k_df['seed'].unique()
            returns = [k_df[k_df['seed']==s]['episode_reward'].values for s in seeds]
            min_len = min(len(r) for r in returns)
            returns_a = [r[:min_len] for r in returns]
            step = k_df[k_df['seed']==seeds[0]]['step'].values[:min_len] / 1e6
            avg = np.mean(returns_a, axis=0)
            std = np.std(returns_a, axis=0)
            c = k_colors.get(k, 'gray')
            ax.plot(step, avg, color=c, label=f'k={k}', linewidth=2)
            ax.fill_between(step, avg-std, avg+std, facecolor=(*c if isinstance(c, tuple) else (0,0,0), 0.1), edgecolor=(0,0,0,0))

    ax.set_xlabel('Environment Steps ($\\times 10^6$)', fontsize=12)
    ax.set_ylabel('Episode Return', fontsize=12)
    ax.set_title(f'{env_label(task)} — Effect of k', fontsize=14)
    ax.grid(alpha=0.3, linestyle=':', linewidth=0.25)
    ax.legend(fontsize=10)
    ax.set_xlim(0, 0.5)

    # ------ (d) 初始化 ------
    ax = axs[1]
    init_colors = {
        'kaiming_uniform': '#e41a1c', 'kaiming_normal': '#377eb8',
        'xavier_uniform': '#4daf4a', 'xavier_normal': '#984ea3',
        'orthogonal': '#ff7f00'
    }
    init_vals = ab_df['init'].unique() if 'init' in ab_df.columns else []
    if len(init_vals) <= 1:
        ax.text(0.5, 0.5, 'Need init-column in CSV', transform=ax.transAxes, ha='center')
    else:
        for init in sorted(init_vals):
            init_df = ab_df[ab_df['init'] == init]
            seeds = init_df['seed'].unique()
            returns = [init_df[init_df['seed']==s]['episode_reward'].values for s in seeds]
            min_len = min(len(r) for r in returns)
            returns_a = [r[:min_len] for r in returns]
            step = init_df[init_df['seed']==seeds[0]]['step'].values[:min_len] / 1e6
            avg = np.mean(returns_a, axis=0)
            std = np.std(returns_a, axis=0)
            c = init_colors.get(init, 'gray')
            label = init.replace('_', ' ').title()
            ax.plot(step, avg, color=c, label=label, linewidth=1.5)
            ax.fill_between(step, avg-std, avg+std, alpha=0.1, color=c)

    ax.set_xlabel('Environment Steps ($\\times 10^6$)', fontsize=12)
    ax.set_ylabel('Episode Return', fontsize=12)
    ax.set_title(f'{env_label(task)} — Effect of Initialization', fontsize=14)
    ax.grid(alpha=0.3, linestyle=':', linewidth=0.25)
    ax.legend(fontsize=8)
    ax.set_xlim(0, 0.5)

    plt.tight_layout()
    fig.savefig(f'{save_dir}/fig10_ablation.pdf', dpi=200, bbox_inches='tight')
    fig.savefig(f'{save_dir}/fig10_ablation.png', dpi=200, bbox_inches='tight')
    print(f"  → {save_dir}/fig10_ablation.pdf")


def fig4_all6(df, save_dir='plots'):
    """Figure 4 完整版: 全部6任务 (可选)"""
    tasks = ['walker_run_sparse', 'hopper_hop', 'quadruped_run',
             'cheetah_run_sparse', 'cartpole_swingup_sparse', 'pendulum_swingup']
    ncol = 3
    nrow = 2
    fig, axs = plt.subplots(nrow, ncol, figsize=(5*ncol, 4*nrow), dpi=150)
    axs = axs.flatten()

    for idx, env in enumerate(tasks):
        ax = axs[idx]
        for method in ['RAD', 'RAD+RE3']:
            plot_learning_curve(ax, df, env, method)
        ax.set_xlabel('Environment Steps ($\\times 10^6$)', fontsize=12)
        ax.set_ylabel('Episode Return', fontsize=12)
        ax.tick_params(labelsize=10)
        ax.set_title(env_label(env), fontsize=14)
        ax.grid(alpha=0.3, linestyle=':', linewidth=0.25)
        ax.set_xlim(0, 0.5)
        ax.set_ylim(*YLIMS.get(env, (-20, 1000)))
        ax.legend(fontsize=10, edgecolor='black', borderaxespad=0.1, handlelength=1.25)

    plt.tight_layout()
    fig.savefig(f'{save_dir}/fig4_full6.pdf', dpi=200, bbox_inches='tight')
    fig.savefig(f'{save_dir}/fig4_full6.png', dpi=200, bbox_inches='tight')
    print(f"  → {save_dir}/fig4_full6.pdf")


def main():
    parser = argparse.ArgumentParser(description='RE3 结果画图')
    parser.add_argument('--csv', type=str, default='results_all.csv',
                        help='实验结果 CSV (由 collect_results.py 生成)')
    parser.add_argument('--save_dir', type=str, default='plots',
                        help='图片保存目录')
    parser.add_argument('--figs', type=str, default='4,6,9,10',
                        help='要生成的图，逗号分隔，如 4,6,9,10')
    args = parser.parse_args()

    Path(args.save_dir).mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.csv)
    print(f"加载 {len(df)} 条记录")
    print(f"环境: {sorted(df['env'].unique())}")
    print(f"方法: {sorted(df['method'].unique())}")
    print(f"种子数: {len(df['seed'].unique())}")
    print()

    figs = args.figs.split(',')
    if '4' in figs:
        print("[Figure 4] RAD vs RAD+RE3 核心3任务")
        fig4_rad_re3(df, args.save_dir)
        print("[Figure 4-full] 全部6任务 (可选)")
        fig4_all6(df, args.save_dir)
    if '6' in figs:
        print("[Figure 6] RE3 vs RND vs ICM")
        fig6_comparison(df, args.save_dir)
    if '9' in figs:
        print("[Figure 9] 预训练+微调")
        fig9_finetune(df, args.save_dir)
    if '10' in figs:
        print("[Figure 10] 消融实验")
        fig10_ablation(df, args.save_dir)

    print(f"\n所有图片保存在 {args.save_dir}/")


if __name__ == '__main__':
    main()
