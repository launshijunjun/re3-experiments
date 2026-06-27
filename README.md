# RE3 核心实验复现

## 准备

把 `experiments/` 目录上传到服务器 `/root/`（scp / U盘 / 网盘）

## 三步走

```bash
# 1. 装环境 (5分钟)
cd /root/experiments && bash SETUP.sh

# 2. 拷脚本 + 跑实验 (~40小时)
cp /root/experiments/{run_core_experiments.sh,collect_results.py,plot_results.py} /root/sj-tmp/RE3/
tmux new -s re3
conda activate re3
cd /root/sj-tmp/RE3
bash run_core_experiments.sh
# Ctrl+B D 退出, 关终端

# 3. 收结果
tmux attach -s re3      # 回来看
python3 collect_results.py
python3 plot_results.py
ls plots/
```

## 实验内容

| 脚本参数 | 对应论文 | 内容 | 耗时 |
|---------|---------|------|------|
| `--fig4` | Fig 4 | RAD vs RE3, 3任务×3种子 | ~8h |
| `--fig6` | Fig 6 | RE3 vs RND vs ICM, 3任务×3种子 | ~12h |
| `--fig9` | Fig 9 | 预训练+微调 Hopper | ~8h |
| `--fig10` | Fig 10 | 消融(k值/初始化) | ~10h |
| (默认) | 以上全部 | | **~38h** |

```bash
# 也可以分阶段跑
bash run_core_experiments.sh --fig4
bash run_core_experiments.sh --fig6
# ...
```

## 输出

```
plots/
├── fig4_core.pdf        # RAD vs RAD+RE3
├── fig6_exploration.pdf # vs RND/ICM
├── fig9_finetune.pdf    # 预训练+微调
└── fig10_ablation.pdf   # k值+初始化
```

> **注意**: 如果训练报错说参数名不对（如 `use_rnd`/`k/encoder_init` 等），检查 `rad_re3/train.py` 里的实际参数名然后改 `run_core_experiments.sh`。
