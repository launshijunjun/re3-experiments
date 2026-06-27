#!/bin/bash
# ============================================================
# RE3 核心实验 - 精简版 (3090 ~40h)
# ============================================================
#   bash run_core_experiments.sh           全部运行
#   bash run_core_experiments.sh --fig4    只跑 Fig4
#   bash run_core_experiments.sh --fig6    只跑 Fig6
#   bash run_core_experiments.sh --fig9    只跑 Fig9
#   bash run_core_experiments.sh --fig10   只跑 Fig10
# ============================================================
set -e

cd /root/sj-tmp/RE3/rad_re3

SEEDS=(12345 23451 34512)
LOGDIR="runs"

# ── Fig4: RAD vs RAD+RE3 (3任务 × 2方法 × 3种子 = 18次, ~8h) ──
run_fig4() {
    local tasks=(hopper_hop walker_run_sparse cheetah_run_sparse)
    echo "=== Fig4: RAD vs RE3 (3 tasks) ==="
    for t in "${tasks[@]}"; do
        for s in "${SEEDS[@]}"; do
            echo "[FIG4] RAD $t seed=$s"
            python train.py env=$t batch_size=512 action_repeat=2 \
                logdir=$LOGDIR/fig4_rad/$t seed=$s use_state_entropy=false
        done
        for s in "${SEEDS[@]}"; do
            echo "[FIG4] RAD+RE3 $t seed=$s"
            python train.py env=$t batch_size=512 action_repeat=2 \
                logdir=$LOGDIR/fig4_re3/$t seed=$s
        done
    done
}

# ── Fig6: RE3 vs RND vs ICM (3任务 × 4方法 × 3种子 = 36次, ~12h) ──
run_fig6() {
    local tasks=(hopper_hop walker_run_sparse cheetah_run_sparse)
    echo "=== Fig6: RE3 vs RND vs ICM ==="
    for t in "${tasks[@]}"; do
        # RAD baseline
        for s in "${SEEDS[@]}"; do
            echo "[FIG6] RAD $t seed=$s"
            python train.py env=$t batch_size=512 action_repeat=2 \
                logdir=$LOGDIR/fig6_rad/$t seed=$s use_state_entropy=false
        done
        # RAD+RND
        for s in "${SEEDS[@]}"; do
            echo "[FIG6] RAD+RND $t seed=$s"
            python train.py env=$t batch_size=512 action_repeat=2 \
                logdir=$LOGDIR/fig6_rnd/$t seed=$s \
                use_state_entropy=false use_rnd=true
        done
        # RAD+ICM
        for s in "${SEEDS[@]}"; do
            echo "[FIG6] RAD+ICM $t seed=$s"
            python train.py env=$t batch_size=512 action_repeat=2 \
                logdir=$LOGDIR/fig6_icm/$t seed=$s \
                use_state_entropy=false use_icm=true
        done
        # RAD+RE3
        for s in "${SEEDS[@]}"; do
            echo "[FIG6] RAD+RE3 $t seed=$s"
            python train.py env=$t batch_size=512 action_repeat=2 \
                logdir=$LOGDIR/fig6_re3/$t seed=$s
        done
    done
}

# ── Fig9: 无监督预训练+微调 (Hopper, ~8h) ──
run_fig9() {
    echo "=== Fig9: Pretrain + Finetune Hopper ==="
    local ptask=hopper_hop
    # 阶段1: 预训练 500K (无外在奖励)
    for s in "${SEEDS[@]}"; do
        echo "[FIG9] Pretrain $s"
        python train.py env=$ptask batch_size=512 action_repeat=2 \
            logdir=$LOGDIR/fig9_pretrain/$ptask seed=$s \
            use_extrinsic_reward=false
    done
    # 阶段2: 微调 Hopper Hop + Hopper Stand
    for t in hopper_hop hopper_stand; do
        for s in "${SEEDS[@]}"; do
            echo "[FIG9] Finetune $t seed=$s"
            python train.py env=$t batch_size=512 action_repeat=2 \
                logdir=$LOGDIR/fig9_finetune/$t seed=$s \
                pretrain_dir=$LOGDIR/fig9_pretrain/$ptask/$s
        done
    done
}

# ── Fig10: 消融 (k值 + 初始化, Hopper Hop, ~10h) ──
run_fig10() {
    echo "=== Fig10: Ablation ==="
    # (c) k 值
    for k in 1 3 5 7 9; do
        for s in "${SEEDS[@]}"; do
            echo "[FIG10] k=$k seed=$s"
            python train.py env=hopper_hop batch_size=512 action_repeat=2 \
                logdir=$LOGDIR/fig10_k/k${k} seed=$s k=$k
        done
    done
    # (d) 初始化方法
    for init in kaiming_uniform kaiming_normal xavier_uniform xavier_normal orthogonal; do
        for s in "${SEEDS[@]}"; do
            echo "[FIG10] init=$init seed=$s"
            python train.py env=hopper_hop batch_size=512 action_repeat=2 \
                logdir=$LOGDIR/fig10_init/$init seed=$s encoder_init=$init
        done
    done
}

# ── 入口 ──
case "${1:-all}" in
    --fig4)  run_fig4 ;;
    --fig6)  run_fig6 ;;
    --fig9)  run_fig9 ;;
    --fig10) run_fig10 ;;
    all|*)
        echo "精简核心实验 (Fig4/6/9/10)  预计 ~40h"
        run_fig4; run_fig6; run_fig9; run_fig10
        echo "=== 全部完成 ==="
        echo "收集结果: python3 collect_results.py"
        echo "画图:     python3 plot_results.py"
        ;;
esac
