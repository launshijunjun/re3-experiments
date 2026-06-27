#!/bin/bash
# ============================================================
# RE3 环境一键配置
# 服务器: Xeon E5-2650 v3 / 50GB RAM / RTX 3090
# 全部文件放 /root/sj-tmp (50GB 快盘)
# 系统盘 / (30GB) 不动
# ============================================================
set -e

WORK_DIR="/root/sj-tmp/RE3"
CONDA_DIR="/root/sj-tmp/miniconda3"

echo "=== RE3 环境配置 ==="
echo "工作目录: $WORK_DIR"
echo "Conda:     $CONDA_DIR"
echo ""

# ---- 0. 确保快盘存在 ----
mkdir -p /root/sj-tmp

# ---- 1. 安装 Miniconda ----
if ! command -v conda &>/dev/null; then
    echo "[1/6] 安装 Miniconda..."
    wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/mc.sh
    bash /tmp/mc.sh -b -p $CONDA_DIR
    eval "$($CONDA_DIR/bin/conda shell.bash hook)"
    conda init bash
    rm /tmp/mc.sh
fi
eval "$($CONDA_DIR/bin/conda shell.bash hook)"

# ---- 2. 建环境 ----
echo "[2/6] 创建 conda 环境 re3..."
conda config --add pkgs_dirs /root/sj-tmp/conda_pkgs 2>/dev/null || true
conda create -n re3 python=3.7 -y 2>/dev/null || echo "  环境已存在"
conda activate re3

# ---- 3. PyTorch ----
echo "[3/6] 安装 PyTorch 1.7 + CUDA 11.0..."
pip install -q torch==1.7.1+cu110 torchvision==0.8.2+cu110 \
    -f https://download.pytorch.org/whl/torch_stable.html

# ---- 4. 其余依赖 ----
echo "[4/6] 安装其余依赖..."
pip install -q absl-py pyparsing scikit-image termcolor tb-nightly
pip install -q imageio imageio-ffmpeg pandas ipdb tqdm matplotlib kornia yapf sklearn
pip install -q git+https://github.com/deepmind/dm_control.git
pip install -q git+https://github.com/denisyarats/dmc2gym.git
pip install -q git+https://github.com/facebookresearch/hydra@0.11_branch
pip install -q mujoco_py==2.0.2.13

# ---- 5. 克隆 RE3 ----
echo "[5/6] 克隆 RE3 代码..."
if [ ! -d "$WORK_DIR" ]; then
    git clone --depth=1 https://github.com/younggyoseo/RE3.git "$WORK_DIR"
fi
cd "$WORK_DIR/envs/dm_control" && pip install -q -e .
cd "$WORK_DIR"

# ---- 6. 验证 ----
echo "[6/6] 验证..."
python -c "import torch; print(f'  PyTorch {torch.__version__}, CUDA={torch.cuda.is_available()}')"
python -c "import dm_control; print('  dm_control OK')"

echo ""
echo "=== 配置完成 ==="
df -h / /root/sj-tmp 2>/dev/null
echo ""
echo "下一步："
echo "  conda activate re3"
echo "  cd /root/sj-tmp/RE3"
echo "  bash run_core_experiments.sh"
