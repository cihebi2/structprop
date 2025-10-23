#!/bin/bash

# eSol数据集结构特征预计算启动脚本

echo "============================================"
echo "🚀 启动eSol数据集结构特征预计算"
echo "============================================"
echo ""

# 设置环境变量
export CUDA_VISIBLE_DEVICES=0  # 使用GPU 0
export PYTHONPATH=/home/qlyu/sequence/StructDiff-8.0.0:$PYTHONPATH

# 显示配置信息
echo "📍 工作目录: $(pwd)"
echo "🎯 使用GPU: $CUDA_VISIBLE_DEVICES"
echo "🐍 Python路径: $(which python)"
echo ""

# 检查Python环境
echo "📦 检查Python环境..."
python -c "import torch; print(f'PyTorch版本: {torch.__version__}')"
python -c "import torch; print(f'CUDA可用: {torch.cuda.is_available()}')"
python -c "import torch; print(f'GPU数量: {torch.cuda.device_count()}')"
echo ""

# 创建必要的目录
echo "📂 创建必要的目录..."
mkdir -p logs/esol_precompute
mkdir -p structure_cache_esol
echo ""

# 启动预计算脚本
echo "🔄 开始预计算..."
echo "============================================"
echo ""

# 运行预计算脚本
python precompute_esol_structures.py

# 检查退出状态
if [ $? -eq 0 ]; then
    echo ""
    echo "============================================"
    echo "✅ eSol结构特征预计算成功完成!"
    echo "============================================"
else
    echo ""
    echo "============================================"
    echo "❌ eSol结构特征预计算失败!"
    echo "============================================"
    exit 1
fi