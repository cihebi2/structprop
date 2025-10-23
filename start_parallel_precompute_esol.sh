#!/bin/bash

# eSol数据集并行结构特征预计算启动脚本
# 使用GPU 4和5分别处理训练集和测试集

echo "============================================"
echo "🚀 启动eSol数据集并行结构特征预计算"
echo "============================================"
echo ""

# 设置Python路径
export PYTHONPATH=/home/qlyu/sequence/StructDiff-8.0.0:$PYTHONPATH

# 显示配置信息
echo "📍 工作目录: $(pwd)"
echo "🎯 GPU配置:"
echo "  • GPU 4: 处理训练集（2019个序列）"
echo "  • GPU 5: 处理测试集（660个序列）"
echo "🐍 Python路径: $(which python)"
echo ""

# 检查Python环境
echo "📦 检查Python环境..."
python -c "import torch; print(f'PyTorch版本: {torch.__version__}')"
echo ""

# 创建必要的目录
echo "📂 创建必要的目录..."
mkdir -p logs/esol_precompute
mkdir -p structure_cache_esol
echo ""

# 检查GPU状态
echo "🔍 检查GPU状态..."
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv
echo ""

# 启动训练集预计算（GPU 4）
echo "🔄 启动训练集预计算（GPU 4）..."
CUDA_VISIBLE_DEVICES=4 python precompute_esol_train.py > logs/esol_precompute/train_gpu4.out 2>&1 &
TRAIN_PID=$!
echo "  ✓ 训练集进程已启动 (PID: $TRAIN_PID)"

# 稍等片刻，避免同时初始化模型
sleep 5

# 启动测试集预计算（GPU 5）
echo "🔄 启动测试集预计算（GPU 5）..."
CUDA_VISIBLE_DEVICES=5 python precompute_esol_test.py > logs/esol_precompute/test_gpu5.out 2>&1 &
TEST_PID=$!
echo "  ✓ 测试集进程已启动 (PID: $TEST_PID)"

echo ""
echo "============================================"
echo "📊 进程监控信息"
echo "============================================"
echo "训练集进程 PID: $TRAIN_PID"
echo "测试集进程 PID: $TEST_PID"
echo ""
echo "📝 日志文件："
echo "  • 训练集: logs/esol_precompute/train_gpu4.out"
echo "  • 测试集: logs/esol_precompute/test_gpu5.out"
echo ""
echo "💡 监控命令："
echo "  • 查看训练集进度: tail -f logs/esol_precompute/train_gpu4.out"
echo "  • 查看测试集进度: tail -f logs/esol_precompute/test_gpu5.out"
echo "  • 查看GPU使用: watch -n 1 nvidia-smi"
echo "  • 查看缓存文件: find structure_cache_esol -name '*.pkl' | wc -l"
echo ""
echo "⚠️ 停止进程："
echo "  • 停止训练集: kill -TERM $TRAIN_PID"
echo "  • 停止测试集: kill -TERM $TEST_PID"
echo "  • 停止所有: kill -TERM $TRAIN_PID $TEST_PID"
echo ""
echo "============================================"
echo "✅ 并行预计算已启动，进程在后台运行"
echo "============================================"

# 保存进程ID到文件
echo "$TRAIN_PID" > .esol_train_pid
echo "$TEST_PID" > .esol_test_pid

# 等待用户输入（可选）
echo ""
echo "按 Ctrl+C 退出（进程将继续在后台运行）"
echo ""

# 可选：监控进程状态
while true; do
    # 检查进程是否仍在运行
    if ps -p $TRAIN_PID > /dev/null 2>&1; then
        TRAIN_STATUS="🟢 运行中"
    else
        TRAIN_STATUS="🔴 已停止"
    fi
    
    if ps -p $TEST_PID > /dev/null 2>&1; then
        TEST_STATUS="🟢 运行中"
    else
        TEST_STATUS="🔴 已停止"
    fi
    
    # 统计缓存文件数
    CACHE_COUNT=$(find structure_cache_esol -name "*.pkl" 2>/dev/null | wc -l)
    
    # 显示状态
    echo -ne "\r状态 | 训练集: $TRAIN_STATUS | 测试集: $TEST_STATUS | 缓存文件: $CACHE_COUNT"
    
    # 如果两个进程都停止，退出循环
    if [[ $TRAIN_STATUS == "🔴 已停止" ]] && [[ $TEST_STATUS == "🔴 已停止" ]]; then
        echo ""
        echo ""
        echo "============================================"
        echo "✅ 所有进程已完成"
        echo "============================================"
        break
    fi
    
    sleep 5
done