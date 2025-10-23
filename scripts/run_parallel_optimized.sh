#!/bin/bash
# 优化的并行结构预测脚本
# 使用GPU 1, 2, 3, 5进行并行预测

echo "============================================"
echo "优化的并行结构预测"
echo "使用GPUs: 1, 2, 3, 5"
echo "时间: $(date)"
echo "============================================"

# 配置
CSV_FILE="data/all_sequences.csv"
CACHE_DIR="cache/structures_optimized"
TOTAL_SEQUENCES=2679

# GPU分配（均匀分布）
# GPU 1: 0-670 (670个序列)
# GPU 2: 670-1340 (670个序列)
# GPU 3: 1340-2010 (670个序列)
# GPU 5: 2010-2679 (669个序列)

# 创建必要的目录
mkdir -p $CACHE_DIR
mkdir -p logs/structure_precompute

echo ""
echo "清理旧的进程..."
pkill -f "precompute_structures_optimized.py" 2>/dev/null
sleep 2

echo ""
echo "启动并行预测进程..."
echo ""

# 启动GPU 1（在CUDA_VISIBLE_DEVICES=1环境下，使用设备0）
echo "启动GPU 1 (序列 0-670)..."
CUDA_VISIBLE_DEVICES=1 python scripts/precompute_structures_optimized.py \
    --gpu-id 1 \
    --csv $CSV_FILE \
    --start-idx 0 \
    --end-idx 670 \
    --cache-dir $CACHE_DIR \
    --batch-size 10 \
    --checkpoint-interval 50 \
    > logs/structure_precompute/gpu_1_output.log 2>&1 &
GPU1_PID=$!
echo "GPU 1 进程启动 (PID: $GPU1_PID)"

# 启动GPU 2
echo "启动GPU 2 (序列 670-1340)..."
CUDA_VISIBLE_DEVICES=2 python scripts/precompute_structures_optimized.py \
    --gpu-id 2 \
    --csv $CSV_FILE \
    --start-idx 670 \
    --end-idx 1340 \
    --cache-dir $CACHE_DIR \
    --batch-size 10 \
    --checkpoint-interval 50 \
    > logs/structure_precompute/gpu_2_output.log 2>&1 &
GPU2_PID=$!
echo "GPU 2 进程启动 (PID: $GPU2_PID)"

# 启动GPU 3
echo "启动GPU 3 (序列 1340-2010)..."
CUDA_VISIBLE_DEVICES=3 python scripts/precompute_structures_optimized.py \
    --gpu-id 3 \
    --csv $CSV_FILE \
    --start-idx 1340 \
    --end-idx 2010 \
    --cache-dir $CACHE_DIR \
    --batch-size 10 \
    --checkpoint-interval 50 \
    > logs/structure_precompute/gpu_3_output.log 2>&1 &
GPU3_PID=$!
echo "GPU 3 进程启动 (PID: $GPU3_PID)"

# 启动GPU 5
echo "启动GPU 5 (序列 2010-2679)..."
CUDA_VISIBLE_DEVICES=5 python scripts/precompute_structures_optimized.py \
    --gpu-id 5 \
    --csv $CSV_FILE \
    --start-idx 2010 \
    --end-idx 2679 \
    --cache-dir $CACHE_DIR \
    --batch-size 10 \
    --checkpoint-interval 50 \
    > logs/structure_precompute/gpu_5_output.log 2>&1 &
GPU5_PID=$!
echo "GPU 5 进程启动 (PID: $GPU5_PID)"

echo ""
echo "============================================"
echo "所有GPU进程已启动！"
echo "进程PIDs: GPU1=$GPU1_PID, GPU2=$GPU2_PID, GPU3=$GPU3_PID, GPU5=$GPU5_PID"
echo ""
echo "监控命令："
echo "  实时监控: python scripts/monitor_parallel_optimized.py"
echo "  查看日志: tail -f logs/structure_precompute/gpu_*.log"
echo "  GPU状态: watch -n 1 nvidia-smi"
echo "============================================"
echo ""

# 可选：等待所有进程完成
echo "等待所有进程完成..."
wait $GPU1_PID $GPU2_PID $GPU3_PID $GPU5_PID

echo ""
echo "============================================"
echo "所有进程已完成！"
echo "时间: $(date)"
echo "============================================"

# 显示最终统计
echo ""
echo "统计缓存结果..."
python -c "
import json
from pathlib import Path

cache_dir = Path('$CACHE_DIR')
total_computed = 0
total_cached = 0
total_failed = 0

for gpu_id in [1, 2, 3, 5]:
    progress_file = cache_dir / f'gpu_{gpu_id}' / 'progress.json'
    if progress_file.exists():
        with open(progress_file) as f:
            data = json.load(f)
            stats = data.get('stats', {})
            computed = stats.get('computed', 0)
            cached = stats.get('cached', 0)
            failed = stats.get('failed', 0)
            total_computed += computed
            total_cached += cached
            total_failed += failed
            print(f'GPU {gpu_id}: 计算={computed}, 缓存={cached}, 失败={failed}')

print(f'\n总计: 计算={total_computed}, 缓存={total_cached}, 失败={total_failed}')
print(f'成功率: {(total_computed/(total_computed+total_failed)*100):.1f}%' if total_computed+total_failed > 0 else 'N/A')
"