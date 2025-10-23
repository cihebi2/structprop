#!/bin/bash
# 全量数据训练启动脚本
# 使用2679个序列和ESMFold结构进行训练

echo "========================================"
echo "全量数据训练 - ESol溶解度预测"
echo "========================================"
echo "开始时间: $(date)"
echo ""

# 配置
CONFIG_FILE="configs/full_training_config.yaml"
OUTPUT_DIR="outputs/full_training"
EXPERIMENT_NAME="esol_full_$(date +%Y%m%d_%H%M%S)"

# 检查GPU
echo "检查GPU状态..."
nvidia-smi --query-gpu=index,name,memory.used,memory.free --format=csv
echo ""

# 创建输出目录
mkdir -p $OUTPUT_DIR

# 准备数据文件（合并训练集和验证集）
echo "准备数据文件..."
if [ ! -f "data/esol_train_full.csv" ]; then
    echo "合并训练集和验证集..."
    python -c "
import pandas as pd
# 读取原始数据
train_df = pd.read_csv('data/eSol_train.csv')
test_df = pd.read_csv('data/eSol_test.csv')
# 使用部分test作为validation
val_df = test_df.sample(frac=0.5, random_state=42)

# 合并训练和验证集
full_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
print(f'总样本数: {len(full_df)}')

# 重新划分数据集 (80/10/10)
n_total = len(full_df)
n_train = int(n_total * 0.8)
n_val = int(n_total * 0.1)

# 打乱数据
full_df = full_df.sample(frac=1, random_state=42).reset_index(drop=True)

# 划分并保存
train_df = full_df[:n_train]
val_df = full_df[n_train:n_train+n_val]
test_df = full_df[n_train+n_val:]

train_df.to_csv('data/esol_train_full.csv', index=False)
val_df.to_csv('data/esol_val_full.csv', index=False)
test_df.to_csv('data/esol_test_full.csv', index=False)

print(f'训练集: {len(train_df)} 样本')
print(f'验证集: {len(val_df)} 样本')
print(f'测试集: {len(test_df)} 样本')
"
fi
echo ""

# 更新配置文件路径
echo "更新配置文件..."
cp $CONFIG_FILE ${CONFIG_FILE}.tmp
sed -i 's|train_path:.*|train_path: "data/esol_train_full.csv"|' ${CONFIG_FILE}.tmp
sed -i 's|val_path:.*|val_path: "data/esol_val_full.csv"|' ${CONFIG_FILE}.tmp
sed -i 's|test_path:.*|test_path: "data/esol_test_full.csv"|' ${CONFIG_FILE}.tmp

# 启动训练
echo "启动训练..."
echo "配置文件: ${CONFIG_FILE}.tmp"
echo "输出目录: $OUTPUT_DIR/$EXPERIMENT_NAME"
echo ""

# 使用GPU 0进行训练
CUDA_VISIBLE_DEVICES=0 python scripts/train_enhanced.py \
    --config ${CONFIG_FILE}.tmp \
    --output_dir $OUTPUT_DIR/$EXPERIMENT_NAME \
    --experiment_name $EXPERIMENT_NAME \
    2>&1 | tee $OUTPUT_DIR/$EXPERIMENT_NAME.log

# 检查训练结果
if [ $? -eq 0 ]; then
    echo ""
    echo "========================================"
    echo "训练完成！"
    echo "模型保存在: $OUTPUT_DIR/$EXPERIMENT_NAME"
    echo "结束时间: $(date)"
    echo "========================================"
    
    # 显示最终指标
    echo ""
    echo "最终训练指标:"
    tail -50 $OUTPUT_DIR/$EXPERIMENT_NAME.log | grep -E "Epoch|Loss|R2|RMSE"
else
    echo ""
    echo "========================================"
    echo "训练失败！请检查日志文件"
    echo "日志: $OUTPUT_DIR/$EXPERIMENT_NAME.log"
    echo "========================================"
fi

# 清理临时文件
rm -f ${CONFIG_FILE}.tmp