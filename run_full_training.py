#!/usr/bin/env python3
"""
全量数据训练脚本
使用2679个序列和ESMFold结构进行训练
"""

import os
import sys
import yaml
import shutil
from pathlib import Path
from datetime import datetime

# 配置
config_file = "configs/full_training_config.yaml"
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
experiment_name = f"esol_full_{timestamp}"
output_dir = f"outputs/full_training/{experiment_name}"

# 创建输出目录
os.makedirs(output_dir, exist_ok=True)

# 复制配置文件并更新
config_copy = f"{output_dir}/config.yaml"
shutil.copy(config_file, config_copy)

# 更新配置中的输出目录
with open(config_copy, 'r') as f:
    config = yaml.safe_load(f)

# 更新路径
config['data']['train_path'] = "data/esol_train_full.csv"
config['data']['val_path'] = "data/esol_val_full.csv"
config['data']['test_path'] = "data/esol_test_full.csv"
config['output']['output_dir'] = output_dir
config['output']['experiment_name'] = experiment_name

# 保存更新后的配置
with open(config_copy, 'w') as f:
    yaml.dump(config, f, default_flow_style=False)

print("="*60)
print("全量数据训练 - ESol溶解度预测")
print("="*60)
print(f"实验名称: {experiment_name}")
print(f"输出目录: {output_dir}")
print(f"配置文件: {config_copy}")
print()
print("数据集:")
print("  训练集: 2407 样本")
print("  验证集: 300 样本")
print("  测试集: 302 样本")
print("  S.cerevisiae测试集: 108 样本")
print()
print("模型配置:")
print(f"  编码器: {config['model']['encoder_config']['model_name']}")
print(f"  结构特征: {'启用' if config['model']['structure_encoder_config']['enable'] else '禁用'}")
print(f"  批次大小: {config['training']['batch_size']}")
print(f"  训练轮数: {config['training']['num_epochs']}")
print(f"  学习率: {config['training']['optimizer']['learning_rate']}")
print()

# 启动训练
print("开始训练...")
print("-"*60)

# 使用环境变量设置GPU
if 'CUDA_VISIBLE_DEVICES' not in os.environ:
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'

# 调用训练脚本
cmd = f"python scripts/train_enhanced.py --config {config_copy}"
exit_code = os.system(cmd)

if exit_code == 0:
    print()
    print("="*60)
    print("✅ 训练完成！")
    print(f"模型保存在: {output_dir}")
    print("="*60)
else:
    print()
    print("="*60)
    print("❌ 训练失败！")
    print(f"请检查日志: {output_dir}/train.log")
    print("="*60)
    sys.exit(1)