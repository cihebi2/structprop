# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 项目概述

StructDiff 是一个结构感知的扩散模型，用于生成功能性肽段。它结合序列和3D结构信息，使用ESMFold预测来生成具有特定功能（抗菌、抗真菌等）的高质量肽段。

## 常用开发命令

### 环境安装
```bash
# 使用 conda 创建环境
conda env create -f environment.yml
conda activate structdiff

# 或使用 pip
pip install -r requirements.txt
pip install -e .

# 验证安装
python -c "import structdiff; print('StructDiff 安装成功')"
```

### 训练命令

#### 简单训练（测试用）
```bash
# 使用最小配置快速测试
python simple_train.py --config configs/minimal_test.yaml
```

#### 完整训练
```bash
# 单GPU训练
./launch_train.sh --config configs/default.yaml

# 多GPU分布式训练（如4个GPU）
./launch_train.sh --config configs/default.yaml --num_gpus 4 --output_dir outputs/multi_gpu_run

# 从检查点恢复训练
./launch_train.sh --config configs/default.yaml --resume outputs/checkpoints/checkpoint_latest.pth

# 分离式训练（内存优化）
python scripts/train_separated.py --config configs/separated_training_production.yaml
```

#### ESMFold训练
```bash
# 基于ESMFold的训练（内存密集型）
python scripts/train_peptide_esmfold.py --config configs/peptide_esmfold_config.yaml
```

### 生成命令
```bash
# 使用默认设置生成肽段
python scripts/generate.py --checkpoint checkpoints/best_model.pth --num_samples 100

# 条件生成（特定肽段类型）
python scripts/generate.py \
    --checkpoint checkpoints/best_model.pth \
    --peptide_type antimicrobial \
    --min_length 10 \
    --max_length 30 \
    --num_samples 500

# CFG引导生成
python scripts/generate.py \
    --checkpoint checkpoints/best_model.pth \
    --guidance_scale 2.0 \
    --peptide_type antimicrobial
```

### 评估命令
```bash
# 基础评估
python scripts/evaluate.py \
    --generated results/generated_peptides.fasta \
    --reference data/test.csv

# 增强评估套件
python scripts/enhanced_evaluation_suite.py \
    --generated results/generated_peptides.fasta \
    --reference data/test.csv \
    --output results/evaluation_report.json

# CPL-Diff标准评估
python scripts/cpldiff_standard_evaluation.py \
    --checkpoint checkpoints/best_model.pth \
    --test_path data/test.csv
```

### 数据处理
```bash
# 预处理肽段数据
python scripts/preprocess_data.py \
    --input data/raw/peptides.fasta \
    --output_dir data/processed \
    --min_length 5 \
    --max_length 50 \
    --split_ratios 0.8 0.1 0.1
```

### 监控和调试
```bash
# 监控训练进度
python monitor_training.py --output_dir outputs/your_training_run --mode monitor

# 查看训练曲线
python monitor_training.py --output_dir outputs/your_training_run --mode plot

# 启动TensorBoard
tensorboard --logdir outputs/your_training_run/tensorboard

# 检查GPU使用情况
watch -n 1 nvidia-smi
```

### 代码质量检查
```bash
# 格式化代码
black structdiff/ tests/
isort structdiff/ tests/

# 代码检查
flake8 structdiff/ tests/

# 运行测试
pytest tests/
```

## 高层架构

### 核心组件

代码库采用模块化架构，包含以下关键组件：

#### 1. 模型架构 (`structdiff/models/`)
- **StructDiff**: 主模型，结合序列和结构编码器与去噪网络
- **序列编码器**: 基于ESM的编码器，使用LoRA进行高效微调
- **结构编码器**: 多尺度编码器，处理局部（CNN）和全局（注意力）结构特征
- **去噪器**: 基于Transformer的网络，执行反向扩散过程

#### 2. 扩散框架 (`structdiff/diffusion/`)
- **GaussianDiffusion**: 实现前向和反向扩散过程
- **NoiseScheduler**: 控制噪声调度（余弦、线性、平方根）
- 支持多种采样方法：DDPM、DDIM、PNDM

#### 3. 数据管道 (`structdiff/data/`)
- **PeptideStructureDataset**: 处理带有可选结构信息的肽段序列
- **PeptideStructureCollator**: 动态填充的批处理
- 支持预测（ESMFold）和实验结构

#### 4. 训练系统 (`structdiff/training/`)
- **分布式训练**: DDP支持多GPU训练
- **内存优化**: 梯度累积、混合精度（AMP）、共享ESMFold实例
- **EMA**: 指数移动平均，用于稳定生成
- **检查点**: 自动保存最佳、最新和定期检查点

#### 5. 评估指标 (`structdiff/metrics/`)
- 序列级别：困惑度、准确率、多样性
- 结构级别：TM分数、RMSD、接触图准确率
- 生成质量：新颖性、有效性、唯一性

### 关键设计模式

1. **分离式训练**: 支持预计算和缓存结构编码，训练时节省内存

2. **无分类器引导 (CFG)**: 实现带有可配置引导尺度的条件生成

3. **自适应条件化**: 支持多种条件策略，包括肽段类型、长度和结构约束

4. **模块化配置**: 使用YAML配置和OmegaConf进行灵活的实验管理

### 内存管理策略

1. **ESMFold优化**: 
   - 单例模式避免多次加载模型
   - 可选的CPU卸载用于结构预测
   - 带自动OOM恢复的批处理

2. **梯度累积**: 模拟更大批次而不增加内存

3. **混合精度训练**: FP16/BF16训练，带自动损失缩放

### 重要配置文件

- `configs/default.yaml`: 标准训练配置
- `configs/separated_training_production.yaml`: 生产训练优化配置
- `configs/peptide_esmfold_config.yaml`: 启用ESMFold的配置
- `configs/minimal_test.yaml`: 快速测试配置

### 关键执行路径

1. **训练流程**: 
   `train.py` → `StructDiff.forward()` → `GaussianDiffusion.training_losses()` → 优化器步骤

2. **生成流程**:
   `generate.py` → `GaussianDiffusion.p_sample_loop()` → `StructDiff.forward()` → 解码序列

3. **结构处理**:
   输入序列 → ESMFold预测 → 结构编码器 → 与序列特征融合

### 性能考虑

- ESMFold结构预测是主要瓶颈；考虑预计算结构
- 使用梯度累积代替大批次以提高内存效率
- 启用混合精度训练可获得2倍加速
- 多GPU训练在8个GPU内接近线性扩展

### 常见问题及解决方案

1. **CUDA内存不足**: 减少batch_size，增加gradient_accumulation_steps，或禁用ESMFold
2. **训练速度慢**: 启用AMP，增加num_workers，检查数据加载管道
3. **ESMFold加载失败**: 确保网络连接用于首次下载，或预下载权重
4. **分布式训练挂起**: 检查可用GPU，确保端口空闲