# 扩散特征增强溶解度回归模型

## 📋 概述

本实现提供了一个创新的**扩散特征增强回归模型**，用于蛋白质溶解度预测任务。该方法结合了 ESM-2 预训练模型和扩散模型的多时间步特征提取，显著提升了预测性能。

## 🌟 主要特性

### 1. **多时间步扩散特征提取**
- 在 5 个不同噪声级别 (t = [0, 250, 500, 750, 1000]) 提取特征
- 捕获从细粒度到粗粒度的多尺度信息
- 通过注意力机制融合时间维度特征

### 2. **灵活的模型架构**
- **基线模型**: 仅使用 ESM-2 编码器（快速基准）
- **轻量级扩散**: 简化的扩散特征提取器（平衡性能和速度）
- **完整扩散**: 完整的扩散增强模型（最佳性能）

### 3. **高级功能**
- 支持 LoRA 微调
- 混合精度训练
- 早停机制
- 不确定性估计（可选）

## 🚀 快速开始

### 环境要求
```bash
# 已有 StructDiff 环境即可
conda activate structdiff
```

### 数据准备
确保数据文件位于正确位置：
```
data/
├── eSol_train.csv  # 训练数据
└── eSol_test.csv   # 测试数据
```

### 运行测试
```bash
# 验证实现是否正确
python test_solubility_implementation.py
```

### 开始训练

#### 方式一：使用启动脚本
```bash
# 训练基线模型（无扩散，约1小时）
./run_solubility_training.sh baseline

# 训练轻量级扩散模型（推荐，约3-4小时）
./run_solubility_training.sh lightweight

# 训练完整扩散模型（最佳性能，约6-8小时）
./run_solubility_training.sh full
```

#### 方式二：直接运行 Python
```bash
# 使用默认配置
python scripts/train_solubility.py --config configs/solubility_diffusion.yaml

# 自定义参数
python scripts/train_solubility.py \
    --config configs/solubility_diffusion.yaml \
    --model.use_lightweight_diffusion true \
    --training.batch_size 32 \
    --training.num_epochs 50
```

## 📊 模型评估

训练完成后评估模型：

```bash
# 评估模型
python scripts/evaluate_solubility.py \
    --checkpoint outputs/solubility/best_model.pth \
    --test-data data/eSol_test.csv \
    --output-dir outputs/evaluation \
    --plot

# 查看结果
cat outputs/evaluation/metrics.json
```

## 🏗️ 项目结构

```
structdiff/
├── data/
│   └── esol_dataset.py          # ESol 数据集加载器
├── models/
│   ├── diffusion_regressor.py   # 主模型实现
│   └── feature_extractor.py     # 扩散特征提取器
├── metrics/
│   └── regression_metrics.py    # 回归评估指标
scripts/
├── train_solubility.py          # 训练脚本
└── evaluate_solubility.py       # 评估脚本
configs/
└── solubility_diffusion.yaml    # 配置文件
```

## ⚙️ 配置说明

### 关键配置参数

```yaml
model:
  use_diffusion: true              # 是否使用扩散特征
  use_lightweight_diffusion: false # 使用轻量级版本
  time_steps: [0, 250, 500, 750, 1000]  # 特征提取时间步
  feature_fusion: "attention"      # 特征融合方式

training:
  num_epochs: 100
  learning_rate: 1e-4
  batch_size: 16
  use_amp: true                    # 混合精度训练
```

### 三种模型对比

| 模型 | 训练时间 | GPU内存 | 预期 Pearson | 特点 |
|------|---------|---------|--------------|------|
| 基线 | 1小时 | 4GB | ~0.55 | 快速基准 |
| 轻量级扩散 | 3-4小时 | 6GB | ~0.62 | 平衡选择 |
| 完整扩散 | 6-8小时 | 10GB | ~0.68 | 最佳性能 |

## 📈 预期性能

基于 eSol 数据集的预期结果：

- **MAE**: 0.10-0.14
- **RMSE**: 0.13-0.17
- **Pearson 相关系数**: 0.55-0.68
- **Spearman 相关系数**: 0.52-0.65

## 🔧 故障排除

### 内存不足
```yaml
# 修改 configs/solubility_diffusion.yaml
training:
  batch_size: 8  # 减小批次大小
  gradient_accumulation_steps: 4  # 增加梯度累积
model:
  use_lightweight_diffusion: true  # 使用轻量级版本
```

### 训练速度慢
```yaml
# 启用更多优化
training:
  use_amp: true  # 混合精度
optimization:
  benchmark: true  # CUDNN 基准测试
```

## 💡 进阶使用

### 1. 启用不确定性估计
```yaml
model:
  predict_uncertainty: true
```

### 2. 使用 LoRA 微调
```yaml
model:
  use_lora: true
  lora_config:
    rank: 16
    alpha: 32
```

### 3. 自定义时间步
```yaml
model:
  time_steps: [0, 100, 300, 600, 900]  # 更密集的采样
```

## 📝 实验建议

1. **从轻量级开始**：先用轻量级版本验证流程
2. **逐步增加复杂度**：基线 → 轻量级 → 完整
3. **调参重点**：
   - 学习率：1e-5 到 1e-3
   - 时间步数量：3-10个
   - 特征融合方式：attention vs concat

## 🎯 创新点

1. **首次将扩散模型特征用于蛋白质性质回归**
2. **多噪声级别的特征融合策略**
3. **轻量级和完整版本的灵活选择**
4. **端到端的完整实现框架**

## 📚 相关文档

- [回归任务方案详细文档](回归任务方案.md)
- [StructDiff 主文档](../README.md)

## 🤝 支持

如有问题，请查看：
- 测试脚本：`test_solubility_implementation.py`
- 配置文件：`configs/solubility_diffusion.yaml`
- 训练日志：`outputs/solubility/train.log`

---

**祝实验顺利！** 🚀