#!/bin/bash

# Mini training test - train for just 3 epochs to verify everything works

echo "======================================"
echo "Mini Training Test (3 epochs)"
echo "======================================"

# Create mini config by modifying the main config
cat > configs/mini_test.yaml << EOF
# Mini test configuration
experiment:
  name: "mini_test"
  description: "Quick test with 3 epochs"
  seed: 42
  output_dir: "outputs/mini_test"
  save_frequency: 1

data:
  train_path: "data/eSol_train.csv"
  test_path: "data/eSol_test.csv"
  max_length: 256
  batch_size: 8
  num_workers: 2
  normalize_targets: false

model:
  encoder_name: "facebook/esm2_t6_8M_UR50D"
  freeze_encoder: true
  use_lora: false
  use_diffusion: false  # Start with baseline
  regression_hidden_dims: [256, 128]
  dropout: 0.2
  predict_uncertainty: false

training:
  num_epochs: 3
  learning_rate: 1e-3
  weight_decay: 0.01
  gradient_clip: 1.0
  
  scheduler:
    type: "constant"
  
  use_amp: false
  gradient_accumulation_steps: 1
  
  early_stopping:
    enabled: false
  
  loss:
    type: "mse"

evaluation:
  metrics: ["mae", "rmse", "pearson"]
  plot_results: false
  save_predictions: true

logging:
  use_wandb: false
  use_tensorboard: false
  log_frequency: 5
EOF

echo "Running mini training test..."
python scripts/train_solubility.py --config configs/mini_test.yaml

echo ""
echo "Training completed! Check outputs/mini_test for results."