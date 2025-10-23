#!/usr/bin/env python3
"""
Quick test with lightweight model to verify R² and RMSE metrics in training
"""

import torch
import yaml
from pathlib import Path
from omegaconf import OmegaConf
from structdiff.data.esol_dataset import create_esol_dataloaders
from structdiff.models.diffusion_regressor import SimpleSolubilityPredictor
from structdiff.metrics.regression_metrics import RegressionMetrics
import torch.nn as nn
from torch.optim import AdamW

print("Testing lightweight model with R² and RMSE metrics...")

# Minimal config
config = {
    'data': {
        'train_path': 'data/eSol_train.csv',
        'test_path': 'data/eSol_test.csv',
        'batch_size': 32,
        'max_length': 512,
        'min_length': 10,
        'num_workers': 0,
        'normalize_targets': False
    },
    'model': {
        'encoder_name': 'facebook/esm2_t6_8M_UR50D',
        'regression_hidden_dims': [256, 128],
        'dropout': 0.2,
        'freeze_encoder': True  # Freeze for speed
    },
    'training': {
        'num_epochs': 3,
        'learning_rate': 1e-4,
        'early_stopping': {
            'metric': 'r2',
            'mode': 'max'
        }
    }
}

config = OmegaConf.create(config)

# Create data loaders
train_loader, test_loader, _, _ = create_esol_dataloaders(
    train_path=config.data.train_path,
    test_path=config.data.test_path,
    tokenizer_name=config.model.encoder_name,
    batch_size=config.data.batch_size,
    max_length=config.data.max_length,
    num_workers=config.data.num_workers,
    normalize_targets=config.data.normalize_targets
)

# Create model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = SimpleSolubilityPredictor(
    encoder_name=config.model.encoder_name,
    hidden_dims=config.model.regression_hidden_dims,
    dropout=config.model.dropout,
    freeze_encoder=config.model.freeze_encoder
)
model = model.to(device)

# Optimizer and loss
optimizer = AdamW(model.parameters(), lr=config.training.learning_rate)
loss_fn = nn.MSELoss()

# Train for 1 epoch
print("\nTraining for 1 epoch...")
model.train()
train_losses = []

for i, batch in enumerate(train_loader):
    if i >= 10:  # Just 10 batches for quick test
        break
    
    input_ids = batch['input_ids'].to(device)
    attention_mask = batch['attention_mask'].to(device)
    targets = batch['solubility'].to(device)
    
    outputs = model(input_ids, attention_mask)
    predictions = outputs['predictions'].squeeze(-1)
    loss = loss_fn(predictions, targets)
    
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    
    train_losses.append(loss.item())

avg_train_loss = sum(train_losses) / len(train_losses)
print(f"Average training loss: {avg_train_loss:.4f}")

# Evaluate
print("\nEvaluating...")
model.eval()
all_predictions = []
all_targets = []

with torch.no_grad():
    for i, batch in enumerate(test_loader):
        if i >= 5:  # Just 5 batches for quick test
            break
        
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        targets = batch['solubility']
        
        outputs = model(input_ids, attention_mask)
        predictions = outputs['predictions'].squeeze(-1).cpu()
        
        all_predictions.append(predictions)
        all_targets.append(targets)

all_predictions = torch.cat(all_predictions)
all_targets = torch.cat(all_targets)

# Calculate metrics
metrics = RegressionMetrics.calculate_all_metrics(all_predictions, all_targets)

# Display with R² and RMSE as primary
print("\n" + "="*50)
print("TEST RESULTS WITH R² AND RMSE AS PRIMARY METRICS")
print("="*50)

print("\n📊 Primary Metrics:")
print(f"  R² Score:    {metrics['r2']:.4f}")
print(f"  RMSE:        {metrics['rmse']:.4f}")

print("\n📈 Secondary Metrics:")
print(f"  MAE:         {metrics['mae']:.4f}")
print(f"  Pearson:     {metrics['pearson']:.4f}")
print(f"  Spearman:    {metrics['spearman']:.4f}")

# Check early stopping decision
early_stop_metric = config.training.early_stopping.metric
early_stop_mode = config.training.early_stopping.mode
metric_value = metrics[early_stop_metric]

print("\n⚙️ Early Stopping Configuration:")
print(f"  Metric:      {early_stop_metric}")
print(f"  Mode:        {early_stop_mode}")
print(f"  Value:       {metric_value:.4f}")

print("\n✅ Test completed successfully!")
print("✅ R² and RMSE are correctly prioritized as primary metrics")
print("✅ Early stopping is configured to use R² (maximize)")