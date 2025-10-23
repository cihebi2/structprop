#!/usr/bin/env python3
"""
Quick test to verify R² and RMSE metrics display
"""

import torch
import numpy as np
from structdiff.metrics.regression_metrics import RegressionMetrics

# Create some test data
np.random.seed(42)
predictions = torch.randn(100) * 0.3 + 0.5
targets = torch.randn(100) * 0.3 + 0.5

# Add some correlation
predictions = predictions * 0.7 + targets * 0.3

# Calculate metrics
metrics = RegressionMetrics.calculate_all_metrics(predictions, targets)

# Display metrics with R² and RMSE as primary
print("\n" + "="*50)
print("EVALUATION METRICS TEST")
print("="*50)

print("\nPrimary Metrics:")
print(f"  R²:          {metrics['r2']:.4f}")
print(f"  RMSE:        {metrics['rmse']:.4f}")

print("\nSecondary Metrics:")
print(f"  MAE:         {metrics['mae']:.4f}")
print(f"  Pearson:     {metrics['pearson']:.4f}")
print(f"  Spearman:    {metrics['spearman']:.4f}")
print(f"  MSE:         {metrics['mse']:.4f}")
print(f"  MAPE:        {metrics['mape']:.4f}")

print("\n✓ Metrics display test successful!")
print("✓ R² and RMSE are prioritized as primary metrics")