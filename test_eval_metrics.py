#!/usr/bin/env python3
"""
Test evaluation script metrics display
"""

import torch
import numpy as np
from pathlib import Path
import json

# Simulate evaluation results
results = {
    'metrics': {
        'r2': 0.7523,
        'rmse': 0.1876,
        'mae': 0.1523,
        'pearson': 0.8734,
        'spearman': 0.8512,
        'mse': 0.0352,
        'mape': 32.5
    },
    'num_samples': 577
}

# Simulate the evaluation display logic
print("\n" + "="*50)
print("EVALUATION RESULTS")
print("="*50)

# Display primary metrics first
primary_metrics = ['r2', 'rmse', 'mae']
secondary_metrics = ['pearson', 'spearman', 'mse', 'mape']

print("\nPrimary Metrics:")
for metric_name in primary_metrics:
    if metric_name in results['metrics']:
        value = results['metrics'][metric_name]
        print(f"  {metric_name.upper():10s}: {value:.4f}")

print("\nSecondary Metrics:")
for metric_name in secondary_metrics:
    if metric_name in results['metrics']:
        value = results['metrics'][metric_name]
        print(f"  {metric_name:10s}: {value:.4f}")

print(f"\nNumber of samples: {results['num_samples']}")

# Save test results
output_dir = Path("outputs/test_evaluation")
output_dir.mkdir(parents=True, exist_ok=True)

metrics_path = output_dir / "metrics.json"
with open(metrics_path, 'w') as f:
    json.dump(results['metrics'], f, indent=2)

print(f"\n✅ Metrics saved to {metrics_path}")
print("✅ Evaluation display test successful!")
print("✅ R² and RMSE are displayed as primary metrics")