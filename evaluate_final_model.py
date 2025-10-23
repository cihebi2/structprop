#!/usr/bin/env python3
"""
Evaluate the final trained model on test set
"""

import torch
import numpy as np
from pathlib import Path
import pandas as pd
from structdiff.data.esol_dataset import create_esol_dataloaders
from structdiff.models.diffusion_regressor import DiffusionEnhancedRegressor
from structdiff.metrics.regression_metrics import RegressionMetrics
from omegaconf import OmegaConf
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from scipy.stats import pearsonr, spearmanr

def evaluate_model(checkpoint_path, config_path, test_data_path):
    """Evaluate model on test set"""
    
    print(f"Loading configuration from {config_path}")
    config = OmegaConf.load(config_path)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create test dataloader
    print("Loading test data...")
    _, test_loader, _, test_dataset = create_esol_dataloaders(
        train_path=config.data.train_path,
        test_path=test_data_path,
        tokenizer_name=config.model.encoder_name,
        batch_size=8,
        max_length=config.data.max_length,
        num_workers=4,
        normalize_targets=False
    )
    
    # Create model
    print("Creating model...")
    model = DiffusionEnhancedRegressor(config.model)
    
    # Load checkpoint (handle potential issues)
    print(f"Loading checkpoint from {checkpoint_path}")
    try:
        # Use weights_only=False for compatibility
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        print("Model loaded successfully")
    except Exception as e:
        print(f"Warning: Could not load full checkpoint: {e}")
        print("Attempting to load partial state...")
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        # Try to load what we can
        model_dict = model.state_dict()
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            pretrained_dict = checkpoint['model_state_dict']
        else:
            pretrained_dict = checkpoint
        
        # Filter out mismatched keys
        pretrained_dict = {k: v for k, v in pretrained_dict.items() 
                          if k in model_dict and model_dict[k].shape == v.shape}
        model_dict.update(pretrained_dict)
        model.load_state_dict(model_dict)
        print(f"Loaded {len(pretrained_dict)}/{len(model_dict)} parameters")
    
    model = model.to(device)
    model.eval()
    
    # Evaluate
    print("Evaluating model...")
    all_predictions = []
    all_targets = []
    
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            targets = batch['solubility']
            
            outputs = model(input_ids, attention_mask)
            predictions = outputs['predictions'].squeeze(-1).cpu().numpy()
            
            all_predictions.extend(predictions)
            all_targets.extend(targets.numpy())
    
    all_predictions = np.array(all_predictions)
    all_targets = np.array(all_targets)
    
    # Calculate metrics
    r2 = r2_score(all_targets, all_predictions)
    rmse = np.sqrt(mean_squared_error(all_targets, all_predictions))
    mae = mean_absolute_error(all_targets, all_predictions)
    pearson_corr, _ = pearsonr(all_targets, all_predictions)
    spearman_corr, _ = spearmanr(all_targets, all_predictions)
    
    print("\n" + "="*50)
    print("FINAL TEST SET EVALUATION RESULTS")
    print("="*50)
    print(f"R² Score:        {r2:.4f}")
    print(f"RMSE:           {rmse:.4f}")
    print(f"MAE:            {mae:.4f}")
    print(f"Pearson Corr:   {pearson_corr:.4f}")
    print(f"Spearman Corr:  {spearman_corr:.4f}")
    print("="*50)
    
    # Create visualization
    plt.figure(figsize=(10, 8))
    
    # Scatter plot
    plt.subplot(2, 2, 1)
    plt.scatter(all_targets, all_predictions, alpha=0.5)
    plt.plot([0, 1], [0, 1], 'r--', lw=2)
    plt.xlabel('True Solubility')
    plt.ylabel('Predicted Solubility')
    plt.title(f'Predictions vs True Values (R²={r2:.3f})')
    plt.grid(True, alpha=0.3)
    
    # Residual plot
    plt.subplot(2, 2, 2)
    residuals = all_predictions - all_targets
    plt.scatter(all_targets, residuals, alpha=0.5)
    plt.axhline(y=0, color='r', linestyle='--')
    plt.xlabel('True Solubility')
    plt.ylabel('Residuals')
    plt.title('Residual Plot')
    plt.grid(True, alpha=0.3)
    
    # Distribution of predictions
    plt.subplot(2, 2, 3)
    plt.hist(all_predictions, bins=30, alpha=0.5, label='Predicted', color='blue')
    plt.hist(all_targets, bins=30, alpha=0.5, label='True', color='red')
    plt.xlabel('Solubility')
    plt.ylabel('Frequency')
    plt.title('Distribution Comparison')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Error distribution
    plt.subplot(2, 2, 4)
    plt.hist(residuals, bins=30, alpha=0.7, color='green')
    plt.xlabel('Prediction Error')
    plt.ylabel('Frequency')
    plt.title(f'Error Distribution (MAE={mae:.3f})')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    output_dir = Path(checkpoint_path).parent
    plt.savefig(output_dir / 'final_evaluation.png', dpi=150, bbox_inches='tight')
    print(f"\nPlot saved to {output_dir / 'final_evaluation.png'}")
    
    # Save results
    results = {
        'r2': r2,
        'rmse': rmse,
        'mae': mae,
        'pearson': pearson_corr,
        'spearman': spearman_corr,
        'num_samples': len(all_targets)
    }
    
    results_df = pd.DataFrame([results])
    results_df.to_csv(output_dir / 'final_metrics.csv', index=False)
    print(f"Metrics saved to {output_dir / 'final_metrics.csv'}")
    
    return results

if __name__ == "__main__":
    checkpoint = "outputs/esol_full_training_20250824_094306/checkpoint_epoch_10.pth"
    config = "outputs/esol_full_training_20250824_094306/config.yaml"
    test_data = "data/eSol_test.csv"
    
    evaluate_model(checkpoint, config, test_data)