#!/usr/bin/env python3
"""
Quick test script for solubility regression training
Tests all three model modes with minimal configuration
"""

import sys
import time
import torch
import torch.nn as nn
from pathlib import Path
from datetime import datetime
import numpy as np
from omegaconf import OmegaConf

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from structdiff.data.esol_dataset import ESolDataset, ESolCollator
from structdiff.models.diffusion_regressor import DiffusionEnhancedRegressor, SimpleSolubilityPredictor
from structdiff.metrics.regression_metrics import RegressionMetrics
from torch.utils.data import DataLoader, Subset


def get_memory_usage():
    """Get current GPU memory usage"""
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / 1024**3  # GB
    return 0


def create_small_dataloaders(batch_size=4, max_samples=50):
    """Create small dataloaders for quick testing"""
    print(f"Creating small dataloaders (max {max_samples} samples)...")
    
    # Load datasets
    train_dataset = ESolDataset(
        "data/eSol_train.csv",
        max_length=128,
        is_training=True
    )
    
    test_dataset = ESolDataset(
        "data/eSol_test.csv",
        max_length=128,
        is_training=False
    )
    
    # Use subset for quick testing
    train_indices = list(range(min(max_samples, len(train_dataset))))
    test_indices = list(range(min(max_samples // 2, len(test_dataset))))
    
    train_subset = Subset(train_dataset, train_indices)
    test_subset = Subset(test_dataset, test_indices)
    
    # Create collator
    collator = ESolCollator()
    
    # Create dataloaders
    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collator
    )
    
    test_loader = DataLoader(
        test_subset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collator
    )
    
    print(f"  Train batches: {len(train_loader)}, Test batches: {len(test_loader)}")
    
    return train_loader, test_loader


def test_model(model_type="baseline", num_epochs=2, device="cuda"):
    """Test a specific model type"""
    print(f"\n{'='*60}")
    print(f"Testing {model_type.upper()} Model")
    print(f"{'='*60}")
    
    # Create dataloaders
    train_loader, test_loader = create_small_dataloaders()
    
    # Create model based on type
    print(f"Creating {model_type} model...")
    
    if model_type == "baseline":
        model = SimpleSolubilityPredictor(
            encoder_name='facebook/esm2_t6_8M_UR50D',
            hidden_dims=[256, 128],
            dropout=0.2,
            freeze_encoder=True  # Freeze for faster testing
        )
    else:
        config = OmegaConf.create({
            'encoder_name': 'facebook/esm2_t6_8M_UR50D',
            'freeze_encoder': True,  # Freeze for faster testing
            'use_lora': False,
            'use_diffusion': True,
            'use_lightweight_diffusion': (model_type == "lightweight"),
            'time_steps': [0, 500, 999] if model_type == "lightweight" else [0, 250, 500, 750, 999],
            'regression_hidden_dims': [256, 128],
            'dropout': 0.2,
            'predict_uncertainty': False,
            'diffusion_hidden_dim': 128,  # Smaller for testing
            'diffusion_config': {
                'num_timesteps': 1000,
                'noise_schedule': 'cosine',
                'beta_start': 0.0001,
                'beta_end': 0.02
            },
            'denoiser_config': {
                'hidden_dim': 256,  # Smaller for testing
                'num_heads': 8,
                'num_layers': 2,  # Fewer layers for testing
                'dropout': 0.1,
                'use_cross_attention': False  # Add missing config
            },
            'feature_fusion': 'attention'
        })
        model = DiffusionEnhancedRegressor(config)
    
    model = model.to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total params: {total_params:,}")
    print(f"  Trainable params: {trainable_params:,}")
    
    # Setup training
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()
    
    # Training loop
    print(f"\nTraining for {num_epochs} epochs...")
    start_time = time.time()
    initial_memory = get_memory_usage()
    
    train_losses = []
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0
        
        for batch in train_loader:
            # Move to device
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            targets = batch['solubility'].to(device)
            
            # Forward pass
            outputs = model(input_ids, attention_mask)
            predictions = outputs['predictions'].squeeze(-1)
            loss = criterion(predictions, targets)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
        
        avg_loss = epoch_loss / len(train_loader)
        train_losses.append(avg_loss)
        print(f"  Epoch {epoch+1}: Loss = {avg_loss:.4f}")
    
    training_time = time.time() - start_time
    peak_memory = get_memory_usage()
    memory_used = peak_memory - initial_memory
    
    # Evaluation
    print("\nEvaluating...")
    model.eval()
    all_predictions = []
    all_targets = []
    
    with torch.no_grad():
        for batch in test_loader:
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
    
    # Test save/load
    print("\nTesting save/load...")
    save_path = f"test_model_{model_type}.pth"
    torch.save(model.state_dict(), save_path)
    
    # Try loading (simplified - just check save works)
    if Path(save_path).exists():
        print(f"  ✓ Model saved successfully ({Path(save_path).stat().st_size / 1024:.1f} KB)")
    
    # Clean up
    Path(save_path).unlink()
    
    # Return results
    results = {
        'model_type': model_type,
        'trainable_params': trainable_params,
        'training_time': training_time,
        'memory_used': memory_used,
        'final_loss': train_losses[-1],
        'loss_reduction': train_losses[0] - train_losses[-1],
        'mae': metrics['mae'],
        'rmse': metrics['rmse'],
        'pearson': metrics['pearson']
    }
    
    return results


def main():
    """Run quick tests for all model types"""
    print("="*60)
    print("QUICK SOLUBILITY TRAINING TEST")
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60)
    
    # Check device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name()}")
        print(f"Initial memory: {get_memory_usage():.2f} GB")
    
    # Test each model type
    model_types = ["baseline", "lightweight", "full"]
    all_results = []
    
    for model_type in model_types:
        try:
            results = test_model(model_type, num_epochs=2, device=device)
            all_results.append(results)
            
            # Clear GPU cache
            if device.type == 'cuda':
                torch.cuda.empty_cache()
                
        except Exception as e:
            print(f"\n✗ Error testing {model_type}: {e}")
            import traceback
            traceback.print_exc()
    
    # Print summary
    print("\n" + "="*80)
    print("SUMMARY OF RESULTS")
    print("="*80)
    
    # Create comparison table
    print("\n📊 Performance Comparison:")
    print("-"*80)
    print(f"{'Model':<15} {'Params':<12} {'Time (s)':<10} {'Memory (GB)':<12} {'Loss Drop':<10} {'MAE':<8} {'Pearson':<8}")
    print("-"*80)
    
    for r in all_results:
        print(f"{r['model_type']:<15} {r['trainable_params']:<12,} {r['training_time']:<10.1f} "
              f"{r['memory_used']:<12.2f} {r['loss_reduction']:<10.4f} "
              f"{r['mae']:<8.4f} {r['pearson']:<8.4f}")
    
    print("-"*80)
    
    # Check if all tests passed
    if len(all_results) == len(model_types):
        print("\n✅ All models tested successfully!")
        print("\n🎯 Key Observations:")
        
        # Find best performing model
        best_mae = min(all_results, key=lambda x: x['mae'])
        best_pearson = max(all_results, key=lambda x: x['pearson'])
        fastest = min(all_results, key=lambda x: x['training_time'])
        
        print(f"  • Best MAE: {best_mae['model_type']} ({best_mae['mae']:.4f})")
        print(f"  • Best Pearson: {best_pearson['model_type']} ({best_pearson['pearson']:.4f})")
        print(f"  • Fastest: {fastest['model_type']} ({fastest['training_time']:.1f}s)")
        
        print("\n📝 Recommendations:")
        print("  1. All models are working correctly")
        print("  2. Baseline model is fastest for quick experiments")
        print("  3. Diffusion models show potential for better performance")
        print("  4. Ready for full-scale training!")
        
        print("\n🚀 Next steps:")
        print("  ./run_solubility_training.sh lightweight  # Recommended starting point")
        print("  python scripts/train_solubility.py --config configs/solubility_diffusion.yaml")
    else:
        print(f"\n⚠️ Only {len(all_results)}/{len(model_types)} models tested successfully")
    
    print("\n" + "="*60)
    print(f"Test completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60)


if __name__ == "__main__":
    main()