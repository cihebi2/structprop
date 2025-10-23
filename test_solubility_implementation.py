#!/usr/bin/env python3
"""
Test script to verify the solubility regression implementation
"""

import sys
from pathlib import Path
import torch
import pandas as pd

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

def test_imports():
    """Test if all modules can be imported"""
    print("Testing imports...")
    try:
        from structdiff.data.esol_dataset import ESolDataset, create_esol_dataloaders
        from structdiff.models.diffusion_regressor import DiffusionEnhancedRegressor, SimpleSolubilityPredictor
        from structdiff.models.feature_extractor import DiffusionFeatureExtractor, LightweightDiffusionExtractor
        from structdiff.metrics.regression_metrics import RegressionMetrics
        print("✓ All imports successful")
        return True
    except ImportError as e:
        print(f"✗ Import error: {e}")
        return False


def test_dataset():
    """Test dataset loading"""
    print("\nTesting dataset...")
    try:
        from structdiff.data.esol_dataset import ESolDataset
        
        # Check if data files exist
        train_path = "data/eSol_train.csv"
        test_path = "data/eSol_test.csv"
        
        if not Path(train_path).exists():
            print(f"✗ Training data not found: {train_path}")
            return False
        
        if not Path(test_path).exists():
            print(f"✗ Test data not found: {test_path}")
            return False
        
        # Try to load dataset
        dataset = ESolDataset(train_path, max_length=256)
        print(f"✓ Dataset loaded: {len(dataset)} samples")
        
        # Get a sample
        sample = dataset[0]
        print(f"✓ Sample keys: {sample.keys()}")
        
        # Check statistics
        stats = dataset.get_statistics()
        print(f"✓ Mean solubility: {stats['mean_solubility']:.3f}")
        print(f"✓ Solubility range: [{stats['min_solubility']:.3f}, {stats['max_solubility']:.3f}]")
        
        return True
    except Exception as e:
        print(f"✗ Dataset error: {e}")
        return False


def test_models():
    """Test model creation"""
    print("\nTesting models...")
    try:
        from structdiff.models.diffusion_regressor import SimpleSolubilityPredictor, DiffusionEnhancedRegressor
        from omegaconf import OmegaConf
        
        # Test simple model
        simple_model = SimpleSolubilityPredictor()
        print(f"✓ Simple model created")
        
        # Test diffusion model with minimal config
        config = OmegaConf.create({
            'encoder_name': 'facebook/esm2_t6_8M_UR50D',
            'use_diffusion': True,
            'use_lightweight_diffusion': True,  # Use lightweight for testing
            'use_lora': False,
            'freeze_encoder': True,
            'time_steps': [0, 500, 1000],
            'regression_hidden_dims': [256, 128],
            'dropout': 0.1,
            'predict_uncertainty': False
        })
        
        diffusion_model = DiffusionEnhancedRegressor(config)
        print(f"✓ Diffusion model created")
        
        # Test forward pass with dummy data
        # Use valid token IDs for ESM-2 (vocab size is 33)
        batch_size = 2
        seq_length = 100
        dummy_input = torch.randint(0, 33, (batch_size, seq_length))  # ESM-2 vocab size
        dummy_mask = torch.ones(batch_size, seq_length)
        
        with torch.no_grad():
            output = simple_model(dummy_input, dummy_mask)
            print(f"✓ Simple model forward pass: output shape = {output['predictions'].shape}")
            
            output = diffusion_model(dummy_input, dummy_mask)
            print(f"✓ Diffusion model forward pass: output shape = {output['predictions'].shape}")
        
        return True
    except Exception as e:
        print(f"✗ Model error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_metrics():
    """Test metrics calculation"""
    print("\nTesting metrics...")
    try:
        from structdiff.metrics.regression_metrics import RegressionMetrics
        
        # Create dummy predictions and targets
        predictions = torch.rand(100)
        targets = torch.rand(100)
        
        # Calculate metrics
        metrics = RegressionMetrics.calculate_all_metrics(predictions, targets)
        
        print(f"✓ Metrics calculated:")
        for key, value in metrics.items():
            if not key.endswith('_p'):
                print(f"  - {key}: {value:.4f}")
        
        return True
    except Exception as e:
        print(f"✗ Metrics error: {e}")
        return False


def test_training_step():
    """Test a single training step"""
    print("\nTesting training step...")
    try:
        from structdiff.data.esol_dataset import create_esol_dataloaders
        from structdiff.models.diffusion_regressor import SimpleSolubilityPredictor
        import torch.nn as nn
        import torch.optim as optim
        
        # Create small dataloader for testing
        train_loader, _, _, _ = create_esol_dataloaders(
            "data/eSol_train.csv",
            "data/eSol_test.csv",
            batch_size=2,
            max_length=128
        )
        
        # Create model
        model = SimpleSolubilityPredictor()
        optimizer = optim.Adam(model.parameters(), lr=1e-4)
        criterion = nn.MSELoss()
        
        # Get one batch
        batch = next(iter(train_loader))
        
        # Forward pass
        model.train()
        outputs = model(batch['input_ids'], batch['attention_mask'])
        predictions = outputs['predictions'].squeeze(-1)
        
        # Calculate loss
        loss = criterion(predictions, batch['solubility'])
        print(f"✓ Loss calculated: {loss.item():.4f}")
        
        # Backward pass
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        
        print(f"✓ Training step completed")
        
        return True
    except Exception as e:
        print(f"✗ Training step error: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests"""
    print("="*50)
    print("Testing Solubility Regression Implementation")
    print("="*50)
    
    tests = [
        ("Imports", test_imports),
        ("Dataset", test_dataset),
        ("Models", test_models),
        ("Metrics", test_metrics),
        ("Training Step", test_training_step)
    ]
    
    results = []
    for name, test_func in tests:
        try:
            success = test_func()
            results.append((name, success))
        except Exception as e:
            print(f"\n✗ Test '{name}' failed with exception: {e}")
            results.append((name, False))
    
    # Summary
    print("\n" + "="*50)
    print("TEST SUMMARY")
    print("="*50)
    
    all_passed = True
    for name, success in results:
        status = "✓ PASSED" if success else "✗ FAILED"
        print(f"{name:20s}: {status}")
        if not success:
            all_passed = False
    
    if all_passed:
        print("\n🎉 All tests passed! The implementation is ready to use.")
        print("\nTo start training, run:")
        print("  ./run_solubility_training.sh baseline    # For baseline model")
        print("  ./run_solubility_training.sh lightweight # For lightweight diffusion")
        print("  ./run_solubility_training.sh full        # For full diffusion model")
    else:
        print("\n⚠️ Some tests failed. Please check the errors above.")
    
    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)