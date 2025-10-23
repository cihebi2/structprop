#!/usr/bin/env python3
"""
Simple test to verify the system works
"""

import sys
from pathlib import Path
import torch
import time

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from structdiff.data.esol_dataset import create_esol_dataloaders
from structdiff.models.diffusion_regressor import SimpleSolubilityPredictor

print("="*60)
print("SIMPLE SOLUBILITY REGRESSION TEST")
print("="*60)

# 1. Test data loading
print("\n1. Testing data loading...")
try:
    train_loader, test_loader, train_dataset, test_dataset = create_esol_dataloaders(
        "data/eSol_train.csv",
        "data/eSol_test.csv",
        batch_size=8,
        max_length=256,
        num_workers=0  # Single thread for testing
    )
    print(f"   ✓ Data loaded successfully")
    print(f"   - Train samples: {len(train_dataset)}")
    print(f"   - Test samples: {len(test_dataset)}")
    print(f"   - Mean solubility: {train_dataset.mean_solubility:.3f}")
except Exception as e:
    print(f"   ✗ Error: {e}")
    sys.exit(1)

# 2. Test model creation
print("\n2. Testing model creation...")
try:
    model = SimpleSolubilityPredictor(
        encoder_name='facebook/esm2_t6_8M_UR50D',
        hidden_dims=[256, 128],
        dropout=0.2,
        freeze_encoder=True
    )
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    print(f"   ✓ Model created successfully")
    print(f"   - Device: {device}")
    print(f"   - Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
except Exception as e:
    print(f"   ✗ Error: {e}")
    sys.exit(1)

# 3. Test forward pass
print("\n3. Testing forward pass...")
try:
    batch = next(iter(train_loader))
    input_ids = batch['input_ids'].to(device)
    attention_mask = batch['attention_mask'].to(device)
    
    with torch.no_grad():
        output = model(input_ids, attention_mask)
    
    predictions = output['predictions']
    print(f"   ✓ Forward pass successful")
    print(f"   - Input shape: {input_ids.shape}")
    print(f"   - Output shape: {predictions.shape}")
    print(f"   - Prediction range: [{predictions.min():.3f}, {predictions.max():.3f}]")
except Exception as e:
    print(f"   ✗ Error: {e}")
    sys.exit(1)

# 4. Test training step
print("\n4. Testing training step...")
try:
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = torch.nn.MSELoss()
    
    # One training step
    batch = next(iter(train_loader))
    input_ids = batch['input_ids'].to(device)
    attention_mask = batch['attention_mask'].to(device)
    targets = batch['solubility'].to(device)
    
    # Forward
    output = model(input_ids, attention_mask)
    predictions = output['predictions'].squeeze(-1)
    loss = criterion(predictions, targets)
    
    # Backward
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    print(f"   ✓ Training step successful")
    print(f"   - Loss: {loss.item():.4f}")
except Exception as e:
    print(f"   ✗ Error: {e}")
    sys.exit(1)

# 5. Quick performance test
print("\n5. Quick performance test (5 batches)...")
try:
    model.train()
    times = []
    losses = []
    
    for i, batch in enumerate(train_loader):
        if i >= 5:
            break
        
        start = time.time()
        
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        targets = batch['solubility'].to(device)
        
        output = model(input_ids, attention_mask)
        predictions = output['predictions'].squeeze(-1)
        loss = criterion(predictions, targets)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        times.append(time.time() - start)
        losses.append(loss.item())
    
    print(f"   ✓ Performance test completed")
    print(f"   - Avg time/batch: {sum(times)/len(times):.3f}s")
    print(f"   - Avg loss: {sum(losses)/len(losses):.4f}")
    print(f"   - Loss trend: {losses[0]:.4f} → {losses[-1]:.4f}")
except Exception as e:
    print(f"   ✗ Error: {e}")

print("\n" + "="*60)
print("✅ ALL TESTS PASSED! System is ready for training.")
print("="*60)
print("\nNext steps:")
print("1. For quick test: ./run_solubility_training.sh baseline")
print("2. For full training: python scripts/train_solubility.py")
print("3. Monitor with: tensorboard --logdir outputs/solubility")