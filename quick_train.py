#!/usr/bin/env python3
"""
Quick training test - train for 3 epochs to verify everything works
"""

import sys
from pathlib import Path
import torch
import torch.nn as nn
from datetime import datetime

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from structdiff.data.esol_dataset import create_esol_dataloaders
from structdiff.models.diffusion_regressor import SimpleSolubilityPredictor
from structdiff.metrics.regression_metrics import RegressionMetrics

print("="*60)
print("QUICK TRAINING TEST")
print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*60)

# Settings
NUM_EPOCHS = 3
BATCH_SIZE = 8
LEARNING_RATE = 1e-3
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print(f"\nDevice: {DEVICE}")
if DEVICE.type == 'cuda':
    print(f"GPU: {torch.cuda.get_device_name()}")

# Load data
print("\nLoading data...")
train_loader, test_loader, train_dataset, test_dataset = create_esol_dataloaders(
    "data/eSol_train.csv",
    "data/eSol_test.csv",
    batch_size=BATCH_SIZE,
    max_length=256,
    num_workers=2
)
print(f"  Train batches: {len(train_loader)}")
print(f"  Test batches: {len(test_loader)}")

# Create model
print("\nCreating model...")
model = SimpleSolubilityPredictor(
    encoder_name='facebook/esm2_t6_8M_UR50D',
    hidden_dims=[256, 128],
    dropout=0.2,
    freeze_encoder=True  # Freeze for faster training
)
model = model.to(DEVICE)

trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"  Trainable parameters: {trainable_params:,}")

# Setup training
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
criterion = nn.MSELoss()

# Training loop
print(f"\nTraining for {NUM_EPOCHS} epochs...")
print("-"*40)

for epoch in range(1, NUM_EPOCHS + 1):
    # Training phase
    model.train()
    train_loss = 0
    
    for batch_idx, batch in enumerate(train_loader):
        # Move to device
        input_ids = batch['input_ids'].to(DEVICE)
        attention_mask = batch['attention_mask'].to(DEVICE)
        targets = batch['solubility'].to(DEVICE)
        
        # Forward pass
        outputs = model(input_ids, attention_mask)
        predictions = outputs['predictions'].squeeze(-1)
        loss = criterion(predictions, targets)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        train_loss += loss.item()
        
        # Progress
        if (batch_idx + 1) % 20 == 0:
            print(f"  Epoch {epoch} [{batch_idx+1}/{len(train_loader)}] Loss: {loss.item():.4f}")
    
    avg_train_loss = train_loss / len(train_loader)
    
    # Evaluation phase
    model.eval()
    all_predictions = []
    all_targets = []
    test_loss = 0
    
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)
            targets = batch['solubility'].to(DEVICE)
            
            outputs = model(input_ids, attention_mask)
            predictions = outputs['predictions'].squeeze(-1)
            
            loss = criterion(predictions, targets)
            test_loss += loss.item()
            
            all_predictions.append(predictions.cpu())
            all_targets.append(targets.cpu())
    
    avg_test_loss = test_loss / len(test_loader)
    
    # Calculate metrics
    all_predictions = torch.cat(all_predictions)
    all_targets = torch.cat(all_targets)
    
    mae = torch.mean(torch.abs(all_predictions - all_targets)).item()
    pearson = torch.corrcoef(torch.stack([all_predictions.flatten(), all_targets.flatten()]))[0, 1].item()
    
    print(f"Epoch {epoch}: Train Loss: {avg_train_loss:.4f}, Test Loss: {avg_test_loss:.4f}, MAE: {mae:.4f}, Pearson: {pearson:.4f}")

print("-"*40)

# Final evaluation
print("\nFinal Evaluation:")
metrics = RegressionMetrics.calculate_all_metrics(all_predictions, all_targets)
for key, value in metrics.items():
    if not key.endswith('_p'):
        print(f"  {key}: {value:.4f}")

# Save model
save_path = "quick_train_model.pth"
torch.save(model.state_dict(), save_path)
print(f"\nModel saved to {save_path}")

print("\n" + "="*60)
print("✅ TRAINING TEST COMPLETED SUCCESSFULLY!")
print("="*60)
print("\nThe system is working properly. You can now:")
print("1. Run full training with: python scripts/train_solubility.py")
print("2. Use the trained model: quick_train_model.pth")
print("3. Evaluate with: python scripts/evaluate_solubility.py")