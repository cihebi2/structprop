#!/usr/bin/env python3
"""
5-fold cross-validation training for eSol solubility prediction
"""

import os
import sys
import argparse
import random
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
from sklearn.model_selection import KFold
from tqdm import tqdm
import yaml
from omegaconf import OmegaConf

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from structdiff.data.esol_dataset import ESolDataset
from structdiff.models.diffusion_regressor import DiffusionEnhancedRegressor
from structdiff.metrics.regression_metrics import RegressionMetrics
from structdiff.utils.logger import setup_logger, get_logger

logger = get_logger(__name__)


def set_seed(seed: int):
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
    scaler: GradScaler = None,
    gradient_accumulation_steps: int = 1,
    gradient_clip: float = 1.0
) -> float:
    """Train for one epoch"""
    model.train()
    total_loss = 0
    num_batches = 0
    
    progress_bar = tqdm(dataloader, desc="Training", leave=False)
    
    for batch_idx, batch in enumerate(progress_bar):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        targets = batch['solubility'].to(device)
        
        if scaler is not None:
            with autocast():
                outputs = model(input_ids, attention_mask)
                predictions = outputs['predictions'].squeeze(-1)
                loss = loss_fn(predictions, targets)
                loss = loss / gradient_accumulation_steps
            
            scaler.scale(loss).backward()
            
            if (batch_idx + 1) % gradient_accumulation_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
        else:
            outputs = model(input_ids, attention_mask)
            predictions = outputs['predictions'].squeeze(-1)
            loss = loss_fn(predictions, targets)
            loss = loss / gradient_accumulation_steps
            
            loss.backward()
            
            if (batch_idx + 1) % gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
                optimizer.step()
                optimizer.zero_grad()
        
        total_loss += loss.item() * gradient_accumulation_steps
        num_batches += 1
        progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    return total_loss / num_batches


def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    loss_fn: nn.Module = None
) -> Dict[str, float]:
    """Evaluate model"""
    model.eval()
    
    all_predictions = []
    all_targets = []
    total_loss = 0
    num_batches = 0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating", leave=False):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            targets = batch['solubility'].to(device)
            
            outputs = model(input_ids, attention_mask)
            predictions = outputs['predictions'].squeeze(-1)
            
            if loss_fn is not None:
                loss = loss_fn(predictions, targets)
                total_loss += loss.item()
                num_batches += 1
            
            all_predictions.append(predictions.cpu())
            all_targets.append(targets.cpu())
    
    all_predictions = torch.cat(all_predictions)
    all_targets = torch.cat(all_targets)
    
    metrics = RegressionMetrics.calculate_all_metrics(all_predictions, all_targets)
    
    if loss_fn is not None:
        metrics['loss'] = total_loss / num_batches
    
    return metrics


def train_fold(
    fold: int,
    train_dataset: ESolDataset,
    train_indices: np.ndarray,
    val_indices: np.ndarray,
    config: Dict,
    output_dir: Path,
    device: torch.device
) -> Dict[str, float]:
    """Train a single fold"""
    logger.info(f"\n{'='*60}")
    logger.info(f"FOLD {fold + 1}/5")
    logger.info(f"{'='*60}")
    logger.info(f"Training samples: {len(train_indices)}")
    logger.info(f"Validation samples: {len(val_indices)}")
    
    # Create fold directory
    fold_dir = output_dir / f"fold_{fold + 1}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    
    # Create data subsets
    train_subset = Subset(train_dataset, train_indices)
    val_subset = Subset(train_dataset, val_indices)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_subset,
        batch_size=config.data.batch_size,
        shuffle=True,
        num_workers=config.data.num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_subset,
        batch_size=config.data.batch_size,
        shuffle=False,
        num_workers=config.data.num_workers,
        pin_memory=True
    )
    
    # Create model
    model = DiffusionEnhancedRegressor(config.model)
    model = model.to(device)
    
    # Create optimizer and scheduler
    optimizer = AdamW(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay
    )
    
    # Get min_lr from config (handle different config structures)
    min_lr = getattr(config.training, 'min_lr', 1e-6)
    
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=config.training.num_epochs,
        eta_min=min_lr
    )
    
    # Loss function
    loss_fn = nn.MSELoss()
    
    # Mixed precision training
    scaler = GradScaler() if config.training.use_amp else None
    
    # TensorBoard writer
    writer = SummaryWriter(fold_dir / "tensorboard")
    
    # Training loop
    best_val_r2 = -float('inf')
    best_epoch = 0
    patience_counter = 0
    
    for epoch in range(1, config.training.num_epochs + 1):
        logger.info(f"\nEpoch {epoch}/{config.training.num_epochs}")
        
        # Train
        train_loss = train_epoch(
            model, train_loader, optimizer, loss_fn, device,
            scaler=scaler,
            gradient_accumulation_steps=config.training.gradient_accumulation_steps,
            gradient_clip=config.training.gradient_clip
        )
        
        # Evaluate
        val_metrics = evaluate(model, val_loader, device, loss_fn)
        
        # Update scheduler
        scheduler.step()
        
        # Log metrics
        current_lr = optimizer.param_groups[0]['lr']
        logger.info(f"Train Loss: {train_loss:.4f}, LR: {current_lr:.6f}")
        logger.info(f"Val Metrics: R²={val_metrics['r2']:.4f}, RMSE={val_metrics['rmse']:.4f}, "
                   f"MAE={val_metrics['mae']:.4f}, Pearson={val_metrics['pearson']:.4f}")
        
        # TensorBoard logging
        writer.add_scalar('Loss/train', train_loss, epoch)
        writer.add_scalar('Loss/val', val_metrics['loss'], epoch)
        writer.add_scalar('LR', current_lr, epoch)
        for metric_name, metric_value in val_metrics.items():
            if metric_name != 'loss':
                writer.add_scalar(f'Val/{metric_name}', metric_value, epoch)
        
        # Check for improvement
        if val_metrics['r2'] > best_val_r2:
            best_val_r2 = val_metrics['r2']
            best_epoch = epoch
            patience_counter = 0
            
            # Save best model
            checkpoint_path = fold_dir / "best_model.pth"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'metrics': val_metrics,
                'fold': fold
            }, checkpoint_path)
            logger.info(f"New best validation R²: {best_val_r2:.4f}")
        else:
            patience_counter += 1
        
        # Early stopping (handle both bool and object config)
        early_stop_enabled = False
        early_stop_patience = 10
        
        if hasattr(config.training, 'early_stopping'):
            if isinstance(config.training.early_stopping, bool):
                early_stop_enabled = config.training.early_stopping
                early_stop_patience = getattr(config.training, 'early_stopping_patience', 10)
            else:
                early_stop_enabled = getattr(config.training.early_stopping, 'enabled', False)
                early_stop_patience = getattr(config.training.early_stopping, 'patience', 10)
        
        if early_stop_enabled and patience_counter >= early_stop_patience:
            logger.info(f"Early stopping triggered after {epoch} epochs")
            break
    
    writer.close()
    
    # Return best metrics
    return {
        'fold': fold + 1,
        'best_val_r2': best_val_r2,
        'best_epoch': best_epoch,
        'final_metrics': val_metrics
    }


def evaluate_ensemble(
    fold_models: List[nn.Module],
    test_loader: DataLoader,
    device: torch.device
) -> Tuple[Dict[str, float], torch.Tensor, torch.Tensor]:
    """Evaluate ensemble of models"""
    all_fold_predictions = []
    
    # Get predictions from each fold model
    for model in fold_models:
        model.eval()
        fold_predictions = []
        
        with torch.no_grad():
            for batch in tqdm(test_loader, desc="Ensemble prediction", leave=False):
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                
                outputs = model(input_ids, attention_mask)
                predictions = outputs['predictions'].squeeze(-1)
                fold_predictions.append(predictions.cpu())
        
        fold_predictions = torch.cat(fold_predictions)
        all_fold_predictions.append(fold_predictions)
    
    # Ensemble predictions (mean)
    ensemble_predictions = torch.stack(all_fold_predictions).mean(dim=0)
    
    # Get targets
    all_targets = []
    for batch in test_loader:
        all_targets.append(batch['solubility'])
    all_targets = torch.cat(all_targets)
    
    # Calculate metrics
    metrics = RegressionMetrics.calculate_all_metrics(ensemble_predictions, all_targets)
    
    # Also calculate std of predictions across folds
    prediction_std = torch.stack(all_fold_predictions).std(dim=0).mean().item()
    metrics['prediction_std'] = prediction_std
    
    return metrics, ensemble_predictions, all_targets


def main(config):
    """Main 5-fold CV training function"""
    # Set up experiment directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_dir = Path(config.experiment.output_dir) / f"{config.experiment.name}_{timestamp}"
    experiment_dir.mkdir(parents=True, exist_ok=True)
    
    # Set up logging
    setup_logger(log_file=experiment_dir / "train_cv.log")
    logger.info(f"Starting 5-fold CV experiment: {config.experiment.name}")
    logger.info(f"Output directory: {experiment_dir}")
    
    # Save config
    config_path = experiment_dir / "config.yaml"
    with open(config_path, 'w') as f:
        yaml.dump(OmegaConf.to_container(config), f)
    
    # Set seed
    set_seed(config.experiment.seed)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Load full training dataset
    logger.info("Loading training data...")
    train_dataset = ESolDataset(
        data_path=config.data.train_path,
        tokenizer_name=config.model.encoder_name,
        max_length=config.data.max_length,
        min_length=config.data.min_length,
        is_training=True,
        normalize_targets=config.data.normalize_targets
    )
    
    logger.info(f"Total training samples: {len(train_dataset)}")
    
    # Create 5-fold splits
    kfold = KFold(
        n_splits=config.cross_validation.num_folds,
        shuffle=config.cross_validation.shuffle,
        random_state=config.cross_validation.random_state
    )
    
    # Train each fold
    fold_results = []
    fold_models = []
    
    for fold, (train_idx, val_idx) in enumerate(kfold.split(train_dataset)):
        fold_result = train_fold(
            fold, train_dataset, train_idx, val_idx,
            config, experiment_dir, device
        )
        fold_results.append(fold_result)
        
        # Load best model from fold
        fold_dir = experiment_dir / f"fold_{fold + 1}"
        checkpoint_path = fold_dir / "best_model.pth"
        
        model = DiffusionEnhancedRegressor(config.model)
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(device)
        fold_models.append(model)
    
    # Summary of fold results
    logger.info("\n" + "="*60)
    logger.info("5-FOLD CROSS-VALIDATION RESULTS")
    logger.info("="*60)
    
    val_r2_scores = [r['best_val_r2'] for r in fold_results]
    logger.info(f"Validation R² scores: {val_r2_scores}")
    logger.info(f"Mean validation R²: {np.mean(val_r2_scores):.4f} ± {np.std(val_r2_scores):.4f}")
    
    # Save fold results
    fold_results_df = pd.DataFrame(fold_results)
    fold_results_df.to_csv(experiment_dir / "fold_results.csv", index=False)
    
    # Evaluate on test set
    logger.info("\n" + "="*60)
    logger.info("EVALUATING ENSEMBLE ON TEST SET")
    logger.info("="*60)
    
    # Load test dataset
    test_dataset = ESolDataset(
        data_path=config.data.test_path,
        tokenizer_name=config.model.encoder_name,
        max_length=config.data.max_length,
        min_length=config.data.min_length,
        is_training=False,
        normalize_targets=config.data.normalize_targets
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.data.batch_size,
        shuffle=False,
        num_workers=config.data.num_workers,
        pin_memory=True
    )
    
    logger.info(f"Test samples: {len(test_dataset)}")
    
    # Evaluate ensemble
    ensemble_metrics, ensemble_preds, test_targets = evaluate_ensemble(
        fold_models, test_loader, device
    )
    
    logger.info("\n" + "="*60)
    logger.info("ENSEMBLE TEST RESULTS")
    logger.info("="*60)
    logger.info(f"R² Score:        {ensemble_metrics['r2']:.4f}")
    logger.info(f"RMSE:           {ensemble_metrics['rmse']:.4f}")
    logger.info(f"MAE:            {ensemble_metrics['mae']:.4f}")
    logger.info(f"Pearson Corr:   {ensemble_metrics['pearson']:.4f}")
    logger.info(f"Spearman Corr:  {ensemble_metrics['spearman']:.4f}")
    logger.info(f"Prediction STD: {ensemble_metrics['prediction_std']:.4f}")
    logger.info("="*60)
    
    # Save final results
    final_results = {
        'fold_val_r2_mean': np.mean(val_r2_scores),
        'fold_val_r2_std': np.std(val_r2_scores),
        'test_ensemble_r2': ensemble_metrics['r2'],
        'test_ensemble_rmse': ensemble_metrics['rmse'],
        'test_ensemble_mae': ensemble_metrics['mae'],
        'test_ensemble_pearson': ensemble_metrics['pearson'],
        'test_ensemble_spearman': ensemble_metrics['spearman']
    }
    
    with open(experiment_dir / "final_results.yaml", 'w') as f:
        yaml.dump(final_results, f)
    
    # Save predictions
    np.save(experiment_dir / "ensemble_predictions.npy", ensemble_preds.numpy())
    np.save(experiment_dir / "test_targets.npy", test_targets.numpy())
    
    logger.info(f"\nTraining completed! Results saved to {experiment_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="5-fold CV training for solubility prediction")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/esol_5fold_cv.yaml",
        help="Path to configuration file"
    )
    
    args = parser.parse_args()
    
    # Load config
    config = OmegaConf.load(args.config)
    
    # Run training
    main(config)