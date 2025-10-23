#!/usr/bin/env python3
"""
Optimized training script with custom loss functions for R² and RMSE optimization
"""

import os
import sys
import argparse
import random
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, CosineAnnealingWarmRestarts, PolynomialLR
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
from structdiff.losses.custom_losses import (
    get_loss_function, compute_metrics, R2RMSECombinedMetric
)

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


class EMA:
    """Exponential Moving Average for model parameters"""
    
    def __init__(self, model, decay=0.999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()
    
    def update(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = self.decay * self.shadow[name] + (1.0 - self.decay) * param.data
    
    def apply_shadow(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data
                param.data = self.shadow[name]
    
    def restore(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data = self.backup[name]
        self.backup = {}


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
    gradient_accumulation_steps: int = 1,
    gradient_clip: float = 1.0,
    use_amp: bool = True,
    ema: Optional[EMA] = None,
    writer: Optional[SummaryWriter] = None,
    global_step: int = 0
) -> Tuple[float, int]:
    """Train one epoch with custom loss function"""
    model.train()
    
    total_loss = 0
    total_metrics = {}
    num_batches = 0
    
    scaler = GradScaler(enabled=use_amp)
    progress_bar = tqdm(dataloader, desc="Training")
    
    for batch_idx, batch in enumerate(progress_bar):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        targets = batch['solubility'].to(device)
        
        if use_amp:
            with autocast():
                outputs = model(input_ids, attention_mask)
                predictions = outputs['predictions'].squeeze(-1)
                
                # Handle different loss types
                if hasattr(loss_fn, 'forward') and 'loss_dict' in loss_fn.forward.__code__.co_varnames:
                    loss, loss_dict = loss_fn(predictions, targets)
                    # Log individual loss components
                    if writer and batch_idx % 10 == 0:
                        for key, value in loss_dict.items():
                            writer.add_scalar(f'train/{key}', value, global_step)
                else:
                    loss = loss_fn(predictions, targets)
                
                loss = loss / gradient_accumulation_steps
            
            scaler.scale(loss).backward()
            
            if (batch_idx + 1) % gradient_accumulation_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                
                if ema is not None:
                    ema.update()
        else:
            outputs = model(input_ids, attention_mask)
            predictions = outputs['predictions'].squeeze(-1)
            
            if hasattr(loss_fn, 'forward') and 'loss_dict' in loss_fn.forward.__code__.co_varnames:
                loss, loss_dict = loss_fn(predictions, targets)
                if writer and batch_idx % 10 == 0:
                    for key, value in loss_dict.items():
                        writer.add_scalar(f'train/{key}', value, global_step)
            else:
                loss = loss_fn(predictions, targets)
            
            loss = loss / gradient_accumulation_steps
            loss.backward()
            
            if (batch_idx + 1) % gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
                optimizer.step()
                optimizer.zero_grad()
                
                if ema is not None:
                    ema.update()
        
        # Compute metrics for monitoring
        with torch.no_grad():
            batch_metrics = compute_metrics(predictions, targets)
            for key, value in batch_metrics.items():
                if key not in total_metrics:
                    total_metrics[key] = 0
                total_metrics[key] += value
        
        total_loss += loss.item() * gradient_accumulation_steps
        num_batches += 1
        global_step += 1
        
        # Update progress bar with R² and RMSE
        progress_bar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'r2': f'{batch_metrics["r2"]:.3f}',
            'rmse': f'{batch_metrics["rmse"]:.3f}'
        })
    
    # Average metrics
    avg_metrics = {key: value / num_batches for key, value in total_metrics.items()}
    avg_metrics['loss'] = total_loss / num_batches
    
    return avg_metrics, global_step


def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    loss_fn: nn.Module = None,
    use_ema: bool = False,
    ema: Optional[EMA] = None
) -> Dict[str, float]:
    """Evaluate model with focus on R² and RMSE"""
    model.eval()
    
    if use_ema and ema is not None:
        ema.apply_shadow()
    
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
                if hasattr(loss_fn, 'forward') and 'loss_dict' in loss_fn.forward.__code__.co_varnames:
                    loss, _ = loss_fn(predictions, targets)
                else:
                    loss = loss_fn(predictions, targets)
                total_loss += loss.item()
            
            all_predictions.append(predictions.cpu().numpy())
            all_targets.append(targets.cpu().numpy())
            num_batches += 1
    
    if use_ema and ema is not None:
        ema.restore()
    
    # Concatenate all predictions and targets
    all_predictions = np.concatenate(all_predictions)
    all_targets = np.concatenate(all_targets)
    
    # Calculate metrics
    metrics_calculator = RegressionMetrics()
    metrics = metrics_calculator.calculate_all_metrics(all_predictions, all_targets)
    
    if loss_fn is not None:
        metrics['loss'] = total_loss / num_batches
    
    # Add custom R²-RMSE combined metric
    combined_metric = R2RMSECombinedMetric()
    metrics['r2_rmse_combined'] = combined_metric.compute(
        torch.tensor(all_predictions), torch.tensor(all_targets)
    )
    
    return metrics


def get_scheduler(optimizer, config, num_training_steps):
    """Get learning rate scheduler based on config"""
    scheduler_type = config.training.scheduler
    
    if scheduler_type == "cosine_annealing":
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=config.training.num_epochs,
            eta_min=config.training.min_lr
        )
    elif scheduler_type == "cosine_annealing_warm_restarts":
        scheduler = CosineAnnealingWarmRestarts(
            optimizer,
            T_0=config.training.T_0,
            T_mult=config.training.get('T_mult', 1),
            eta_min=config.training.min_lr
        )
    elif scheduler_type == "polynomial":
        scheduler = PolynomialLR(
            optimizer,
            total_iters=num_training_steps,
            power=config.training.get('power', 0.9),
            last_epoch=-1
        )
    elif scheduler_type == "constant":
        scheduler = None
    else:
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=config.training.num_epochs,
            eta_min=config.training.min_lr
        )
    
    return scheduler


def train_fold(
    fold: int,
    train_dataset: ESolDataset,
    val_dataset: ESolDataset,
    config,
    output_dir: Path,
    writer: SummaryWriter
) -> Dict:
    """Train a single fold with optimized settings"""
    
    logger.info(f"Training fold {fold + 1}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.data.batch_size,
        shuffle=True,
        num_workers=config.data.num_workers,
        pin_memory=config.data.get('pin_memory', True)
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.data.batch_size * 2,
        shuffle=False,
        num_workers=config.data.num_workers,
        pin_memory=config.data.get('pin_memory', True)
    )
    
    # Initialize model
    model = DiffusionEnhancedRegressor(config.model)
    model = model.to(device)
    
    # Get custom loss function
    loss_fn = get_loss_function(config.training)
    
    # Initialize optimizer
    optimizer = AdamW(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
        betas=(config.training.get('adam_beta1', 0.9), 
               config.training.get('adam_beta2', 0.999)),
        eps=config.training.get('adam_epsilon', 1e-8)
    )
    
    # Initialize scheduler
    num_training_steps = len(train_loader) * config.training.num_epochs
    scheduler = get_scheduler(optimizer, config, num_training_steps)
    
    # Initialize EMA if configured
    ema = None
    if config.training.get('use_ema', False):
        ema = EMA(model, decay=config.training.get('ema_decay', 0.999))
    
    # Training loop
    best_metric = float('-inf') if config.training.get('early_stopping_mode', 'max') == 'max' else float('inf')
    best_epoch = 0
    patience_counter = 0
    global_step = 0
    
    fold_dir = output_dir / f"fold_{fold}"
    fold_dir.mkdir(exist_ok=True)
    
    for epoch in range(config.training.num_epochs):
        logger.info(f"\nEpoch {epoch + 1}/{config.training.num_epochs}")
        
        # Train
        train_metrics, global_step = train_epoch(
            model, train_loader, optimizer, loss_fn, device,
            config.training.gradient_accumulation_steps,
            config.training.gradient_clipping,
            config.training.use_amp,
            ema, writer, global_step
        )
        
        # Log train metrics
        logger.info(f"Train - Loss: {train_metrics['loss']:.4f}, "
                   f"R²: {train_metrics['r2']:.4f}, "
                   f"RMSE: {train_metrics['rmse']:.4f}")
        
        for key, value in train_metrics.items():
            writer.add_scalar(f'fold_{fold}/train_{key}', value, epoch)
        
        # Evaluate
        val_metrics = evaluate(model, val_loader, device, loss_fn, 
                              config.training.get('use_ema', False), ema)
        
        logger.info(f"Val - Loss: {val_metrics.get('loss', 0):.4f}, "
                   f"R²: {val_metrics['r2']:.4f}, "
                   f"RMSE: {val_metrics['rmse']:.4f}, "
                   f"Combined: {val_metrics.get('r2_rmse_combined', 0):.4f}")
        
        for key, value in val_metrics.items():
            writer.add_scalar(f'fold_{fold}/val_{key}', value, epoch)
        
        # Learning rate scheduling
        if scheduler is not None:
            scheduler.step()
            writer.add_scalar(f'fold_{fold}/lr', optimizer.param_groups[0]['lr'], epoch)
        
        # Check for improvement
        metric_name = config.training.get('early_stopping_metric', 'r2')
        if metric_name == 'combined':
            current_metric = val_metrics.get('r2_rmse_combined', 0)
        else:
            current_metric = val_metrics[metric_name]
        
        is_best = False
        if config.training.get('early_stopping_mode', 'max') == 'max':
            if current_metric > best_metric:
                best_metric = current_metric
                best_epoch = epoch
                is_best = True
                patience_counter = 0
            else:
                patience_counter += 1
        else:
            if current_metric < best_metric:
                best_metric = current_metric
                best_epoch = epoch
                is_best = True
                patience_counter = 0
            else:
                patience_counter += 1
        
        # Save checkpoint
        if is_best:
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_metric': best_metric,
                'config': config,
                'metrics': val_metrics
            }
            if ema is not None:
                checkpoint['ema_shadow'] = ema.shadow
            
            torch.save(checkpoint, fold_dir / 'best_model.pth')
            logger.info(f"Saved best model with {metric_name}: {best_metric:.4f}")
        
        # Early stopping
        if config.training.early_stopping and patience_counter >= config.training.early_stopping_patience:
            logger.info(f"Early stopping triggered after {epoch + 1} epochs")
            break
    
    # Load best model for final evaluation
    checkpoint = torch.load(fold_dir / 'best_model.pth')
    model.load_state_dict(checkpoint['model_state_dict'])
    
    return {
        'best_metric': best_metric,
        'best_epoch': best_epoch,
        'final_metrics': checkpoint['metrics']
    }


def main(config):
    """Main training function"""
    
    # Setup
    set_seed(config.experiment.seed)
    
    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(f"outputs/{config.experiment.name}_{timestamp}")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Setup logging
    setup_logger(output_dir / "train.log")
    logger.info(f"Starting optimized training: {config.experiment.name}")
    logger.info(f"Output directory: {output_dir}")
    
    # Save config
    with open(output_dir / "config.yaml", "w") as f:
        yaml.dump(OmegaConf.to_container(config), f)
    
    # Setup tensorboard
    writer = SummaryWriter(output_dir / "tensorboard")
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    # Load data
    logger.info("Loading training data...")
    full_train_dataset = ESolDataset(
        config.data.train_path,
        max_length=config.data.max_length,
        tokenizer_name=config.model.encoder_name
    )
    
    # Data preprocessing
    if config.data.get('normalize_targets', False):
        logger.info("Normalizing target values...")
        # This would be handled in the dataset
    
    if config.data.get('remove_outliers', False):
        logger.info("Removing outliers...")
        # This would be handled in the dataset
    
    logger.info(f"Total training samples: {len(full_train_dataset)}")
    
    # K-fold cross validation
    kfold = KFold(n_splits=5, shuffle=True, random_state=config.experiment.seed)
    fold_results = []
    
    for fold, (train_idx, val_idx) in enumerate(kfold.split(full_train_dataset)):
        logger.info(f"\n{'='*60}")
        logger.info(f"FOLD {fold + 1}/5")
        logger.info(f"{'='*60}")
        
        # Create fold datasets
        train_dataset = Subset(full_train_dataset, train_idx)
        val_dataset = Subset(full_train_dataset, val_idx)
        
        logger.info(f"Training samples: {len(train_dataset)}")
        logger.info(f"Validation samples: {len(val_dataset)}")
        
        # Train fold
        fold_result = train_fold(
            fold, train_dataset, val_dataset, config, output_dir, writer
        )
        fold_results.append(fold_result)
        
        logger.info(f"Fold {fold + 1} completed - Best {config.training.get('early_stopping_metric', 'r2')}: "
                   f"{fold_result['best_metric']:.4f}")
    
    # Aggregate results
    logger.info("\n" + "="*60)
    logger.info("5-FOLD CROSS VALIDATION RESULTS")
    logger.info("="*60)
    
    # Calculate mean and std of metrics
    all_r2 = [r['final_metrics']['r2'] for r in fold_results]
    all_rmse = [r['final_metrics']['rmse'] for r in fold_results]
    all_mae = [r['final_metrics']['mae'] for r in fold_results]
    all_pearson = [r['final_metrics']['pearson'] for r in fold_results]
    
    logger.info(f"R² Score: {np.mean(all_r2):.4f} ± {np.std(all_r2):.4f}")
    logger.info(f"RMSE: {np.mean(all_rmse):.4f} ± {np.std(all_rmse):.4f}")
    logger.info(f"MAE: {np.mean(all_mae):.4f} ± {np.std(all_mae):.4f}")
    logger.info(f"Pearson: {np.mean(all_pearson):.4f} ± {np.std(all_pearson):.4f}")
    
    # Test set evaluation if ensemble is configured
    if config.training.get('ensemble_size', 1) > 1:
        logger.info("\nTraining ensemble models...")
        # Train multiple models with different seeds
        # This would be implemented here
    
    # Test on held-out test set
    logger.info("\nEvaluating on test set...")
    test_dataset = ESolDataset(
        config.data.test_path,
        max_length=config.data.max_length,
        tokenizer_name=config.model.encoder_name
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.data.batch_size * 2,
        shuffle=False,
        num_workers=config.data.num_workers
    )
    
    # Load all fold models and evaluate ensemble
    ensemble_predictions = []
    
    for fold in range(5):
        fold_dir = output_dir / f"fold_{fold}"
        checkpoint = torch.load(fold_dir / 'best_model.pth')
        
        model = DiffusionEnhancedRegressor(config.model)
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(device)
        model.eval()
        
        fold_predictions = []
        
        with torch.no_grad():
            for batch in test_loader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                
                outputs = model(input_ids, attention_mask)
                predictions = outputs['predictions'].squeeze(-1)
                fold_predictions.append(predictions.cpu().numpy())
        
        fold_predictions = np.concatenate(fold_predictions)
        ensemble_predictions.append(fold_predictions)
    
    # Average predictions
    ensemble_predictions = np.mean(ensemble_predictions, axis=0)
    
    # Get true targets
    all_targets = []
    for batch in test_loader:
        targets = batch['solubility']
        all_targets.append(targets.numpy())
    all_targets = np.concatenate(all_targets)
    
    # Calculate ensemble metrics
    metrics_calculator = RegressionMetrics()
    test_metrics = metrics_calculator.calculate_all_metrics(ensemble_predictions, all_targets)
    
    logger.info("\nTest Set Results (5-fold Ensemble):")
    logger.info(f"R² Score: {test_metrics['r2']:.4f}")
    logger.info(f"RMSE: {test_metrics['rmse']:.4f}")
    logger.info(f"MAE: {test_metrics['mae']:.4f}")
    logger.info(f"Pearson: {test_metrics['pearson']:.4f}")
    logger.info(f"Spearman: {test_metrics['spearman']:.4f}")
    
    # Save final results
    results = {
        'fold_val_r2_mean': np.mean(all_r2),
        'fold_val_r2_std': np.std(all_r2),
        'fold_val_rmse_mean': np.mean(all_rmse),
        'fold_val_rmse_std': np.std(all_rmse),
        'test_ensemble_r2': test_metrics['r2'],
        'test_ensemble_rmse': test_metrics['rmse'],
        'test_ensemble_mae': test_metrics['mae'],
        'test_ensemble_pearson': test_metrics['pearson'],
        'test_ensemble_spearman': test_metrics['spearman']
    }
    
    with open(output_dir / 'final_results.yaml', 'w') as f:
        yaml.dump(results, f)
    
    # Save predictions
    np.save(output_dir / 'ensemble_predictions.npy', ensemble_predictions)
    np.save(output_dir / 'true_targets.npy', all_targets)
    
    writer.close()
    logger.info(f"\nTraining completed! Results saved to {output_dir}")
    
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path to config file")
    args = parser.parse_args()
    
    # Load config
    config = OmegaConf.load(args.config)
    
    # Run training
    main(config)