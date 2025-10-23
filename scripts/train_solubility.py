#!/usr/bin/env python3
"""
Training script for diffusion-enhanced solubility regression
"""

import os
import sys
import argparse
import random
from pathlib import Path
from datetime import datetime
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import yaml
from omegaconf import OmegaConf

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from structdiff.data.esol_dataset import create_esol_dataloaders
from structdiff.models.diffusion_regressor import DiffusionEnhancedRegressor, SimpleSolubilityPredictor
from structdiff.metrics.regression_metrics import RegressionMetrics, plot_regression_results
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


def get_loss_function(config):
    """Get loss function based on config"""
    loss_type = config.training.loss.type
    
    if loss_type == "mse":
        return nn.MSELoss()
    elif loss_type == "mae":
        return nn.L1Loss()
    elif loss_type == "huber":
        return nn.HuberLoss(delta=config.training.loss.huber_delta)
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
    scaler: Optional[GradScaler] = None,
    gradient_accumulation_steps: int = 1,
    gradient_clip: float = 1.0
) -> float:
    """
    Train for one epoch
    
    Args:
        model: Model to train
        dataloader: Training dataloader
        optimizer: Optimizer
        loss_fn: Loss function
        device: Device to train on
        scaler: GradScaler for mixed precision
        gradient_accumulation_steps: Steps for gradient accumulation
        gradient_clip: Gradient clipping value
        
    Returns:
        Average loss for the epoch
    """
    model.train()
    total_loss = 0
    num_batches = 0
    
    progress_bar = tqdm(dataloader, desc="Training", leave=False)
    
    for batch_idx, batch in enumerate(progress_bar):
        # Move batch to device
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        targets = batch['solubility'].to(device)
        
        # Mixed precision training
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
            # Regular training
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
        
        # Update progress bar
        progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    return total_loss / num_batches


def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    loss_fn: Optional[nn.Module] = None
) -> Dict[str, float]:
    """
    Evaluate model
    
    Args:
        model: Model to evaluate
        dataloader: Evaluation dataloader
        device: Device
        loss_fn: Optional loss function
        
    Returns:
        Dictionary of metrics
    """
    model.eval()
    
    all_predictions = []
    all_targets = []
    total_loss = 0
    num_batches = 0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating", leave=False):
            # Move batch to device
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            targets = batch['solubility'].to(device)
            
            # Forward pass
            outputs = model(input_ids, attention_mask)
            predictions = outputs['predictions'].squeeze(-1)
            
            # Calculate loss if provided
            if loss_fn is not None:
                loss = loss_fn(predictions, targets)
                total_loss += loss.item()
                num_batches += 1
            
            # Collect predictions and targets
            all_predictions.append(predictions.cpu())
            all_targets.append(targets.cpu())
    
    # Concatenate all predictions and targets
    all_predictions = torch.cat(all_predictions)
    all_targets = torch.cat(all_targets)
    
    # Calculate metrics
    metrics = RegressionMetrics.calculate_all_metrics(all_predictions, all_targets)
    
    if loss_fn is not None:
        metrics['loss'] = total_loss / num_batches
    
    return metrics


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: Dict[str, float],
    config: Dict,
    checkpoint_path: str
):
    """Save training checkpoint"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'metrics': metrics,
        'config': OmegaConf.to_container(config)
    }
    torch.save(checkpoint, checkpoint_path)
    logger.info(f"Saved checkpoint to {checkpoint_path}")


def load_checkpoint(checkpoint_path: str, model: nn.Module, optimizer: Optional[torch.optim.Optimizer] = None):
    """Load training checkpoint"""
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    logger.info(f"Loaded checkpoint from {checkpoint_path}")
    return checkpoint['epoch'], checkpoint.get('metrics', {})


def main(config):
    """Main training function"""
    # Set up experiment directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_dir = Path(config.experiment.output_dir) / f"{config.experiment.name}_{timestamp}"
    experiment_dir.mkdir(parents=True, exist_ok=True)
    
    # Set up logging
    setup_logger(log_file=experiment_dir / "train.log")
    logger.info(f"Starting experiment: {config.experiment.name}")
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
    
    # Create dataloaders
    logger.info("Loading data...")
    train_loader, test_loader, train_dataset, test_dataset = create_esol_dataloaders(
        train_path=config.data.train_path,
        test_path=config.data.test_path,
        tokenizer_name=config.model.encoder_name,
        batch_size=config.data.batch_size,
        max_length=config.data.max_length,
        num_workers=config.data.num_workers,
        normalize_targets=config.data.normalize_targets
    )
    
    # Log dataset statistics
    train_stats = train_dataset.get_statistics()
    logger.info(f"Training dataset: {train_stats}")
    
    # Create model
    logger.info("Creating model...")
    if config.model.use_diffusion:
        model = DiffusionEnhancedRegressor(config.model)
    else:
        model = SimpleSolubilityPredictor(
            encoder_name=config.model.encoder_name,
            hidden_dims=config.model.regression_hidden_dims,
            dropout=config.model.dropout,
            freeze_encoder=config.model.freeze_encoder
        )
    model = model.to(device)
    
    # Create optimizer
    optimizer = AdamW(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay
    )
    
    # Create scheduler
    if config.training.scheduler.type == "cosine":
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=config.training.num_epochs,
            eta_min=config.training.scheduler.min_lr
        )
    elif config.training.scheduler.type == "linear":
        scheduler = LinearLR(
            optimizer,
            start_factor=1.0,
            end_factor=config.training.scheduler.min_lr / config.training.learning_rate,
            total_iters=config.training.num_epochs
        )
    else:
        scheduler = None
    
    # Create loss function
    loss_fn = get_loss_function(config)
    
    # Mixed precision training
    scaler = GradScaler() if config.training.use_amp else None
    
    # TensorBoard writer
    if config.logging.use_tensorboard:
        writer = SummaryWriter(experiment_dir / "tensorboard")
    else:
        writer = None
    
    # Training loop
    best_metric = -float('inf') if config.training.early_stopping.mode == "max" else float('inf')
    best_epoch = 0
    patience_counter = 0
    
    logger.info("Starting training...")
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
        test_metrics = evaluate(model, test_loader, device, loss_fn)
        
        # Update scheduler
        if scheduler is not None:
            scheduler.step()
        
        # Log metrics (highlight R² and RMSE)
        current_lr = optimizer.param_groups[0]['lr']
        logger.info(f"Train Loss: {train_loss:.4f}, LR: {current_lr:.6f}")
        
        # Format key metrics
        r2 = test_metrics.get('r2', 0)
        rmse = test_metrics.get('rmse', 0)
        mae = test_metrics.get('mae', 0)
        pearson = test_metrics.get('pearson', 0)
        
        logger.info(f"Test Metrics: R²={r2:.4f}, RMSE={rmse:.4f}, MAE={mae:.4f}, Pearson={pearson:.4f}")
        
        # TensorBoard logging
        if writer is not None:
            writer.add_scalar('Loss/train', train_loss, epoch)
            writer.add_scalar('Loss/test', test_metrics.get('loss', 0), epoch)
            writer.add_scalar('LR', current_lr, epoch)
            
            for metric_name, metric_value in test_metrics.items():
                if metric_name != 'loss':
                    writer.add_scalar(f'Metrics/{metric_name}', metric_value, epoch)
        
        # Check for improvement (prioritize R² and RMSE)
        if hasattr(config.training.early_stopping, 'metric'):
            monitor_metric_name = config.training.early_stopping.metric
        else:
            # Default to R² as primary metric
            monitor_metric_name = 'r2'
        
        monitor_metric = test_metrics.get(monitor_metric_name, 0)
        
        # Auto-detect mode based on metric if not specified
        if hasattr(config.training.early_stopping, 'mode'):
            mode = config.training.early_stopping.mode
        else:
            # R² should be maximized, RMSE should be minimized
            mode = "max" if monitor_metric_name in ['r2', 'pearson', 'spearman'] else "min"
        
        if mode == "max":
            is_better = monitor_metric > best_metric
        else:
            is_better = monitor_metric < best_metric
        
        if is_better:
            best_metric = monitor_metric
            best_epoch = epoch
            patience_counter = 0
            
            # Save best model
            best_checkpoint_path = experiment_dir / "best_model.pth"
            save_checkpoint(model, optimizer, epoch, test_metrics, config, best_checkpoint_path)
            logger.info(f"New best {config.training.early_stopping.metric}: {best_metric:.4f}")
        else:
            patience_counter += 1
        
        # Save regular checkpoint
        if epoch % config.experiment.save_frequency == 0:
            checkpoint_path = experiment_dir / f"checkpoint_epoch_{epoch}.pth"
            save_checkpoint(model, optimizer, epoch, test_metrics, config, checkpoint_path)
        
        # Early stopping
        if config.training.early_stopping.enabled and patience_counter >= config.training.early_stopping.patience:
            logger.info(f"Early stopping triggered after {epoch} epochs")
            break
    
    # Load best model for final evaluation
    logger.info("\nFinal evaluation with best model...")
    best_checkpoint_path = experiment_dir / "best_model.pth"
    if best_checkpoint_path.exists():
        load_checkpoint(best_checkpoint_path, model)
    
    # Final evaluation
    final_metrics = evaluate(model, test_loader, device, loss_fn)
    logger.info(f"Final Test Metrics: {final_metrics}")
    
    # Save final results
    results = {
        'best_epoch': best_epoch,
        'best_metric': best_metric,
        'final_metrics': final_metrics,
        'config': OmegaConf.to_container(config)
    }
    
    results_path = experiment_dir / "results.yaml"
    with open(results_path, 'w') as f:
        yaml.dump(results, f)
    
    # Plot results if requested
    if config.evaluation.plot_results:
        model.eval()
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for batch in test_loader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                outputs = model(input_ids, attention_mask)
                predictions = outputs['predictions'].squeeze(-1).cpu().numpy()
                targets = batch['solubility'].numpy()
                
                all_predictions.extend(predictions)
                all_targets.extend(targets)
        
        all_predictions = np.array(all_predictions)
        all_targets = np.array(all_targets)
        
        plot_path = experiment_dir / "predictions_plot.png"
        plot_regression_results(all_predictions, all_targets, save_path=str(plot_path))
    
    # Clean up
    if writer is not None:
        writer.close()
    
    logger.info(f"Training completed! Results saved to {experiment_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train solubility regression model")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/solubility_diffusion.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume from"
    )
    
    args = parser.parse_args()
    
    # Load config
    config = OmegaConf.load(args.config)
    
    # Run training
    main(config)