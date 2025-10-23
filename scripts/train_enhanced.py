#!/usr/bin/env python3
"""
Enhanced training script with comprehensive logging, monitoring, and recovery
"""

import os
import sys
import argparse
import random
import time
import json
import psutil
import GPUtil
from pathlib import Path
from datetime import datetime
from typing import Dict, Optional, Tuple
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, ReduceLROnPlateau
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import yaml
from omegaconf import OmegaConf
import wandb

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from structdiff.data.esol_dataset_enhanced import create_enhanced_dataloaders
from structdiff.models.diffusion_regressor import DiffusionEnhancedRegressor, SimpleSolubilityPredictor
from structdiff.metrics.regression_metrics import RegressionMetrics, plot_regression_results
from structdiff.utils.logger import setup_logger, get_logger

logger = get_logger(__name__)


class TrainingMonitor:
    """
    Comprehensive training monitor with detailed logging
    """
    
    def __init__(self, log_dir: Path, use_tensorboard: bool = True, use_wandb: bool = False):
        """
        Initialize training monitor
        
        Args:
            log_dir: Directory for logs
            use_tensorboard: Use TensorBoard logging
            use_wandb: Use Weights & Biases logging
        """
        self.log_dir = log_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize loggers
        self.use_tensorboard = use_tensorboard
        self.use_wandb = use_wandb
        
        if use_tensorboard:
            self.tb_writer = SummaryWriter(log_dir / "tensorboard")
        
        if use_wandb:
            wandb.init(project="solubility-regression", dir=str(log_dir))
        
        # Training history
        self.history = defaultdict(list)
        self.best_metrics = {}
        
        # System monitoring
        self.system_stats = []
        
        # Timing
        self.epoch_times = []
        self.batch_times = []
    
    def log_scalar(self, tag: str, value: float, step: int):
        """Log scalar value"""
        self.history[tag].append((step, value))
        
        if self.use_tensorboard:
            self.tb_writer.add_scalar(tag, value, step)
        
        if self.use_wandb:
            wandb.log({tag: value}, step=step)
    
    def log_metrics(self, metrics: Dict[str, float], step: int, prefix: str = ""):
        """Log multiple metrics"""
        for name, value in metrics.items():
            tag = f"{prefix}/{name}" if prefix else name
            self.log_scalar(tag, value, step)
    
    def log_system_stats(self, step: int):
        """Log system resource usage"""
        # CPU stats
        cpu_percent = psutil.cpu_percent(interval=1)
        memory = psutil.virtual_memory()
        
        stats = {
            'cpu_percent': cpu_percent,
            'memory_percent': memory.percent,
            'memory_used_gb': memory.used / (1024**3)
        }
        
        # GPU stats
        try:
            gpus = GPUtil.getGPUs()
            if gpus:
                gpu = gpus[0]  # Use first GPU
                stats.update({
                    'gpu_utilization': gpu.load * 100,
                    'gpu_memory_percent': gpu.memoryUtil * 100,
                    'gpu_memory_used_gb': gpu.memoryUsed / 1024,
                    'gpu_temperature': gpu.temperature
                })
        except:
            pass
        
        self.system_stats.append((step, stats))
        self.log_metrics(stats, step, prefix="system")
    
    def log_epoch_summary(
        self,
        epoch: int,
        train_loss: float,
        test_metrics: Dict[str, float],
        lr: float,
        epoch_time: float
    ):
        """Log epoch summary"""
        summary = {
            'epoch': epoch,
            'train_loss': train_loss,
            'learning_rate': lr,
            'epoch_time': epoch_time
        }
        summary.update({f"test_{k}": v for k, v in test_metrics.items()})
        
        # Console output with formatting
        logger.info("="*60)
        logger.info(f"EPOCH {epoch} SUMMARY")
        logger.info("="*60)
        logger.info(f"Train Loss:     {train_loss:.4f}")
        logger.info(f"Learning Rate:  {lr:.6f}")
        logger.info(f"Epoch Time:     {epoch_time:.1f}s")
        logger.info("-"*60)
        logger.info("Test Metrics:")
        logger.info(f"  R² Score:     {test_metrics.get('r2', 0):.4f}")
        logger.info(f"  RMSE:         {test_metrics.get('rmse', 0):.4f}")
        logger.info(f"  MAE:          {test_metrics.get('mae', 0):.4f}")
        logger.info(f"  Pearson:      {test_metrics.get('pearson', 0):.4f}")
        logger.info(f"  Spearman:     {test_metrics.get('spearman', 0):.4f}")
        logger.info("="*60)
        
        # Update best metrics
        for metric_name, value in test_metrics.items():
            if metric_name not in self.best_metrics:
                self.best_metrics[metric_name] = value
            else:
                if metric_name in ['r2', 'pearson', 'spearman']:  # Higher is better
                    self.best_metrics[metric_name] = max(self.best_metrics[metric_name], value)
                else:  # Lower is better
                    self.best_metrics[metric_name] = min(self.best_metrics[metric_name], value)
        
        # Save summary to file
        summary_file = self.log_dir / "training_summary.json"
        with open(summary_file, 'a') as f:
            f.write(json.dumps(summary) + "\n")
    
    def save_checkpoint(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[object],
        epoch: int,
        metrics: Dict[str, float],
        config: Dict,
        is_best: bool = False
    ):
        """Save training checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
            'metrics': metrics,
            'config': OmegaConf.to_container(config),
            'history': dict(self.history),
            'best_metrics': self.best_metrics
        }
        
        # Save latest checkpoint
        latest_path = self.log_dir / "checkpoint_latest.pth"
        torch.save(checkpoint, latest_path)
        
        # Save best checkpoint
        if is_best:
            best_path = self.log_dir / "checkpoint_best.pth"
            torch.save(checkpoint, best_path)
            logger.info(f"Saved best checkpoint (epoch {epoch})")
        
        # Save periodic checkpoint
        if epoch % 10 == 0:
            periodic_path = self.log_dir / f"checkpoint_epoch_{epoch}.pth"
            torch.save(checkpoint, periodic_path)
    
    def close(self):
        """Close all loggers"""
        if self.use_tensorboard:
            self.tb_writer.close()
        
        if self.use_wandb:
            wandb.finish()
        
        # Save final history
        history_path = self.log_dir / "training_history.json"
        with open(history_path, 'w') as f:
            json.dump({
                'history': dict(self.history),
                'best_metrics': self.best_metrics,
                'system_stats': self.system_stats
            }, f, indent=2)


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
    scaler: Optional[GradScaler] = None,
    gradient_accumulation_steps: int = 1,
    gradient_clip: float = 1.0,
    monitor: Optional[TrainingMonitor] = None,
    global_step: int = 0
) -> Tuple[float, int]:
    """
    Train for one epoch with detailed monitoring
    
    Returns:
        Tuple of (average_loss, global_step)
    """
    model.train()
    total_loss = 0
    num_batches = 0
    batch_losses = []
    
    # Progress bar with detailed metrics
    pbar = tqdm(dataloader, desc="Training", leave=False)
    
    for batch_idx, batch in enumerate(pbar):
        batch_start = time.time()
        
        # Move batch to device
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        targets = batch['solubility'].to(device)
        
        # Handle structure features if present
        structure_features = None
        if 'structure_features' in batch:
            structure_features = {
                k: v.to(device) for k, v in batch['structure_features'].items()
            }
        
        # Mixed precision training
        if scaler is not None:
            with autocast():
                outputs = model(input_ids, attention_mask, structure_features)
                predictions = outputs['predictions'].squeeze(-1)
                loss = loss_fn(predictions, targets)
                loss = loss / gradient_accumulation_steps
            
            scaler.scale(loss).backward()
            
            if (batch_idx + 1) % gradient_accumulation_steps == 0:
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                
                global_step += 1
        else:
            # Regular training
            outputs = model(input_ids, attention_mask, structure_features)
            predictions = outputs['predictions'].squeeze(-1)
            loss = loss_fn(predictions, targets)
            loss = loss / gradient_accumulation_steps
            
            loss.backward()
            
            if (batch_idx + 1) % gradient_accumulation_steps == 0:
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
                optimizer.step()
                optimizer.zero_grad()
                
                global_step += 1
        
        # Record metrics
        batch_loss = loss.item() * gradient_accumulation_steps
        batch_losses.append(batch_loss)
        total_loss += batch_loss
        num_batches += 1
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{batch_loss:.4f}',
            'avg_loss': f'{np.mean(batch_losses[-100:]):.4f}',
            'grad_norm': f'{grad_norm:.2f}' if 'grad_norm' in locals() else 'N/A'
        })
        
        # Log to monitor
        if monitor and global_step % 10 == 0:
            monitor.log_scalar('train/batch_loss', batch_loss, global_step)
            if 'grad_norm' in locals():
                monitor.log_scalar('train/grad_norm', grad_norm, global_step)
            
            # Log batch time
            batch_time = time.time() - batch_start
            monitor.log_scalar('train/batch_time', batch_time, global_step)
            
            # Log system stats periodically
            if global_step % 100 == 0:
                monitor.log_system_stats(global_step)
    
    return total_loss / num_batches, global_step


def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    loss_fn: Optional[nn.Module] = None
) -> Dict[str, float]:
    """
    Evaluate model with comprehensive metrics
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
            
            # Handle structure features
            structure_features = None
            if 'structure_features' in batch:
                structure_features = {
                    k: v.to(device) for k, v in batch['structure_features'].items()
                }
            
            # Forward pass
            outputs = model(input_ids, attention_mask, structure_features)
            predictions = outputs['predictions'].squeeze(-1)
            
            # Calculate loss
            if loss_fn is not None:
                loss = loss_fn(predictions, targets)
                total_loss += loss.item()
                num_batches += 1
            
            # Collect predictions
            all_predictions.append(predictions.cpu())
            all_targets.append(targets.cpu())
    
    # Concatenate all predictions
    all_predictions = torch.cat(all_predictions)
    all_targets = torch.cat(all_targets)
    
    # Calculate metrics
    metrics = RegressionMetrics.calculate_all_metrics(all_predictions, all_targets)
    
    if loss_fn is not None:
        metrics['loss'] = total_loss / num_batches
    
    return metrics


def main(config):
    """Main training function with comprehensive features"""
    
    # Set up experiment directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_name = f"{config.experiment.name}_{timestamp}"
    experiment_dir = Path(config.experiment.output_dir) / experiment_name
    experiment_dir.mkdir(parents=True, exist_ok=True)
    
    # Set up logging
    log_file = experiment_dir / "training.log"
    setup_logger(log_file=log_file, level="INFO")
    
    logger.info("="*60)
    logger.info("ENHANCED TRAINING SYSTEM")
    logger.info("="*60)
    logger.info(f"Experiment: {experiment_name}")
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
    
    if device.type == 'cuda':
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    # Initialize monitor
    monitor = TrainingMonitor(
        log_dir=experiment_dir,
        use_tensorboard=config.logging.use_tensorboard,
        use_wandb=config.logging.use_wandb
    )
    
    # Create data loaders
    logger.info("Loading data...")
    train_loader, test_loader, train_dataset, test_dataset = create_enhanced_dataloaders(
        train_path=config.data.train_path,
        test_path=config.data.test_path,
        tokenizer_name=config.model.encoder_name,
        batch_size=config.data.batch_size,
        max_length=config.data.max_length,
        num_workers=config.data.num_workers,
        normalize_targets=config.data.normalize_targets,
        use_structures=config.data.get('use_structures', False),
        structure_cache_dir=config.data.get('structure_cache_dir', 'cache/structures'),
        augment_sequences=config.data.get('augment_sequences', False)
    )
    
    # Log dataset statistics
    train_stats = train_dataset.get_statistics()
    test_stats = test_dataset.get_statistics()
    
    logger.info("Dataset Statistics:")
    logger.info(f"  Train: {train_stats['num_samples']} samples")
    logger.info(f"  Test: {test_stats['num_samples']} samples")
    logger.info(f"  Solubility range: [{train_stats['min_solubility']:.3f}, "
               f"{train_stats['max_solubility']:.3f}]")
    
    if 'cached_structures' in train_stats:
        logger.info(f"  Cached structures: {train_stats['cached_structures']}/{train_stats['num_samples']} "
                   f"({train_stats['cache_coverage']*100:.1f}%)")
    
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
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model parameters: {total_params:,} total, {trainable_params:,} trainable")
    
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
    elif config.training.scheduler.type == "plateau":
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode='max' if config.training.early_stopping.metric == 'r2' else 'min',
            factor=0.5,
            patience=5,
            min_lr=config.training.scheduler.min_lr
        )
    else:
        scheduler = None
    
    # Loss function
    loss_fn = nn.MSELoss()
    
    # Mixed precision
    scaler = GradScaler() if config.training.use_amp else None
    
    # Resume from checkpoint if specified
    start_epoch = 1
    if config.get('resume'):
        logger.info(f"Resuming from checkpoint: {config.resume}")
        checkpoint = torch.load(config.resume, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if scheduler and checkpoint.get('scheduler_state_dict'):
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        monitor.history = defaultdict(list, checkpoint.get('history', {}))
        monitor.best_metrics = checkpoint.get('best_metrics', {})
    
    # Training loop
    logger.info("Starting training...")
    best_metric = -float('inf') if config.training.early_stopping.mode == 'max' else float('inf')
    patience_counter = 0
    global_step = 0
    
    for epoch in range(start_epoch, config.training.num_epochs + 1):
        epoch_start = time.time()
        
        logger.info(f"\nEpoch {epoch}/{config.training.num_epochs}")
        
        # Train
        train_loss, global_step = train_epoch(
            model, train_loader, optimizer, loss_fn, device,
            scaler=scaler,
            gradient_accumulation_steps=config.training.gradient_accumulation_steps,
            gradient_clip=config.training.gradient_clip,
            monitor=monitor,
            global_step=global_step
        )
        
        # Evaluate
        test_metrics = evaluate(model, test_loader, device, loss_fn)
        
        # Update scheduler
        current_lr = optimizer.param_groups[0]['lr']
        if scheduler:
            if isinstance(scheduler, ReduceLROnPlateau):
                scheduler.step(test_metrics[config.training.early_stopping.metric])
            else:
                scheduler.step()
        
        # Log epoch summary
        epoch_time = time.time() - epoch_start
        monitor.log_epoch_summary(epoch, train_loss, test_metrics, current_lr, epoch_time)
        
        # Check for improvement
        monitor_metric = test_metrics[config.training.early_stopping.metric]
        
        if config.training.early_stopping.mode == 'max':
            is_best = monitor_metric > best_metric
        else:
            is_best = monitor_metric < best_metric
        
        if is_best:
            best_metric = monitor_metric
            patience_counter = 0
            logger.info(f"New best {config.training.early_stopping.metric}: {best_metric:.4f}")
        else:
            patience_counter += 1
        
        # Save checkpoint
        monitor.save_checkpoint(
            model, optimizer, scheduler, epoch, test_metrics, config, is_best
        )
        
        # Early stopping
        if patience_counter >= config.training.early_stopping.patience:
            logger.info(f"Early stopping triggered after {epoch} epochs")
            break
    
    # Final evaluation
    logger.info("\nFinal evaluation...")
    final_metrics = evaluate(model, test_loader, device, loss_fn)
    
    logger.info("\n" + "="*60)
    logger.info("TRAINING COMPLETE")
    logger.info("="*60)
    logger.info("Best Metrics:")
    for name, value in monitor.best_metrics.items():
        logger.info(f"  {name}: {value:.4f}")
    
    # Save final results
    results = {
        'experiment_name': experiment_name,
        'final_metrics': final_metrics,
        'best_metrics': monitor.best_metrics,
        'total_epochs': epoch,
        'config': OmegaConf.to_container(config)
    }
    
    results_path = experiment_dir / "results.json"
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    # Close monitor
    monitor.close()
    
    logger.info(f"\nResults saved to: {experiment_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Enhanced training for solubility regression")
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
    
    # Override resume if provided
    if args.resume:
        config.resume = args.resume
    
    # Run training
    main(config)