#!/usr/bin/env python3
"""
5-fold cross-validation training script for eSol dataset
使用原始的训练/测试集划分，在训练集上进行5折交叉验证
"""

import os
import sys
import json
import argparse
import random
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
from sklearn.model_selection import KFold
from tqdm import tqdm
import yaml
from omegaconf import OmegaConf

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from structdiff.data.esol_dataset_enhanced import ESolDatasetEnhanced
from structdiff.models.diffusion_regressor import DiffusionEnhancedRegressor
from structdiff.metrics.regression_metrics import RegressionMetrics
from structdiff.utils.ema import EMA

# Set up logging
import logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def set_seed(seed: int):
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class CrossValidationTrainer:
    """5-fold cross-validation trainer for solubility prediction"""
    
    def __init__(self, config_path: str):
        """
        Initialize trainer with config
        
        Args:
            config_path: Path to configuration file
        """
        self.config = OmegaConf.load(config_path)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Set random seed
        set_seed(self.config.training.get('seed', 42))
        
        # Create output directory
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.output_dir = Path(self.config.training.output_dir) / f"esol_5fold_{timestamp}"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save config
        with open(self.output_dir / 'config.yaml', 'w') as f:
            yaml.dump(OmegaConf.to_container(self.config), f)
        
        # Initialize metrics tracker
        self.fold_metrics = []
        
        logger.info(f"Initialized 5-fold CV trainer")
        logger.info(f"Output directory: {self.output_dir}")
        logger.info(f"Device: {self.device}")
    
    def load_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Load train and test data"""
        logger.info("Loading data...")
        
        train_df = pd.read_csv(self.config.data.train_path)
        test_df = pd.read_csv(self.config.data.test_path)
        
        logger.info(f"Train data: {len(train_df)} samples")
        logger.info(f"Test data: {len(test_df)} samples")
        
        return train_df, test_df
    
    def create_dataset(self, df: pd.DataFrame) -> ESolDatasetEnhanced:
        """Create dataset from dataframe"""
        # Save temporary CSV for dataset
        temp_path = self.output_dir / 'temp_data.csv'
        df.to_csv(temp_path, index=False)
        
        dataset = ESolDatasetEnhanced(
            data_path=str(temp_path),
            use_structures=self.config.data.use_structures,
            structure_cache_dir=self.config.data.structure_cache_dir,
            max_length=self.config.data.get('max_length', 512)
        )
        
        return dataset
    
    def create_model(self) -> nn.Module:
        """Create model instance"""
        model_config = {
            'encoder': {
                'name': self.config.model.encoder_name,
                'use_lora': self.config.model.use_lora,
                'lora_r': self.config.model.lora_r,
                'lora_alpha': self.config.model.lora_alpha,
                'lora_dropout': 0.1,
                'lora_target_modules': ['query', 'value']
            },
            'diffusion': {
                'timesteps': self.config.diffusion.timesteps,
                'feature_dim': self.config.diffusion.feature_dim,
                'hidden_dim': 512,
                'num_layers': 2
            },
            'regression': {
                'hidden_dims': [512, 256, 128],
                'dropout_rate': self.config.model.get('dropout_rate', 0.1),
                'use_uncertainty': False
            }
        }
        
        model = DiffusionEnhancedRegressor(model_config)
        
        return model.to(self.device)
    
    def train_epoch(
        self,
        model: nn.Module,
        dataloader: DataLoader,
        optimizer: torch.optim.Optimizer,
        loss_fn: nn.Module,
        scaler: Optional[GradScaler] = None,
        gradient_accumulation_steps: int = 1
    ) -> float:
        """Train for one epoch"""
        model.train()
        total_loss = 0
        num_batches = 0
        
        progress_bar = tqdm(dataloader, desc="Training", leave=False)
        
        for batch_idx, batch in enumerate(progress_bar):
            # Move batch to device
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            targets = batch['solubility'].to(self.device)
            
            # Handle structure features if available
            structure_features = None
            if 'structure_features' in batch and batch['structure_features'] is not None:
                structure_features = {
                    k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                    for k, v in batch['structure_features'].items()
                }
            
            # Forward pass with mixed precision
            with autocast(enabled=scaler is not None):
                predictions = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    structure_features=structure_features
                )
                loss = loss_fn(predictions, targets)
                loss = loss / gradient_accumulation_steps
            
            # Backward pass
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            
            # Optimizer step
            if (batch_idx + 1) % gradient_accumulation_steps == 0:
                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad()
            
            total_loss += loss.item() * gradient_accumulation_steps
            num_batches += 1
            
            # Update progress bar
            progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        return total_loss / num_batches
    
    def evaluate(
        self,
        model: nn.Module,
        dataloader: DataLoader
    ) -> Dict[str, float]:
        """Evaluate model"""
        model.eval()
        predictions = []
        targets = []
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Evaluating", leave=False):
                # Move batch to device
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                batch_targets = batch['solubility'].to(self.device)
                
                # Handle structure features
                structure_features = None
                if 'structure_features' in batch and batch['structure_features'] is not None:
                    structure_features = {
                        k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                        for k, v in batch['structure_features'].items()
                    }
                
                # Forward pass
                with autocast(enabled=True):
                    batch_predictions = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        structure_features=structure_features
                    )
                
                predictions.append(batch_predictions.cpu())
                targets.append(batch_targets.cpu())
        
        # Concatenate all predictions and targets
        predictions = torch.cat(predictions, dim=0).numpy()
        targets = torch.cat(targets, dim=0).numpy()
        
        # Calculate metrics
        metrics = RegressionMetrics()
        results = metrics.compute_all_metrics(targets, predictions)
        
        return results
    
    def train_fold(
        self,
        fold: int,
        train_dataset: ESolDatasetEnhanced,
        train_indices: np.ndarray,
        val_indices: np.ndarray
    ) -> Dict[str, float]:
        """Train a single fold"""
        logger.info(f"\n{'='*50}")
        logger.info(f"Training Fold {fold + 1}/5")
        logger.info(f"Train samples: {len(train_indices)}, Val samples: {len(val_indices)}")
        logger.info(f"{'='*50}")
        
        # Create fold output directory
        fold_dir = self.output_dir / f"fold_{fold + 1}"
        fold_dir.mkdir(exist_ok=True)
        
        # Create data subsets
        train_subset = Subset(train_dataset, train_indices)
        val_subset = Subset(train_dataset, val_indices)
        
        # Create dataloaders
        train_loader = DataLoader(
            train_subset,
            batch_size=self.config.training.batch_size,
            shuffle=True,
            num_workers=self.config.training.get('num_workers', 4),
            pin_memory=True
        )
        
        val_loader = DataLoader(
            val_subset,
            batch_size=self.config.training.batch_size * 2,
            shuffle=False,
            num_workers=self.config.training.get('num_workers', 4),
            pin_memory=True
        )
        
        # Create model
        model = self.create_model()
        
        # Setup optimizer
        optimizer = AdamW(
            model.parameters(),
            lr=self.config.training.learning_rate,
            weight_decay=self.config.training.get('weight_decay', 0.01)
        )
        
        # Setup scheduler
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.5,
            patience=5,
            verbose=True
        )
        
        # Setup loss function
        loss_fn = nn.MSELoss()
        
        # Setup mixed precision
        scaler = GradScaler() if self.config.training.get('use_amp', True) else None
        
        # Setup EMA
        ema = EMA(model, decay=0.999) if self.config.training.get('use_ema', True) else None
        
        # Training loop
        best_val_loss = float('inf')
        best_val_r2 = -float('inf')
        patience_counter = 0
        
        train_losses = []
        val_losses = []
        val_metrics_history = []
        
        for epoch in range(self.config.training.num_epochs):
            logger.info(f"\nEpoch {epoch + 1}/{self.config.training.num_epochs}")
            
            # Train
            train_loss = self.train_epoch(
                model,
                train_loader,
                optimizer,
                loss_fn,
                scaler,
                self.config.training.gradient_accumulation_steps
            )
            train_losses.append(train_loss)
            
            # Update EMA
            if ema is not None:
                ema.update()
            
            # Evaluate
            if ema is not None:
                ema.apply_shadow()
            
            val_metrics = self.evaluate(model, val_loader)
            val_loss = val_metrics['mse']
            val_r2 = val_metrics['r2']
            val_losses.append(val_loss)
            val_metrics_history.append(val_metrics)
            
            if ema is not None:
                ema.restore()
            
            # Update scheduler
            scheduler.step(val_loss)
            
            # Log metrics
            logger.info(f"Train Loss: {train_loss:.4f}")
            logger.info(f"Val Loss: {val_loss:.4f}")
            logger.info(f"Val R²: {val_r2:.4f}")
            logger.info(f"Val RMSE: {val_metrics['rmse']:.4f}")
            
            # Save best model
            if val_r2 > best_val_r2:
                best_val_r2 = val_r2
                best_val_loss = val_loss
                patience_counter = 0
                
                # Save model
                if ema is not None:
                    ema.apply_shadow()
                
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_metrics': val_metrics,
                    'config': OmegaConf.to_container(self.config)
                }, fold_dir / 'best_model.pth')
                
                if ema is not None:
                    ema.restore()
                
                logger.info(f"✅ New best model saved (R² = {val_r2:.4f})")
            else:
                patience_counter += 1
            
            # Early stopping
            if patience_counter >= self.config.training.early_stopping_patience:
                logger.info(f"Early stopping triggered after {epoch + 1} epochs")
                break
        
        # Load best model for final evaluation
        checkpoint = torch.load(fold_dir / 'best_model.pth')
        model.load_state_dict(checkpoint['model_state_dict'])
        final_metrics = self.evaluate(model, val_loader)
        
        # Save fold results
        fold_results = {
            'fold': fold + 1,
            'best_epoch': checkpoint['epoch'] + 1,
            'train_samples': len(train_indices),
            'val_samples': len(val_indices),
            'best_val_metrics': final_metrics,
            'train_losses': train_losses,
            'val_losses': val_losses
        }
        
        with open(fold_dir / 'results.json', 'w') as f:
            json.dump(fold_results, f, indent=2)
        
        logger.info(f"\nFold {fold + 1} completed!")
        logger.info(f"Best Val R²: {final_metrics['r2']:.4f}")
        logger.info(f"Best Val RMSE: {final_metrics['rmse']:.4f}")
        
        return final_metrics
    
    def run_cross_validation(self):
        """Run 5-fold cross-validation"""
        logger.info("\n" + "="*70)
        logger.info("Starting 5-Fold Cross-Validation Training")
        logger.info("="*70)
        
        # Load data
        train_df, test_df = self.load_data()
        
        # Create full training dataset
        train_dataset = self.create_dataset(train_df)
        
        # Initialize KFold
        kf = KFold(
            n_splits=self.config.training.num_folds,
            shuffle=True,
            random_state=self.config.training.get('seed', 42)
        )
        
        # Run cross-validation
        fold_metrics = []
        
        for fold, (train_idx, val_idx) in enumerate(kf.split(range(len(train_dataset)))):
            fold_results = self.train_fold(fold, train_dataset, train_idx, val_idx)
            fold_metrics.append(fold_results)
        
        # Calculate average metrics
        avg_metrics = {}
        for key in fold_metrics[0].keys():
            values = [m[key] for m in fold_metrics]
            avg_metrics[key] = {
                'mean': np.mean(values),
                'std': np.std(values),
                'values': values
            }
        
        # Save cross-validation results
        cv_results = {
            'num_folds': self.config.training.num_folds,
            'fold_metrics': fold_metrics,
            'average_metrics': avg_metrics,
            'config': OmegaConf.to_container(self.config)
        }
        
        with open(self.output_dir / 'cv_results.json', 'w') as f:
            json.dump(cv_results, f, indent=2)
        
        # Print summary
        logger.info("\n" + "="*70)
        logger.info("5-Fold Cross-Validation Results")
        logger.info("="*70)
        
        for fold, metrics in enumerate(fold_metrics):
            logger.info(f"\nFold {fold + 1}:")
            logger.info(f"  R²: {metrics['r2']:.4f}")
            logger.info(f"  RMSE: {metrics['rmse']:.4f}")
            logger.info(f"  MAE: {metrics['mae']:.4f}")
        
        logger.info(f"\nAverage Performance:")
        logger.info(f"  R²: {avg_metrics['r2']['mean']:.4f} ± {avg_metrics['r2']['std']:.4f}")
        logger.info(f"  RMSE: {avg_metrics['rmse']['mean']:.4f} ± {avg_metrics['rmse']['std']:.4f}")
        logger.info(f"  MAE: {avg_metrics['mae']['mean']:.4f} ± {avg_metrics['mae']['std']:.4f}")
        
        return cv_results
    
    def evaluate_ensemble_on_test(self, test_df: pd.DataFrame):
        """Evaluate ensemble model on test set"""
        logger.info("\n" + "="*70)
        logger.info("Evaluating Ensemble Model on Test Set")
        logger.info("="*70)
        
        # Create test dataset
        test_dataset = self.create_dataset(test_df)
        test_loader = DataLoader(
            test_dataset,
            batch_size=self.config.training.batch_size * 2,
            shuffle=False,
            num_workers=self.config.training.get('num_workers', 4),
            pin_memory=True
        )
        
        # Load all fold models
        fold_predictions = []
        
        for fold in range(self.config.training.num_folds):
            fold_dir = self.output_dir / f"fold_{fold + 1}"
            
            # Load model
            model = self.create_model()
            checkpoint = torch.load(fold_dir / 'best_model.pth')
            model.load_state_dict(checkpoint['model_state_dict'])
            model.eval()
            
            # Get predictions
            predictions = []
            
            with torch.no_grad():
                for batch in tqdm(test_loader, desc=f"Fold {fold + 1}", leave=False):
                    input_ids = batch['input_ids'].to(self.device)
                    attention_mask = batch['attention_mask'].to(self.device)
                    
                    structure_features = None
                    if 'structure_features' in batch and batch['structure_features'] is not None:
                        structure_features = {
                            k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                            for k, v in batch['structure_features'].items()
                        }
                    
                    with autocast(enabled=True):
                        batch_predictions = model(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            structure_features=structure_features
                        )
                    
                    predictions.append(batch_predictions.cpu())
            
            fold_predictions.append(torch.cat(predictions, dim=0).numpy())
        
        # Ensemble predictions (average)
        ensemble_predictions = np.mean(fold_predictions, axis=0)
        
        # Get true targets
        targets = test_dataset.get_all_targets()
        
        # Calculate metrics
        metrics = RegressionMetrics()
        test_metrics = metrics.compute_all_metrics(targets, ensemble_predictions)
        
        # Save test results
        test_results = {
            'test_samples': len(test_df),
            'ensemble_metrics': test_metrics,
            'individual_fold_predictions': [pred.tolist() for pred in fold_predictions],
            'ensemble_predictions': ensemble_predictions.tolist(),
            'true_values': targets.tolist()
        }
        
        with open(self.output_dir / 'test_results.json', 'w') as f:
            json.dump(test_results, f, indent=2)
        
        # Save predictions to CSV
        results_df = pd.DataFrame({
            'sequence': test_df['sequence'].values,
            'true_solubility': targets,
            'predicted_solubility': ensemble_predictions
        })
        results_df.to_csv(self.output_dir / 'test_predictions.csv', index=False)
        
        # Print results
        logger.info(f"\nTest Set Results (Ensemble of {self.config.training.num_folds} models):")
        logger.info(f"  R²: {test_metrics['r2']:.4f}")
        logger.info(f"  RMSE: {test_metrics['rmse']:.4f}")
        logger.info(f"  MAE: {test_metrics['mae']:.4f}")
        logger.info(f"  Pearson: {test_metrics['pearson']:.4f}")
        logger.info(f"  Spearman: {test_metrics['spearman']:.4f}")
        
        return test_results


def main():
    parser = argparse.ArgumentParser(description='5-fold cross-validation training for eSol dataset')
    parser.add_argument(
        '--config',
        type=str,
        default='configs/esol_5fold_config.yaml',
        help='Path to configuration file'
    )
    
    args = parser.parse_args()
    
    # Initialize trainer
    trainer = CrossValidationTrainer(args.config)
    
    # Run cross-validation
    cv_results = trainer.run_cross_validation()
    
    # Evaluate ensemble on test set
    _, test_df = trainer.load_data()
    test_results = trainer.evaluate_ensemble_on_test(test_df)
    
    # Create summary report
    summary = f"""
# 5-Fold Cross-Validation Training Summary

## Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Cross-Validation Results
- Average R²: {cv_results['average_metrics']['r2']['mean']:.4f} ± {cv_results['average_metrics']['r2']['std']:.4f}
- Average RMSE: {cv_results['average_metrics']['rmse']['mean']:.4f} ± {cv_results['average_metrics']['rmse']['std']:.4f}
- Average MAE: {cv_results['average_metrics']['mae']['mean']:.4f} ± {cv_results['average_metrics']['mae']['std']:.4f}

## Test Set Results (Ensemble)
- R²: {test_results['ensemble_metrics']['r2']:.4f}
- RMSE: {test_results['ensemble_metrics']['rmse']:.4f}
- MAE: {test_results['ensemble_metrics']['mae']:.4f}
- Pearson: {test_results['ensemble_metrics']['pearson']:.4f}
- Spearman: {test_results['ensemble_metrics']['spearman']:.4f}

## Output Directory
{trainer.output_dir}
"""
    
    with open(trainer.output_dir / 'summary.md', 'w') as f:
        f.write(summary)
    
    logger.info("\n" + summary)
    logger.info("Training completed successfully!")


if __name__ == '__main__':
    main()