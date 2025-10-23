#!/usr/bin/env python3
"""
Evaluation script for solubility prediction models
"""

import os
import sys
import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml
from omegaconf import OmegaConf

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from structdiff.data.esol_dataset import ESolDataset, ESolCollator
from structdiff.models.diffusion_regressor import DiffusionEnhancedRegressor, SimpleSolubilityPredictor
from structdiff.metrics.regression_metrics import (
    RegressionMetrics,
    UncertaintyMetrics,
    plot_regression_results,
    plot_uncertainty_calibration
)
from structdiff.utils.logger import setup_logger, get_logger

logger = get_logger(__name__)


def load_model(checkpoint_path: str, config_path: Optional[str] = None, device: str = 'cpu'):
    """
    Load model from checkpoint
    
    Args:
        checkpoint_path: Path to model checkpoint
        config_path: Optional path to config file
        device: Device to load model on
        
    Returns:
        Loaded model and config
    """
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Load config
    if config_path:
        config = OmegaConf.load(config_path)
    elif 'config' in checkpoint:
        config = OmegaConf.create(checkpoint['config'])
    else:
        raise ValueError("No config found in checkpoint and no config path provided")
    
    # Create model
    if config.model.use_diffusion:
        model = DiffusionEnhancedRegressor(config.model)
    else:
        model = SimpleSolubilityPredictor(
            encoder_name=config.model.encoder_name,
            hidden_dims=config.model.regression_hidden_dims,
            dropout=config.model.dropout,
            freeze_encoder=config.model.freeze_encoder
        )
    
    # Load state dict
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    logger.info(f"Loaded model from {checkpoint_path}")
    
    return model, config


def predict_batch(model: torch.nn.Module, batch: Dict, device: torch.device) -> Dict[str, torch.Tensor]:
    """
    Make predictions for a batch
    
    Args:
        model: Model to use for prediction
        batch: Batch of data
        device: Device to run on
        
    Returns:
        Predictions dictionary
    """
    input_ids = batch['input_ids'].to(device)
    attention_mask = batch['attention_mask'].to(device)
    
    with torch.no_grad():
        outputs = model(input_ids, attention_mask, return_features=True)
    
    return outputs


def evaluate_model(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    save_predictions: bool = False
) -> Dict:
    """
    Comprehensive model evaluation
    
    Args:
        model: Model to evaluate
        dataloader: Data loader
        device: Device to run on
        save_predictions: Whether to save individual predictions
        
    Returns:
        Evaluation results dictionary
    """
    model.eval()
    
    all_predictions = []
    all_targets = []
    all_genes = []
    all_sequences = []
    all_uncertainties = []
    all_features = []
    
    # Check if model predicts uncertainty
    predict_uncertainty = hasattr(model, 'predict_uncertainty') and model.predict_uncertainty
    
    logger.info("Running predictions...")
    for batch in tqdm(dataloader, desc="Evaluating"):
        outputs = predict_batch(model, batch, device)
        
        # Collect predictions
        predictions = outputs['predictions'].squeeze(-1).cpu().numpy()
        targets = batch['solubility'].numpy()
        genes = batch['genes']
        sequences = batch['sequences']
        
        all_predictions.extend(predictions)
        all_targets.extend(targets)
        all_genes.extend(genes)
        all_sequences.extend(sequences)
        
        # Collect uncertainty if available
        if predict_uncertainty and 'std' in outputs:
            uncertainties = outputs['std'].squeeze(-1).cpu().numpy()
            all_uncertainties.extend(uncertainties)
        
        # Collect features if available
        if 'features' in outputs:
            features = outputs['features'].cpu().numpy()
            all_features.append(features)
    
    # Convert to numpy arrays
    all_predictions = np.array(all_predictions)
    all_targets = np.array(all_targets)
    
    # Calculate regression metrics
    logger.info("Calculating metrics...")
    metrics = RegressionMetrics.calculate_all_metrics(
        torch.tensor(all_predictions),
        torch.tensor(all_targets)
    )
    
    # Calculate uncertainty metrics if available
    if all_uncertainties:
        all_uncertainties = np.array(all_uncertainties)
        uncertainty_metrics = {
            'calibration_error': UncertaintyMetrics.calibration_error(
                torch.tensor(all_predictions),
                torch.tensor(all_uncertainties),
                torch.tensor(all_targets)
            ),
            'interval_coverage_95': UncertaintyMetrics.interval_coverage(
                torch.tensor(all_predictions),
                torch.tensor(all_uncertainties),
                torch.tensor(all_targets),
                confidence_level=0.95
            ),
            'interval_coverage_90': UncertaintyMetrics.interval_coverage(
                torch.tensor(all_predictions),
                torch.tensor(all_uncertainties),
                torch.tensor(all_targets),
                confidence_level=0.90
            ),
            'avg_uncertainty': UncertaintyMetrics.sharpness(torch.tensor(all_uncertainties))
        }
        metrics.update(uncertainty_metrics)
    
    # Create results dictionary
    results = {
        'metrics': metrics,
        'num_samples': len(all_predictions)
    }
    
    # Save individual predictions if requested
    if save_predictions:
        predictions_df = pd.DataFrame({
            'gene': all_genes,
            'sequence': all_sequences,
            'true_solubility': all_targets,
            'predicted_solubility': all_predictions,
            'error': all_predictions - all_targets,
            'abs_error': np.abs(all_predictions - all_targets)
        })
        
        if all_uncertainties:
            predictions_df['uncertainty'] = all_uncertainties
        
        results['predictions'] = predictions_df
    
    # Save features if available
    if all_features:
        all_features = np.concatenate(all_features, axis=0)
        results['features'] = all_features
    
    return results


def analyze_errors(predictions_df: pd.DataFrame) -> Dict:
    """
    Analyze prediction errors
    
    Args:
        predictions_df: DataFrame with predictions
        
    Returns:
        Error analysis results
    """
    analysis = {}
    
    # Overall statistics
    analysis['mean_error'] = predictions_df['error'].mean()
    analysis['std_error'] = predictions_df['error'].std()
    analysis['mean_abs_error'] = predictions_df['abs_error'].mean()
    
    # Worst predictions
    worst_idx = predictions_df['abs_error'].nlargest(10).index
    analysis['worst_predictions'] = predictions_df.loc[worst_idx, ['gene', 'true_solubility', 'predicted_solubility', 'abs_error']].to_dict('records')
    
    # Best predictions
    best_idx = predictions_df['abs_error'].nsmallest(10).index
    analysis['best_predictions'] = predictions_df.loc[best_idx, ['gene', 'true_solubility', 'predicted_solubility', 'abs_error']].to_dict('records')
    
    # Error by solubility range
    bins = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
    predictions_df['solubility_bin'] = pd.cut(predictions_df['true_solubility'], bins=bins)
    
    error_by_range = predictions_df.groupby('solubility_bin')['abs_error'].agg(['mean', 'std', 'count'])
    analysis['error_by_range'] = error_by_range.to_dict()
    
    # Error by sequence length
    predictions_df['seq_length'] = predictions_df['sequence'].str.len()
    
    # Quartiles of sequence length
    length_quartiles = predictions_df['seq_length'].quantile([0.25, 0.5, 0.75])
    bins = [0] + length_quartiles.tolist() + [float('inf')]
    predictions_df['length_bin'] = pd.cut(predictions_df['seq_length'], bins=bins, labels=['Q1', 'Q2', 'Q3', 'Q4'])
    
    error_by_length = predictions_df.groupby('length_bin')['abs_error'].agg(['mean', 'std', 'count'])
    analysis['error_by_length'] = error_by_length.to_dict()
    
    return analysis


def main(args):
    """Main evaluation function"""
    # Set up logging
    setup_logger()
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Load model
    model, config = load_model(args.checkpoint, args.config, device)
    
    # Create dataset and dataloader
    logger.info(f"Loading test data from {args.test_data}")
    
    test_dataset = ESolDataset(
        data_path=args.test_data,
        tokenizer_name=config.model.encoder_name,
        max_length=config.data.max_length,
        is_training=False,
        normalize_targets=False  # Don't normalize for evaluation
    )
    
    collator = ESolCollator()
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        collate_fn=collator
    )
    
    # Log dataset statistics
    dataset_stats = test_dataset.get_statistics()
    logger.info(f"Test dataset statistics: {dataset_stats}")
    
    # Evaluate model
    results = evaluate_model(
        model,
        test_loader,
        device,
        save_predictions=True
    )
    
    # Print metrics (prioritize R² and RMSE)
    logger.info("\n" + "="*50)
    logger.info("EVALUATION RESULTS")
    logger.info("="*50)
    
    # Display primary metrics first
    primary_metrics = ['r2', 'rmse', 'mae']
    secondary_metrics = ['pearson', 'spearman', 'mse', 'mape']
    
    logger.info("\nPrimary Metrics:")
    for metric_name in primary_metrics:
        if metric_name in results['metrics']:
            value = results['metrics'][metric_name]
            logger.info(f"  {metric_name.upper():10s}: {value:.4f}")
    
    logger.info("\nSecondary Metrics:")
    for metric_name in secondary_metrics:
        if metric_name in results['metrics']:
            value = results['metrics'][metric_name]
            logger.info(f"  {metric_name:10s}: {value:.4f}")
    
    # Analyze errors if predictions were saved
    if 'predictions' in results:
        predictions_df = results['predictions']
        
        # Error analysis
        logger.info("\n" + "="*50)
        logger.info("ERROR ANALYSIS")
        logger.info("="*50)
        
        error_analysis = analyze_errors(predictions_df)
        
        logger.info(f"Mean Error: {error_analysis['mean_error']:.4f}")
        logger.info(f"Std Error: {error_analysis['std_error']:.4f}")
        logger.info(f"Mean Absolute Error: {error_analysis['mean_abs_error']:.4f}")
        
        logger.info("\nWorst Predictions:")
        for pred in error_analysis['worst_predictions'][:5]:
            logger.info(f"  {pred['gene']}: True={pred['true_solubility']:.3f}, Pred={pred['predicted_solubility']:.3f}, Error={pred['abs_error']:.3f}")
        
        # Save predictions to CSV
        if args.output_dir:
            output_dir = Path(args.output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # Save predictions
            predictions_path = output_dir / "predictions.csv"
            predictions_df.to_csv(predictions_path, index=False)
            logger.info(f"Saved predictions to {predictions_path}")
            
            # Save metrics
            metrics_path = output_dir / "metrics.json"
            with open(metrics_path, 'w') as f:
                json.dump(results['metrics'], f, indent=2)
            logger.info(f"Saved metrics to {metrics_path}")
            
            # Save error analysis
            analysis_path = output_dir / "error_analysis.json"
            
            # Convert numpy types to Python types for JSON serialization
            def convert_types(obj):
                if isinstance(obj, np.ndarray):
                    return obj.tolist()
                elif isinstance(obj, (np.int64, np.int32)):
                    return int(obj)
                elif isinstance(obj, (np.float64, np.float32)):
                    return float(obj)
                elif isinstance(obj, dict):
                    return {k: convert_types(v) for k, v in obj.items()}
                elif isinstance(obj, list):
                    return [convert_types(item) for item in obj]
                return obj
            
            error_analysis_json = convert_types(error_analysis)
            
            with open(analysis_path, 'w') as f:
                json.dump(error_analysis_json, f, indent=2)
            logger.info(f"Saved error analysis to {analysis_path}")
            
            # Generate plots
            if args.plot:
                plot_path = output_dir / "regression_plot.png"
                plot_regression_results(
                    predictions_df['predicted_solubility'].values,
                    predictions_df['true_solubility'].values,
                    save_path=str(plot_path),
                    title="Solubility Prediction Results"
                )
                logger.info(f"Saved regression plot to {plot_path}")
                
                # Plot uncertainty if available
                if 'uncertainty' in predictions_df.columns:
                    uncertainty_plot_path = output_dir / "uncertainty_plot.png"
                    plot_uncertainty_calibration(
                        predictions_df['predicted_solubility'].values,
                        predictions_df['uncertainty'].values,
                        predictions_df['true_solubility'].values,
                        save_path=str(uncertainty_plot_path)
                    )
                    logger.info(f"Saved uncertainty plot to {uncertainty_plot_path}")
    
    logger.info("\nEvaluation completed!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate solubility prediction model")
    
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint"
    )
    
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to config file (if not in checkpoint)"
    )
    
    parser.add_argument(
        "--test-data",
        type=str,
        default="data/eSol_test.csv",
        help="Path to test data CSV"
    )
    
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for evaluation"
    )
    
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/evaluation",
        help="Directory to save results"
    )
    
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Generate plots"
    )
    
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Use CPU instead of GPU"
    )
    
    args = parser.parse_args()
    
    main(args)