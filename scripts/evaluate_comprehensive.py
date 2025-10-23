#!/usr/bin/env python3
"""
Comprehensive evaluation script with detailed analysis and visualization
"""

import os
import sys
import argparse
import json
import pickle
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from omegaconf import OmegaConf

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from structdiff.data.esol_dataset_enhanced import ESolDatasetEnhanced, ESolCollatorEnhanced
from structdiff.models.diffusion_regressor import DiffusionEnhancedRegressor, SimpleSolubilityPredictor
from structdiff.metrics.regression_metrics import (
    RegressionMetrics,
    UncertaintyMetrics,
    plot_regression_results,
    plot_uncertainty_calibration
)
from structdiff.utils.logger import setup_logger, get_logger

logger = get_logger(__name__)

# Set style for better plots
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


class ComprehensiveEvaluator:
    """
    Comprehensive model evaluation with advanced analysis
    """
    
    def __init__(
        self,
        model: torch.nn.Module,
        device: torch.device,
        output_dir: Path
    ):
        """
        Initialize evaluator
        
        Args:
            model: Model to evaluate
            device: Device to use
            output_dir: Directory for outputs
        """
        self.model = model
        self.device = device
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Results storage
        self.predictions = []
        self.targets = []
        self.metadata = []
        self.features = {}
    
    def evaluate_dataset(
        self,
        dataloader: DataLoader,
        dataset_name: str = "test"
    ) -> Dict:
        """
        Evaluate on a dataset
        
        Args:
            dataloader: Data loader
            dataset_name: Name of the dataset
            
        Returns:
            Evaluation results dictionary
        """
        logger.info(f"Evaluating on {dataset_name} dataset...")
        
        self.model.eval()
        
        all_predictions = []
        all_targets = []
        all_genes = []
        all_sequences = []
        all_uncertainties = []
        all_features = defaultdict(list)
        
        # Check if model predicts uncertainty
        predict_uncertainty = hasattr(self.model, 'predict_uncertainty') and self.model.predict_uncertainty
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc=f"Evaluating {dataset_name}"):
                # Move to device
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                targets = batch['solubility']
                
                # Handle structure features
                structure_features = None
                if 'structure_features' in batch:
                    structure_features = {
                        k: v.to(self.device) for k, v in batch['structure_features'].items()
                    }
                
                # Forward pass
                outputs = self.model(
                    input_ids,
                    attention_mask,
                    structure_features
                )
                
                # Extract predictions
                predictions = outputs['predictions'].squeeze(-1).cpu()
                
                # Collect data
                all_predictions.extend(predictions.numpy())
                all_targets.extend(targets.numpy())
                all_genes.extend(batch['genes'])
                all_sequences.extend(batch['sequences'])
                
                # Collect uncertainty if available
                if predict_uncertainty and 'std' in outputs:
                    uncertainties = outputs['std'].squeeze(-1).cpu()
                    all_uncertainties.extend(uncertainties.numpy())
                
                # Collect intermediate features if available
                if 'features' in outputs:
                    for key, value in outputs['features'].items():
                        all_features[key].append(value.cpu().numpy())
        
        # Convert to arrays
        all_predictions = np.array(all_predictions)
        all_targets = np.array(all_targets)
        
        # Store for later analysis
        self.predictions = all_predictions
        self.targets = all_targets
        self.metadata = {
            'genes': all_genes,
            'sequences': all_sequences,
            'dataset': dataset_name
        }
        
        if all_uncertainties:
            self.metadata['uncertainties'] = np.array(all_uncertainties)
        
        if all_features:
            self.features = {k: np.concatenate(v) for k, v in all_features.items()}
        
        # Calculate comprehensive metrics
        results = self._calculate_metrics(all_predictions, all_targets)
        results['num_samples'] = len(all_predictions)
        results['dataset'] = dataset_name
        
        # Add uncertainty metrics if available
        if all_uncertainties:
            uncertainty_results = self._calculate_uncertainty_metrics(
                all_predictions,
                np.array(all_uncertainties),
                all_targets
            )
            results['uncertainty'] = uncertainty_results
        
        return results
    
    def _calculate_metrics(
        self,
        predictions: np.ndarray,
        targets: np.ndarray
    ) -> Dict:
        """Calculate comprehensive regression metrics"""
        
        # Convert to tensors for metric calculation
        pred_tensor = torch.tensor(predictions)
        target_tensor = torch.tensor(targets)
        
        # Basic metrics
        metrics = RegressionMetrics.calculate_all_metrics(pred_tensor, target_tensor)
        
        # Additional statistical metrics
        errors = predictions - targets
        abs_errors = np.abs(errors)
        
        # Error statistics
        metrics['error_mean'] = np.mean(errors)
        metrics['error_std'] = np.std(errors)
        metrics['error_median'] = np.median(errors)
        metrics['error_q25'] = np.percentile(errors, 25)
        metrics['error_q75'] = np.percentile(errors, 75)
        
        # Absolute error statistics
        metrics['abs_error_mean'] = np.mean(abs_errors)
        metrics['abs_error_std'] = np.std(abs_errors)
        metrics['abs_error_median'] = np.median(abs_errors)
        metrics['abs_error_q95'] = np.percentile(abs_errors, 95)
        
        # Percentage errors (avoid division by zero)
        mask = targets != 0
        if np.any(mask):
            percentage_errors = np.abs((predictions[mask] - targets[mask]) / targets[mask]) * 100
            metrics['mape_filtered'] = np.mean(percentage_errors)
            metrics['median_ape'] = np.median(percentage_errors)
        
        # Statistical tests
        if len(predictions) > 1:
            # Normality test for residuals
            _, p_value = stats.normaltest(errors)
            metrics['residuals_normal_p'] = p_value
            
            # Homoscedasticity test (Breusch-Pagan)
            try:
                from statsmodels.stats.diagnostic import het_breuschpagan
                _, p_value, _, _ = het_breuschpagan(errors, predictions.reshape(-1, 1))
                metrics['homoscedasticity_p'] = p_value
            except:
                pass
        
        return metrics
    
    def _calculate_uncertainty_metrics(
        self,
        predictions: np.ndarray,
        uncertainties: np.ndarray,
        targets: np.ndarray
    ) -> Dict:
        """Calculate uncertainty-specific metrics"""
        
        metrics = {}
        
        # Convert to tensors
        pred_tensor = torch.tensor(predictions)
        unc_tensor = torch.tensor(uncertainties)
        target_tensor = torch.tensor(targets)
        
        # Calibration error
        metrics['calibration_error'] = UncertaintyMetrics.calibration_error(
            pred_tensor, unc_tensor, target_tensor
        )
        
        # Interval coverage at different confidence levels
        for conf in [0.68, 0.90, 0.95]:
            coverage = UncertaintyMetrics.interval_coverage(
                pred_tensor, unc_tensor, target_tensor, conf
            )
            metrics[f'coverage_{int(conf*100)}'] = coverage
        
        # Sharpness (average uncertainty)
        metrics['avg_uncertainty'] = UncertaintyMetrics.sharpness(unc_tensor)
        
        # Correlation between uncertainty and error
        errors = np.abs(predictions - targets)
        metrics['uncertainty_error_corr'] = np.corrcoef(uncertainties, errors)[0, 1]
        
        return metrics
    
    def analyze_by_groups(self, dataframe: pd.DataFrame) -> Dict:
        """
        Analyze performance by different groups
        
        Args:
            dataframe: DataFrame with predictions and metadata
            
        Returns:
            Group analysis results
        """
        analysis = {}
        
        # Analyze by sequence length
        dataframe['seq_length'] = dataframe['sequence'].str.len()
        length_bins = pd.qcut(dataframe['seq_length'], q=4, labels=['Q1', 'Q2', 'Q3', 'Q4'])
        dataframe['length_bin'] = length_bins
        
        length_analysis = dataframe.groupby('length_bin').agg({
            'abs_error': ['mean', 'std', 'median'],
            'seq_length': ['min', 'max', 'mean']
        }).round(4)
        
        analysis['by_length'] = length_analysis.to_dict()
        
        # Analyze by solubility range
        sol_bins = pd.qcut(dataframe['true_solubility'], q=4, labels=['Low', 'Med-Low', 'Med-High', 'High'])
        dataframe['solubility_bin'] = sol_bins
        
        sol_analysis = dataframe.groupby('solubility_bin').agg({
            'abs_error': ['mean', 'std', 'median'],
            'true_solubility': ['min', 'max', 'mean']
        }).round(4)
        
        analysis['by_solubility'] = sol_analysis.to_dict()
        
        # Identify outliers (top 5% errors)
        threshold = dataframe['abs_error'].quantile(0.95)
        outliers = dataframe[dataframe['abs_error'] > threshold]
        
        analysis['outliers'] = {
            'count': len(outliers),
            'threshold': threshold,
            'mean_length': outliers['seq_length'].mean(),
            'samples': outliers[['gene', 'true_solubility', 'predicted_solubility', 'abs_error']].head(10).to_dict('records')
        }
        
        return analysis
    
    def generate_plots(self):
        """Generate comprehensive visualization plots"""
        
        # Create figure directory
        plot_dir = self.output_dir / "plots"
        plot_dir.mkdir(exist_ok=True)
        
        # 1. Main regression plot
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # Scatter plot
        ax = axes[0, 0]
        ax.scatter(self.targets, self.predictions, alpha=0.5, s=10)
        ax.plot([self.targets.min(), self.targets.max()],
                [self.targets.min(), self.targets.max()],
                'r--', lw=2)
        ax.set_xlabel('True Solubility')
        ax.set_ylabel('Predicted Solubility')
        ax.set_title(f'Predictions vs True (R²={r2_score(self.targets, self.predictions):.3f})')
        
        # Residual plot
        ax = axes[0, 1]
        residuals = self.predictions - self.targets
        ax.scatter(self.predictions, residuals, alpha=0.5, s=10)
        ax.axhline(y=0, color='r', linestyle='--')
        ax.set_xlabel('Predicted Solubility')
        ax.set_ylabel('Residuals')
        ax.set_title('Residual Plot')
        
        # Histogram of errors
        ax = axes[1, 0]
        ax.hist(residuals, bins=50, edgecolor='black', alpha=0.7)
        ax.set_xlabel('Prediction Error')
        ax.set_ylabel('Frequency')
        ax.set_title('Error Distribution')
        ax.axvline(x=0, color='r', linestyle='--')
        
        # Q-Q plot
        ax = axes[1, 1]
        stats.probplot(residuals, dist="norm", plot=ax)
        ax.set_title('Q-Q Plot')
        
        plt.tight_layout()
        plt.savefig(plot_dir / 'regression_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Error analysis by groups
        if 'sequences' in self.metadata:
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            
            # Error by sequence length
            seq_lengths = [len(seq) for seq in self.metadata['sequences']]
            abs_errors = np.abs(self.predictions - self.targets)
            
            ax = axes[0]
            ax.scatter(seq_lengths, abs_errors, alpha=0.3, s=10)
            ax.set_xlabel('Sequence Length')
            ax.set_ylabel('Absolute Error')
            ax.set_title('Error vs Sequence Length')
            
            # Add trend line
            z = np.polyfit(seq_lengths, abs_errors, 1)
            p = np.poly1d(z)
            ax.plot(sorted(seq_lengths), p(sorted(seq_lengths)), "r--", alpha=0.8)
            
            # Error by target value
            ax = axes[1]
            ax.scatter(self.targets, abs_errors, alpha=0.3, s=10)
            ax.set_xlabel('True Solubility')
            ax.set_ylabel('Absolute Error')
            ax.set_title('Error vs True Value')
            
            plt.tight_layout()
            plt.savefig(plot_dir / 'error_analysis.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        # 3. Uncertainty plots if available
        if 'uncertainties' in self.metadata:
            fig, axes = plt.subplots(2, 2, figsize=(12, 10))
            
            uncertainties = self.metadata['uncertainties']
            abs_errors = np.abs(self.predictions - self.targets)
            
            # Uncertainty vs error
            ax = axes[0, 0]
            ax.scatter(uncertainties, abs_errors, alpha=0.3, s=10)
            ax.set_xlabel('Predicted Uncertainty (std)')
            ax.set_ylabel('Absolute Error')
            ax.set_title('Uncertainty Calibration')
            
            # Add ideal calibration line
            max_unc = uncertainties.max()
            ax.plot([0, max_unc], [0, max_unc], 'r--', label='Perfect calibration')
            ax.legend()
            
            # Confidence intervals
            ax = axes[0, 1]
            sorted_idx = np.argsort(self.targets)
            sorted_targets = self.targets[sorted_idx]
            sorted_preds = self.predictions[sorted_idx]
            sorted_unc = uncertainties[sorted_idx]
            
            ax.plot(sorted_targets, sorted_preds, 'b-', alpha=0.5, label='Predictions')
            ax.fill_between(sorted_targets,
                           sorted_preds - 2*sorted_unc,
                           sorted_preds + 2*sorted_unc,
                           alpha=0.2, label='95% CI')
            ax.plot(sorted_targets, sorted_targets, 'r--', alpha=0.5, label='Perfect')
            ax.set_xlabel('True Solubility')
            ax.set_ylabel('Predicted Solubility')
            ax.set_title('Predictions with Confidence Intervals')
            ax.legend()
            
            # Uncertainty distribution
            ax = axes[1, 0]
            ax.hist(uncertainties, bins=50, edgecolor='black', alpha=0.7)
            ax.set_xlabel('Uncertainty (std)')
            ax.set_ylabel('Frequency')
            ax.set_title('Uncertainty Distribution')
            
            # Coverage plot
            ax = axes[1, 1]
            confidence_levels = np.linspace(0.1, 0.99, 20)
            actual_coverage = []
            
            for conf in confidence_levels:
                z_score = stats.norm.ppf((1 + conf) / 2)
                lower = self.predictions - z_score * uncertainties
                upper = self.predictions + z_score * uncertainties
                coverage = np.mean((self.targets >= lower) & (self.targets <= upper))
                actual_coverage.append(coverage)
            
            ax.plot(confidence_levels, actual_coverage, 'b-', label='Actual')
            ax.plot(confidence_levels, confidence_levels, 'r--', label='Expected')
            ax.set_xlabel('Confidence Level')
            ax.set_ylabel('Coverage')
            ax.set_title('Prediction Interval Coverage')
            ax.legend()
            
            plt.tight_layout()
            plt.savefig(plot_dir / 'uncertainty_analysis.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        logger.info(f"Plots saved to {plot_dir}")
    
    def generate_report(self, results: Dict):
        """Generate comprehensive evaluation report"""
        
        # Create report
        report = []
        report.append("="*80)
        report.append("COMPREHENSIVE EVALUATION REPORT")
        report.append("="*80)
        report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"Dataset: {results['dataset']}")
        report.append(f"Number of samples: {results['num_samples']}")
        report.append("")
        
        # Primary metrics
        report.append("PRIMARY METRICS")
        report.append("-"*40)
        report.append(f"R² Score:            {results['r2']:.4f}")
        report.append(f"RMSE:                {results['rmse']:.4f}")
        report.append(f"MAE:                 {results['mae']:.4f}")
        report.append("")
        
        # Secondary metrics
        report.append("SECONDARY METRICS")
        report.append("-"*40)
        report.append(f"Pearson Correlation: {results['pearson']:.4f}")
        report.append(f"Spearman Correlation:{results['spearman']:.4f}")
        report.append(f"MSE:                 {results['mse']:.4f}")
        report.append(f"MAPE:                {results.get('mape', 0):.2f}%")
        report.append("")
        
        # Error statistics
        report.append("ERROR STATISTICS")
        report.append("-"*40)
        report.append(f"Mean Error:          {results['error_mean']:.4f}")
        report.append(f"Std Error:           {results['error_std']:.4f}")
        report.append(f"Median Error:        {results['error_median']:.4f}")
        report.append(f"IQR:                 [{results['error_q25']:.4f}, {results['error_q75']:.4f}]")
        report.append("")
        
        # Statistical tests
        if 'residuals_normal_p' in results:
            report.append("STATISTICAL TESTS")
            report.append("-"*40)
            report.append(f"Residuals Normality (p-value): {results['residuals_normal_p']:.4f}")
            if 'homoscedasticity_p' in results:
                report.append(f"Homoscedasticity (p-value):    {results['homoscedasticity_p']:.4f}")
            report.append("")
        
        # Uncertainty metrics if available
        if 'uncertainty' in results:
            unc = results['uncertainty']
            report.append("UNCERTAINTY METRICS")
            report.append("-"*40)
            report.append(f"Calibration Error:   {unc['calibration_error']:.4f}")
            report.append(f"Coverage (68%):      {unc.get('coverage_68', 0):.3f}")
            report.append(f"Coverage (90%):      {unc.get('coverage_90', 0):.3f}")
            report.append(f"Coverage (95%):      {unc.get('coverage_95', 0):.3f}")
            report.append(f"Avg Uncertainty:     {unc['avg_uncertainty']:.4f}")
            report.append(f"Unc-Error Corr:      {unc.get('uncertainty_error_corr', 0):.3f}")
            report.append("")
        
        # Save report
        report_text = "\n".join(report)
        report_path = self.output_dir / "evaluation_report.txt"
        with open(report_path, 'w') as f:
            f.write(report_text)
        
        # Also print to console
        print(report_text)
        
        # Save detailed results as JSON
        results_path = self.output_dir / "evaluation_results.json"
        with open(results_path, 'w') as f:
            # Convert numpy types for JSON serialization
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
            
            json.dump(convert_types(results), f, indent=2)
        
        logger.info(f"Report saved to {self.output_dir}")
    
    def save_predictions(self):
        """Save detailed predictions to CSV"""
        
        # Create DataFrame
        df = pd.DataFrame({
            'gene': self.metadata['genes'],
            'sequence': self.metadata['sequences'],
            'true_solubility': self.targets,
            'predicted_solubility': self.predictions,
            'error': self.predictions - self.targets,
            'abs_error': np.abs(self.predictions - self.targets)
        })
        
        # Add uncertainty if available
        if 'uncertainties' in self.metadata:
            df['uncertainty'] = self.metadata['uncertainties']
            df['lower_bound'] = self.predictions - 2 * self.metadata['uncertainties']
            df['upper_bound'] = self.predictions + 2 * self.metadata['uncertainties']
        
        # Add sequence length
        df['seq_length'] = df['sequence'].str.len()
        
        # Sort by absolute error (worst predictions first)
        df = df.sort_values('abs_error', ascending=False)
        
        # Save to CSV
        csv_path = self.output_dir / "predictions_detailed.csv"
        df.to_csv(csv_path, index=False)
        
        # Also save summary statistics
        summary = df.describe()
        summary_path = self.output_dir / "predictions_summary.csv"
        summary.to_csv(summary_path)
        
        logger.info(f"Predictions saved to {csv_path}")
        
        return df


def load_model(checkpoint_path: str, config_path: Optional[str], device: torch.device):
    """Load model from checkpoint"""
    
    # Load checkpoint (weights_only=False for compatibility)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    # Load config
    if config_path:
        config = OmegaConf.load(config_path)
    elif 'config' in checkpoint:
        config = OmegaConf.create(checkpoint['config'])
    else:
        raise ValueError("No config found")
    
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
    
    # Load weights
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    logger.info(f"Loaded model from {checkpoint_path}")
    
    return model, config


def main():
    """Main evaluation function"""
    parser = argparse.ArgumentParser(description="Comprehensive model evaluation")
    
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
        help="Path to config file"
    )
    
    parser.add_argument(
        "--test-data",
        type=str,
        default="data/eSol_test.csv",
        help="Path to test data"
    )
    
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size"
    )
    
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/evaluation",
        help="Output directory"
    )
    
    parser.add_argument(
        "--use-structures",
        action="store_true",
        help="Use cached structures"
    )
    
    parser.add_argument(
        "--structure-cache-dir",
        type=str,
        default="cache/structures",
        help="Structure cache directory"
    )
    
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
        help="Device to use"
    )
    
    args = parser.parse_args()
    
    # Setup
    setup_logger(level="INFO")
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    # Create output directory
    output_dir = Path(args.output_dir) / f"eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load model
    model, config = load_model(args.checkpoint, args.config, device)
    
    # Create dataset
    logger.info(f"Loading test data from {args.test_data}")
    test_dataset = ESolDatasetEnhanced(
        data_path=args.test_data,
        tokenizer_name=config.model.encoder_name,
        max_length=config.data.max_length,
        is_training=False,
        normalize_targets=False,
        use_structures=args.use_structures,
        structure_cache_dir=args.structure_cache_dir
    )
    
    # Create data loader
    collator = ESolCollatorEnhanced(pad_structure_features=args.use_structures)
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        collate_fn=collator
    )
    
    # Create evaluator
    evaluator = ComprehensiveEvaluator(model, device, output_dir)
    
    # Run evaluation
    results = evaluator.evaluate_dataset(test_loader, "test")
    
    # Save predictions
    df = evaluator.save_predictions()
    
    # Analyze by groups
    group_analysis = evaluator.analyze_by_groups(df)
    results['group_analysis'] = group_analysis
    
    # Generate plots
    evaluator.generate_plots()
    
    # Generate report
    evaluator.generate_report(results)
    
    logger.info("Evaluation complete!")


if __name__ == "__main__":
    main()