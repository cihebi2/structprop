"""
Regression metrics for protein solubility prediction
"""

import torch
import numpy as np
from scipy import stats
from typing import Dict, Optional, Tuple
import matplotlib.pyplot as plt
import seaborn as sns

from ..utils.logger import get_logger

logger = get_logger(__name__)


class RegressionMetrics:
    """
    Comprehensive regression metrics for solubility prediction
    """
    
    @staticmethod
    def mean_absolute_error(predictions: torch.Tensor, targets: torch.Tensor) -> float:
        """
        Calculate Mean Absolute Error (MAE)
        
        Args:
            predictions: Predicted values
            targets: True values
            
        Returns:
            MAE value
        """
        return torch.mean(torch.abs(predictions - targets)).item()
    
    @staticmethod
    def mean_squared_error(predictions: torch.Tensor, targets: torch.Tensor) -> float:
        """
        Calculate Mean Squared Error (MSE)
        
        Args:
            predictions: Predicted values
            targets: True values
            
        Returns:
            MSE value
        """
        return torch.mean((predictions - targets) ** 2).item()
    
    @staticmethod
    def root_mean_squared_error(predictions: torch.Tensor, targets: torch.Tensor) -> float:
        """
        Calculate Root Mean Squared Error (RMSE)
        
        Args:
            predictions: Predicted values
            targets: True values
            
        Returns:
            RMSE value
        """
        mse = RegressionMetrics.mean_squared_error(predictions, targets)
        return np.sqrt(mse)
    
    @staticmethod
    def pearson_correlation(predictions: torch.Tensor, targets: torch.Tensor) -> Tuple[float, float]:
        """
        Calculate Pearson correlation coefficient
        
        Args:
            predictions: Predicted values
            targets: True values
            
        Returns:
            Tuple of (correlation coefficient, p-value)
        """
        # Handle both torch tensors and numpy arrays
        if isinstance(predictions, torch.Tensor):
            predictions_np = predictions.cpu().numpy().flatten()
        else:
            predictions_np = predictions.flatten() if hasattr(predictions, 'flatten') else predictions
        
        if isinstance(targets, torch.Tensor):
            targets_np = targets.cpu().numpy().flatten()
        else:
            targets_np = targets.flatten() if hasattr(targets, 'flatten') else targets
        
        correlation, p_value = stats.pearsonr(predictions_np, targets_np)
        return correlation, p_value
    
    @staticmethod
    def spearman_correlation(predictions: torch.Tensor, targets: torch.Tensor) -> Tuple[float, float]:
        """
        Calculate Spearman rank correlation coefficient
        
        Args:
            predictions: Predicted values
            targets: True values
            
        Returns:
            Tuple of (correlation coefficient, p-value)
        """
        # Handle both torch tensors and numpy arrays
        if isinstance(predictions, torch.Tensor):
            predictions_np = predictions.cpu().numpy().flatten()
        else:
            predictions_np = predictions.flatten() if hasattr(predictions, 'flatten') else predictions
        
        if isinstance(targets, torch.Tensor):
            targets_np = targets.cpu().numpy().flatten()
        else:
            targets_np = targets.flatten() if hasattr(targets, 'flatten') else targets
        
        correlation, p_value = stats.spearmanr(predictions_np, targets_np)
        return correlation, p_value
    
    @staticmethod
    def r_squared(predictions: torch.Tensor, targets: torch.Tensor) -> float:
        """
        Calculate R-squared (coefficient of determination)
        
        Args:
            predictions: Predicted values
            targets: True values
            
        Returns:
            R-squared value
        """
        ss_res = torch.sum((targets - predictions) ** 2)
        ss_tot = torch.sum((targets - torch.mean(targets)) ** 2)
        r2 = 1 - (ss_res / ss_tot)
        return r2.item()
    
    @staticmethod
    def mean_absolute_percentage_error(predictions: torch.Tensor, targets: torch.Tensor) -> float:
        """
        Calculate Mean Absolute Percentage Error (MAPE)
        
        Args:
            predictions: Predicted values
            targets: True values
            
        Returns:
            MAPE value (percentage)
        """
        # Avoid division by zero
        mask = targets != 0
        if mask.sum() == 0:
            return 0.0
        
        mape = torch.mean(torch.abs((targets[mask] - predictions[mask]) / targets[mask])) * 100
        return mape.item()
    
    @staticmethod
    def calculate_all_metrics(
        predictions: torch.Tensor,
        targets: torch.Tensor,
        prefix: str = ""
    ) -> Dict[str, float]:
        """
        Calculate all regression metrics
        
        Args:
            predictions: Predicted values
            targets: True values
            prefix: Prefix for metric names
            
        Returns:
            Dictionary of all metrics
        """
        pearson_corr, pearson_p = RegressionMetrics.pearson_correlation(predictions, targets)
        spearman_corr, spearman_p = RegressionMetrics.spearman_correlation(predictions, targets)
        
        metrics = {
            f"{prefix}mae": RegressionMetrics.mean_absolute_error(predictions, targets),
            f"{prefix}mse": RegressionMetrics.mean_squared_error(predictions, targets),
            f"{prefix}rmse": RegressionMetrics.root_mean_squared_error(predictions, targets),
            f"{prefix}pearson": pearson_corr,
            f"{prefix}pearson_p": pearson_p,
            f"{prefix}spearman": spearman_corr,
            f"{prefix}spearman_p": spearman_p,
            f"{prefix}r2": RegressionMetrics.r_squared(predictions, targets),
            f"{prefix}mape": RegressionMetrics.mean_absolute_percentage_error(predictions, targets)
        }
        
        return metrics


class UncertaintyMetrics:
    """
    Metrics for evaluating uncertainty estimates
    """
    
    @staticmethod
    def calibration_error(
        predictions: torch.Tensor,
        uncertainties: torch.Tensor,
        targets: torch.Tensor,
        n_bins: int = 10
    ) -> float:
        """
        Calculate Expected Calibration Error (ECE) for regression
        
        Args:
            predictions: Predicted means
            uncertainties: Predicted standard deviations
            targets: True values
            n_bins: Number of bins for calibration
            
        Returns:
            ECE value
        """
        # Calculate z-scores
        z_scores = torch.abs((predictions - targets) / (uncertainties + 1e-6))
        
        # Bin by uncertainty
        bin_boundaries = torch.linspace(0, uncertainties.max(), n_bins + 1)
        ece = 0.0
        
        for i in range(n_bins):
            mask = (uncertainties >= bin_boundaries[i]) & (uncertainties < bin_boundaries[i + 1])
            if mask.sum() > 0:
                bin_confidence = uncertainties[mask].mean()
                bin_accuracy = (z_scores[mask] <= 1).float().mean()  # Within 1 std
                bin_weight = mask.sum().float() / len(uncertainties)
                ece += bin_weight * torch.abs(bin_confidence - bin_accuracy)
        
        return ece.item()
    
    @staticmethod
    def interval_coverage(
        predictions: torch.Tensor,
        uncertainties: torch.Tensor,
        targets: torch.Tensor,
        confidence_level: float = 0.95
    ) -> float:
        """
        Calculate prediction interval coverage
        
        Args:
            predictions: Predicted means
            uncertainties: Predicted standard deviations
            targets: True values
            confidence_level: Confidence level for interval
            
        Returns:
            Coverage percentage
        """
        # Calculate z-score for confidence level
        z_score = stats.norm.ppf((1 + confidence_level) / 2)
        
        # Calculate intervals
        lower_bound = predictions - z_score * uncertainties
        upper_bound = predictions + z_score * uncertainties
        
        # Check coverage
        covered = ((targets >= lower_bound) & (targets <= upper_bound)).float().mean()
        
        return covered.item()
    
    @staticmethod
    def sharpness(uncertainties: torch.Tensor) -> float:
        """
        Calculate average prediction interval width (sharpness)
        
        Args:
            uncertainties: Predicted standard deviations
            
        Returns:
            Average interval width
        """
        return uncertainties.mean().item()


def plot_regression_results(
    predictions: np.ndarray,
    targets: np.ndarray,
    save_path: Optional[str] = None,
    title: str = "Solubility Prediction Results"
) -> None:
    """
    Plot regression results
    
    Args:
        predictions: Predicted values
        targets: True values
        save_path: Path to save figure
        title: Plot title
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Scatter plot
    ax = axes[0]
    ax.scatter(targets, predictions, alpha=0.5)
    ax.plot([targets.min(), targets.max()], [targets.min(), targets.max()], 'r--', lw=2)
    ax.set_xlabel('True Solubility')
    ax.set_ylabel('Predicted Solubility')
    ax.set_title('Predictions vs True Values')
    
    # Calculate and display metrics
    pearson_corr = stats.pearsonr(predictions, targets)[0]
    rmse = np.sqrt(np.mean((predictions - targets) ** 2))
    ax.text(0.05, 0.95, f'Pearson: {pearson_corr:.3f}\nRMSE: {rmse:.3f}',
            transform=ax.transAxes, verticalalignment='top')
    
    # Residual plot
    ax = axes[1]
    residuals = predictions - targets
    ax.scatter(targets, residuals, alpha=0.5)
    ax.axhline(y=0, color='r', linestyle='--')
    ax.set_xlabel('True Solubility')
    ax.set_ylabel('Residuals')
    ax.set_title('Residual Plot')
    
    # Distribution plot
    ax = axes[2]
    ax.hist(predictions, bins=30, alpha=0.5, label='Predictions', density=True)
    ax.hist(targets, bins=30, alpha=0.5, label='True Values', density=True)
    ax.set_xlabel('Solubility')
    ax.set_ylabel('Density')
    ax.set_title('Distribution Comparison')
    ax.legend()
    
    plt.suptitle(title)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
        logger.info(f"Saved plot to {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_uncertainty_calibration(
    predictions: np.ndarray,
    uncertainties: np.ndarray,
    targets: np.ndarray,
    save_path: Optional[str] = None
) -> None:
    """
    Plot uncertainty calibration
    
    Args:
        predictions: Predicted means
        uncertainties: Predicted standard deviations
        targets: True values
        save_path: Path to save figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Uncertainty vs Error
    ax = axes[0]
    errors = np.abs(predictions - targets)
    ax.scatter(uncertainties, errors, alpha=0.5)
    ax.plot([0, uncertainties.max()], [0, uncertainties.max()], 'r--', lw=2)
    ax.set_xlabel('Predicted Uncertainty')
    ax.set_ylabel('Absolute Error')
    ax.set_title('Uncertainty Calibration')
    
    # Confidence intervals
    ax = axes[1]
    sorted_idx = np.argsort(uncertainties)
    ax.errorbar(range(len(predictions)), predictions[sorted_idx],
                yerr=1.96 * uncertainties[sorted_idx], fmt='o', alpha=0.5,
                label='95% CI')
    ax.scatter(range(len(targets)), targets[sorted_idx], color='red',
              alpha=0.5, label='True Values')
    ax.set_xlabel('Sample Index (sorted by uncertainty)')
    ax.set_ylabel('Solubility')
    ax.set_title('Prediction Intervals')
    ax.legend()
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
        logger.info(f"Saved uncertainty plot to {save_path}")
    else:
        plt.show()
    
    plt.close()