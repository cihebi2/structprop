"""Custom loss functions for R² and RMSE optimization."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple


class PearsonCorrelationLoss(nn.Module):
    """Loss based on Pearson correlation coefficient."""
    
    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute 1 - Pearson correlation as loss.
        Higher correlation -> Lower loss.
        """
        # Center the data
        pred_mean = pred.mean()
        target_mean = target.mean()
        
        pred_centered = pred - pred_mean
        target_centered = target - target_mean
        
        # Compute correlation
        numerator = (pred_centered * target_centered).sum()
        denominator = torch.sqrt(
            (pred_centered ** 2).sum() * (target_centered ** 2).sum() + self.eps
        )
        
        correlation = numerator / denominator
        
        # Return 1 - correlation as loss (to minimize)
        return 1 - correlation


class R2Loss(nn.Module):
    """Loss based on R² score."""
    
    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute 1 - R² as loss.
        Higher R² -> Lower loss.
        """
        # Calculate residual sum of squares
        ss_res = ((target - pred) ** 2).sum()
        
        # Calculate total sum of squares
        target_mean = target.mean()
        ss_tot = ((target - target_mean) ** 2).sum()
        
        # Calculate R²
        r2 = 1 - (ss_res / (ss_tot + self.eps))
        
        # Return 1 - R² as loss
        return 1 - r2


class LogCoshLoss(nn.Module):
    """Log-cosh loss function - smoother than L2, more robust than L1."""
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute log(cosh(error))."""
        diff = pred - target
        return torch.log(torch.cosh(diff)).mean()


class CombinedLoss(nn.Module):
    """Combine multiple loss functions with weights."""
    
    def __init__(self, config: Dict):
        super().__init__()
        self.config = config
        self.losses = {}
        
        # Initialize loss functions based on config
        if "mse" in config.get("loss_components", {}):
            self.losses["mse"] = nn.MSELoss()
        
        if "mae" in config.get("loss_components", {}):
            self.losses["mae"] = nn.L1Loss()
        
        if "huber" in config.get("loss_components", {}):
            delta = config.get("huber_delta", 1.0)
            self.losses["huber"] = nn.HuberLoss(delta=delta)
        
        if "pearson" in config.get("loss_components", {}):
            self.losses["pearson"] = PearsonCorrelationLoss()
        
        if "r2" in config.get("loss_components", {}):
            self.losses["r2"] = R2Loss()
        
        if "log_cosh" in config.get("loss_components", {}):
            self.losses["log_cosh"] = LogCoshLoss()
        
        # Get weights
        self.weights = config.get("loss_components", {})
        
        # Normalize weights if needed
        total_weight = sum(self.weights.values())
        if abs(total_weight - 1.0) > 1e-6:
            for key in self.weights:
                self.weights[key] /= total_weight
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        """
        Compute combined loss.
        Returns total loss and individual components.
        """
        total_loss = 0
        loss_dict = {}
        
        for loss_name, loss_fn in self.losses.items():
            weight = self.weights.get(loss_name, 0)
            if weight > 0:
                loss_val = loss_fn(pred, target)
                total_loss += weight * loss_val
                loss_dict[f"loss_{loss_name}"] = loss_val.item()
        
        loss_dict["loss_total"] = total_loss.item()
        
        return total_loss, loss_dict


class WeightedCombinationLoss(nn.Module):
    """Weighted combination of MSE, MAE, and Huber losses."""
    
    def __init__(self, config: Dict):
        super().__init__()
        components = config.get("loss_components", {})
        
        self.mse_weight = components.get("mse", 0.5)
        self.mae_weight = components.get("mae", 0.3)
        self.huber_weight = components.get("huber", 0.2)
        
        self.huber_delta = config.get("huber_delta", 1.0)
        
        self.mse = nn.MSELoss()
        self.mae = nn.L1Loss()
        self.huber = nn.HuberLoss(delta=self.huber_delta)
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute weighted combination of losses."""
        loss = 0
        
        if self.mse_weight > 0:
            loss += self.mse_weight * self.mse(pred, target)
        
        if self.mae_weight > 0:
            loss += self.mae_weight * self.mae(pred, target)
        
        if self.huber_weight > 0:
            loss += self.huber_weight * self.huber(pred, target)
        
        return loss


class R2RMSECombinedMetric:
    """Combined metric for R² and RMSE optimization."""
    
    def __init__(self, r2_weight: float = 0.5, rmse_weight: float = -0.5):
        self.r2_weight = r2_weight
        self.rmse_weight = rmse_weight
    
    def compute(self, pred: torch.Tensor, target: torch.Tensor) -> float:
        """
        Compute combined metric.
        Higher is better (R² maximized, RMSE minimized).
        """
        # Compute R²
        ss_res = ((target - pred) ** 2).sum()
        target_mean = target.mean()
        ss_tot = ((target - target_mean) ** 2).sum()
        r2 = 1 - (ss_res / (ss_tot + 1e-8))
        
        # Compute RMSE
        mse = ((pred - target) ** 2).mean()
        rmse = torch.sqrt(mse)
        
        # Combine (RMSE weight is negative because we want to minimize it)
        combined = self.r2_weight * r2 + self.rmse_weight * rmse
        
        return combined.item()


def get_loss_function(config: Dict) -> nn.Module:
    """Factory function to get the appropriate loss function."""
    
    loss_type = config.get("loss_type", "mse")
    
    if loss_type == "mse":
        return nn.MSELoss()
    elif loss_type == "mae":
        return nn.L1Loss()
    elif loss_type == "huber":
        delta = config.get("huber_delta", 1.0)
        return nn.HuberLoss(delta=delta)
    elif loss_type == "pearson":
        return PearsonCorrelationLoss()
    elif loss_type == "r2":
        return R2Loss()
    elif loss_type == "log_cosh":
        return LogCoshLoss()
    elif loss_type == "combined":
        return CombinedLoss(config)
    elif loss_type == "weighted_combination":
        return WeightedCombinationLoss(config)
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")


def compute_metrics(pred: torch.Tensor, target: torch.Tensor) -> Dict[str, float]:
    """Compute various metrics for evaluation."""
    
    metrics = {}
    
    # MSE and RMSE
    mse = F.mse_loss(pred, target)
    metrics["mse"] = mse.item()
    metrics["rmse"] = torch.sqrt(mse).item()
    
    # MAE
    metrics["mae"] = F.l1_loss(pred, target).item()
    
    # R²
    ss_res = ((target - pred) ** 2).sum()
    target_mean = target.mean()
    ss_tot = ((target - target_mean) ** 2).sum()
    r2 = 1 - (ss_res / (ss_tot + 1e-8))
    metrics["r2"] = r2.item()
    
    # Pearson correlation
    pred_mean = pred.mean()
    target_mean = target.mean()
    pred_centered = pred - pred_mean
    target_centered = target - target_mean
    
    numerator = (pred_centered * target_centered).sum()
    denominator = torch.sqrt(
        (pred_centered ** 2).sum() * (target_centered ** 2).sum() + 1e-8
    )
    correlation = numerator / denominator
    metrics["pearson"] = correlation.item()
    
    return metrics