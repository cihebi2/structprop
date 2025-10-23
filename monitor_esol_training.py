#!/usr/bin/env python3
"""
Monitor eSol training progress
"""

import time
import os
import re
from pathlib import Path
from datetime import datetime

def parse_log_file(log_path):
    """Parse training log to extract metrics"""
    if not os.path.exists(log_path):
        return None
    
    metrics = {
        'current_epoch': 0,
        'total_epochs': 50,
        'train_loss': None,
        'test_r2': None,
        'test_rmse': None,
        'test_mae': None,
        'best_r2': None,
        'learning_rate': None
    }
    
    with open(log_path, 'r') as f:
        lines = f.readlines()
    
    for line in lines:
        # Parse epoch info
        if 'Epoch' in line and '/' in line:
            match = re.search(r'Epoch (\d+)/(\d+)', line)
            if match:
                metrics['current_epoch'] = int(match.group(1))
                metrics['total_epochs'] = int(match.group(2))
        
        # Parse train loss
        if 'Train Loss:' in line:
            match = re.search(r'Train Loss: ([\d.]+)', line)
            if match:
                metrics['train_loss'] = float(match.group(1))
        
        # Parse test metrics
        if 'Test Metrics:' in line:
            # R²
            match = re.search(r'R²=([\d.]+)', line)
            if match:
                metrics['test_r2'] = float(match.group(1))
            # RMSE
            match = re.search(r'RMSE=([\d.]+)', line)
            if match:
                metrics['test_rmse'] = float(match.group(1))
            # MAE
            match = re.search(r'MAE=([\d.]+)', line)
            if match:
                metrics['test_mae'] = float(match.group(1))
        
        # Parse best R²
        if 'New best r2:' in line:
            match = re.search(r'New best r2: ([\d.]+)', line)
            if match:
                metrics['best_r2'] = float(match.group(1))
        
        # Parse learning rate
        if 'LR:' in line:
            match = re.search(r'LR: ([\d.e-]+)', line)
            if match:
                metrics['learning_rate'] = float(match.group(1))
    
    return metrics

def monitor_training(log_path, interval=30):
    """Monitor training progress"""
    print(f"Monitoring training log: {log_path}")
    print("=" * 80)
    
    while True:
        metrics = parse_log_file(log_path)
        
        if metrics:
            # Clear screen (optional)
            # os.system('clear')
            
            # Print header
            print(f"\n[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Training Progress")
            print("=" * 80)
            
            # Progress bar
            if metrics['total_epochs'] > 0:
                progress = metrics['current_epoch'] / metrics['total_epochs'] * 100
                bar_length = 40
                filled = int(bar_length * metrics['current_epoch'] / metrics['total_epochs'])
                bar = '█' * filled + '░' * (bar_length - filled)
                print(f"Progress: [{bar}] {progress:.1f}% ({metrics['current_epoch']}/{metrics['total_epochs']} epochs)")
            
            # Current metrics
            print("\nCurrent Metrics:")
            if metrics['train_loss'] is not None:
                print(f"  Train Loss: {metrics['train_loss']:.4f}")
            if metrics['learning_rate'] is not None:
                print(f"  Learning Rate: {metrics['learning_rate']:.2e}")
            
            # Test metrics
            if metrics['test_r2'] is not None:
                print("\nTest Performance:")
                print(f"  R² Score: {metrics['test_r2']:.4f}")
                print(f"  RMSE: {metrics['test_rmse']:.4f}")
                print(f"  MAE: {metrics['test_mae']:.4f}")
            
            # Best performance
            if metrics['best_r2'] is not None:
                print(f"\nBest R² Score: {metrics['best_r2']:.4f}")
            
            # Check if training completed
            if metrics['current_epoch'] >= metrics['total_epochs']:
                print("\n✅ Training completed!")
                break
            
            # Check for output directory
            output_dir = Path(log_path).parent / Path(log_path).stem.replace('.log', '')
            if output_dir.exists():
                checkpoints = list(output_dir.glob("*.pth"))
                if checkpoints:
                    print(f"\nCheckpoints saved: {len(checkpoints)}")
                    latest = max(checkpoints, key=lambda p: p.stat().st_mtime)
                    print(f"  Latest: {latest.name}")
        else:
            print("Waiting for log file...")
        
        print("\n" + "-" * 80)
        time.sleep(interval)

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Monitor eSol training progress")
    parser.add_argument(
        "--log",
        type=str,
        default="outputs/esol_full_training.log",
        help="Path to training log file"
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=30,
        help="Update interval in seconds"
    )
    
    args = parser.parse_args()
    
    try:
        monitor_training(args.log, args.interval)
    except KeyboardInterrupt:
        print("\n\nMonitoring stopped by user.")