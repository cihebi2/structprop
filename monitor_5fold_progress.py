#!/usr/bin/env python3
"""
Monitor 5-fold CV training progress
"""

import time
import re
from pathlib import Path
from datetime import datetime

def parse_cv_log(log_path):
    """Parse 5-fold CV training log"""
    if not Path(log_path).exists():
        return None
    
    with open(log_path, 'r') as f:
        lines = f.readlines()
    
    # Track fold-specific metrics
    fold_info = {}
    current_fold = 0
    
    for line in lines:
        # Detect fold start
        if 'FOLD' in line and '=' not in line:
            match = re.search(r'FOLD (\d+)/5', line)
            if match:
                current_fold = int(match.group(1))
                fold_info[current_fold] = {
                    'epochs': [],
                    'train_loss': [],
                    'val_r2': [],
                    'best_val_r2': None
                }
        
        # Parse epoch info
        if current_fold > 0 and 'Epoch' in line and '/' in line:
            match = re.search(r'Epoch (\d+)/(\d+)', line)
            if match:
                epoch = int(match.group(1))
                if current_fold in fold_info:
                    fold_info[current_fold]['epochs'].append(epoch)
        
        # Parse train loss
        if current_fold > 0 and 'Train Loss:' in line:
            match = re.search(r'Train Loss: ([\d.]+)', line)
            if match:
                loss = float(match.group(1))
                if current_fold in fold_info:
                    fold_info[current_fold]['train_loss'].append(loss)
        
        # Parse validation R²
        if current_fold > 0 and 'Val Metrics:' in line:
            match = re.search(r'R²=([\d.]+)', line)
            if match:
                r2 = float(match.group(1))
                if current_fold in fold_info:
                    fold_info[current_fold]['val_r2'].append(r2)
        
        # Parse best validation R²
        if current_fold > 0 and 'New best validation R²:' in line:
            match = re.search(r'New best validation R²: ([\d.]+)', line)
            if match:
                best_r2 = float(match.group(1))
                if current_fold in fold_info:
                    fold_info[current_fold]['best_val_r2'] = best_r2
        
        # Check for ensemble results
        if 'ENSEMBLE TEST RESULTS' in line:
            fold_info['ensemble_started'] = True
        
        if 'R² Score:' in line and 'ensemble_started' in fold_info:
            match = re.search(r'R² Score:\s+([\d.]+)', line)
            if match:
                fold_info['ensemble_r2'] = float(match.group(1))
    
    return fold_info

def monitor_training(log_path, interval=30):
    """Monitor 5-fold CV training"""
    print(f"Monitoring 5-fold CV training: {log_path}")
    print("=" * 80)
    
    while True:
        fold_info = parse_cv_log(log_path)
        
        if fold_info:
            # Clear and update display
            print(f"\n[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] 5-Fold CV Progress")
            print("=" * 80)
            
            # Display fold progress
            completed_folds = []
            for fold_num in range(1, 6):
                if fold_num in fold_info:
                    fold_data = fold_info[fold_num]
                    if fold_data['epochs']:
                        current_epoch = fold_data['epochs'][-1] if fold_data['epochs'] else 0
                        latest_r2 = fold_data['val_r2'][-1] if fold_data['val_r2'] else 0
                        best_r2 = fold_data['best_val_r2'] if fold_data['best_val_r2'] else latest_r2
                        
                        status = "🟢 Training" if current_epoch < 30 else "✅ Complete"
                        if fold_data['best_val_r2'] is not None:
                            completed_folds.append(fold_data['best_val_r2'])
                        
                        print(f"Fold {fold_num}: {status} | Epoch {current_epoch}/30 | "
                              f"Val R²: {latest_r2:.4f} | Best: {best_r2:.4f}")
                    else:
                        print(f"Fold {fold_num}: ⏳ Starting...")
                else:
                    print(f"Fold {fold_num}: ⏸️  Pending")
            
            # Show overall progress
            print("\n" + "-" * 80)
            total_folds = 5
            completed = len(completed_folds)
            progress = completed / total_folds * 100
            bar_length = 40
            filled = int(bar_length * completed / total_folds)
            bar = '█' * filled + '░' * (bar_length - filled)
            print(f"Overall Progress: [{bar}] {progress:.0f}% ({completed}/{total_folds} folds)")
            
            if completed_folds:
                mean_r2 = sum(completed_folds) / len(completed_folds)
                print(f"Mean Validation R² (completed folds): {mean_r2:.4f}")
            
            # Check for ensemble results
            if 'ensemble_r2' in fold_info:
                print("\n" + "=" * 80)
                print("🎯 ENSEMBLE RESULTS ON TEST SET")
                print(f"Final R² Score: {fold_info['ensemble_r2']:.4f}")
                print("Training completed!")
                break
        else:
            print("Waiting for log file...")
        
        print("\n" + "-" * 80)
        time.sleep(interval)

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Monitor 5-fold CV training")
    parser.add_argument(
        "--log",
        type=str,
        default="outputs/5fold_cv_training.log",
        help="Path to training log"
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
        print("\n\nMonitoring stopped.")