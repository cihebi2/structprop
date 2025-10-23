#!/usr/bin/env python3
"""
Real-time training monitoring and visualization script
"""

import os
import sys
import time
import json
import argparse
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.gridspec import GridSpec
import seaborn as sns
import pandas as pd

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


class TrainingMonitor:
    """
    Real-time training monitor with live plotting
    """
    
    def __init__(
        self,
        output_dir: str,
        update_interval: int = 5,
        plot_last_n: Optional[int] = None
    ):
        """
        Initialize training monitor
        
        Args:
            output_dir: Training output directory
            update_interval: Update interval in seconds
            plot_last_n: Plot only last N epochs
        """
        self.output_dir = Path(output_dir)
        self.update_interval = update_interval
        self.plot_last_n = plot_last_n
        
        # File paths
        self.summary_file = self.output_dir / "training_summary.json"
        self.history_file = self.output_dir / "training_history.json"
        
        # Data storage
        self.history = {
            'epochs': [],
            'train_loss': [],
            'test_r2': [],
            'test_rmse': [],
            'test_mae': [],
            'learning_rate': [],
            'epoch_time': []
        }
        
        # Check if files exist
        if not self.summary_file.exists():
            print(f"Training summary file not found: {self.summary_file}")
            print("Waiting for training to start...")
    
    def load_latest_data(self) -> bool:
        """
        Load latest training data
        
        Returns:
            True if new data was loaded
        """
        if not self.summary_file.exists():
            return False
        
        # Read summary file
        try:
            with open(self.summary_file, 'r') as f:
                lines = f.readlines()
            
            if not lines:
                return False
            
            # Parse latest epochs
            new_epochs = []
            for line in lines[len(self.history['epochs']):]:
                try:
                    data = json.loads(line)
                    new_epochs.append(data)
                except:
                    continue
            
            if not new_epochs:
                return False
            
            # Update history
            for data in new_epochs:
                self.history['epochs'].append(data['epoch'])
                self.history['train_loss'].append(data['train_loss'])
                self.history['test_r2'].append(data.get('test_r2', 0))
                self.history['test_rmse'].append(data.get('test_rmse', 0))
                self.history['test_mae'].append(data.get('test_mae', 0))
                self.history['learning_rate'].append(data['learning_rate'])
                self.history['epoch_time'].append(data.get('epoch_time', 0))
            
            return True
            
        except Exception as e:
            print(f"Error loading data: {e}")
            return False
    
    def create_live_plot(self):
        """Create live updating plot"""
        
        # Create figure
        fig = plt.figure(figsize=(16, 10))
        gs = GridSpec(3, 3, figure=fig, hspace=0.3, wspace=0.3)
        
        # Subplots
        ax1 = fig.add_subplot(gs[0, :2])  # Loss
        ax2 = fig.add_subplot(gs[1, 0])   # R²
        ax3 = fig.add_subplot(gs[1, 1])   # RMSE
        ax4 = fig.add_subplot(gs[1, 2])   # MAE
        ax5 = fig.add_subplot(gs[2, 0])   # Learning Rate
        ax6 = fig.add_subplot(gs[2, 1])   # Epoch Time
        ax7 = fig.add_subplot(gs[0, 2])   # Summary Text
        ax8 = fig.add_subplot(gs[2, 2])   # Progress
        
        # Configure summary text area
        ax7.axis('off')
        ax8.axis('off')
        
        def animate(frame):
            """Animation function"""
            
            # Load latest data
            new_data = self.load_latest_data()
            
            if not self.history['epochs']:
                return
            
            # Determine data range
            if self.plot_last_n and len(self.history['epochs']) > self.plot_last_n:
                start_idx = -self.plot_last_n
                epochs = self.history['epochs'][start_idx:]
                train_loss = self.history['train_loss'][start_idx:]
                test_r2 = self.history['test_r2'][start_idx:]
                test_rmse = self.history['test_rmse'][start_idx:]
                test_mae = self.history['test_mae'][start_idx:]
                learning_rate = self.history['learning_rate'][start_idx:]
                epoch_time = self.history['epoch_time'][start_idx:]
            else:
                epochs = self.history['epochs']
                train_loss = self.history['train_loss']
                test_r2 = self.history['test_r2']
                test_rmse = self.history['test_rmse']
                test_mae = self.history['test_mae']
                learning_rate = self.history['learning_rate']
                epoch_time = self.history['epoch_time']
            
            # Clear axes
            for ax in [ax1, ax2, ax3, ax4, ax5, ax6]:
                ax.clear()
            
            # Plot training loss
            ax1.plot(epochs, train_loss, 'b-', label='Train Loss', linewidth=2)
            ax1.set_xlabel('Epoch')
            ax1.set_ylabel('Loss')
            ax1.set_title('Training Loss', fontsize=12, fontweight='bold')
            ax1.grid(True, alpha=0.3)
            ax1.legend()
            
            # Plot R²
            ax2.plot(epochs, test_r2, 'g-', linewidth=2)
            ax2.set_xlabel('Epoch')
            ax2.set_ylabel('R²')
            ax2.set_title('R² Score', fontsize=12, fontweight='bold')
            ax2.grid(True, alpha=0.3)
            ax2.set_ylim([0, 1])
            
            # Plot RMSE
            ax3.plot(epochs, test_rmse, 'r-', linewidth=2)
            ax3.set_xlabel('Epoch')
            ax3.set_ylabel('RMSE')
            ax3.set_title('RMSE', fontsize=12, fontweight='bold')
            ax3.grid(True, alpha=0.3)
            
            # Plot MAE
            ax4.plot(epochs, test_mae, 'orange', linewidth=2)
            ax4.set_xlabel('Epoch')
            ax4.set_ylabel('MAE')
            ax4.set_title('MAE', fontsize=12, fontweight='bold')
            ax4.grid(True, alpha=0.3)
            
            # Plot learning rate
            ax5.plot(epochs, learning_rate, 'purple', linewidth=2)
            ax5.set_xlabel('Epoch')
            ax5.set_ylabel('Learning Rate')
            ax5.set_title('Learning Rate', fontsize=12, fontweight='bold')
            ax5.grid(True, alpha=0.3)
            ax5.set_yscale('log')
            
            # Plot epoch time
            ax6.bar(epochs, epoch_time, color='teal', alpha=0.7)
            ax6.set_xlabel('Epoch')
            ax6.set_ylabel('Time (s)')
            ax6.set_title('Epoch Time', fontsize=12, fontweight='bold')
            ax6.grid(True, alpha=0.3)
            
            # Update summary text
            ax7.clear()
            ax7.axis('off')
            
            latest_epoch = self.history['epochs'][-1]
            latest_r2 = self.history['test_r2'][-1]
            latest_rmse = self.history['test_rmse'][-1]
            best_r2 = max(self.history['test_r2']) if self.history['test_r2'] else 0
            best_rmse = min(self.history['test_rmse']) if self.history['test_rmse'] else 999
            
            summary_text = f"""
TRAINING SUMMARY
{'='*25}
Current Epoch: {latest_epoch}
Latest R²: {latest_r2:.4f}
Latest RMSE: {latest_rmse:.4f}

Best R²: {best_r2:.4f}
Best RMSE: {best_rmse:.4f}

Total Time: {sum(epoch_time):.1f}s
Avg Time/Epoch: {np.mean(epoch_time):.1f}s
"""
            ax7.text(0.1, 0.9, summary_text, transform=ax7.transAxes,
                    fontsize=11, verticalalignment='top', fontfamily='monospace')
            
            # Update progress
            ax8.clear()
            ax8.axis('off')
            
            # Estimate time remaining (if we can)
            if len(self.history['epochs']) > 1:
                avg_epoch_time = np.mean(self.history['epoch_time'][-10:])
                
                # Try to find max epochs from config
                config_file = self.output_dir / "config.yaml"
                max_epochs = 100  # default
                if config_file.exists():
                    try:
                        import yaml
                        with open(config_file, 'r') as f:
                            config = yaml.safe_load(f)
                            max_epochs = config.get('training', {}).get('num_epochs', 100)
                    except:
                        pass
                
                epochs_remaining = max_epochs - latest_epoch
                time_remaining = epochs_remaining * avg_epoch_time
                
                progress_text = f"""
PROGRESS
{'='*25}
Epochs: {latest_epoch}/{max_epochs}
Progress: {latest_epoch/max_epochs*100:.1f}%

Est. Time Remaining:
{timedelta(seconds=int(time_remaining))}

Last Update:
{datetime.now().strftime('%H:%M:%S')}
"""
                ax8.text(0.1, 0.9, progress_text, transform=ax8.transAxes,
                        fontsize=11, verticalalignment='top', fontfamily='monospace')
            
            # Add overall title
            fig.suptitle(f'Training Monitor - {self.output_dir.name}',
                        fontsize=14, fontweight='bold')
            
            plt.tight_layout()
        
        # Create animation
        ani = animation.FuncAnimation(
            fig, animate, interval=self.update_interval*1000, cache_frame_data=False
        )
        
        plt.show()
    
    def print_summary(self):
        """Print current training summary"""
        
        if not self.history['epochs']:
            print("No training data available yet.")
            return
        
        print("\n" + "="*60)
        print("TRAINING SUMMARY")
        print("="*60)
        
        latest_epoch = self.history['epochs'][-1]
        print(f"Current Epoch: {latest_epoch}")
        print(f"Train Loss: {self.history['train_loss'][-1]:.4f}")
        print(f"Test R²: {self.history['test_r2'][-1]:.4f}")
        print(f"Test RMSE: {self.history['test_rmse'][-1]:.4f}")
        print(f"Test MAE: {self.history['test_mae'][-1]:.4f}")
        print(f"Learning Rate: {self.history['learning_rate'][-1]:.6f}")
        
        print("\nBest Performance:")
        best_r2_idx = np.argmax(self.history['test_r2'])
        print(f"Best R²: {self.history['test_r2'][best_r2_idx]:.4f} (Epoch {self.history['epochs'][best_r2_idx]})")
        
        best_rmse_idx = np.argmin(self.history['test_rmse'])
        print(f"Best RMSE: {self.history['test_rmse'][best_rmse_idx]:.4f} (Epoch {self.history['epochs'][best_rmse_idx]})")
        
        print("\nTraining Statistics:")
        total_time = sum(self.history['epoch_time'])
        print(f"Total Training Time: {timedelta(seconds=int(total_time))}")
        print(f"Average Epoch Time: {np.mean(self.history['epoch_time']):.1f}s")
        
        print("="*60)
    
    def export_plots(self, save_dir: Optional[Path] = None):
        """Export static plots"""
        
        if not self.history['epochs']:
            print("No data to export.")
            return
        
        if save_dir is None:
            save_dir = self.output_dir / "plots"
        save_dir.mkdir(exist_ok=True)
        
        # Create comprehensive plot
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        epochs = self.history['epochs']
        
        # Training loss
        axes[0, 0].plot(epochs, self.history['train_loss'], 'b-', linewidth=2)
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Training Loss')
        axes[0, 0].grid(True, alpha=0.3)
        
        # R² Score
        axes[0, 1].plot(epochs, self.history['test_r2'], 'g-', linewidth=2)
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('R²')
        axes[0, 1].set_title('R² Score')
        axes[0, 1].grid(True, alpha=0.3)
        
        # RMSE
        axes[0, 2].plot(epochs, self.history['test_rmse'], 'r-', linewidth=2)
        axes[0, 2].set_xlabel('Epoch')
        axes[0, 2].set_ylabel('RMSE')
        axes[0, 2].set_title('RMSE')
        axes[0, 2].grid(True, alpha=0.3)
        
        # MAE
        axes[1, 0].plot(epochs, self.history['test_mae'], 'orange', linewidth=2)
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('MAE')
        axes[1, 0].set_title('MAE')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Learning Rate
        axes[1, 1].plot(epochs, self.history['learning_rate'], 'purple', linewidth=2)
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Learning Rate')
        axes[1, 1].set_title('Learning Rate Schedule')
        axes[1, 1].set_yscale('log')
        axes[1, 1].grid(True, alpha=0.3)
        
        # Epoch Time
        axes[1, 2].bar(epochs, self.history['epoch_time'], color='teal', alpha=0.7)
        axes[1, 2].set_xlabel('Epoch')
        axes[1, 2].set_ylabel('Time (s)')
        axes[1, 2].set_title('Epoch Time')
        axes[1, 2].grid(True, alpha=0.3)
        
        plt.suptitle(f'Training Progress - {self.output_dir.name}', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        # Save plot
        plot_path = save_dir / "training_progress.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Plots exported to {plot_path}")
        
        # Also save data as CSV
        df = pd.DataFrame(self.history)
        csv_path = save_dir / "training_history.csv"
        df.to_csv(csv_path, index=False)
        print(f"Data exported to {csv_path}")


def main():
    """Main monitoring function"""
    parser = argparse.ArgumentParser(description="Monitor training progress")
    
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Training output directory to monitor"
    )
    
    parser.add_argument(
        "--mode",
        type=str,
        default="live",
        choices=["live", "summary", "export"],
        help="Monitoring mode"
    )
    
    parser.add_argument(
        "--update-interval",
        type=int,
        default=5,
        help="Update interval in seconds (for live mode)"
    )
    
    parser.add_argument(
        "--plot-last-n",
        type=int,
        default=None,
        help="Plot only last N epochs"
    )
    
    parser.add_argument(
        "--export-dir",
        type=str,
        default=None,
        help="Directory to export plots"
    )
    
    args = parser.parse_args()
    
    # Create monitor
    monitor = TrainingMonitor(
        output_dir=args.output_dir,
        update_interval=args.update_interval,
        plot_last_n=args.plot_last_n
    )
    
    # Run based on mode
    if args.mode == "live":
        print(f"Starting live monitoring of {args.output_dir}")
        print(f"Update interval: {args.update_interval} seconds")
        print("Press Ctrl+C to stop")
        monitor.create_live_plot()
        
    elif args.mode == "summary":
        monitor.load_latest_data()
        monitor.print_summary()
        
    elif args.mode == "export":
        monitor.load_latest_data()
        export_dir = Path(args.export_dir) if args.export_dir else None
        monitor.export_plots(export_dir)


if __name__ == "__main__":
    main()