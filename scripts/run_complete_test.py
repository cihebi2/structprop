#!/usr/bin/env python3
"""
Automated complete test workflow for 100 sequences
Includes data preparation, structure precomputation, training, and evaluation
"""

import os
import sys
import subprocess
import time
import json
import argparse
from pathlib import Path
from datetime import datetime, timedelta
import pandas as pd
import torch

def run_command(cmd, description, capture_output=False):
    """Run a shell command with error handling"""
    print(f"\n{'='*60}")
    print(f"⚙️  {description}")
    print(f"{'='*60}")
    print(f"Command: {cmd}")
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    start_time = time.time()
    
    try:
        if capture_output:
            result = subprocess.run(
                cmd,
                shell=True,
                capture_output=True,
                text=True,
                check=True
            )
            elapsed = time.time() - start_time
            print(f"✅ Completed in {timedelta(seconds=int(elapsed))}")
            return result.stdout
        else:
            result = subprocess.run(cmd, shell=True, check=True)
            elapsed = time.time() - start_time
            print(f"✅ Completed in {timedelta(seconds=int(elapsed))}")
            return None
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed with error code {e.returncode}")
        print(f"Error: {e}")
        sys.exit(1)


def check_environment():
    """Check if environment is properly set up"""
    print("\n🔍 Checking environment...")
    
    # Check Python version
    python_version = sys.version_info
    print(f"Python version: {python_version.major}.{python_version.minor}.{python_version.micro}")
    
    # Check PyTorch
    try:
        import torch
        print(f"PyTorch version: {torch.__version__}")
        print(f"CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    except ImportError:
        print("❌ PyTorch not installed")
        sys.exit(1)
    
    # Check transformers
    try:
        import transformers
        print(f"Transformers version: {transformers.__version__}")
    except ImportError:
        print("❌ Transformers not installed")
        sys.exit(1)
    
    # Check if ESMFold is available
    try:
        from transformers import EsmForProteinFolding
        print("✅ ESMFold is available")
    except:
        print("⚠️  ESMFold might not be available, structure prediction may fail")
    
    print("✅ Environment check passed")


def prepare_data(num_samples=100, force=False):
    """Step 1: Prepare and split data"""
    output_dir = Path("data/test_100")
    
    if output_dir.exists() and not force:
        print(f"\n📁 Data directory already exists: {output_dir}")
        print("   Use --force to regenerate")
        
        # Check if all required files exist
        required_files = ["train.csv", "val.csv", "test.csv", "all_100.csv", "metadata.json"]
        all_exist = all((output_dir / f).exists() for f in required_files)
        
        if all_exist:
            print("✅ All required data files exist")
            return
        else:
            print("⚠️  Some files missing, regenerating...")
    
    cmd = f"python scripts/prepare_test_data.py --num-samples {num_samples} --output-dir data/test_100"
    run_command(cmd, "Preparing test dataset")


def precompute_structures(force=False):
    """Step 2: Precompute structures for all sequences"""
    cache_dir = Path("cache/structures_test_100")
    data_file = Path("data/test_100/all_100.csv")
    
    if not data_file.exists():
        print("❌ Data file not found. Run data preparation first.")
        sys.exit(1)
    
    # Check if cache already exists
    progress_file = cache_dir / "precompute_progress.json"
    if progress_file.exists() and not force:
        with open(progress_file, 'r') as f:
            progress = json.load(f)
        
        if 'processed_indices' in progress:
            num_processed = len(progress['processed_indices'])
            print(f"\n📊 Found existing cache with {num_processed} processed sequences")
            
            # Check total sequences
            df = pd.read_csv(data_file)
            total_sequences = len(df)
            
            if num_processed >= total_sequences:
                print("✅ All structures already cached")
                return
            else:
                print(f"   Continuing from sequence {num_processed}/{total_sequences}")
    
    cmd = (
        f"python scripts/precompute_structures.py "
        f"--csv {data_file} "
        f"--cache-dir {cache_dir} "
        f"--device cuda "
        f"--checkpoint-interval 10"
    )
    
    if not force:
        cmd += " --resume"  # Resume from checkpoint by default
    
    run_command(cmd, "Precomputing protein structures")


def train_model(config_path="configs/test_100_config.yaml", resume_checkpoint=None):
    """Step 3: Train the model"""
    cmd = f"python scripts/train_enhanced.py --config {config_path}"
    
    if resume_checkpoint:
        cmd += f" --resume {resume_checkpoint}"
    
    # Run training in background and capture output for monitoring
    print("\n🚀 Starting model training...")
    print("   This will take approximately 20-30 minutes")
    print("   You can monitor progress in another terminal with:")
    print(f"   python scripts/monitor_training.py --output-dir outputs/test_100/[training_dir] --mode live")
    
    run_command(cmd, "Training model")


def evaluate_model(checkpoint_path=None, test_data="data/test_100/test.csv"):
    """Step 4: Evaluate the trained model"""
    # Find best checkpoint if not specified
    if checkpoint_path is None:
        # Find latest training directory
        output_dir = Path("outputs/test_100")
        if not output_dir.exists():
            print("❌ No training output found")
            sys.exit(1)
        
        # Get most recent training directory
        training_dirs = sorted([d for d in output_dir.iterdir() if d.is_dir()], 
                              key=lambda x: x.stat().st_mtime, reverse=True)
        
        if not training_dirs:
            print("❌ No training directories found")
            sys.exit(1)
        
        latest_dir = training_dirs[0]
        checkpoint_path = latest_dir / "checkpoint_best.pth"
        
        if not checkpoint_path.exists():
            # Try latest checkpoint
            checkpoint_path = latest_dir / "checkpoint_latest.pth"
        
        if not checkpoint_path.exists():
            print(f"❌ No checkpoint found in {latest_dir}")
            sys.exit(1)
    
    print(f"\n📊 Using checkpoint: {checkpoint_path}")
    
    # Create evaluation output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    eval_output_dir = f"outputs/test_100/evaluation_{timestamp}"
    
    cmd = (
        f"python scripts/evaluate_comprehensive.py "
        f"--checkpoint {checkpoint_path} "
        f"--test-data {test_data} "
        f"--output-dir {eval_output_dir} "
        f"--batch-size 8 "
        f"--use-structures "
        f"--structure-cache-dir cache/structures_test_100"
    )
    
    run_command(cmd, "Evaluating model on test set")
    
    # Print evaluation summary
    print_evaluation_summary(eval_output_dir)


def print_evaluation_summary(eval_dir):
    """Print a summary of evaluation results"""
    eval_path = Path(eval_dir)
    results_file = eval_path / "evaluation_results.json"
    
    if not results_file.exists():
        print("⚠️  Evaluation results not found")
        return
    
    with open(results_file, 'r') as f:
        results = json.load(f)
    
    print("\n" + "="*60)
    print("📈 EVALUATION RESULTS SUMMARY")
    print("="*60)
    
    print(f"Dataset: {results.get('dataset', 'test')}")
    print(f"Number of samples: {results.get('num_samples', 'N/A')}")
    
    print("\n🎯 Primary Metrics:")
    print(f"  R² Score:     {results.get('r2', 0):.4f}")
    print(f"  RMSE:         {results.get('rmse', 0):.4f}")
    print(f"  MAE:          {results.get('mae', 0):.4f}")
    
    print("\n📊 Secondary Metrics:")
    print(f"  Pearson:      {results.get('pearson', 0):.4f}")
    print(f"  Spearman:     {results.get('spearman', 0):.4f}")
    
    print("\n✅ Full results saved to:", eval_dir)


def print_workflow_summary(start_time):
    """Print final workflow summary"""
    total_time = time.time() - start_time
    
    print("\n" + "="*60)
    print("🎉 COMPLETE TEST WORKFLOW FINISHED")
    print("="*60)
    
    print(f"Total execution time: {timedelta(seconds=int(total_time))}")
    
    print("\n📁 Output locations:")
    print("  • Data: data/test_100/")
    print("  • Structure cache: cache/structures_test_100/")
    print("  • Training outputs: outputs/test_100/")
    print("  • Evaluation results: outputs/test_100/evaluation_*/")
    
    print("\n📊 Next steps:")
    print("  1. Review training logs: outputs/test_100/*/training.log")
    print("  2. Check training curves: outputs/test_100/*/plots/")
    print("  3. Analyze predictions: outputs/test_100/evaluation_*/predictions_detailed.csv")
    print("  4. View evaluation plots: outputs/test_100/evaluation_*/plots/")
    
    print("\n✅ Workflow completed successfully!")


def main():
    parser = argparse.ArgumentParser(
        description="Run complete test workflow with 100 sequences"
    )
    
    parser.add_argument(
        "--num-samples",
        type=int,
        default=100,
        help="Number of samples to use"
    )
    
    parser.add_argument(
        "--skip-data-prep",
        action="store_true",
        help="Skip data preparation step"
    )
    
    parser.add_argument(
        "--skip-structure",
        action="store_true",
        help="Skip structure precomputation"
    )
    
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="Skip training step"
    )
    
    parser.add_argument(
        "--skip-evaluation",
        action="store_true",
        help="Skip evaluation step"
    )
    
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force regeneration of existing data"
    )
    
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Resume training from checkpoint"
    )
    
    parser.add_argument(
        "--config",
        type=str,
        default="configs/test_100_config.yaml",
        help="Configuration file to use"
    )
    
    args = parser.parse_args()
    
    # Start timer
    start_time = time.time()
    
    print("\n" + "="*60)
    print("🚀 STARTING COMPLETE TEST WORKFLOW")
    print("="*60)
    print(f"Configuration: {args.config}")
    print(f"Number of samples: {args.num_samples}")
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Check environment
    check_environment()
    
    # Step 1: Prepare data
    if not args.skip_data_prep:
        prepare_data(args.num_samples, args.force)
    else:
        print("\n⏭️  Skipping data preparation")
    
    # Step 2: Precompute structures
    if not args.skip_structure:
        precompute_structures(args.force)
    else:
        print("\n⏭️  Skipping structure precomputation")
    
    # Step 3: Train model
    if not args.skip_training:
        train_model(args.config, args.resume)
    else:
        print("\n⏭️  Skipping model training")
    
    # Step 4: Evaluate model
    if not args.skip_evaluation:
        evaluate_model()
    else:
        print("\n⏭️  Skipping model evaluation")
    
    # Print summary
    print_workflow_summary(start_time)


if __name__ == "__main__":
    main()