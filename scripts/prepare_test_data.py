#!/usr/bin/env python3
"""
Prepare test dataset with 100 sequences for complete workflow testing
"""

import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
import argparse
import json

def prepare_test_data(
    source_file: str,
    output_dir: str,
    num_samples: int = 100,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
    random_seed: int = 42,
    min_length: int = 50,
    max_length: int = 400
):
    """
    Prepare test dataset by sampling and splitting
    
    Args:
        source_file: Source CSV file path
        output_dir: Output directory for split datasets
        num_samples: Number of samples to use
        train_ratio: Training set ratio
        val_ratio: Validation set ratio
        test_ratio: Test set ratio
        random_seed: Random seed for reproducibility
        min_length: Minimum sequence length
        max_length: Maximum sequence length
    """
    print(f"=== Preparing Test Dataset with {num_samples} Sequences ===")
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Load source data
    print(f"Loading data from {source_file}...")
    df = pd.read_csv(source_file)
    print(f"Total samples in source: {len(df)}")
    
    # Filter by sequence length
    df['seq_length'] = df['sequence'].str.len()
    df_filtered = df[(df['seq_length'] >= min_length) & (df['seq_length'] <= max_length)]
    print(f"Samples after length filtering ({min_length}-{max_length}): {len(df_filtered)}")
    
    # Sample data with stratification by solubility ranges
    # Create solubility bins for stratified sampling
    df_filtered['solubility_bin'] = pd.qcut(df_filtered['solubility'], q=4, labels=['Low', 'Med-Low', 'Med-High', 'High'])
    
    # Sample ensuring representation from each bin
    if len(df_filtered) > num_samples:
        # Stratified sampling
        sampled_df = df_filtered.groupby('solubility_bin', group_keys=False).apply(
            lambda x: x.sample(min(len(x), num_samples // 4), random_state=random_seed)
        )
        
        # If we need more samples, add randomly
        if len(sampled_df) < num_samples:
            remaining = num_samples - len(sampled_df)
            remaining_df = df_filtered[~df_filtered.index.isin(sampled_df.index)]
            additional = remaining_df.sample(min(remaining, len(remaining_df)), random_state=random_seed)
            sampled_df = pd.concat([sampled_df, additional])
        
        # Trim if we have too many
        if len(sampled_df) > num_samples:
            sampled_df = sampled_df.sample(num_samples, random_state=random_seed)
    else:
        sampled_df = df_filtered
    
    # Remove the bin column
    sampled_df = sampled_df.drop('solubility_bin', axis=1)
    
    print(f"Selected {len(sampled_df)} samples")
    
    # Print statistics
    print("\n=== Dataset Statistics ===")
    print(f"Solubility range: [{sampled_df['solubility'].min():.3f}, {sampled_df['solubility'].max():.3f}]")
    print(f"Mean solubility: {sampled_df['solubility'].mean():.3f} ± {sampled_df['solubility'].std():.3f}")
    print(f"Sequence length range: [{sampled_df['seq_length'].min()}, {sampled_df['seq_length'].max()}]")
    print(f"Mean sequence length: {sampled_df['seq_length'].mean():.1f} ± {sampled_df['seq_length'].std():.1f}")
    
    # Split data
    print(f"\n=== Splitting Data ===")
    print(f"Split ratios - Train: {train_ratio:.0%}, Val: {val_ratio:.0%}, Test: {test_ratio:.0%}")
    
    # First split: train+val vs test
    train_val_df, test_df = train_test_split(
        sampled_df,
        test_size=test_ratio,
        random_state=random_seed,
        stratify=pd.qcut(sampled_df['solubility'], q=3, labels=False, duplicates='drop')
    )
    
    # Second split: train vs val
    val_size = val_ratio / (train_ratio + val_ratio)
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=val_size,
        random_state=random_seed,
        stratify=pd.qcut(train_val_df['solubility'], q=3, labels=False, duplicates='drop')
    )
    
    print(f"Train samples: {len(train_df)}")
    print(f"Val samples: {len(val_df)}")
    print(f"Test samples: {len(test_df)}")
    
    # Remove seq_length column before saving
    train_df = train_df.drop('seq_length', axis=1)
    val_df = val_df.drop('seq_length', axis=1)
    test_df = test_df.drop('seq_length', axis=1)
    
    # Save split datasets
    train_path = output_path / "train.csv"
    val_path = output_path / "val.csv"
    test_path = output_path / "test.csv"
    all_path = output_path / "all_100.csv"
    
    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)
    sampled_df.drop('seq_length', axis=1).to_csv(all_path, index=False)
    
    print(f"\n=== Files Saved ===")
    print(f"Training set: {train_path}")
    print(f"Validation set: {val_path}")
    print(f"Test set: {test_path}")
    print(f"All samples: {all_path}")
    
    # Save metadata
    metadata = {
        'num_samples': len(sampled_df),
        'train_samples': len(train_df),
        'val_samples': len(val_df),
        'test_samples': len(test_df),
        'split_ratios': {
            'train': train_ratio,
            'val': val_ratio,
            'test': test_ratio
        },
        'statistics': {
            'solubility': {
                'min': float(sampled_df['solubility'].min()),
                'max': float(sampled_df['solubility'].max()),
                'mean': float(sampled_df['solubility'].mean()),
                'std': float(sampled_df['solubility'].std())
            },
            'sequence_length': {
                'min': int(sampled_df['sequence'].str.len().min()),
                'max': int(sampled_df['sequence'].str.len().max()),
                'mean': float(sampled_df['sequence'].str.len().mean()),
                'std': float(sampled_df['sequence'].str.len().std())
            }
        },
        'random_seed': random_seed,
        'source_file': source_file
    }
    
    metadata_path = output_path / "metadata.json"
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"Metadata: {metadata_path}")
    
    # Print split statistics
    print("\n=== Split Statistics ===")
    for name, df_split in [('Train', train_df), ('Val', val_df), ('Test', test_df)]:
        print(f"\n{name} Set:")
        print(f"  Solubility: {df_split['solubility'].mean():.3f} ± {df_split['solubility'].std():.3f}")
        print(f"  Range: [{df_split['solubility'].min():.3f}, {df_split['solubility'].max():.3f}]")
        print(f"  Seq length: {df_split['sequence'].str.len().mean():.0f} ± {df_split['sequence'].str.len().std():.0f}")
    
    return metadata


def main():
    parser = argparse.ArgumentParser(description="Prepare test dataset with 100 sequences")
    parser.add_argument(
        "--source",
        type=str,
        default="data/eSol_train.csv",
        help="Source CSV file"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/test_100",
        help="Output directory"
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=100,
        help="Number of samples to use"
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.6,
        help="Training set ratio"
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.2,
        help="Validation set ratio"
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.2,
        help="Test set ratio"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed"
    )
    parser.add_argument(
        "--min-length",
        type=int,
        default=50,
        help="Minimum sequence length"
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=400,
        help="Maximum sequence length"
    )
    
    args = parser.parse_args()
    
    # Validate ratios
    total_ratio = args.train_ratio + args.val_ratio + args.test_ratio
    if abs(total_ratio - 1.0) > 0.001:
        print(f"Error: Split ratios must sum to 1.0 (current sum: {total_ratio})")
        sys.exit(1)
    
    # Prepare data
    prepare_test_data(
        source_file=args.source,
        output_dir=args.output_dir,
        num_samples=args.num_samples,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        random_seed=args.seed,
        min_length=args.min_length,
        max_length=args.max_length
    )
    
    print("\n✅ Dataset preparation complete!")


if __name__ == "__main__":
    main()