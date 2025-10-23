#!/usr/bin/env python3
"""
Merge all sequence data files for parallel processing
"""

import pandas as pd
import os
from pathlib import Path

def merge_sequence_files():
    """Merge train and test CSV files into one"""
    
    # Read data files
    print("Reading data files...")
    train_df = pd.read_csv('data/eSol_train.csv')
    test_df = pd.read_csv('data/eSol_test.csv')
    
    print(f"Train samples: {len(train_df)}")
    print(f"Test samples: {len(test_df)}")
    
    # Add source column
    train_df['source'] = 'train'
    test_df['source'] = 'test'
    
    # Merge dataframes
    all_df = pd.concat([train_df, test_df], ignore_index=True)
    
    # Reset index to ensure continuous numbering
    all_df.reset_index(drop=True, inplace=True)
    
    print(f"Total samples: {len(all_df)}")
    
    # Save merged file
    output_path = 'data/all_sequences.csv'
    all_df.to_csv(output_path, index=False)
    print(f"Saved to: {output_path}")
    
    # Print statistics
    print("\n=== Statistics ===")
    print(f"Sequence length range: {all_df['sequence'].str.len().min()} - {all_df['sequence'].str.len().max()}")
    print(f"Mean sequence length: {all_df['sequence'].str.len().mean():.1f}")
    print(f"Solubility range: {all_df['solubility'].min():.3f} - {all_df['solubility'].max():.3f}")
    
    return all_df

if __name__ == "__main__":
    merge_sequence_files()