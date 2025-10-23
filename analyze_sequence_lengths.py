#!/usr/bin/env python3
"""
Analyze sequence length distribution in eSol dataset
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load datasets
train_df = pd.read_csv('data/eSol_train.csv')
test_df = pd.read_csv('data/eSol_test.csv')

# Calculate sequence lengths
train_df['seq_length'] = train_df['sequence'].str.len()
test_df['seq_length'] = test_df['sequence'].str.len()

# Combine for overall statistics
all_df = pd.concat([train_df, test_df])
all_df['seq_length'] = all_df['sequence'].str.len()

print("="*60)
print("SEQUENCE LENGTH ANALYSIS")
print("="*60)

print("\n📊 Overall Statistics:")
print(f"Total sequences: {len(all_df)}")
print(f"Mean length: {all_df['seq_length'].mean():.1f}")
print(f"Median length: {all_df['seq_length'].median():.1f}")
print(f"Std deviation: {all_df['seq_length'].std():.1f}")
print(f"Min length: {all_df['seq_length'].min()}")
print(f"Max length: {all_df['seq_length'].max()}")

print("\n📈 Percentiles:")
percentiles = [50, 75, 90, 95, 99, 99.5, 100]
for p in percentiles:
    val = np.percentile(all_df['seq_length'], p)
    print(f"  {p:5.1f}%: {val:6.0f}")

print("\n🔍 Sequences by length threshold:")
thresholds = [400, 512, 600, 700, 800, 900, 1000, 1024]
for thresh in thresholds:
    count = (all_df['seq_length'] <= thresh).sum()
    pct = count / len(all_df) * 100
    excluded = len(all_df) - count
    print(f"  ≤{thresh:4d}: {count:4d}/{len(all_df)} ({pct:5.1f}%) - excluded: {excluded:4d}")

print("\n📂 Training Set:")
print(f"Total: {len(train_df)}")
print(f"Mean: {train_df['seq_length'].mean():.1f}")
print(f"Max: {train_df['seq_length'].max()}")
for thresh in [512, 700, 1024]:
    count = (train_df['seq_length'] <= thresh).sum()
    pct = count / len(train_df) * 100
    print(f"  ≤{thresh}: {count}/{len(train_df)} ({pct:.1f}%)")

print("\n📂 Test Set:")
print(f"Total: {len(test_df)}")
print(f"Mean: {test_df['seq_length'].mean():.1f}")
print(f"Max: {test_df['seq_length'].max()}")
for thresh in [512, 700, 1024]:
    count = (test_df['seq_length'] <= thresh).sum()
    pct = count / len(test_df) * 100
    print(f"  ≤{thresh}: {count}/{len(test_df)} ({pct:.1f}%)")

# Create visualization
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

# Histogram
axes[0, 0].hist(all_df['seq_length'], bins=50, alpha=0.7, color='blue', edgecolor='black')
axes[0, 0].axvline(512, color='red', linestyle='--', label='512 (current)')
axes[0, 0].axvline(700, color='orange', linestyle='--', label='700 (suggested)')
axes[0, 0].axvline(1024, color='green', linestyle='--', label='1024 (max)')
axes[0, 0].set_xlabel('Sequence Length')
axes[0, 0].set_ylabel('Count')
axes[0, 0].set_title('Sequence Length Distribution')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# Cumulative distribution
sorted_lengths = np.sort(all_df['seq_length'])
cumulative = np.arange(1, len(sorted_lengths) + 1) / len(sorted_lengths) * 100
axes[0, 1].plot(sorted_lengths, cumulative, linewidth=2)
axes[0, 1].axvline(512, color='red', linestyle='--', label='512')
axes[0, 1].axvline(700, color='orange', linestyle='--', label='700')
axes[0, 1].axhline(95, color='gray', linestyle=':', alpha=0.5)
axes[0, 1].set_xlabel('Sequence Length')
axes[0, 1].set_ylabel('Cumulative %')
axes[0, 1].set_title('Cumulative Distribution')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# Box plot comparison
axes[1, 0].boxplot([train_df['seq_length'], test_df['seq_length']], 
                   labels=['Train', 'Test'])
axes[1, 0].axhline(512, color='red', linestyle='--', alpha=0.5)
axes[1, 0].set_ylabel('Sequence Length')
axes[1, 0].set_title('Train vs Test Distribution')
axes[1, 0].grid(True, alpha=0.3)

# Length vs Solubility
axes[1, 1].scatter(all_df['seq_length'], all_df['solubility'], alpha=0.3, s=10)
axes[1, 1].set_xlabel('Sequence Length')
axes[1, 1].set_ylabel('Solubility')
axes[1, 1].set_title('Length vs Solubility')
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('sequence_length_analysis.png', dpi=150, bbox_inches='tight')
print(f"\n📊 Plot saved to sequence_length_analysis.png")

# Recommendation
print("\n" + "="*60)
print("💡 RECOMMENDATION")
print("="*60)
if all_df['seq_length'].max() <= 700:
    recommended = 700
    coverage = (all_df['seq_length'] <= recommended).sum() / len(all_df) * 100
    print(f"Set max_length=700 to cover {coverage:.1f}% of sequences")
elif all_df['seq_length'].max() <= 1024:
    recommended = 1024
    coverage = (all_df['seq_length'] <= recommended).sum() / len(all_df) * 100
    print(f"Set max_length=1024 to cover {coverage:.1f}% of sequences")
else:
    print(f"Maximum sequence length ({all_df['seq_length'].max()}) exceeds 1024.")
    print(f"Consider using max_length=1024 and accepting some truncation.")

# Find optimal threshold for 95% coverage
optimal_95 = np.percentile(all_df['seq_length'], 95)
print(f"\nFor 95% coverage: max_length={int(optimal_95)}")
optimal_99 = np.percentile(all_df['seq_length'], 99)
print(f"For 99% coverage: max_length={int(optimal_99)}")
print(f"For 100% coverage: max_length={all_df['seq_length'].max()}")