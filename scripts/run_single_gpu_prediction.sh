#!/bin/bash
# Single GPU structure prediction for efficiency

echo "============================================"
echo "Starting Single GPU Structure Prediction"
echo "Using GPU 4 (RTX 4090)"
echo "Time: $(date)"
echo "============================================"

# Configuration
CSV_FILE="data/all_sequences.csv"
CACHE_DIR="cache/structures_all"
TOTAL_SEQUENCES=2679

# Create directories
mkdir -p $CACHE_DIR
mkdir -p logs

echo ""
echo "Processing all $TOTAL_SEQUENCES sequences on GPU 4..."
echo ""

# Run on GPU 4 (which seems to be available and fast)
CUDA_VISIBLE_DEVICES=4 python scripts/precompute_structures.py \
    --csv $CSV_FILE \
    --cache-dir $CACHE_DIR \
    --device cuda \
    --checkpoint-interval 50 \
    --log-level INFO \
    2>&1 | tee logs/gpu4_prediction_full.log

echo ""
echo "============================================"
echo "Prediction completed!"
echo "Time: $(date)"
echo "============================================"