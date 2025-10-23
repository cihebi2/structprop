#!/bin/bash
# Parallel structure prediction using GPUs 1, 2, 3, 5

echo "============================================"
echo "Starting Parallel Structure Prediction"
echo "Using GPUs: 1, 2, 3, 5"
echo "Time: $(date)"
echo "============================================"

# Configuration
CSV_FILE="data/all_sequences.csv"
CACHE_DIR="cache/structures_all"
TOTAL_SEQUENCES=2679

# Calculate ranges for each GPU (roughly equal distribution)
# GPU 1: 0-670 (670 sequences)
# GPU 2: 670-1340 (670 sequences)
# GPU 3: 1340-2010 (670 sequences) 
# GPU 5: 2010-2679 (669 sequences)

# Create cache directory
mkdir -p $CACHE_DIR

# Function to run prediction on a specific GPU
run_gpu() {
    local gpu_id=$1
    local start=$2
    local end=$3
    
    echo "Starting GPU $gpu_id: sequences $start-$end"
    
    CUDA_VISIBLE_DEVICES=$gpu_id python scripts/precompute_structures_parallel.py \
        --csv $CSV_FILE \
        --cache-dir $CACHE_DIR \
        --start-idx $start \
        --end-idx $end \
        --gpu-id $gpu_id \
        --device cuda \
        --checkpoint-interval 10 \
        > logs/gpu${gpu_id}_prediction.log 2>&1 &
    
    echo "GPU $gpu_id process started (PID: $!)"
}

# Create log directory
mkdir -p logs

# Start all GPU processes
run_gpu 1 0 670
run_gpu 2 670 1340
run_gpu 3 1340 2010
run_gpu 5 2010 2679

echo ""
echo "All GPU processes started!"
echo "Monitor progress with: python scripts/monitor_parallel_prediction.py --cache-dir $CACHE_DIR"
echo "Check individual logs in: logs/gpu*_prediction.log"
echo ""

# Wait for all background processes to complete
echo "Waiting for all processes to complete..."
wait

echo ""
echo "============================================"
echo "All processes completed!"
echo "Time: $(date)"
echo "============================================"

# Show final statistics
echo ""
echo "Checking final statistics..."
python -c "
import json
from pathlib import Path

cache_dir = Path('$CACHE_DIR')
total_processed = 0
total_failed = 0

for gpu_id in [1, 2, 3, 5]:
    progress_file = cache_dir / f'progress_gpu{gpu_id}.json'
    if progress_file.exists():
        with open(progress_file) as f:
            data = json.load(f)
            processed = len(data.get('processed_indices', []))
            failed = len(data.get('failed_sequences', []))
            total_processed += processed
            total_failed += failed
            print(f'GPU {gpu_id}: {processed} processed, {failed} failed')

print(f'\\nTotal: {total_processed} processed, {total_failed} failed')
print(f'Success rate: {(total_processed-total_failed)/total_processed*100:.1f}%' if total_processed > 0 else 'N/A')
"