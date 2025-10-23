#!/bin/bash

# Launch optimization experiments V2 with simplified configs
echo "=========================================="
echo "Starting eSol Optimization Experiments V2"
echo "Date: $(date)"
echo "=========================================="

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

LOG_DIR="logs/optimization_v2"
mkdir -p $LOG_DIR

# Kill any existing processes
echo "Cleaning up old processes..."
for pid_file in logs/optimization_experiments/*.pid; do
    if [ -f "$pid_file" ]; then
        pid=$(cat $pid_file)
        if ps -p $pid > /dev/null 2>&1; then
            echo "Killing old process $pid"
            kill -9 $pid 2>/dev/null
        fi
    fi
done

# Launch experiments
echo ""
echo "=== Launching Optimization Experiments V2 ==="

# GPU 2: Architecture optimization (4-layer denoiser)
echo "Starting GPU 2: Architecture optimization..."
CUDA_VISIBLE_DEVICES=2 nohup python scripts/train_solubility.py \
    --config configs/gpu2_arch_opt_v2.yaml \
    > ${LOG_DIR}/gpu2_arch_opt.log 2>&1 &
echo "GPU 2 PID: $!"

sleep 3

# GPU 4: Data optimization (strong regularization)
echo "Starting GPU 4: Data optimization..."
CUDA_VISIBLE_DEVICES=4 nohup python scripts/train_solubility.py \
    --config configs/gpu4_data_opt_v2.yaml \
    > ${LOG_DIR}/gpu4_data_opt.log 2>&1 &
echo "GPU 4 PID: $!"

sleep 3

# GPU 5: Training optimization (50 epochs)
echo "Starting GPU 5: Training optimization..."
CUDA_VISIBLE_DEVICES=5 nohup python scripts/train_solubility.py \
    --config configs/gpu5_train_opt_v2.yaml \
    > ${LOG_DIR}/gpu5_train_opt.log 2>&1 &
echo "GPU 5 PID: $!"

echo ""
echo "=========================================="
echo "All experiments launched!"
echo ""
echo "Monitor with:"
echo "  tail -f ${LOG_DIR}/*.log"
echo ""
echo "Check GPU usage:"
echo "  nvidia-smi -l 1"
echo "=========================================="