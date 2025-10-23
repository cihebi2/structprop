#!/bin/bash

# Launch optimization experiments on GPUs 2, 4, 5
# Based on training plan in docs/训练方案-2.md

echo "=========================================="
echo "Starting eSol Optimization Experiments"
echo "Date: $(date)"
echo "=========================================="

# Set environment
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

# Create log directory
LOG_DIR="logs/optimization_experiments"
mkdir -p $LOG_DIR

# Function to check GPU availability
check_gpu() {
    local gpu_id=$1
    if nvidia-smi -i $gpu_id &> /dev/null; then
        local gpu_mem=$(nvidia-smi -i $gpu_id --query-gpu=memory.free --format=csv,noheader,nounits)
        echo "GPU $gpu_id available with ${gpu_mem}MB free memory"
        return 0
    else
        echo "GPU $gpu_id not available"
        return 1
    fi
}

# Function to launch training
launch_training() {
    local gpu_id=$1
    local config=$2
    local exp_name=$3
    local log_file="${LOG_DIR}/${exp_name}_gpu${gpu_id}.log"
    
    echo "----------------------------------------"
    echo "Launching $exp_name on GPU $gpu_id"
    echo "Config: $config"
    echo "Log: $log_file"
    echo "----------------------------------------"
    
    CUDA_VISIBLE_DEVICES=$gpu_id nohup python scripts/train_solubility.py \
        --config $config \
        > $log_file 2>&1 &
    
    local pid=$!
    echo "Started process PID: $pid"
    echo "$pid" > "${LOG_DIR}/${exp_name}_gpu${gpu_id}.pid"
    
    # Wait a moment to check if process started successfully
    sleep 5
    if ps -p $pid > /dev/null; then
        echo "✓ $exp_name successfully started on GPU $gpu_id"
    else
        echo "✗ Failed to start $exp_name on GPU $gpu_id"
        echo "Check log file: $log_file"
    fi
}

# Main execution
echo ""
echo "=== Checking GPU Availability ==="
check_gpu 2
check_gpu 4
check_gpu 5

echo ""
echo "=== Launching Experiments ==="

# GPU 2: Architecture Optimization (ARCH-OPT)
if check_gpu 2; then
    launch_training 2 "configs/gpu2_arch_opt.yaml" "arch_opt"
else
    echo "Skipping GPU 2 - not available"
fi

# GPU 4: Data Optimization (DATA-OPT)
if check_gpu 4; then
    launch_training 4 "configs/gpu4_data_opt.yaml" "data_opt"
else
    echo "Skipping GPU 4 - not available"
fi

# GPU 5: Training Optimization (TRAIN-OPT)
if check_gpu 5; then
    launch_training 5 "configs/gpu5_train_opt.yaml" "train_opt"
else
    echo "Skipping GPU 5 - not available"
fi

echo ""
echo "=========================================="
echo "All experiments launched!"
echo "Monitor progress with:"
echo "  tail -f logs/optimization_experiments/*.log"
echo ""
echo "Check running processes:"
echo "  ps aux | grep train_esol_cv"
echo ""
echo "View GPU usage:"
echo "  watch -n 1 nvidia-smi"
echo "=========================================="

# Create monitoring script
cat > monitor_optimization.sh << 'EOF'
#!/bin/bash
# Monitor optimization experiments

echo "=== Optimization Experiment Status ==="
echo "Time: $(date)"
echo ""

# Check running processes
echo "Running processes:"
for pid_file in logs/optimization_experiments/*.pid; do
    if [ -f "$pid_file" ]; then
        pid=$(cat $pid_file)
        exp_name=$(basename $pid_file .pid)
        if ps -p $pid > /dev/null; then
            echo "  ✓ $exp_name (PID: $pid) - RUNNING"
        else
            echo "  ✗ $exp_name (PID: $pid) - STOPPED"
        fi
    fi
done

echo ""
echo "Latest log entries:"
echo "----------------------------------------"

# Show last 5 lines from each log
for log_file in logs/optimization_experiments/*.log; do
    if [ -f "$log_file" ]; then
        exp_name=$(basename $log_file .log)
        echo "[$exp_name]"
        tail -n 5 $log_file | grep -E "(Epoch|R2|RMSE|Loss|val_)" || echo "  No relevant metrics yet"
        echo ""
    fi
done

echo "----------------------------------------"
echo "GPU Usage:"
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv

EOF

chmod +x monitor_optimization.sh

echo ""
echo "Created monitoring script: ./monitor_optimization.sh"
echo "Run it to check experiment status"