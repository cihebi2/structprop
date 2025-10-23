#!/bin/bash

# Optimized training launcher for R² and RMSE optimization
# Usage: ./launch_optimized_training.sh [start|stop|status]

set -e

# Color codes
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Configuration
GPU_CONFIGS=(
    "2:configs/gpu2_rmse_optimized.yaml"
    "3:configs/gpu3_r2_optimized.yaml"
    "4:configs/gpu4_balanced.yaml"
    "5:configs/gpu5_experiments.yaml"
)

PID_DIR="outputs/pids"
LOG_DIR="outputs/logs"

# Create directories if they don't exist
mkdir -p $PID_DIR
mkdir -p $LOG_DIR

function print_header() {
    echo "=========================================="
    echo "Optimized R²/RMSE Training Launcher"
    echo "Date: $(date)"
    echo "=========================================="
    echo ""
}

function launch_training() {
    local gpu_id=$1
    local config_file=$2
    local exp_name=$(basename $config_file .yaml)
    
    echo -e "${BLUE}Launching training on GPU $gpu_id with config: $config_file${NC}"
    
    # Launch training in background
    CUDA_VISIBLE_DEVICES=$gpu_id python train_optimized.py \
        --config "$config_file" \
        > "$LOG_DIR/gpu_${gpu_id}_${exp_name}.log" 2>&1 &
    
    local pid=$!
    echo $pid > "$PID_DIR/gpu_${gpu_id}.pid"
    
    echo -e "${GREEN}Started training on GPU $gpu_id (PID: $pid)${NC}"
}

function stop_training() {
    local gpu_id=$1
    local pid_file="$PID_DIR/gpu_${gpu_id}.pid"
    
    if [ -f "$pid_file" ]; then
        local pid=$(cat "$pid_file")
        if kill -0 $pid 2>/dev/null; then
            kill $pid
            echo -e "${YELLOW}Stopped training on GPU $gpu_id (PID: $pid)${NC}"
        else
            echo -e "${YELLOW}Process on GPU $gpu_id already stopped${NC}"
        fi
        rm -f "$pid_file"
    else
        echo -e "${YELLOW}No training found on GPU $gpu_id${NC}"
    fi
}

function check_status() {
    local gpu_id=$1
    local pid_file="$PID_DIR/gpu_${gpu_id}.pid"
    
    if [ -f "$pid_file" ]; then
        local pid=$(cat "$pid_file")
        if kill -0 $pid 2>/dev/null; then
            echo -e "${GREEN}GPU $gpu_id: Running (PID: $pid)${NC}"
            
            # Check latest log output
            local log_file=$(ls -t "$LOG_DIR/gpu_${gpu_id}_"*.log 2>/dev/null | head -1)
            if [ -f "$log_file" ]; then
                echo "  Latest output:"
                tail -n 3 "$log_file" | sed 's/^/    /'
            fi
        else
            echo -e "${RED}GPU $gpu_id: Process died (PID: $pid)${NC}"
            rm -f "$pid_file"
        fi
    else
        echo -e "${YELLOW}GPU $gpu_id: Not running${NC}"
    fi
}

function monitor_progress() {
    while true; do
        clear
        print_header
        echo -e "${BLUE}Training Status:${NC}"
        echo ""
        
        for config in "${GPU_CONFIGS[@]}"; do
            IFS=':' read -r gpu_id config_file <<< "$config"
            check_status $gpu_id
            echo ""
        done
        
        echo "=========================================="
        echo -e "${BLUE}GPU Memory Usage:${NC}"
        nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu \
            --format=csv,noheader,nounits | \
            awk -F', ' '{printf "  GPU %s: %5s MiB / %5s MiB (%3s %% util)\n", $1, $3, $4, $5}'
        
        echo ""
        echo "Press Ctrl+C to stop monitoring (training will continue)"
        sleep 30
    done
}

function start_all() {
    echo -e "${BLUE}Starting optimized training on all GPUs...${NC}"
    
    for config in "${GPU_CONFIGS[@]}"; do
        IFS=':' read -r gpu_id config_file <<< "$config"
        
        # Check if config exists
        if [ ! -f "$config_file" ]; then
            echo -e "${RED}Error: Config file not found: $config_file${NC}"
            continue
        fi
        
        # Stop any existing training
        stop_training $gpu_id 2>/dev/null || true
        
        # Launch new training
        launch_training $gpu_id $config_file
        
        # Small delay between launches
        sleep 2
    done
    
    echo ""
    echo -e "${GREEN}All training processes started!${NC}"
    echo ""
    
    # Start monitoring
    echo -e "${BLUE}Starting monitoring (Ctrl+C to exit)...${NC}"
    sleep 3
    monitor_progress
}

function stop_all() {
    echo -e "${YELLOW}Stopping all training processes...${NC}"
    
    for config in "${GPU_CONFIGS[@]}"; do
        IFS=':' read -r gpu_id config_file <<< "$config"
        stop_training $gpu_id
    done
    
    echo -e "${GREEN}All training processes stopped${NC}"
}

function status_all() {
    print_header
    echo -e "${BLUE}Current Training Status:${NC}"
    echo ""
    
    for config in "${GPU_CONFIGS[@]}"; do
        IFS=':' read -r gpu_id config_file <<< "$config"
        check_status $gpu_id
        echo ""
    done
    
    echo "=========================================="
    echo -e "${BLUE}GPU Memory Status:${NC}"
    nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu \
        --format=csv,noheader,nounits | \
        awk -F', ' '{printf "  GPU %s: %5s MiB / %5s MiB (%3s %% util)\n", $1, $3, $4, $5}'
}

function show_results() {
    echo -e "${BLUE}Latest Results:${NC}"
    echo ""
    
    for config in "${GPU_CONFIGS[@]}"; do
        IFS=':' read -r gpu_id config_file <<< "$config"
        local exp_name=$(basename $config_file .yaml)
        
        echo -e "${GREEN}GPU $gpu_id ($exp_name):${NC}"
        
        # Find latest results file
        local results_file=$(find outputs -name "final_results.yaml" -path "*${exp_name}*" -type f 2>/dev/null | sort -r | head -1)
        
        if [ -f "$results_file" ]; then
            echo "  Results from: $results_file"
            grep -E "(r2|rmse):" "$results_file" | head -4 | sed 's/^/    /'
        else
            echo "  No results yet"
        fi
        echo ""
    done
}

# Main execution
print_header

case "${1:-status}" in
    start)
        start_all
        ;;
    stop)
        stop_all
        ;;
    status)
        status_all
        ;;
    monitor)
        monitor_progress
        ;;
    results)
        show_results
        ;;
    *)
        echo "Usage: $0 {start|stop|status|monitor|results}"
        echo ""
        echo "  start   - Start training on all configured GPUs"
        echo "  stop    - Stop all training processes"
        echo "  status  - Show current status of all training"
        echo "  monitor - Continuously monitor training progress"
        echo "  results - Show latest results from completed training"
        exit 1
        ;;
esac