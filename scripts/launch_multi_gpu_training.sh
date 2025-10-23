#!/bin/bash

# Multi-GPU Parallel Training Script for eSol Dataset
# Launches training on GPUs 2, 3, and 5 simultaneously

echo "=========================================="
echo "Multi-GPU Training Launcher"
echo "Date: $(date)"
echo "=========================================="

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to check if GPU is available
check_gpu() {
    local gpu_id=$1
    local mem_used=$(nvidia-smi --id=$gpu_id --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null)
    
    if [ -z "$mem_used" ]; then
        echo -e "${RED}GPU $gpu_id not found${NC}"
        return 1
    elif [ "$mem_used" -gt 1000 ]; then
        echo -e "${YELLOW}GPU $gpu_id is in use (${mem_used}MB used)${NC}"
        return 1
    else
        echo -e "${GREEN}GPU $gpu_id is available${NC}"
        return 0
    fi
}

# Function to launch training on a specific GPU
launch_training() {
    local gpu_id=$1
    local config_file=$2
    local experiment_name=$3
    local log_file=$4
    
    echo -e "${BLUE}Launching $experiment_name on GPU $gpu_id...${NC}"
    
    # Create output directory if it doesn't exist
    mkdir -p $(dirname "$log_file")
    
    # Launch training in background
    CUDA_VISIBLE_DEVICES=$gpu_id python train_5fold_cv.py \
        --config "$config_file" \
        2>&1 | tee "$log_file" &
    
    local pid=$!
    echo -e "${GREEN}Started $experiment_name (PID: $pid)${NC}"
    echo "$pid" > "outputs/.pid_gpu${gpu_id}"
    
    return 0
}

# Function to monitor training progress
monitor_progress() {
    echo -e "\n${BLUE}Monitoring training progress...${NC}"
    echo "Press Ctrl+C to stop monitoring (training will continue)"
    
    while true; do
        clear
        echo "=========================================="
        echo "Training Status - $(date)"
        echo "=========================================="
        
        # GPU 2 status
        if [ -f "outputs/.pid_gpu2" ]; then
            pid=$(cat outputs/.pid_gpu2)
            if ps -p $pid > /dev/null; then
                echo -e "${GREEN}GPU 2: Running (PID: $pid)${NC}"
                tail -n 2 outputs/gpu2_optimized_training.log 2>/dev/null | grep -E "Epoch|loss" || echo "  Waiting for output..."
            else
                echo -e "${YELLOW}GPU 2: Completed${NC}"
            fi
        else
            echo -e "${RED}GPU 2: Not started${NC}"
        fi
        
        echo ""
        
        # GPU 3 status
        if [ -f "outputs/.pid_gpu3" ]; then
            pid=$(cat outputs/.pid_gpu3)
            if ps -p $pid > /dev/null; then
                echo -e "${GREEN}GPU 3: Running (PID: $pid)${NC}"
                tail -n 2 outputs/gpu3_medium_training.log 2>/dev/null | grep -E "Epoch|loss" || echo "  Waiting for output..."
            else
                echo -e "${YELLOW}GPU 3: Completed${NC}"
            fi
        else
            echo -e "${RED}GPU 3: Not started${NC}"
        fi
        
        echo ""
        
        # GPU 5 status
        if [ -f "outputs/.pid_gpu5" ]; then
            pid=$(cat outputs/.pid_gpu5)
            if ps -p $pid > /dev/null; then
                echo -e "${GREEN}GPU 5: Running (PID: $pid)${NC}"
                tail -n 2 outputs/gpu5_fast_training.log 2>/dev/null | grep -E "Epoch|loss" || echo "  Waiting for output..."
            else
                echo -e "${YELLOW}GPU 5: Completed${NC}"
            fi
        else
            echo -e "${RED}GPU 5: Not started${NC}"
        fi
        
        echo ""
        echo "=========================================="
        
        # Check GPU memory usage
        echo -e "${BLUE}GPU Memory Usage:${NC}"
        nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu \
            --format=csv,noheader | grep -E "^(2|3|5)," | \
            awk -F',' '{printf "  GPU %d: %s / %s (%s util)\n", $1, $3, $4, $5}'
        
        sleep 30
    done
}

# Function to stop all training
stop_all() {
    echo -e "\n${YELLOW}Stopping all training processes...${NC}"
    
    for gpu in 2 3 5; do
        if [ -f "outputs/.pid_gpu${gpu}" ]; then
            pid=$(cat "outputs/.pid_gpu${gpu}")
            if ps -p $pid > /dev/null; then
                echo -e "${YELLOW}Stopping GPU $gpu training (PID: $pid)${NC}"
                kill $pid 2>/dev/null
            fi
            rm -f "outputs/.pid_gpu${gpu}"
        fi
    done
    
    echo -e "${GREEN}All training processes stopped${NC}"
}

# Trap Ctrl+C to handle graceful shutdown
trap 'echo -e "\n${YELLOW}Monitoring stopped. Training continues in background.${NC}"; exit 0' INT

# Main execution
main() {
    # Parse command line arguments
    ACTION=${1:-"start"}
    
    case $ACTION in
        start)
            echo "Checking GPU availability..."
            
            # Check each GPU
            gpu2_available=false
            gpu3_available=false
            gpu5_available=false
            
            if check_gpu 2; then gpu2_available=true; fi
            if check_gpu 3; then gpu3_available=true; fi
            if check_gpu 5; then gpu5_available=true; fi
            
            # Launch training on available GPUs
            if [ "$gpu2_available" = true ]; then
                launch_training 2 \
                    "configs/gpu2_optimized.yaml" \
                    "GPU2_Optimized" \
                    "outputs/gpu2_optimized_training.log"
            fi
            
            if [ "$gpu3_available" = true ]; then
                launch_training 3 \
                    "configs/gpu3_medium.yaml" \
                    "GPU3_Medium" \
                    "outputs/gpu3_medium_training.log"
            fi
            
            if [ "$gpu5_available" = true ]; then
                launch_training 5 \
                    "configs/gpu5_fast.yaml" \
                    "GPU5_Fast" \
                    "outputs/gpu5_fast_training.log"
            fi
            
            # Wait a moment for processes to start
            sleep 5
            
            # Start monitoring
            monitor_progress
            ;;
            
        stop)
            stop_all
            ;;
            
        status)
            echo "Training Status:"
            for gpu in 2 3 5; do
                if [ -f "outputs/.pid_gpu${gpu}" ]; then
                    pid=$(cat "outputs/.pid_gpu${gpu}")
                    if ps -p $pid > /dev/null; then
                        echo -e "${GREEN}GPU $gpu: Running (PID: $pid)${NC}"
                    else
                        echo -e "${YELLOW}GPU $gpu: Completed${NC}"
                    fi
                else
                    echo -e "${RED}GPU $gpu: Not started${NC}"
                fi
            done
            ;;
            
        logs)
            # Show last 10 lines of each log
            echo -e "${BLUE}=== GPU 2 Log ===${NC}"
            tail -n 10 outputs/gpu2_optimized_training.log 2>/dev/null || echo "No log found"
            echo ""
            
            echo -e "${BLUE}=== GPU 3 Log ===${NC}"
            tail -n 10 outputs/gpu3_medium_training.log 2>/dev/null || echo "No log found"
            echo ""
            
            echo -e "${BLUE}=== GPU 5 Log ===${NC}"
            tail -n 10 outputs/gpu5_fast_training.log 2>/dev/null || echo "No log found"
            ;;
            
        *)
            echo "Usage: $0 {start|stop|status|logs}"
            echo "  start  - Start training on all available GPUs"
            echo "  stop   - Stop all training processes"
            echo "  status - Check status of training processes"
            echo "  logs   - Show recent log entries"
            exit 1
            ;;
    esac
}

# Run main function
main "$@"