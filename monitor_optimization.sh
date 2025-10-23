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

