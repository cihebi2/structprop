#!/bin/bash

# Quick start script for solubility regression training

echo "========================================"
echo "StructDiff Solubility Regression Training"
echo "========================================"

# Check if data files exist
if [ ! -f "data/eSol_train.csv" ] || [ ! -f "data/eSol_test.csv" ]; then
    echo "Error: eSol data files not found in data/ directory"
    echo "Please ensure data/eSol_train.csv and data/eSol_test.csv exist"
    exit 1
fi

# Create output directory
mkdir -p outputs/solubility

# Training options
TRAINING_MODE=${1:-"full"}  # "full", "lightweight", or "baseline"

echo "Training mode: $TRAINING_MODE"

case $TRAINING_MODE in
    "baseline")
        echo "Training baseline model (without diffusion)..."
        # Create baseline config by modifying the main config
        cat configs/solubility_diffusion.yaml | sed 's/use_diffusion: true/use_diffusion: false/' > configs/solubility_baseline.yaml
        python scripts/train_solubility.py --config configs/solubility_baseline.yaml
        ;;
    
    "lightweight")
        echo "Training lightweight diffusion model..."
        # Create lightweight config
        cat configs/solubility_diffusion.yaml | sed 's/use_lightweight_diffusion: false/use_lightweight_diffusion: true/' > configs/solubility_lightweight.yaml
        python scripts/train_solubility.py --config configs/solubility_lightweight.yaml
        ;;
    
    "full")
        echo "Training full diffusion-enhanced model..."
        python scripts/train_solubility.py --config configs/solubility_diffusion.yaml
        ;;
    
    *)
        echo "Unknown training mode: $TRAINING_MODE"
        echo "Usage: ./run_solubility_training.sh [baseline|lightweight|full]"
        exit 1
        ;;
esac

echo "Training completed! Check outputs/solubility for results."