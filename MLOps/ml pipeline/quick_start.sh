#!/bin/bash

# MLOps Pipeline Quick Start Script
# This script sets up and runs the complete MLOps pipeline

echo "==================================="
echo "MLOps Pipeline Quick Start"
echo "==================================="

# Check if Python is installed
if ! command -v python &> /dev/null; then
    echo "Error: Python is not installed"
    exit 1
fi

# Check if pip is installed
if ! command -v pip &> /dev/null; then
    echo "Error: pip is not installed"
    exit 1
fi

echo "✓ Python and pip are available"

# Install dependencies
echo "Installing dependencies..."
pip install -r requirements.txt

if [ $? -eq 0 ]; then
    echo "✓ Dependencies installed successfully"
else
    echo "✗ Failed to install dependencies"
    exit 1
fi

# Create necessary directories
echo "Creating directory structure..."
python setup_dirs.py

# Initialize DVC (if not already initialized)
if [ ! -d ".dvc" ]; then
    echo "Initializing DVC..."
    dvc init --no-scm
    echo "✓ DVC initialized"
else
    echo "✓ DVC already initialized"
fi

# Run the complete pipeline
echo "Running MLOps pipeline..."
python pipeline.py --step full

if [ $? -eq 0 ]; then
    echo ""
    echo "==================================="
    echo "✓ Pipeline completed successfully!"
    echo "==================================="
    echo ""
    echo "Check the following directories for results:"
    echo "- data/: Raw, processed, and engineered data"
    echo "- models/: Trained machine learning models"
    echo "- results/: Evaluation reports and visualizations"
    echo ""
    echo "To run individual steps:"
    echo "python pipeline.py --step ingestion"
    echo "python pipeline.py --step preprocessing"
    echo "python pipeline.py --step features"
    echo "python pipeline.py --step models"
    echo "python pipeline.py --step evaluation"
    echo ""
    echo "To use DVC:"
    echo "dvc repro        # Run the pipeline"
    echo "dvc dag          # Show pipeline graph"
    echo "dvc metrics show # Show model metrics"
else
    echo "✗ Pipeline failed"
    exit 1
fi
