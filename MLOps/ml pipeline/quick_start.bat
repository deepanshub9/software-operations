@echo off
REM MLOps Pipeline Quick Start Script for Windows
REM This script sets up and runs the complete MLOps pipeline

echo ===================================
echo MLOps Pipeline Quick Start
echo ===================================

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo Error: Python is not installed
    pause
    exit /b 1
)

REM Check if pip is installed
pip --version >nul 2>&1
if errorlevel 1 (
    echo Error: pip is not installed
    pause
    exit /b 1
)

echo ✓ Python and pip are available

REM Install dependencies
echo Installing dependencies...
pip install -r requirements.txt

if errorlevel 1 (
    echo ✗ Failed to install dependencies
    pause
    exit /b 1
)

echo ✓ Dependencies installed successfully

REM Create necessary directories
echo Creating directory structure...
python setup_dirs.py

REM Initialize DVC (if not already initialized)
if not exist ".dvc" (
    echo Initializing DVC...
    dvc init --no-scm
    echo ✓ DVC initialized
) else (
    echo ✓ DVC already initialized
)

REM Run the complete pipeline
echo Running MLOps pipeline...
python pipeline.py --step full

if errorlevel 1 (
    echo ✗ Pipeline failed
    pause
    exit /b 1
)

echo.
echo ===================================
echo ✓ Pipeline completed successfully!
echo ===================================
echo.
echo Check the following directories for results:
echo - data/: Raw, processed, and engineered data
echo - models/: Trained machine learning models
echo - results/: Evaluation reports and visualizations
echo.
echo To run individual steps:
echo python pipeline.py --step ingestion
echo python pipeline.py --step preprocessing
echo python pipeline.py --step features
echo python pipeline.py --step models
echo python pipeline.py --step evaluation
echo.
echo To use DVC:
echo dvc repro        # Run the pipeline
echo dvc dag          # Show pipeline graph
echo dvc metrics show # Show model metrics

pause
