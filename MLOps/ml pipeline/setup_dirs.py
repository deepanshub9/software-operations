"""
Setup script to create necessary directories for the MLOps pipeline
"""

import os
from pathlib import Path

def create_directories():
    """Create all necessary directories for the MLOps pipeline"""
    
    directories = [
        'data/raw',
        'data/processed', 
        'data/features',
        'models',
        'results',
        'logs',
        'metrics',
        'notebooks',
        'tests',
        'configs'
    ]
    
    print("Creating directory structure...")
    
    for directory in directories:
        dir_path = Path(directory)
        dir_path.mkdir(parents=True, exist_ok=True)
        print(f"✓ Created: {directory}")
    
    # Create empty __init__.py files for Python packages
    init_files = [
        'src/__init__.py',
        'tests/__init__.py'
    ]
    
    for init_file in init_files:
        init_path = Path(init_file)
        init_path.parent.mkdir(parents=True, exist_ok=True)
        init_path.touch(exist_ok=True)
        print(f"✓ Created: {init_file}")
    
    print("Directory structure created successfully!")

if __name__ == "__main__":
    create_directories()
