"""
Data Ingestion Module

This module handles downloading and loading raw data for the ML pipeline.
"""

import os
import pandas as pd
import requests
import logging
from pathlib import Path
from typing import Optional

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataIngestion:
    """Class to handle data ingestion operations"""
    
    def __init__(self, data_dir: str = "data/raw"):
        """
        Initialize DataIngestion
        
        Args:
            data_dir: Directory to store raw data
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
    
    def download_sample_data(self, url: Optional[str] = None) -> str:
        """
        Download sample dataset or create a synthetic one
        
        Args:
            url: URL to download data from
            
        Returns:
            Path to the downloaded/created data file
        """
        data_file = self.data_dir / "iris_dataset.csv"
        
        if url:
            try:
                logger.info(f"Downloading data from {url}")
                response = requests.get(url)
                response.raise_for_status()
                
                with open(data_file, 'wb') as f:
                    f.write(response.content)
                    
                logger.info(f"Data downloaded successfully to {data_file}")
                
            except Exception as e:
                logger.error(f"Error downloading data: {e}")
                raise
        else:
            # Create synthetic Iris-like dataset for demonstration
            logger.info("Creating synthetic dataset")
            from sklearn.datasets import load_iris
            
            iris = load_iris()
            df = pd.DataFrame(iris.data, columns=iris.feature_names)
            df['target'] = iris.target
            df['target_name'] = df['target'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})
            
            df.to_csv(data_file, index=False)
            logger.info(f"Synthetic data created at {data_file}")
        
        return str(data_file)
    
    def load_data(self, file_path: str) -> pd.DataFrame:
        """
        Load data from file
        
        Args:
            file_path: Path to the data file
            
        Returns:
            Loaded DataFrame
        """
        try:
            logger.info(f"Loading data from {file_path}")
            
            if file_path.endswith('.csv'):
                df = pd.read_csv(file_path)
            elif file_path.endswith('.json'):
                df = pd.read_json(file_path)
            else:
                raise ValueError(f"Unsupported file format: {file_path}")
            
            logger.info(f"Data loaded successfully. Shape: {df.shape}")
            return df
            
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            raise
    
    def validate_data(self, df: pd.DataFrame) -> bool:
        """
        Validate the loaded data
        
        Args:
            df: DataFrame to validate
            
        Returns:
            True if validation passes
        """
        try:
            # Basic validation checks
            if df.empty:
                raise ValueError("Dataset is empty")
            
            if df.isnull().all().any():
                logger.warning("Found columns with all null values")
            
            logger.info("Data validation passed")
            return True
            
        except Exception as e:
            logger.error(f"Data validation failed: {e}")
            raise

def main():
    """Main function to demonstrate data ingestion"""
    # Initialize data ingestion
    ingestion = DataIngestion()
    
    # Download/create sample data
    data_file = ingestion.download_sample_data()
    
    # Load and validate data
    df = ingestion.load_data(data_file)
    ingestion.validate_data(df)
    
    # Display basic info
    print("\nDataset Info:")
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print("\nFirst 5 rows:")
    print(df.head())

if __name__ == "__main__":
    main()
