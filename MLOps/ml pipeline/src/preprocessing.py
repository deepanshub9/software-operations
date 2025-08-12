"""
Data Preprocessing Module

This module handles data cleaning, transformation, and preparation for ML models.
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
from typing import Tuple, Optional, List
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataPreprocessor:
    """Class to handle data preprocessing operations"""
    
    def __init__(self, processed_data_dir: str = "data/processed"):
        """
        Initialize DataPreprocessor
        
        Args:
            processed_data_dir: Directory to store processed data
        """
        self.processed_data_dir = Path(processed_data_dir)
        self.processed_data_dir.mkdir(parents=True, exist_ok=True)
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean the raw data
        
        Args:
            df: Raw DataFrame
            
        Returns:
            Cleaned DataFrame
        """
        logger.info("Starting data cleaning")
        df_clean = df.copy()
        
        # Remove duplicates
        initial_shape = df_clean.shape
        df_clean = df_clean.drop_duplicates()
        if df_clean.shape[0] < initial_shape[0]:
            logger.info(f"Removed {initial_shape[0] - df_clean.shape[0]} duplicate rows")
        
        # Get numeric columns for later use
        numeric_columns = df_clean.select_dtypes(include=[np.number]).columns
        
        # Handle missing values
        missing_count = df_clean.isnull().sum().sum()
        if missing_count > 0:
            logger.info(f"Found {missing_count} missing values")
            
            # Fill numeric columns with median
            for col in numeric_columns:
                if df_clean[col].isnull().any():
                    median_val = df_clean[col].median()
                    df_clean[col].fillna(median_val, inplace=True)
                    logger.info(f"Filled missing values in {col} with median: {median_val}")
            
            # Fill categorical columns with mode
            categorical_columns = df_clean.select_dtypes(include=['object']).columns
            for col in categorical_columns:
                if df_clean[col].isnull().any():
                    mode_val = df_clean[col].mode()[0] if not df_clean[col].mode().empty else 'Unknown'
                    df_clean[col].fillna(mode_val, inplace=True)
                    logger.info(f"Filled missing values in {col} with mode: {mode_val}")
        
        # Remove outliers using IQR method for numeric columns
        for col in numeric_columns:
            Q1 = df_clean[col].quantile(0.25)
            Q3 = df_clean[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outliers = df_clean[(df_clean[col] < lower_bound) | (df_clean[col] > upper_bound)]
            if len(outliers) > 0:
                logger.info(f"Found {len(outliers)} outliers in {col}, capping them")
                df_clean[col] = df_clean[col].clip(lower=lower_bound, upper=upper_bound)
        
        logger.info(f"Data cleaning completed. Final shape: {df_clean.shape}")
        return df_clean
    
    def encode_categorical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Encode categorical features
        
        Args:
            df: DataFrame with categorical features
            
        Returns:
            DataFrame with encoded features
        """
        logger.info("Encoding categorical features")
        df_encoded = df.copy()
        
        categorical_columns = df_encoded.select_dtypes(include=['object']).columns
        categorical_columns = [col for col in categorical_columns if col != 'target_name']  # Exclude target
        
        for col in categorical_columns:
            if df_encoded[col].nunique() <= 10:  # One-hot encode if few categories
                dummies = pd.get_dummies(df_encoded[col], prefix=col, drop_first=True)
                df_encoded = pd.concat([df_encoded, dummies], axis=1)
                df_encoded.drop(col, axis=1, inplace=True)
                logger.info(f"One-hot encoded {col}")
            else:  # Label encode if many categories
                df_encoded[col] = self.label_encoder.fit_transform(df_encoded[col].astype(str))
                logger.info(f"Label encoded {col}")
        
        return df_encoded
    
    def normalize_features(self, df: pd.DataFrame, fit_scaler: bool = True) -> pd.DataFrame:
        """
        Normalize numerical features
        
        Args:
            df: DataFrame with numerical features
            fit_scaler: Whether to fit the scaler (True for training data)
            
        Returns:
            DataFrame with normalized features
        """
        logger.info("Normalizing numerical features")
        df_normalized = df.copy()
        
        # Get numerical columns (excluding target columns)
        numerical_columns = df_normalized.select_dtypes(include=[np.number]).columns
        feature_columns = [col for col in numerical_columns if not col.startswith('target')]
        
        if feature_columns:
            if fit_scaler:
                df_normalized[feature_columns] = self.scaler.fit_transform(df_normalized[feature_columns])
                logger.info("Fitted and transformed features with StandardScaler")
            else:
                df_normalized[feature_columns] = self.scaler.transform(df_normalized[feature_columns])
                logger.info("Transformed features with existing scaler")
        
        return df_normalized
    
    def split_data(self, df: pd.DataFrame, target_column: str = 'target', 
                   test_size: float = 0.2, random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Split data into training and testing sets
        
        Args:
            df: Preprocessed DataFrame
            target_column: Name of the target column
            test_size: Proportion of data for testing
            random_state: Random state for reproducibility
            
        Returns:
            X_train, X_test, y_train, y_test
        """
        logger.info(f"Splitting data with test_size={test_size}")
        
        # Separate features and target
        X = df.drop([target_column], axis=1)
        if 'target_name' in X.columns:
            X = X.drop(['target_name'], axis=1)  # Remove target name if present
        y = df[target_column]
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        logger.info(f"Training set shape: {X_train.shape}")
        logger.info(f"Testing set shape: {X_test.shape}")
        
        return X_train, X_test, y_train, y_test
    
    def save_processed_data(self, X_train: pd.DataFrame, X_test: pd.DataFrame, 
                           y_train: pd.Series, y_test: pd.Series) -> dict:
        """
        Save processed data to files
        
        Args:
            X_train, X_test, y_train, y_test: Split datasets
            
        Returns:
            Dictionary with file paths
        """
        logger.info("Saving processed data")
        
        file_paths = {}
        
        # Save training data
        train_file = self.processed_data_dir / "train_features.csv"
        X_train.to_csv(train_file, index=False)
        file_paths['X_train'] = str(train_file)
        
        train_target_file = self.processed_data_dir / "train_target.csv"
        y_train.to_csv(train_target_file, index=False)
        file_paths['y_train'] = str(train_target_file)
        
        # Save testing data
        test_file = self.processed_data_dir / "test_features.csv"
        X_test.to_csv(test_file, index=False)
        file_paths['X_test'] = str(test_file)
        
        test_target_file = self.processed_data_dir / "test_target.csv"
        y_test.to_csv(test_target_file, index=False)
        file_paths['y_test'] = str(test_target_file)
        
        logger.info("Processed data saved successfully")
        return file_paths
    
    def preprocess_pipeline(self, df: pd.DataFrame, target_column: str = 'target') -> dict:
        """
        Complete preprocessing pipeline
        
        Args:
            df: Raw DataFrame
            target_column: Name of the target column
            
        Returns:
            Dictionary with processed data and file paths
        """
        logger.info("Starting preprocessing pipeline")
        
        # Step 1: Clean data
        df_clean = self.clean_data(df)
        
        # Step 2: Encode categorical features
        df_encoded = self.encode_categorical_features(df_clean)
        
        # Step 3: Normalize features
        df_normalized = self.normalize_features(df_encoded, fit_scaler=True)
        
        # Step 4: Split data
        X_train, X_test, y_train, y_test = self.split_data(df_normalized, target_column)
        
        # Step 5: Save processed data
        file_paths = self.save_processed_data(X_train, X_test, y_train, y_test)
        
        logger.info("Preprocessing pipeline completed successfully")
        
        return {
            'X_train': X_train,
            'X_test': X_test,
            'y_train': y_train,
            'y_test': y_test,
            'file_paths': file_paths
        }

def main():
    """Main function to demonstrate data preprocessing"""
    # Load raw data (assuming it exists from data ingestion)
    raw_data_file = "data/raw/iris_dataset.csv"
    
    if Path(raw_data_file).exists():
        df = pd.read_csv(raw_data_file)
        print(f"Loaded raw data with shape: {df.shape}")
        
        # Initialize preprocessor
        preprocessor = DataPreprocessor()
        
        # Run preprocessing pipeline
        results = preprocessor.preprocess_pipeline(df)
        
        print("\nPreprocessing completed!")
        print(f"Training features shape: {results['X_train'].shape}")
        print(f"Testing features shape: {results['X_test'].shape}")
        print(f"Files saved to: {results['file_paths']}")
        
    else:
        print(f"Raw data file not found: {raw_data_file}")
        print("Please run data_ingestion.py first")

if __name__ == "__main__":
    main()
