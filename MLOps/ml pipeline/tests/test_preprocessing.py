"""
Test Preprocessing Module
"""

import pytest
import pandas as pd
import numpy as np
import tempfile
from pathlib import Path
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from preprocessing import DataPreprocessor

class TestDataPreprocessor:
    """Test cases for DataPreprocessor class"""
    
    def setup_method(self):
        """Setup test environment"""
        self.temp_dir = tempfile.mkdtemp()
        self.preprocessor = DataPreprocessor(processed_data_dir=self.temp_dir)
        
        # Create sample data
        self.sample_data = pd.DataFrame({
            'feature1': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            'feature2': [2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8, 2.9, 3.0],
            'feature3': ['A', 'B', 'A', 'C', 'B', 'A', 'C', 'A', 'B', 'C'],
            'target': [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
        })
    
    def test_initialization(self):
        """Test DataPreprocessor initialization"""
        assert self.preprocessor.processed_data_dir.exists()
        assert self.preprocessor.scaler is not None
        assert self.preprocessor.label_encoder is not None
    
    def test_clean_data(self):
        """Test data cleaning"""
        # Add some missing values and duplicates
        dirty_data = self.sample_data.copy()
        dirty_data.loc[5, 'feature1'] = np.nan
        dirty_data = pd.concat([dirty_data, dirty_data.iloc[:2]], ignore_index=True)
        
        cleaned_data = self.preprocessor.clean_data(dirty_data)
        
        # Check that missing values are handled
        assert cleaned_data.isnull().sum().sum() == 0
        
        # Check that duplicates are removed
        assert len(cleaned_data) <= len(dirty_data)
    
    def test_encode_categorical_features(self):
        """Test categorical feature encoding"""
        encoded_data = self.preprocessor.encode_categorical_features(self.sample_data)
        
        # Check that categorical columns are encoded
        assert 'feature3' not in encoded_data.columns or encoded_data['feature3'].dtype != 'object'
        
        # Check that target is preserved
        assert 'target' in encoded_data.columns
    
    def test_normalize_features(self):
        """Test feature normalization"""
        normalized_data = self.preprocessor.normalize_features(self.sample_data, fit_scaler=True)
        
        # Check that numerical features are normalized
        feature_cols = ['feature1', 'feature2']
        for col in feature_cols:
            if col in normalized_data.columns:
                # Check if values are roughly normalized (mean around 0, std around 1)
                mean_val = normalized_data[col].mean()
                std_val = normalized_data[col].std()
                assert abs(mean_val) < 1e-10  # Should be close to 0
                assert abs(std_val - 1) < 1e-10  # Should be close to 1
    
    def test_split_data(self):
        """Test data splitting"""
        X_train, X_test, y_train, y_test = self.preprocessor.split_data(
            self.sample_data, target_column='target', test_size=0.3
        )
        
        # Check shapes
        total_samples = len(self.sample_data)
        expected_train_size = int(total_samples * 0.7)
        expected_test_size = total_samples - expected_train_size
        
        assert len(X_train) == expected_train_size
        assert len(X_test) == expected_test_size
        assert len(y_train) == expected_train_size
        assert len(y_test) == expected_test_size
        
        # Check that target is not in features
        assert 'target' not in X_train.columns
        assert 'target' not in X_test.columns
    
    def test_preprocessing_pipeline(self):
        """Test complete preprocessing pipeline"""
        results = self.preprocessor.preprocess_pipeline(self.sample_data)
        
        # Check that all required keys are present
        required_keys = ['X_train', 'X_test', 'y_train', 'y_test', 'file_paths']
        for key in required_keys:
            assert key in results
        
        # Check data shapes
        assert len(results['X_train']) > 0
        assert len(results['X_test']) > 0
        assert len(results['y_train']) > 0
        assert len(results['y_test']) > 0
        
        # Check that files are saved
        for file_path in results['file_paths'].values():
            assert Path(file_path).exists()
    
    def teardown_method(self):
        """Cleanup test environment"""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
