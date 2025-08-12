"""
Test Data Ingestion Module
"""

import pytest
import pandas as pd
import tempfile
import os
from pathlib import Path
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from data_ingestion import DataIngestion

class TestDataIngestion:
    """Test cases for DataIngestion class"""
    
    def setup_method(self):
        """Setup test environment"""
        self.temp_dir = tempfile.mkdtemp()
        self.ingestion = DataIngestion(data_dir=self.temp_dir)
    
    def test_initialization(self):
        """Test DataIngestion initialization"""
        assert self.ingestion.data_dir.exists()
        assert str(self.ingestion.data_dir) == self.temp_dir
    
    def test_download_sample_data(self):
        """Test sample data creation"""
        data_file = self.ingestion.download_sample_data()
        
        # Check if file exists
        assert os.path.exists(data_file)
        
        # Check if file contains data
        df = pd.read_csv(data_file)
        assert not df.empty
        assert df.shape[0] > 0
        assert df.shape[1] > 0
    
    def test_load_data(self):
        """Test data loading"""
        # Create sample data first
        data_file = self.ingestion.download_sample_data()
        
        # Load data
        df = self.ingestion.load_data(data_file)
        
        # Verify data
        assert isinstance(df, pd.DataFrame)
        assert not df.empty
        assert 'target' in df.columns
    
    def test_validate_data(self):
        """Test data validation"""
        # Create sample data
        data_file = self.ingestion.download_sample_data()
        df = self.ingestion.load_data(data_file)
        
        # Validate data
        is_valid = self.ingestion.validate_data(df)
        assert is_valid is True
    
    def test_validate_empty_data(self):
        """Test validation with empty data"""
        empty_df = pd.DataFrame()
        
        with pytest.raises(ValueError):
            self.ingestion.validate_data(empty_df)
    
    def teardown_method(self):
        """Cleanup test environment"""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
