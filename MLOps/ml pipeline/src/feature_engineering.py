"""
Feature Engineering Module

This module handles feature creation, selection, and transformation for ML models.
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
from typing import List, Dict, Any
from sklearn.feature_selection import SelectKBest, f_classif, RFE
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA
from sklearn.preprocessing import PolynomialFeatures

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FeatureEngineer:
    """Class to handle feature engineering operations"""
    
    def __init__(self, features_dir: str = "data/features"):
        """
        Initialize FeatureEngineer
        
        Args:
            features_dir: Directory to store engineered features
        """
        self.features_dir = Path(features_dir)
        self.features_dir.mkdir(parents=True, exist_ok=True)
        self.feature_selector = None
        self.pca = None
        self.poly_features = None
    
    def create_statistical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create statistical features from existing numerical features
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with additional statistical features
        """
        logger.info("Creating statistical features")
        df_features = df.copy()
        
        # Get numerical columns
        numerical_columns = df_features.select_dtypes(include=[np.number]).columns
        feature_columns = [col for col in numerical_columns if not col.startswith('target')]
        
        if len(feature_columns) >= 2:
            # Create ratio features
            for i, col1 in enumerate(feature_columns):
                for col2 in feature_columns[i+1:]:
                    if df_features[col2].min() > 0:  # Avoid division by zero
                        ratio_name = f"{col1}_{col2}_ratio"
                        df_features[ratio_name] = df_features[col1] / df_features[col2]
            
            # Create sum and difference features
            for i, col1 in enumerate(feature_columns):
                for col2 in feature_columns[i+1:]:
                    sum_name = f"{col1}_{col2}_sum"
                    diff_name = f"{col1}_{col2}_diff"
                    df_features[sum_name] = df_features[col1] + df_features[col2]
                    df_features[diff_name] = df_features[col1] - df_features[col2]
            
            # Create product features
            for i, col1 in enumerate(feature_columns):
                for col2 in feature_columns[i+1:]:
                    product_name = f"{col1}_{col2}_product"
                    df_features[product_name] = df_features[col1] * df_features[col2]
        
        # Create squared features
        for col in feature_columns:
            squared_name = f"{col}_squared"
            df_features[squared_name] = df_features[col] ** 2
        
        # Create square root features (for positive values)
        for col in feature_columns:
            if df_features[col].min() >= 0:
                sqrt_name = f"{col}_sqrt"
                df_features[sqrt_name] = np.sqrt(df_features[col])
        
        logger.info(f"Created statistical features. New shape: {df_features.shape}")
        return df_features
    
    def create_polynomial_features(self, df: pd.DataFrame, degree: int = 2, 
                                 interaction_only: bool = False) -> pd.DataFrame:
        """
        Create polynomial features
        
        Args:
            df: Input DataFrame
            degree: Degree of polynomial features
            interaction_only: Whether to include interaction features only
            
        Returns:
            DataFrame with polynomial features
        """
        logger.info(f"Creating polynomial features with degree={degree}")
        
        # Get feature columns (exclude target)
        feature_columns = [col for col in df.columns if not col.startswith('target')]
        X_features = df[feature_columns]
        
        # Initialize polynomial features
        self.poly_features = PolynomialFeatures(
            degree=degree, 
            interaction_only=interaction_only,
            include_bias=False
        )
        
        # Transform features
        X_poly = self.poly_features.fit_transform(X_features)
        
        # Create column names
        poly_column_names = self.poly_features.get_feature_names_out(feature_columns)
        
        # Create DataFrame with polynomial features
        df_poly = pd.DataFrame(X_poly, columns=poly_column_names, index=df.index)
        
        # Add target columns back
        for col in df.columns:
            if col.startswith('target'):
                df_poly[col] = df[col]
        
        logger.info(f"Created polynomial features. New shape: {df_poly.shape}")
        return df_poly
    
    def create_binned_features(self, df: pd.DataFrame, bins: int = 5) -> pd.DataFrame:
        """
        Create binned features from continuous variables
        
        Args:
            df: Input DataFrame
            bins: Number of bins
            
        Returns:
            DataFrame with binned features
        """
        logger.info(f"Creating binned features with {bins} bins")
        df_binned = df.copy()
        
        # Get numerical columns
        numerical_columns = df_binned.select_dtypes(include=[np.number]).columns
        feature_columns = [col for col in numerical_columns if not col.startswith('target')]
        
        for col in feature_columns:
            binned_name = f"{col}_binned"
            df_binned[binned_name] = pd.cut(df_binned[col], bins=bins, labels=False)
        
        logger.info(f"Created binned features. New shape: {df_binned.shape}")
        return df_binned
    
    def select_features_univariate(self, X: pd.DataFrame, y: pd.Series, 
                                 k: int = 10) -> pd.DataFrame:
        """
        Select features using univariate statistical tests
        
        Args:
            X: Feature matrix
            y: Target vector
            k: Number of features to select
            
        Returns:
            DataFrame with selected features
        """
        logger.info(f"Selecting top {k} features using univariate selection")
        
        self.feature_selector = SelectKBest(score_func=f_classif, k=k)
        X_selected = self.feature_selector.fit_transform(X, y)
        
        # Get selected feature names
        selected_features = X.columns[self.feature_selector.get_support()]
        
        # Create DataFrame with selected features
        df_selected = pd.DataFrame(X_selected, columns=selected_features, index=X.index)
        
        logger.info(f"Selected features: {list(selected_features)}")
        return df_selected
    
    def select_features_rfe(self, X: pd.DataFrame, y: pd.Series, 
                           n_features: int = 10) -> pd.DataFrame:
        """
        Select features using Recursive Feature Elimination
        
        Args:
            X: Feature matrix
            y: Target vector
            n_features: Number of features to select
            
        Returns:
            DataFrame with selected features
        """
        logger.info(f"Selecting {n_features} features using RFE")
        
        # Use RandomForest as estimator for RFE
        estimator = RandomForestClassifier(n_estimators=50, random_state=42)
        rfe = RFE(estimator=estimator, n_features_to_select=n_features)
        
        X_selected = rfe.fit_transform(X, y)
        
        # Get selected feature names
        selected_features = X.columns[rfe.support_]
        
        # Create DataFrame with selected features
        df_selected = pd.DataFrame(X_selected, columns=selected_features, index=X.index)
        
        logger.info(f"Selected features: {list(selected_features)}")
        return df_selected
    
    def apply_pca(self, X: pd.DataFrame, n_components: float = 0.95) -> pd.DataFrame:
        """
        Apply Principal Component Analysis for dimensionality reduction
        
        Args:
            X: Feature matrix
            n_components: Number of components or variance ratio to retain
            
        Returns:
            DataFrame with PCA components
        """
        logger.info(f"Applying PCA with n_components={n_components}")
        
        self.pca = PCA(n_components=n_components, random_state=42)
        X_pca = self.pca.fit_transform(X)
        
        # Create column names for PCA components
        n_comp = X_pca.shape[1]
        pca_columns = [f"pca_component_{i+1}" for i in range(n_comp)]
        
        # Create DataFrame with PCA components
        df_pca = pd.DataFrame(X_pca, columns=pca_columns, index=X.index)
        
        logger.info(f"PCA completed. Explained variance ratio: {self.pca.explained_variance_ratio_.sum():.3f}")
        logger.info(f"Number of components: {n_comp}")
        
        return df_pca
    
    def feature_importance_analysis(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        """
        Analyze feature importance using Random Forest
        
        Args:
            X: Feature matrix
            y: Target vector
            
        Returns:
            DataFrame with feature importance scores
        """
        logger.info("Analyzing feature importance")
        
        # Train Random Forest for feature importance
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(X, y)
        
        # Create feature importance DataFrame
        importance_df = pd.DataFrame({
            'feature': X.columns,
            'importance': rf.feature_importances_
        }).sort_values('importance', ascending=False)
        
        logger.info("Feature importance analysis completed")
        return importance_df
    
    def save_engineered_features(self, X_train: pd.DataFrame, X_test: pd.DataFrame, 
                                feature_names: List[str]) -> Dict[str, str]:
        """
        Save engineered features to files
        
        Args:
            X_train: Training features
            X_test: Testing features
            feature_names: List of feature names
            
        Returns:
            Dictionary with file paths
        """
        logger.info("Saving engineered features")
        
        file_paths = {}
        
        # Save training features
        train_file = self.features_dir / "train_features_engineered.csv"
        X_train.to_csv(train_file, index=False)
        file_paths['X_train'] = str(train_file)
        
        # Save testing features
        test_file = self.features_dir / "test_features_engineered.csv"
        X_test.to_csv(test_file, index=False)
        file_paths['X_test'] = str(test_file)
        
        # Save feature names
        features_file = self.features_dir / "feature_names.txt"
        with open(features_file, 'w') as f:
            f.write('\n'.join(feature_names))
        file_paths['feature_names'] = str(features_file)
        
        logger.info("Engineered features saved successfully")
        return file_paths
    
    def feature_engineering_pipeline(self, X_train: pd.DataFrame, X_test: pd.DataFrame, 
                                   y_train: pd.Series, create_poly: bool = True,
                                   select_features: bool = True, n_features: int = 15) -> Dict[str, Any]:
        """
        Complete feature engineering pipeline
        
        Args:
            X_train: Training features
            X_test: Testing features
            y_train: Training target
            create_poly: Whether to create polynomial features
            select_features: Whether to apply feature selection
            n_features: Number of features to select
            
        Returns:
            Dictionary with engineered features and metadata
        """
        logger.info("Starting feature engineering pipeline")
        
        # Combine train and test for consistent feature engineering
        combined_df = pd.concat([X_train, X_test], ignore_index=True)
        
        # Step 1: Create statistical features
        df_statistical = self.create_statistical_features(combined_df)
        
        # Step 2: Create polynomial features (optional)
        if create_poly:
            df_poly = self.create_polynomial_features(df_statistical, degree=2, interaction_only=True)
        else:
            df_poly = df_statistical
        
        # Step 3: Create binned features
        df_binned = self.create_binned_features(df_poly)
        
        # Split back to train/test
        n_train = len(X_train)
        X_train_eng = df_binned.iloc[:n_train]
        X_test_eng = df_binned.iloc[n_train:]
        
        # Step 4: Feature selection (optional)
        if select_features and X_train_eng.shape[1] > n_features:
            X_train_selected = self.select_features_univariate(X_train_eng, y_train, k=n_features)
            
            # Apply same selection to test set
            selected_columns = X_train_selected.columns
            X_test_selected = X_test_eng[selected_columns]
        else:
            X_train_selected = X_train_eng
            X_test_selected = X_test_eng
        
        # Step 5: Feature importance analysis
        importance_df = self.feature_importance_analysis(X_train_selected, y_train)
        
        # Step 6: Save engineered features
        file_paths = self.save_engineered_features(
            X_train_selected, X_test_selected, list(X_train_selected.columns)
        )
        
        logger.info("Feature engineering pipeline completed successfully")
        
        return {
            'X_train': X_train_selected,
            'X_test': X_test_selected,
            'feature_importance': importance_df,
            'file_paths': file_paths,
            'n_features_original': X_train.shape[1],
            'n_features_final': X_train_selected.shape[1]
        }

def main():
    """Main function to demonstrate feature engineering"""
    # Load processed data (assuming it exists from preprocessing)
    train_features_file = "data/processed/train_features.csv"
    train_target_file = "data/processed/train_target.csv"
    test_features_file = "data/processed/test_features.csv"
    
    if (Path(train_features_file).exists() and 
        Path(train_target_file).exists() and 
        Path(test_features_file).exists()):
        
        X_train = pd.read_csv(train_features_file)
        y_train = pd.read_csv(train_target_file).iloc[:, 0]
        X_test = pd.read_csv(test_features_file)
        
        print(f"Loaded training data: {X_train.shape}")
        print(f"Loaded testing data: {X_test.shape}")
        
        # Initialize feature engineer
        feature_engineer = FeatureEngineer()
        
        # Run feature engineering pipeline
        results = feature_engineer.feature_engineering_pipeline(
            X_train, X_test, y_train, 
            create_poly=True, 
            select_features=True, 
            n_features=15
        )
        
        print("\nFeature engineering completed!")
        print(f"Original features: {results['n_features_original']}")
        print(f"Final features: {results['n_features_final']}")
        print(f"Feature importance (top 5):")
        print(results['feature_importance'].head())
        print(f"Files saved to: {results['file_paths']}")
        
    else:
        print("Processed data files not found")
        print("Please run preprocessing.py first")

if __name__ == "__main__":
    main()
