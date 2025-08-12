"""
Model Building Module

This module handles training different ML models and hyperparameter tuning.
"""

import pandas as pd
import numpy as np
import logging
import joblib
from pathlib import Path
from typing import Dict, Any, List, Tuple
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import classification_report, accuracy_score
import mlflow
import mlflow.sklearn

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelBuilder:
    """Class to handle model building and training operations"""
    
    def __init__(self, models_dir: str = "models"):
        """
        Initialize ModelBuilder
        
        Args:
            models_dir: Directory to store trained models
        """
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.models = {}
        self.best_model = None
        self.best_params = None
    
    def define_models(self) -> Dict[str, Any]:
        """
        Define different ML models to train
        
        Returns:
            Dictionary of model instances
        """
        models = {
            'logistic_regression': LogisticRegression(random_state=42, max_iter=1000),
            'random_forest': RandomForestClassifier(random_state=42),
            'gradient_boosting': GradientBoostingClassifier(random_state=42),
            'svm': SVC(random_state=42),
            'knn': KNeighborsClassifier(),
            'naive_bayes': GaussianNB()
        }
        
        logger.info(f"Defined {len(models)} models: {list(models.keys())}")
        return models
    
    def define_hyperparameters(self) -> Dict[str, Dict]:
        """
        Define hyperparameter grids for each model
        
        Returns:
            Dictionary of hyperparameter grids
        """
        param_grids = {
            'logistic_regression': {
                'C': [0.1, 1, 10],
                'penalty': ['l1', 'l2'],
                'solver': ['liblinear']
            },
            'random_forest': {
                'n_estimators': [50, 100, 200],
                'max_depth': [None, 10, 20],
                'min_samples_split': [2, 5],
                'min_samples_leaf': [1, 2]
            },
            'gradient_boosting': {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.01, 0.1, 0.2],
                'max_depth': [3, 5, 7]
            },
            'svm': {
                'C': [0.1, 1, 10],
                'kernel': ['linear', 'rbf'],
                'gamma': ['scale', 'auto']
            },
            'knn': {
                'n_neighbors': [3, 5, 7, 9],
                'weights': ['uniform', 'distance'],
                'metric': ['euclidean', 'manhattan']
            },
            'naive_bayes': {
                'var_smoothing': [1e-9, 1e-8, 1e-7]
            }
        }
        
        return param_grids
    
    def train_single_model(self, model, X_train: pd.DataFrame, y_train: pd.Series,
                          model_name: str) -> Dict[str, Any]:
        """
        Train a single model
        
        Args:
            model: ML model instance
            X_train: Training features
            y_train: Training target
            model_name: Name of the model
            
        Returns:
            Dictionary with training results
        """
        logger.info(f"Training {model_name}")
        
        # Train the model
        model.fit(X_train, y_train)
        
        # Calculate cross-validation score
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
        
        # Store model
        self.models[model_name] = model
        
        results = {
            'model': model,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'cv_scores': cv_scores
        }
        
        logger.info(f"{model_name} - CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        return results
    
    def hyperparameter_tuning(self, model, param_grid: Dict, X_train: pd.DataFrame, 
                            y_train: pd.Series, model_name: str) -> Dict[str, Any]:
        """
        Perform hyperparameter tuning using GridSearchCV
        
        Args:
            model: ML model instance
            param_grid: Hyperparameter grid
            X_train: Training features
            y_train: Training target
            model_name: Name of the model
            
        Returns:
            Dictionary with tuning results
        """
        logger.info(f"Tuning hyperparameters for {model_name}")
        
        # Perform grid search
        grid_search = GridSearchCV(
            model, param_grid, cv=5, scoring='accuracy', 
            n_jobs=-1, verbose=0
        )
        
        grid_search.fit(X_train, y_train)
        
        # Store best model
        self.models[f"{model_name}_tuned"] = grid_search.best_estimator_
        
        results = {
            'best_model': grid_search.best_estimator_,
            'best_params': grid_search.best_params_,
            'best_score': grid_search.best_score_,
            'grid_search': grid_search
        }
        
        logger.info(f"{model_name} - Best CV Score: {grid_search.best_score_:.4f}")
        logger.info(f"{model_name} - Best Parameters: {grid_search.best_params_}")
        
        return results
    
    def train_all_models(self, X_train: pd.DataFrame, y_train: pd.Series,
                        tune_hyperparameters: bool = True) -> Dict[str, Any]:
        """
        Train all defined models
        
        Args:
            X_train: Training features
            y_train: Training target
            tune_hyperparameters: Whether to perform hyperparameter tuning
            
        Returns:
            Dictionary with all training results
        """
        logger.info("Training all models")
        
        models = self.define_models()
        param_grids = self.define_hyperparameters()
        results = {}
        
        for model_name, model in models.items():
            try:
                # Train base model
                base_results = self.train_single_model(model, X_train, y_train, model_name)
                results[model_name] = base_results
                
                # Hyperparameter tuning
                if tune_hyperparameters and model_name in param_grids:
                    tuned_results = self.hyperparameter_tuning(
                        model, param_grids[model_name], X_train, y_train, model_name
                    )
                    results[f"{model_name}_tuned"] = tuned_results
                    
            except Exception as e:
                logger.error(f"Error training {model_name}: {e}")
                continue
        
        # Find best model
        best_score = 0
        best_model_name = None
        
        for model_name, result in results.items():
            if 'best_score' in result:
                score = result['best_score']
            else:
                score = result['cv_mean']
            
            if score > best_score:
                best_score = score
                best_model_name = model_name
        
        if best_model_name:
            self.best_model = self.models[best_model_name]
            logger.info(f"Best model: {best_model_name} with score: {best_score:.4f}")
        
        return results
    
    def evaluate_model(self, model, X_test: pd.DataFrame, y_test: pd.Series,
                      model_name: str) -> Dict[str, Any]:
        """
        Evaluate a trained model on test data
        
        Args:
            model: Trained model
            X_test: Test features
            y_test: Test target
            model_name: Name of the model
            
        Returns:
            Dictionary with evaluation results
        """
        logger.info(f"Evaluating {model_name}")
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True)
        
        results = {
            'accuracy': accuracy,
            'classification_report': report,
            'predictions': y_pred
        }
        
        logger.info(f"{model_name} - Test Accuracy: {accuracy:.4f}")
        
        return results
    
    def save_model(self, model, model_name: str, metadata: Dict = None) -> str:
        """
        Save trained model to disk
        
        Args:
            model: Trained model
            model_name: Name of the model
            metadata: Additional metadata to save
            
        Returns:
            Path to saved model
        """
        model_file = self.models_dir / f"{model_name}.joblib"
        
        # Save model
        joblib.dump(model, model_file)
        
        # Save metadata
        if metadata:
            metadata_file = self.models_dir / f"{model_name}_metadata.joblib"
            joblib.dump(metadata, metadata_file)
        
        logger.info(f"Model saved: {model_file}")
        return str(model_file)
    
    def load_model(self, model_name: str) -> Any:
        """
        Load saved model from disk
        
        Args:
            model_name: Name of the model
            
        Returns:
            Loaded model
        """
        model_file = self.models_dir / f"{model_name}.joblib"
        
        if model_file.exists():
            model = joblib.load(model_file)
            logger.info(f"Model loaded: {model_file}")
            return model
        else:
            raise FileNotFoundError(f"Model file not found: {model_file}")
    
    def log_experiment_mlflow(self, model_name: str, model, results: Dict,
                             X_train: pd.DataFrame, hyperparameters: Dict = None):
        """
        Log experiment to MLflow
        
        Args:
            model_name: Name of the model
            model: Trained model
            results: Training/evaluation results
            X_train: Training features (for logging feature importance)
            hyperparameters: Hyperparameters used
        """
        with mlflow.start_run(run_name=model_name):
            # Log parameters
            if hyperparameters:
                mlflow.log_params(hyperparameters)
            
            # Log metrics
            if 'cv_mean' in results:
                mlflow.log_metric("cv_accuracy_mean", results['cv_mean'])
                mlflow.log_metric("cv_accuracy_std", results['cv_std'])
            
            if 'best_score' in results:
                mlflow.log_metric("best_cv_score", results['best_score'])
            
            if 'accuracy' in results:
                mlflow.log_metric("test_accuracy", results['accuracy'])
            
            # Log model
            mlflow.sklearn.log_model(model, "model")
            
            # Log feature importance (if available)
            if hasattr(model, 'feature_importances_'):
                importance_df = pd.DataFrame({
                    'feature': X_train.columns,
                    'importance': model.feature_importances_
                }).sort_values('importance', ascending=False)
                
                importance_file = self.models_dir / f"{model_name}_feature_importance.csv"
                importance_df.to_csv(importance_file, index=False)
                mlflow.log_artifact(str(importance_file))
    
    def model_building_pipeline(self, X_train: pd.DataFrame, X_test: pd.DataFrame,
                               y_train: pd.Series, y_test: pd.Series,
                               tune_hyperparameters: bool = True,
                               use_mlflow: bool = False) -> Dict[str, Any]:
        """
        Complete model building pipeline
        
        Args:
            X_train: Training features
            X_test: Test features
            y_train: Training target
            y_test: Test target
            tune_hyperparameters: Whether to perform hyperparameter tuning
            use_mlflow: Whether to use MLflow for experiment tracking
            
        Returns:
            Dictionary with all results
        """
        logger.info("Starting model building pipeline")
        
        if use_mlflow:
            mlflow.set_experiment("ML Pipeline Experiment")
        
        # Train all models
        training_results = self.train_all_models(X_train, y_train, tune_hyperparameters)
        
        # Evaluate all models
        evaluation_results = {}
        model_files = {}
        
        for model_name, model in self.models.items():
            try:
                # Evaluate model
                eval_results = self.evaluate_model(model, X_test, y_test, model_name)
                evaluation_results[model_name] = eval_results
                
                # Save model
                model_file = self.save_model(model, model_name)
                model_files[model_name] = model_file
                
                # Log to MLflow
                if use_mlflow:
                    combined_results = {**training_results.get(model_name, {}), **eval_results}
                    hyperparams = None
                    if f"{model_name}_tuned" in training_results:
                        hyperparams = training_results[f"{model_name}_tuned"].get('best_params')
                    
                    self.log_experiment_mlflow(
                        model_name, model, combined_results, X_train, hyperparams
                    )
                
            except Exception as e:
                logger.error(f"Error evaluating {model_name}: {e}")
                continue
        
        logger.info("Model building pipeline completed successfully")
        
        return {
            'training_results': training_results,
            'evaluation_results': evaluation_results,
            'model_files': model_files,
            'best_model': self.best_model,
            'models': self.models
        }

def main():
    """Main function to demonstrate model building"""
    # Load engineered features (assuming they exist from feature engineering)
    train_features_file = "data/features/train_features_engineered.csv"
    test_features_file = "data/features/test_features_engineered.csv"
    train_target_file = "data/processed/train_target.csv"
    test_target_file = "data/processed/test_target.csv"
    
    files_exist = all([
        Path(train_features_file).exists(),
        Path(test_features_file).exists(),
        Path(train_target_file).exists(),
        Path(test_target_file).exists()
    ])
    
    if files_exist:
        X_train = pd.read_csv(train_features_file)
        X_test = pd.read_csv(test_features_file)
        y_train = pd.read_csv(train_target_file).iloc[:, 0]
        y_test = pd.read_csv(test_target_file).iloc[:, 0]
        
        print(f"Loaded training data: {X_train.shape}")
        print(f"Loaded testing data: {X_test.shape}")
        
        # Initialize model builder
        model_builder = ModelBuilder()
        
        # Run model building pipeline
        results = model_builder.model_building_pipeline(
            X_train, X_test, y_train, y_test,
            tune_hyperparameters=True,
            use_mlflow=False  # Set to True if MLflow is set up
        )
        
        print("\nModel building completed!")
        print(f"Trained {len(results['models'])} models")
        
        # Display evaluation results
        print("\nModel Performance:")
        for model_name, eval_result in results['evaluation_results'].items():
            print(f"{model_name}: {eval_result['accuracy']:.4f}")
        
        print(f"\nModel files saved: {list(results['model_files'].values())}")
        
    else:
        print("Required data files not found")
        print("Please run feature_engineering.py first")

if __name__ == "__main__":
    main()
