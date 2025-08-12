"""
Model Evaluation Module

This module handles comprehensive model evaluation, comparison, and performance analysis.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import logging
import joblib
from pathlib import Path
from typing import Dict, Any, List, Tuple
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score,
    roc_curve, precision_recall_curve, average_precision_score
)
from sklearn.model_selection import learning_curve, validation_curve
import warnings
warnings.filterwarnings('ignore')

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelEvaluator:
    """Class to handle comprehensive model evaluation"""
    
    def __init__(self, results_dir: str = "results"):
        """
        Initialize ModelEvaluator
        
        Args:
            results_dir: Directory to store evaluation results
        """
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.evaluation_results = {}
    
    def calculate_classification_metrics(self, y_true: np.ndarray, y_pred: np.ndarray,
                                       y_pred_proba: np.ndarray = None) -> Dict[str, float]:
        """
        Calculate comprehensive classification metrics
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_pred_proba: Predicted probabilities (optional)
            
        Returns:
            Dictionary of metrics
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision_macro': precision_score(y_true, y_pred, average='macro'),
            'precision_micro': precision_score(y_true, y_pred, average='micro'),
            'precision_weighted': precision_score(y_true, y_pred, average='weighted'),
            'recall_macro': recall_score(y_true, y_pred, average='macro'),
            'recall_micro': recall_score(y_true, y_pred, average='micro'),
            'recall_weighted': recall_score(y_true, y_pred, average='weighted'),
            'f1_macro': f1_score(y_true, y_pred, average='macro'),
            'f1_micro': f1_score(y_true, y_pred, average='micro'),
            'f1_weighted': f1_score(y_true, y_pred, average='weighted')
        }
        
        # Add AUC metrics if probabilities are available
        if y_pred_proba is not None:
            try:
                # For multiclass, use macro averaging
                if len(np.unique(y_true)) > 2:
                    metrics['roc_auc_macro'] = roc_auc_score(y_true, y_pred_proba, 
                                                           multi_class='ovr', average='macro')
                    metrics['roc_auc_weighted'] = roc_auc_score(y_true, y_pred_proba, 
                                                              multi_class='ovr', average='weighted')
                else:
                    # For binary classification
                    metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba[:, 1])
                    metrics['average_precision'] = average_precision_score(y_true, y_pred_proba[:, 1])
            except Exception as e:
                logger.warning(f"Could not calculate AUC metrics: {e}")
        
        return metrics
    
    def plot_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray,
                            class_names: List[str] = None, model_name: str = "Model") -> str:
        """
        Plot confusion matrix
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            class_names: Names of classes
            model_name: Name of the model
            
        Returns:
            Path to saved plot
        """
        plt.figure(figsize=(8, 6))
        
        cm = confusion_matrix(y_true, y_pred)
        
        if class_names is None:
            class_names = [f"Class {i}" for i in range(len(np.unique(y_true)))]
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names)
        plt.title(f'Confusion Matrix - {model_name}')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        
        # Save plot
        plot_file = self.results_dir / f"{model_name}_confusion_matrix.png"
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Confusion matrix saved: {plot_file}")
        return str(plot_file)
    
    def plot_roc_curves(self, models_data: Dict[str, Dict], X_test: pd.DataFrame,
                       y_test: np.ndarray) -> str:
        """
        Plot ROC curves for multiple models
        
        Args:
            models_data: Dictionary with model data
            X_test: Test features
            y_test: Test target
            
        Returns:
            Path to saved plot
        """
        plt.figure(figsize=(10, 8))
        
        # Check if binary classification
        if len(np.unique(y_test)) == 2:
            for model_name, data in models_data.items():
                try:
                    model = data['model']
                    y_pred_proba = model.predict_proba(X_test)[:, 1]
                    
                    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
                    auc_score = roc_auc_score(y_test, y_pred_proba)
                    
                    plt.plot(fpr, tpr, label=f'{model_name} (AUC = {auc_score:.3f})')
                    
                except Exception as e:
                    logger.warning(f"Could not plot ROC for {model_name}: {e}")
                    continue
            
            plt.plot([0, 1], [0, 1], 'k--', label='Random')
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title('ROC Curves Comparison')
            plt.legend()
            plt.grid(True)
            
        else:
            # For multiclass, plot macro-averaged ROC
            from sklearn.preprocessing import label_binarize
            from sklearn.multiclass import OneVsRestClassifier
            
            y_test_bin = label_binarize(y_test, classes=np.unique(y_test))
            n_classes = y_test_bin.shape[1]
            
            for model_name, data in models_data.items():
                try:
                    model = data['model']
                    y_pred_proba = model.predict_proba(X_test)
                    
                    # Compute ROC curve and ROC area for each class
                    fpr = dict()
                    tpr = dict()
                    roc_auc = dict()
                    
                    for i in range(n_classes):
                        fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_pred_proba[:, i])
                        roc_auc[i] = roc_auc_score(y_test_bin[:, i], y_pred_proba[:, i])
                    
                    # Compute macro-average ROC curve and ROC area
                    all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_classes)]))
                    mean_tpr = np.zeros_like(all_fpr)
                    
                    for i in range(n_classes):
                        mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
                    
                    mean_tpr /= n_classes
                    macro_auc = np.mean(list(roc_auc.values()))
                    
                    plt.plot(all_fpr, mean_tpr, 
                            label=f'{model_name} (Macro AUC = {macro_auc:.3f})')
                    
                except Exception as e:
                    logger.warning(f"Could not plot ROC for {model_name}: {e}")
                    continue
            
            plt.plot([0, 1], [0, 1], 'k--', label='Random')
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title('ROC Curves Comparison (Macro-averaged)')
            plt.legend()
            plt.grid(True)
        
        # Save plot
        plot_file = self.results_dir / "roc_curves_comparison.png"
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"ROC curves saved: {plot_file}")
        return str(plot_file)
    
    def plot_precision_recall_curves(self, models_data: Dict[str, Dict],
                                    X_test: pd.DataFrame, y_test: np.ndarray) -> str:
        """
        Plot Precision-Recall curves for multiple models
        
        Args:
            models_data: Dictionary with model data
            X_test: Test features
            y_test: Test target
            
        Returns:
            Path to saved plot
        """
        plt.figure(figsize=(10, 8))
        
        # Only for binary classification
        if len(np.unique(y_test)) == 2:
            for model_name, data in models_data.items():
                try:
                    model = data['model']
                    y_pred_proba = model.predict_proba(X_test)[:, 1]
                    
                    precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
                    avg_precision = average_precision_score(y_test, y_pred_proba)
                    
                    plt.plot(recall, precision, 
                            label=f'{model_name} (AP = {avg_precision:.3f})')
                    
                except Exception as e:
                    logger.warning(f"Could not plot PR curve for {model_name}: {e}")
                    continue
            
            plt.xlabel('Recall')
            plt.ylabel('Precision')
            plt.title('Precision-Recall Curves Comparison')
            plt.legend()
            plt.grid(True)
            
            # Save plot
            plot_file = self.results_dir / "precision_recall_curves.png"
            plt.savefig(plot_file, dpi=300, bbox_inches='tight')
            plt.close()
            
            logger.info(f"Precision-Recall curves saved: {plot_file}")
            return str(plot_file)
        
        else:
            logger.info("Precision-Recall curves only available for binary classification")
            return ""
    
    def plot_learning_curves(self, model, X: pd.DataFrame, y: np.ndarray,
                           model_name: str = "Model") -> str:
        """
        Plot learning curves
        
        Args:
            model: Trained model
            X: Features
            y: Target
            model_name: Name of the model
            
        Returns:
            Path to saved plot
        """
        plt.figure(figsize=(10, 6))
        
        train_sizes, train_scores, val_scores = learning_curve(
            model, X, y, cv=5, n_jobs=-1, 
            train_sizes=np.linspace(0.1, 1.0, 10),
            scoring='accuracy'
        )
        
        train_mean = np.mean(train_scores, axis=1)
        train_std = np.std(train_scores, axis=1)
        val_mean = np.mean(val_scores, axis=1)
        val_std = np.std(val_scores, axis=1)
        
        plt.plot(train_sizes, train_mean, 'o-', color='blue', label='Training Score')
        plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std,
                        alpha=0.1, color='blue')
        
        plt.plot(train_sizes, val_mean, 'o-', color='red', label='Validation Score')
        plt.fill_between(train_sizes, val_mean - val_std, val_mean + val_std,
                        alpha=0.1, color='red')
        
        plt.xlabel('Training Set Size')
        plt.ylabel('Accuracy Score')
        plt.title(f'Learning Curves - {model_name}')
        plt.legend()
        plt.grid(True)
        
        # Save plot
        plot_file = self.results_dir / f"{model_name}_learning_curves.png"
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Learning curves saved: {plot_file}")
        return str(plot_file)
    
    def plot_feature_importance(self, model, feature_names: List[str],
                              model_name: str = "Model", top_n: int = 20) -> str:
        """
        Plot feature importance
        
        Args:
            model: Trained model with feature_importances_ attribute
            feature_names: Names of features
            model_name: Name of the model
            top_n: Number of top features to plot
            
        Returns:
            Path to saved plot
        """
        if hasattr(model, 'feature_importances_'):
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False).head(top_n)
            
            plt.figure(figsize=(10, 8))
            sns.barplot(data=importance_df, x='importance', y='feature', palette='viridis')
            plt.title(f'Top {top_n} Feature Importance - {model_name}')
            plt.xlabel('Importance')
            plt.tight_layout()
            
            # Save plot
            plot_file = self.results_dir / f"{model_name}_feature_importance.png"
            plt.savefig(plot_file, dpi=300, bbox_inches='tight')
            plt.close()
            
            logger.info(f"Feature importance plot saved: {plot_file}")
            return str(plot_file)
        
        else:
            logger.warning(f"Model {model_name} does not have feature_importances_ attribute")
            return ""
    
    def create_model_comparison_report(self, models_data: Dict[str, Dict],
                                     X_test: pd.DataFrame, y_test: np.ndarray) -> str:
        """
        Create comprehensive model comparison report
        
        Args:
            models_data: Dictionary with model data
            X_test: Test features
            y_test: Test target
            
        Returns:
            Path to saved report
        """
        logger.info("Creating model comparison report")
        
        comparison_data = []
        
        for model_name, data in models_data.items():
            try:
                model = data['model']
                
                # Make predictions
                y_pred = model.predict(X_test)
                
                # Get probabilities if available
                y_pred_proba = None
                if hasattr(model, 'predict_proba'):
                    y_pred_proba = model.predict_proba(X_test)
                
                # Calculate metrics
                metrics = self.calculate_classification_metrics(y_test, y_pred, y_pred_proba)
                
                # Add model name
                metrics['model'] = model_name
                comparison_data.append(metrics)
                
                # Store detailed results
                self.evaluation_results[model_name] = {
                    'metrics': metrics,
                    'predictions': y_pred,
                    'probabilities': y_pred_proba
                }
                
            except Exception as e:
                logger.error(f"Error evaluating {model_name}: {e}")
                continue
        
        # Create comparison DataFrame
        comparison_df = pd.DataFrame(comparison_data)
        
        # Sort by accuracy (or another metric)
        comparison_df = comparison_df.sort_values('accuracy', ascending=False)
        
        # Save comparison report
        report_file = self.results_dir / "model_comparison_report.csv"
        comparison_df.to_csv(report_file, index=False)
        
        logger.info(f"Model comparison report saved: {report_file}")
        return str(report_file)
    
    def generate_evaluation_plots(self, models_data: Dict[str, Dict],
                                X_test: pd.DataFrame, y_test: np.ndarray,
                                feature_names: List[str] = None) -> Dict[str, str]:
        """
        Generate all evaluation plots
        
        Args:
            models_data: Dictionary with model data
            X_test: Test features
            y_test: Test target
            feature_names: Names of features
            
        Returns:
            Dictionary with paths to saved plots
        """
        logger.info("Generating evaluation plots")
        
        plot_files = {}
        
        # Model comparison report
        plot_files['comparison_report'] = self.create_model_comparison_report(
            models_data, X_test, y_test
        )
        
        # ROC curves
        plot_files['roc_curves'] = self.plot_roc_curves(models_data, X_test, y_test)
        
        # Precision-Recall curves (binary only)
        pr_plot = self.plot_precision_recall_curves(models_data, X_test, y_test)
        if pr_plot:
            plot_files['precision_recall_curves'] = pr_plot
        
        # Individual model plots
        for model_name, data in models_data.items():
            try:
                model = data['model']
                
                # Confusion matrix
                y_pred = model.predict(X_test)
                plot_files[f'{model_name}_confusion_matrix'] = self.plot_confusion_matrix(
                    y_test, y_pred, model_name=model_name
                )
                
                # Feature importance
                if feature_names and hasattr(model, 'feature_importances_'):
                    importance_plot = self.plot_feature_importance(
                        model, feature_names, model_name
                    )
                    if importance_plot:
                        plot_files[f'{model_name}_feature_importance'] = importance_plot
                
                # Learning curves
                learning_plot = self.plot_learning_curves(
                    model, X_test, y_test, model_name
                )
                plot_files[f'{model_name}_learning_curves'] = learning_plot
                
            except Exception as e:
                logger.error(f"Error generating plots for {model_name}: {e}")
                continue
        
        logger.info("Evaluation plots generated successfully")
        return plot_files
    
    def model_evaluation_pipeline(self, models_data: Dict[str, Dict],
                                X_test: pd.DataFrame, y_test: np.ndarray,
                                feature_names: List[str] = None) -> Dict[str, Any]:
        """
        Complete model evaluation pipeline
        
        Args:
            models_data: Dictionary with model data
            X_test: Test features
            y_test: Test target
            feature_names: Names of features
            
        Returns:
            Dictionary with all evaluation results
        """
        logger.info("Starting model evaluation pipeline")
        
        # Generate all plots and reports
        plot_files = self.generate_evaluation_plots(
            models_data, X_test, y_test, feature_names
        )
        
        # Find best model based on accuracy
        best_model_name = None
        best_accuracy = 0
        
        for model_name, results in self.evaluation_results.items():
            accuracy = results['metrics']['accuracy']
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_model_name = model_name
        
        logger.info(f"Best model: {best_model_name} with accuracy: {best_accuracy:.4f}")
        
        # Save evaluation results
        results_file = self.results_dir / "detailed_evaluation_results.joblib"
        joblib.dump(self.evaluation_results, results_file)
        
        logger.info("Model evaluation pipeline completed successfully")
        
        return {
            'evaluation_results': self.evaluation_results,
            'plot_files': plot_files,
            'best_model': best_model_name,
            'best_accuracy': best_accuracy,
            'results_file': str(results_file)
        }

def main():
    """Main function to demonstrate model evaluation"""
    # Load models and test data
    models_dir = Path("models")
    test_features_file = "data/features/test_features_engineered.csv"
    test_target_file = "data/processed/test_target.csv"
    
    if (models_dir.exists() and 
        Path(test_features_file).exists() and 
        Path(test_target_file).exists()):
        
        # Load test data
        X_test = pd.read_csv(test_features_file)
        y_test = pd.read_csv(test_target_file).iloc[:, 0]
        
        print(f"Loaded test data: {X_test.shape}")
        
        # Load models
        models_data = {}
        for model_file in models_dir.glob("*.joblib"):
            if "metadata" not in model_file.name:
                model_name = model_file.stem
                try:
                    model = joblib.load(model_file)
                    models_data[model_name] = {'model': model}
                    print(f"Loaded model: {model_name}")
                except Exception as e:
                    print(f"Error loading {model_name}: {e}")
        
        if models_data:
            # Initialize evaluator
            evaluator = ModelEvaluator()
            
            # Run evaluation pipeline
            results = evaluator.model_evaluation_pipeline(
                models_data, X_test, y_test, list(X_test.columns)
            )
            
            print("\nModel evaluation completed!")
            print(f"Best model: {results['best_model']}")
            print(f"Best accuracy: {results['best_accuracy']:.4f}")
            print(f"Generated {len(results['plot_files'])} plots and reports")
            print(f"Results saved to: {results['results_file']}")
            
        else:
            print("No models found to evaluate")
    
    else:
        print("Required files not found")
        print("Please run model_building.py first")

if __name__ == "__main__":
    main()
