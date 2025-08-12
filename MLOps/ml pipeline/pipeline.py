"""
Main Pipeline Runner

This script orchestrates the entire ML pipeline from data ingestion to model evaluation.
"""

import sys
import logging
from pathlib import Path
import yaml
import argparse

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from data_ingestion import DataIngestion
from preprocessing import DataPreprocessor
from feature_engineering import FeatureEngineer
from model_building import ModelBuilder
from model_evaluation import ModelEvaluator

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MLPipeline:
    """Main ML Pipeline orchestrator"""
    
    def __init__(self, config_path: str = "configs/config.yaml"):
        """
        Initialize ML Pipeline
        
        Args:
            config_path: Path to configuration file
        """
        self.config_path = config_path
        self.config = self.load_config()
        
    def load_config(self) -> dict:
        """Load configuration from YAML file"""
        try:
            with open(self.config_path, 'r') as file:
                config = yaml.safe_load(file)
            logger.info(f"Configuration loaded from {self.config_path}")
            return config
        except Exception as e:
            logger.error(f"Error loading config: {e}")
            # Return default config if file not found
            return self.get_default_config()
    
    def get_default_config(self) -> dict:
        """Get default configuration"""
        return {
            'data': {
                'test_size': 0.2,
                'random_state': 42
            },
            'feature_engineering': {
                'create_polynomial_features': True,
                'apply_feature_selection': True,
                'n_features_to_select': 15
            },
            'model_training': {
                'perform_hyperparameter_tuning': True
            },
            'model_evaluation': {
                'generate_plots': True
            }
        }
    
    def run_data_ingestion(self) -> str:
        """Run data ingestion step"""
        logger.info("=== Starting Data Ingestion ===")
        
        ingestion = DataIngestion()
        
        # Download/create sample data
        data_file = ingestion.download_sample_data()
        
        # Load and validate data
        df = ingestion.load_data(data_file)
        ingestion.validate_data(df)
        
        logger.info(f"Data ingestion completed. Data shape: {df.shape}")
        return data_file
    
    def run_preprocessing(self, data_file: str) -> dict:
        """Run data preprocessing step"""
        logger.info("=== Starting Data Preprocessing ===")
        
        import pandas as pd
        df = pd.read_csv(data_file)
        
        preprocessor = DataPreprocessor()
        results = preprocessor.preprocess_pipeline(df)
        
        logger.info("Data preprocessing completed")
        return results
    
    def run_feature_engineering(self, preprocessing_results: dict) -> dict:
        """Run feature engineering step"""
        logger.info("=== Starting Feature Engineering ===")
        
        feature_engineer = FeatureEngineer()
        
        config = self.config.get('feature_engineering', {})
        
        results = feature_engineer.feature_engineering_pipeline(
            preprocessing_results['X_train'],
            preprocessing_results['X_test'],
            preprocessing_results['y_train'],
            create_poly=config.get('create_polynomial_features', True),
            select_features=config.get('apply_feature_selection', True),
            n_features=config.get('n_features_to_select', 15)
        )
        
        logger.info("Feature engineering completed")
        return results
    
    def run_model_building(self, feature_engineering_results: dict,
                          preprocessing_results: dict) -> dict:
        """Run model building step"""
        logger.info("=== Starting Model Building ===")
        
        model_builder = ModelBuilder()
        
        config = self.config.get('model_training', {})
        
        results = model_builder.model_building_pipeline(
            feature_engineering_results['X_train'],
            feature_engineering_results['X_test'],
            preprocessing_results['y_train'],
            preprocessing_results['y_test'],
            tune_hyperparameters=config.get('perform_hyperparameter_tuning', True),
            use_mlflow=self.config.get('mlflow', {}).get('enabled', False)
        )
        
        logger.info("Model building completed")
        return results
    
    def run_model_evaluation(self, model_building_results: dict,
                           feature_engineering_results: dict,
                           preprocessing_results: dict) -> dict:
        """Run model evaluation step"""
        logger.info("=== Starting Model Evaluation ===")
        
        evaluator = ModelEvaluator()
        
        # Prepare models data for evaluation
        models_data = {}
        for model_name, model in model_building_results['models'].items():
            models_data[model_name] = {'model': model}
        
        results = evaluator.model_evaluation_pipeline(
            models_data,
            feature_engineering_results['X_test'],
            preprocessing_results['y_test'],
            list(feature_engineering_results['X_test'].columns)
        )
        
        logger.info("Model evaluation completed")
        return results
    
    def run_full_pipeline(self) -> dict:
        """Run the complete ML pipeline"""
        logger.info("=== Starting Complete ML Pipeline ===")
        
        try:
            # Step 1: Data Ingestion
            data_file = self.run_data_ingestion()
            
            # Step 2: Data Preprocessing
            preprocessing_results = self.run_preprocessing(data_file)
            
            # Step 3: Feature Engineering
            feature_engineering_results = self.run_feature_engineering(preprocessing_results)
            
            # Step 4: Model Building
            model_building_results = self.run_model_building(
                feature_engineering_results, preprocessing_results
            )
            
            # Step 5: Model Evaluation
            evaluation_results = self.run_model_evaluation(
                model_building_results, feature_engineering_results, preprocessing_results
            )
            
            # Compile final results
            final_results = {
                'data_file': data_file,
                'preprocessing_results': preprocessing_results,
                'feature_engineering_results': feature_engineering_results,
                'model_building_results': model_building_results,
                'evaluation_results': evaluation_results
            }
            
            logger.info("=== ML Pipeline Completed Successfully ===")
            self.print_pipeline_summary(final_results)
            
            return final_results
            
        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            raise
    
    def print_pipeline_summary(self, results: dict):
        """Print a summary of the pipeline results"""
        print("\n" + "="*60)
        print("ML PIPELINE SUMMARY")
        print("="*60)
        
        # Data info
        print(f"Data file: {results['data_file']}")
        print(f"Training samples: {results['preprocessing_results']['X_train'].shape[0]}")
        print(f"Test samples: {results['preprocessing_results']['X_test'].shape[0]}")
        
        # Feature engineering info
        fe_results = results['feature_engineering_results']
        print(f"Original features: {fe_results['n_features_original']}")
        print(f"Final features: {fe_results['n_features_final']}")
        
        # Model results
        mb_results = results['model_building_results']
        print(f"Models trained: {len(mb_results['models'])}")
        
        # Evaluation results
        eval_results = results['evaluation_results']
        print(f"Best model: {eval_results['best_model']}")
        print(f"Best accuracy: {eval_results['best_accuracy']:.4f}")
        
        print("="*60)

def main():
    """Main function to run the pipeline"""
    parser = argparse.ArgumentParser(description="ML Pipeline Runner")
    parser.add_argument("--config", default="configs/config.yaml",
                       help="Path to configuration file")
    parser.add_argument("--step", choices=['ingestion', 'preprocessing', 'features', 
                                          'models', 'evaluation', 'full'],
                       default='full', help="Pipeline step to run")
    
    args = parser.parse_args()
    
    # Initialize pipeline
    pipeline = MLPipeline(args.config)
    
    if args.step == 'full':
        pipeline.run_full_pipeline()
    elif args.step == 'ingestion':
        pipeline.run_data_ingestion()
    elif args.step == 'preprocessing':
        data_file = pipeline.run_data_ingestion()
        pipeline.run_preprocessing(data_file)
    # Add other individual steps as needed
    else:
        print(f"Step '{args.step}' not fully implemented yet. Use 'full' for complete pipeline.")

if __name__ == "__main__":
    main()
