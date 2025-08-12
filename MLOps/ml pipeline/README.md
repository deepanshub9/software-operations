# MLOps Pipeline with DVC

This project demonstrates a complete MLOps pipeline using DVC (Data Version Control) for data and model versioning, along with comprehensive machine learning workflow automation.

## 🚀 Project Overview

This MLOps project includes:

- **Data Ingestion**: Automated data downloading and validation
- **Data Preprocessing**: Data cleaning, encoding, and normalization
- **Feature Engineering**: Statistical features, polynomial features, and feature selection
- **Model Building**: Multiple ML algorithms with hyperparameter tuning
- **Model Evaluation**: Comprehensive evaluation with visualizations and metrics

## 📁 Project Structure

```
ml-pipeline/
├── .github/
│   └── copilot-instructions.md
├── src/
│   ├── data_ingestion.py          # Data loading and validation
│   ├── preprocessing.py           # Data cleaning and preprocessing
│   ├── feature_engineering.py     # Feature creation and selection
│   ├── model_building.py          # Model training and tuning
│   └── model_evaluation.py        # Model evaluation and comparison
├── data/
│   ├── raw/                       # Raw data
│   ├── processed/                 # Preprocessed data
│   └── features/                  # Engineered features
├── models/                        # Trained models
├── results/                       # Evaluation results and plots
├── configs/
│   └── config.yaml               # Configuration file
├── notebooks/                     # Jupyter notebooks for exploration
├── tests/                         # Unit tests
├── dvc.yaml                      # DVC pipeline definition
├── params.yaml                   # Parameters for DVC
├── requirements.txt              # Python dependencies
└── pipeline.py                   # Main pipeline runner
```

## 🛠️ Technologies Used

- **Python**: Main programming language
- **DVC**: Data Version Control for data and model versioning
- **Scikit-learn**: Machine learning algorithms
- **Pandas**: Data manipulation
- **Matplotlib/Seaborn**: Data visualization
- **MLflow**: Experiment tracking (optional)
- **Jupyter**: Interactive development

## 📋 Prerequisites

- Python 3.8 or higher
- Git
- DVC

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Initialize DVC

```bash
# Initialize DVC in the project
dvc init

# Add DVC remote (optional - for storing data remotely)
dvc remote add -d myremote /path/to/remote/storage
```

### 3. Run the Complete Pipeline

#### Option A: Using DVC (Recommended)

```bash
# Run the entire pipeline
dvc repro

# Check pipeline status
dvc dag

# Show metrics
dvc metrics show
```

#### Option B: Using Python Script

```bash
# Run complete pipeline
python pipeline.py --step full

# Run individual steps
python pipeline.py --step ingestion
python pipeline.py --step preprocessing
python pipeline.py --step features
python pipeline.py --step models
python pipeline.py --step evaluation
```

#### Option C: Run Individual Modules

```bash
# Run each step individually
python src/data_ingestion.py
python src/preprocessing.py
python src/feature_engineering.py
python src/model_building.py
python src/model_evaluation.py
```

## 📊 Pipeline Steps Explained

### 1. Data Ingestion (`data_ingestion.py`)

- Downloads or creates sample dataset (Iris dataset for demo)
- Validates data quality and structure
- Saves raw data to `data/raw/`

### 2. Data Preprocessing (`preprocessing.py`)

- Cleans data (handles missing values, outliers)
- Encodes categorical features
- Normalizes numerical features
- Splits data into train/test sets
- Saves processed data to `data/processed/`

### 3. Feature Engineering (`feature_engineering.py`)

- Creates statistical features (ratios, products, squares)
- Generates polynomial features
- Creates binned features
- Applies feature selection (univariate, RFE, or PCA)
- Saves engineered features to `data/features/`

### 4. Model Building (`model_building.py`)

- Trains multiple ML models:
  - Logistic Regression
  - Random Forest
  - Gradient Boosting
  - SVM
  - K-Nearest Neighbors
  - Naive Bayes
- Performs hyperparameter tuning using GridSearchCV
- Evaluates models using cross-validation
- Saves trained models to `models/`

### 5. Model Evaluation (`model_evaluation.py`)

- Comprehensive model evaluation and comparison
- Generates evaluation plots:
  - Confusion matrices
  - ROC curves
  - Precision-Recall curves
  - Learning curves
  - Feature importance plots
- Creates model comparison reports
- Saves results to `results/`

## 🔧 Configuration

Edit `configs/config.yaml` to customize:

- Data processing parameters
- Feature engineering settings
- Model hyperparameters
- Evaluation metrics

Edit `params.yaml` for DVC-specific parameters.

## 📈 DVC Features Demonstrated

### Data Versioning

```bash
# Track data changes
dvc add data/raw/iris_dataset.csv
git add data/raw/iris_dataset.csv.dvc .gitignore
git commit -m "Add raw data"

# Version your data
git tag v1.0
```

### Pipeline Management

```bash
# Visualize pipeline
dvc dag

# Run specific stage
dvc repro model_building

# Check what changed
dvc status
```

### Experiment Tracking

```bash
# Compare experiments
dvc exp show

# Run experiment with different parameters
dvc exp run -S models.random_forest.n_estimators=300
```

### Model Registry

```bash
# Tag model versions
git tag model-v1.0

# Push models to remote storage
dvc push
```

## 📊 Understanding the Results

After running the pipeline, you'll find:

1. **Model Comparison Report**: `results/model_comparison_report.csv`

   - Comprehensive metrics for all models
   - Sorted by performance

2. **Visualizations**: `results/*.png`

   - Confusion matrices
   - ROC curves
   - Feature importance plots
   - Learning curves

3. **Trained Models**: `models/*.joblib`
   - Serialized model files
   - Ready for deployment

## 🔄 MLOps Best Practices Implemented

### 1. **Reproducibility**

- Fixed random seeds
- Version-controlled code and data
- Parameterized configurations

### 2. **Modularity**

- Separate modules for each pipeline step
- Clear interfaces between components
- Reusable functions

### 3. **Testing**

- Data validation
- Model performance thresholds
- Unit tests (in `tests/` directory)

### 4. **Monitoring**

- Comprehensive logging
- Performance metrics tracking
- Data drift detection capabilities

### 5. **Version Control**

- Git for code versioning
- DVC for data and model versioning
- Experiment tracking

## 🧪 Extending the Pipeline

### Adding New Models

1. Edit `model_building.py`
2. Add model to `define_models()` method
3. Add hyperparameters to `define_hyperparameters()`

### Adding New Features

1. Edit `feature_engineering.py`
2. Add feature creation logic to appropriate methods
3. Update configuration files

### Adding New Data Sources

1. Edit `data_ingestion.py`
2. Add new data loading methods
3. Update validation logic

## 🚨 Troubleshooting

### Common Issues

1. **Import Errors**

   ```bash
   # Ensure all dependencies are installed
   pip install -r requirements.txt
   ```

2. **DVC Issues**

   ```bash
   # Reinitialize DVC if needed
   dvc init --force
   ```

3. **Memory Issues**
   ```bash
   # Reduce dataset size or use sampling
   # Edit config.yaml to adjust parameters
   ```

## 📚 Learning Resources

### MLOps Concepts

- [MLOps Principles](https://ml-ops.org/)
- [DVC Documentation](https://dvc.org/doc)
- [MLflow Documentation](https://mlflow.org/docs/latest/index.html)

### DevOps to MLOps Transition

- **CI/CD for ML**: Automated testing and deployment
- **Infrastructure as Code**: Reproducible environments
- **Monitoring**: Model performance and data quality
- **Versioning**: Code, data, and models

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License.

## 🙋‍♂️ Support

For questions or issues:

1. Check the troubleshooting section
2. Review DVC documentation
3. Open an issue in the repository

---

**Happy Learning MLOps! 🚀**
