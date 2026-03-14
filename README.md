# car-price MLOps project

This repository contains a simple end-to-end workflow for predicting car prices using linear regression.

## Project structure

- `data.csv` - raw dataset used in the workbook.
- `src/car_price/` - core package with data loading, feature engineering, model training, and evaluation.
- `scripts/` - scripts to run the ML pipeline.
- `artifacts/` - directory where intermediate artifacts (.npy, .pkl) are stored.
- `requirements.txt` - Python dependencies.

## Pipeline

The ML pipeline consists of sequential steps, where each step consumes artifacts from the previous one:

1. **Preprocess** (`scripts/preprocess.py`): Load raw data, clean, split into train/val/test, save as `.npy` files.
2. **Validate** (`scripts/validate_data.py`): Check data quality and drift using Evidently, generate HTML reports.
3. **Features** (`scripts/features.py`): Load preprocessed data, engineer features, save feature matrices as `.npy`.
4. **Train** (`scripts/train.py`): Load features and targets, train model, save model as `.pkl`.
5. **Evaluate** (`scripts/evaluate.py`): Load model and data, compute metrics, save metrics as `.pkl`.
6. **Predict** (`scripts/predict.py`): Load model, prepare features for new data, make predictions.

## Usage

### Quick Start (Run Entire Pipeline)

```bash
python main.py
```

This runs all steps: preprocessing, feature engineering, training, evaluation, and predictions.

### Manual Steps

If you prefer to run each step individually:

```bash
# Preprocess data
python scripts/preprocess.py --data data.csv --artifacts artifacts

# Validate data
python scripts/validate_data.py

# Engineer features
python scripts/features.py --artifacts artifacts

# Train model
python scripts/train.py --artifacts artifacts --model-path artifacts/model.pkl

# Evaluate model
python scripts/evaluate.py --artifacts artifacts --model-path artifacts/model.pkl --metrics-path artifacts/metrics.pkl

# Run predictions
python scripts/predict.py --data data.csv --artifacts artifacts --model-path artifacts/model.pkl

# Launch the web app
streamlit run streamlit_app.py
```

## Notes

- The model predicts the log-transformed MSRP (`np.log1p`) and the training/evaluation uses RMSE on the transformed scale.
- Feature engineering is based on the notebook from the course.
- Artifacts are saved as `.csv` (for dataframes), `.npy` (for arrays), and `.pkl` (for models/metrics) for efficient storage and loading.

## 📦 Generated Artifacts

Running the pipeline creates these files in `artifacts/`:
- **`.csv`**: `df_train.csv`, `df_val.csv`, `df_test.csv`
- **`.npy`**: `X_train.npy`, `X_val.npy`, `X_test.npy`, `y_train.npy`, `y_val.npy`, `y_test.npy`
- **`.pkl`**: `model.pkl`, `metrics.pkl`
- **`.html`**: `data_quality_train.html`, `data_drift_train_val.html` (Evidently reports)

## 🚀 Web App

After training the model, launch the interactive web app:

```bash
streamlit run streamlit_app.py
```

This opens a browser window where you can input car features and get price predictions.
