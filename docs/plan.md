# ML + DL Practical Plan

## Problem and approach
Build one structured Jupyter notebook that covers three dataset types (tabular, image, time series), applies classical ML + deep learning models where meaningful, compares results with consistent metrics, and explains model suitability with focus on RMSE and regression loss functions.

## Dataset choices (offline-friendly)
1. **Tabular (Regression):** `sklearn.datasets.load_diabetes`
2. **Image (Classification):** `sklearn.datasets.load_digits`
3. **Time Series (Forecasting/Regression):** `statsmodels.datasets.sunspots`

## Modeling plan by dataset
1. **Tabular (regression)**
   - Linear Regression (baseline)
   - Polynomial Regression (non-linear regression via polynomial features + linear model)
   - Decision Tree Regressor / Random Forest Regressor (tree-based)
   - MLP Regressor (neural network)
   - Metrics: RMSE, MAE, R2
2. **Image (classification)**
   - Decision Tree Classifier / Random Forest Classifier (tree-based)
   - MLP Classifier (neural network)
   - Small CNN (deep learning, Keras/PyTorch; Keras preferred)
   - Metrics: accuracy, macro F1, confusion matrix
3. **Time series (forecasting framed as supervised regression)**
   - Convert series to lag-feature dataset
   - Linear Regression
   - Random Forest Regressor
   - MLP/LSTM (neural network; choose MLP first for simplicity, optional LSTM if runtime permits)
   - Metrics: RMSE, MAE, MAPE

## RMSE and loss-function study
1. Explain RMSE interpretation and why it is sensitive to large errors.
2. Compare regression losses: MSE, MAE, Huber, Log-Cosh.
3. Train the same tabular neural regressor with multiple losses and compare:
   - Convergence behavior
   - Final RMSE/MAE on validation/test data
   - Robustness to outliers
4. Summarize when each loss is preferable.

## Notebook structure (`practical_ml_dl.ipynb`)
1. Setup and imports
2. Reproducibility config (seed, warnings, plotting style)
3. Dataset 1: tabular workflow
4. Dataset 2: image workflow
5. Dataset 3: time-series workflow
6. RMSE and loss-function deep dive
7. Comparative summary tables + final conclusions on suitability

## Setup requirements
- Python 3.10+ (recommended)
- Core libs: `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`, `scipy`, `jupyter`
- Deep learning: `tensorflow` (preferred), fallback `torch` only if TensorFlow unavailable
- Time series data utility: `statsmodels`

## Environment setup commands (Anaconda)
```powershell
conda create -n mlcomp python=3.10 -y
conda activate mlcomp
conda install -y numpy pandas matplotlib seaborn scikit-learn scipy jupyter statsmodels
pip install tensorflow
```

## Execution and outputs
1. Run notebook top-to-bottom.
2. Save comparison tables (per dataset) and one final cross-task suitability table.
3. End with explicit justification:
   - Best algorithm per task
   - Why that algorithm fits data characteristics
   - How RMSE and training loss choice affected outcomes

## Notes
- Keep models right-sized to run on CPU.
- Use train/validation/test discipline and prevent data leakage.
- Keep preprocessing consistent (scaling where needed, especially for linear/NN models).
