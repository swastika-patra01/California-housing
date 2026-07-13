# Task 1 — Build & Evaluate a Linear Regression Model (House Price Predictor)

**Internship:** AI & Machine Learning — MainCrafts Technology
**Author:** Avish Paikaray

## Objective

Train a Linear Regression model on the California Housing dataset to predict median
house value, covering the full ML workflow: data loading, EDA, preprocessing, training,
evaluation, and reporting.

## Contents

| File | Description |
|---|---|
| `task1_ml_linear_regression.ipynb` | Full notebook — EDA, training, evaluation, plots, and comments |
| `Task1_Report.pdf` | 4-page report summarizing EDA, model, metrics, and improvement ideas |
| `house_price_model.pkl` | Saved trained model |
| `predict.py` | Small script to load the model and predict on new inputs |
| `california_housing.csv` | Local copy of the dataset (used as an offline fallback) |

## Results

| Metric | Value |
|---|---|
| MAE | 0.540 (~$54,000) |
| RMSE | 0.751 (~$75,100) |
| R² | 0.587 |

## How to Run

```bash
python -m venv venv
source venv/bin/activate   # venv\Scripts\activate on Windows
pip install pandas numpy scikit-learn matplotlib seaborn jupyter

jupyter notebook task1_ml_linear_regression.ipynb
```

The notebook first tries `sklearn.datasets.fetch_california_housing()`; if that download
is blocked by network settings, it automatically falls back to the bundled
`california_housing.csv` (identical data, reconstructed from the same StatLib source).

To predict on new inputs after training:

```bash
python predict.py
```

## Key Findings

- Median income (`MedInc`) is the strongest predictor of house value.
- The linear model explains ~59% of the variance (R² = 0.587); residuals show the model
  under-predicts the highest-value districts, partly due to a $500,000 cap in the source data.
- Non-linear models (Random Forest, Gradient Boosting) and better handling of geography
  and outliers would likely raise R² above 0.7–0.8.
