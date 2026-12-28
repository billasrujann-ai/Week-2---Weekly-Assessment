# Task 1 Notes — Concepts, Splits & Leakage

## Problem Classification
- **Spam detection:** Supervised (labeled spam/not-spam emails).
- **Customer segmentation:** Unsupervised (grouping customers without target labels).
- **House price prediction:** Supervised (continuous target regression).
- **Anomaly detection:** Unsupervised (outlier/rare-event detection; supervised if labeled fraud data is available).

## ML Workflow (7 Steps)
1. Define problem framing, business constraints, and evaluation metrics.
2. Collect data and perform EDA (missingness, types, class balance).
3. Split data into train/validation/test (60/20/20 stratified, test set held out).
4. Build preprocessing and feature engineering inside pipelines/ColumnTransformer.
5. Train baseline and candidate models with cross-validation.
6. Tune hyperparameters and perform error analysis without touching the test set.
7. Run final test evaluation, package artifacts, and monitor drift in production.

## Data Leakage Explanation (Scaling)
Fitting `StandardScaler` on the full dataset before splitting leaks validation and test distribution statistics (mean and variance) into training. That produces an artificially optimistic score that fails to reflect unseen real-world data. Fitting only on the training split keeps validation and test evaluation honest. In production, new records arrive sequentially, so train-fitted pipeline scaling is required.
