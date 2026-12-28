# Task 3 Results — Supervised & Unsupervised Models

| Model | Validation score |
|---|---|
| LogisticRegression (acc) | 0.8475 |
| DecisionTreeClassifier (acc) | 0.8975 |
| RandomForestClassifier (acc) | 0.9375 |
| HistGradientBoosting fallback (acc) | 0.9275 |
| LinearRegression (R2) | 0.9364 (RMSE 18567.8) |
| Ridge alpha=10 (R2) | 0.9367 (RMSE 18518.1) |
| Lasso alpha=50 (R2) | 0.9369 (RMSE 18497.1) |
| K-Means k=3 (silhouette) | 0.4016 |

- Elbow & silhouette plot: `outputs\task3_kmeans_elbow_silhouette.png`
- K-Means clustering features: `['income', 'debt_to_income', 'credit_score']`