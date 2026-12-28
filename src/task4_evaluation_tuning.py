from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
DATA_PATH = Path("data/loan_customers.csv")
ROC_PLOT_PATH = Path("outputs/task4_roc_curves.png")
REPORT_PATH = Path("reports/task4_results.md")

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False


def build_preprocessor(numeric_cols: list[str], categorical_cols: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imp", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                numeric_cols,
            ),
            (
                "cat",
                Pipeline([
                    ("imp", SimpleImputer(strategy="most_frequent")),
                    ("ohe", OneHotEncoder(handle_unknown="ignore")),
                ]),
                categorical_cols,
            ),
        ]
    )


def main() -> None:
    ROC_PLOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    target_clf = "default"
    target_reg = "loan_amount"

    drop_cols = [c for c in [target_clf, target_reg] if c in df.columns]
    X = df.drop(columns=drop_cols)
    y = df[target_clf].astype(int)

    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    # 60 / 20 / 20 stratified split (test set kept strictly for one-time final eval)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.40, stratify=y, random_state=RANDOM_STATE
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=RANDOM_STATE
    )

    class_counts = y.value_counts().to_dict()
    imbalance_note = (
        f"Class distribution {class_counts}: if 90% of loans are non-default, a dummy model "
        "predicting 0 everywhere gets 90% accuracy with 0 recall on defaults."
    )
    print(f"\nClass imbalance note: {imbalance_note}")

    base_models = {
        "LogisticRegression": Pipeline([
            ("prep", build_preprocessor(numeric_cols, categorical_cols)),
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]),
        "DecisionTree": Pipeline([
            ("prep", build_preprocessor(numeric_cols, categorical_cols)),
            ("clf", DecisionTreeClassifier(max_depth=5, random_state=RANDOM_STATE)),
        ]),
        "RandomForest": Pipeline([
            ("prep", build_preprocessor(numeric_cols, categorical_cols)),
            ("clf", RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=RANDOM_STATE)),
        ]),
    }

    val_probs = {}
    metrics_rows = []

    print("\n--- Validation Metrics per Classifier ---")
    for name, pipe in base_models.items():
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_val)
        probs = pipe.predict_proba(X_val)[:, 1]
        val_probs[name] = probs

        acc = accuracy_score(y_val, preds)
        prec = precision_score(y_val, preds, zero_division=0)
        rec = recall_score(y_val, preds, zero_division=0)
        f1 = f1_score(y_val, preds, zero_division=0)
        auc = roc_auc_score(y_val, probs)
        cm = confusion_matrix(y_val, preds)

        metrics_rows.append((name, acc, prec, rec, f1, auc))
        print(f"{name}: acc={acc:.4f}, prec={prec:.4f}, rec={rec:.4f}, f1={f1:.4f}, auc={auc:.4f}")
        print(f"Confusion matrix:\n{cm}\n")

    # ROC curves for 3 models in one chart
    plt.figure(figsize=(7.5, 5.5))
    for name, probs in val_probs.items():
        fpr, tpr, _ = roc_curve(y_val, probs)
        auc = roc_auc_score(y_val, probs)
        plt.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Validation ROC Curves (3 Models)")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(ROC_PLOT_PATH, dpi=150)
    plt.close()

    # Threshold tuning on RandomForest probabilities for recall >= 0.75
    rf_probs = val_probs["RandomForest"]
    precisions, recalls, thresholds = precision_recall_curve(y_val, rf_probs)
    chosen_threshold = 0.5
    chosen_prec = precision_score(y_val, (rf_probs >= 0.5).astype(int), zero_division=0)
    chosen_rec = recall_score(y_val, (rf_probs >= 0.5).astype(int), zero_division=0)

    valid_idx = [i for i in range(len(thresholds)) if recalls[i] >= 0.75]
    if valid_idx:
        # Highest threshold that still achieves recall >= 0.75
        best_i = max(valid_idx, key=lambda i: thresholds[i])
        chosen_threshold = float(thresholds[best_i])
        chosen_prec = float(precisions[best_i])
        chosen_rec = float(recalls[best_i])

    print(
        f"Threshold tuning (RF, recall>=0.75): threshold={chosen_threshold:.4f}, "
        f"recall={chosen_rec:.4f}, precision={chosen_prec:.4f}"
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # GridSearchCV on RandomForest (3 parameters)
    rf_pipe = Pipeline([
        ("prep", build_preprocessor(numeric_cols, categorical_cols)),
        ("clf", RandomForestClassifier(n_estimators=150, n_jobs=-1, random_state=RANDOM_STATE)),
    ])
    rf_grid = GridSearchCV(
        rf_pipe,
        param_grid={
            "clf__max_depth": [5, 10, None],
            "clf__min_samples_split": [2, 5, 10],
            "clf__max_features": ["sqrt", "log2"],
        },
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
    )
    rf_grid.fit(X_train, y_train)
    rf_best_val_probs = rf_grid.best_estimator_.predict_proba(X_val)[:, 1]
    rf_best_val_preds = (rf_best_val_probs >= 0.5).astype(int)
    rf_best_auc = roc_auc_score(y_val, rf_best_val_probs)
    rf_best_f1 = f1_score(y_val, rf_best_val_preds, zero_division=0)
    print(f"RF GridSearch best params: {rf_grid.best_params_} | CV AUC={rf_grid.best_score_:.4f}")

    # RandomizedSearchCV (n_iter=15) on XGBoost or fallback
    if HAS_XGB:
        xgb_est = XGBClassifier(
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        xgb_param_dist = {
            "clf__n_estimators": [100, 200, 300],
            "clf__max_depth": [3, 4, 6, 8],
            "clf__learning_rate": [0.01, 0.05, 0.1, 0.2],
            "clf__subsample": [0.7, 0.85, 1.0],
            "clf__colsample_bytree": [0.7, 0.85, 1.0],
        }
        xgb_label = "XGBoost"
    else:
        xgb_est = HistGradientBoostingClassifier(random_state=RANDOM_STATE)
        xgb_param_dist = {
            "clf__max_iter": [100, 200, 300],
            "clf__max_depth": [3, 5, 8, None],
            "clf__learning_rate": [0.02, 0.05, 0.1, 0.2],
            "clf__min_samples_leaf": [10, 20, 40],
        }
        xgb_label = "HistGradientBoosting (fallback)"

    xgb_pipe = Pipeline([
        ("prep", build_preprocessor(numeric_cols, categorical_cols)),
        ("clf", xgb_est),
    ])
    xgb_search = RandomizedSearchCV(
        xgb_pipe,
        param_distributions=xgb_param_dist,
        n_iter=15,
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    xgb_search.fit(X_train, y_train)
    xgb_best_val_probs = xgb_search.best_estimator_.predict_proba(X_val)[:, 1]
    xgb_best_val_preds = (xgb_best_val_probs >= 0.5).astype(int)
    xgb_best_auc = roc_auc_score(y_val, xgb_best_val_probs)
    xgb_best_f1 = f1_score(y_val, xgb_best_val_preds, zero_division=0)
    print(f"{xgb_label} RandomizedSearch best params: {xgb_search.best_params_} | CV AUC={xgb_search.best_score_:.4f}")

    # Pick single best classifier by validation ROC-AUC
    candidates = [
        ("RandomForest (GridSearch)", rf_grid.best_estimator_, rf_best_auc, rf_best_f1),
        (f"{xgb_label} (RandomizedSearch)", xgb_search.best_estimator_, xgb_best_auc, xgb_best_f1),
    ]
    best_name, best_model, best_val_auc, best_val_f1 = max(candidates, key=lambda x: x[2])

    # Single final evaluation on test set
    test_probs = best_model.predict_proba(X_test)[:, 1]
    test_preds = (test_probs >= 0.5).astype(int)
    test_auc = roc_auc_score(y_test, test_probs)
    test_f1 = f1_score(y_test, test_preds, zero_division=0)
    test_acc = accuracy_score(y_test, test_preds)
    test_cm = confusion_matrix(y_test, test_preds)
    print(f"\nBest model: {best_name} | ROC-AUC {test_auc:.4f} | F1 {test_f1:.4f} | Acc {test_acc:.4f}")
    print(f"Test confusion matrix:\n{test_cm}")

    # Regression vs mean baseline
    reg_summary = "Regression target not found."
    if target_reg in df.columns:
        X_reg = df.drop(columns=[c for c in [target_reg, target_clf] if c in df.columns])
        y_reg = df[target_reg].astype(float)

        Xr_train, Xr_temp, yr_train, yr_temp = train_test_split(
            X_reg, y_reg, test_size=0.40, random_state=RANDOM_STATE
        )
        Xr_val, Xr_test, yr_val, yr_test = train_test_split(
            Xr_temp, yr_temp, test_size=0.50, random_state=RANDOM_STATE
        )

        reg_num = X_reg.select_dtypes(include=[np.number]).columns.tolist()
        reg_cat = [c for c in X_reg.columns if c not in reg_num]

        baseline = DummyRegressor(strategy="mean")
        baseline.fit(Xr_train, yr_train)
        base_preds = baseline.predict(Xr_test)
        base_mae = mean_absolute_error(yr_test, base_preds)
        base_rmse = np.sqrt(mean_squared_error(yr_test, base_preds))
        base_r2 = r2_score(yr_test, base_preds)

        reg_pipe = Pipeline([
            ("prep", build_preprocessor(reg_num, reg_cat)),
            ("reg", Ridge(alpha=10.0, random_state=RANDOM_STATE)),
        ])
        reg_pipe.fit(Xr_train, yr_train)
        reg_preds = reg_pipe.predict(Xr_test)
        reg_mae = mean_absolute_error(yr_test, reg_preds)
        reg_rmse = np.sqrt(mean_squared_error(yr_test, reg_preds))
        reg_r2 = r2_score(yr_test, reg_preds)

        reg_summary = (
            f"Regression: MAE {reg_mae:.2f} RMSE {reg_rmse:.2f} R2 {reg_r2:.4f} "
            f"vs baseline (MAE {base_mae:.2f}, RMSE {base_rmse:.2f}, R2 {base_r2:.4f})"
        )
        print(reg_summary)

    report_lines = [
        "# Task 4 Results — Evaluation & Tuning",
        "",
        f"- **Best model:** {best_name} | ROC-AUC {test_auc:.4f} | F1 {test_f1:.4f} | Acc {test_acc:.4f}",
        f"- **{reg_summary}**",
        f"- **Imbalance note:** {imbalance_note}",
        f"- **Threshold tuning (recall >= 0.75):** threshold={chosen_threshold:.4f}, precision={chosen_prec:.4f}, recall={chosen_rec:.4f}",
        f"- **RF GridSearch best params:** `{rf_grid.best_params_}` (CV AUC {rf_grid.best_score_:.4f})",
        f"- **{xgb_label} RandomizedSearch best params:** `{xgb_search.best_params_}` (CV AUC {xgb_search.best_score_:.4f})",
        f"- **ROC curves plot:** `{ROC_PLOT_PATH}`",
        "",
        "## Validation Classifier Metrics",
        "",
        "| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |",
        "|---|---|---|---|---|---|",
    ]
    for name, acc, prec, rec, f1, auc in metrics_rows:
        report_lines.append(f"| {name} | {acc:.4f} | {prec:.4f} | {rec:.4f} | {f1:.4f} | {auc:.4f} |")

    REPORT_PATH.write_text("\n".join(report_lines), encoding="utf-8")


if __name__ == "__main__":
    main()