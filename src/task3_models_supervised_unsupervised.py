from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans

RANDOM_STATE = 42
DATA_PATH = Path("data/loan_customers.csv")
OUTPUT_PLOT = Path("outputs/task3_kmeans_elbow_silhouette.png")
REPORT_PATH = Path("reports/task3_results.md")

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    from sklearn.ensemble import HistGradientBoostingClassifier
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


def get_feature_names(prep: ColumnTransformer, numeric_cols: list[str], categorical_cols: list[str]) -> list[str]:
    names = list(numeric_cols)
    if categorical_cols:
        ohe = prep.named_transformers_["cat"].named_steps["ohe"]
        names.extend(ohe.get_feature_names_out(categorical_cols).tolist())
    return names


def main() -> None:
    OUTPUT_PLOT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    target_clf = "default"
    target_reg = "loan_amount"

    drop_cols = [c for c in [target_clf, target_reg] if c in df.columns]
    X = df.drop(columns=drop_cols)
    y = df[target_clf].astype(int)

    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    # 60 / 20 / 20 stratified split (test set kept aside)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.40, stratify=y, random_state=RANDOM_STATE
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=RANDOM_STATE
    )

    results: list[tuple[str, str]] = []

    # 1. LogisticRegression pipeline
    lr_pipe = Pipeline([
        ("prep", build_preprocessor(numeric_cols, categorical_cols)),
        ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ])
    lr_pipe.fit(X_train, y_train)
    lr_val_acc = accuracy_score(y_val, lr_pipe.predict(X_val))
    results.append(("LogisticRegression (acc)", f"{lr_val_acc:.4f}"))

    # predict_proba vs predict for 5 validation rows
    sample_probs = lr_pipe.predict_proba(X_val.iloc[:5])
    sample_preds = lr_pipe.predict(X_val.iloc[:5])
    print("\n--- LogisticRegression: predict_proba vs predict (5 rows) ---")
    for i in range(5):
        print(
            f"Row {i}: P(0)={sample_probs[i, 0]:.3f}, P(1)={sample_probs[i, 1]:.3f} "
            f"-> pred={sample_preds[i]} (actual={y_val.iloc[i]})"
        )

    # 2. DecisionTreeClassifier pipeline
    dt_pipe = Pipeline([
        ("prep", build_preprocessor(numeric_cols, categorical_cols)),
        ("clf", DecisionTreeClassifier(max_depth=5, random_state=RANDOM_STATE)),
    ])
    dt_pipe.fit(X_train, y_train)
    dt_val_acc = accuracy_score(y_val, dt_pipe.predict(X_val))
    results.append(("DecisionTreeClassifier (acc)", f"{dt_val_acc:.4f}"))

    # 3. RandomForestClassifier pipeline with OOB score
    rf_pipe = Pipeline([
        ("prep", build_preprocessor(numeric_cols, categorical_cols)),
        (
            "clf",
            RandomForestClassifier(
                n_estimators=200,
                bootstrap=True,
                oob_score=True,
                n_jobs=-1,
                random_state=RANDOM_STATE,
            ),
        ),
    ])
    rf_pipe.fit(X_train, y_train)
    rf_val_acc = accuracy_score(y_val, rf_pipe.predict(X_val))
    rf_oob = rf_pipe.named_steps["clf"].oob_score_
    print(f"\nRandomForest OOB score: {rf_oob:.4f}")
    results.append(("RandomForestClassifier (acc)", f"{rf_val_acc:.4f}"))

    rf_feat_names = get_feature_names(rf_pipe.named_steps["prep"], numeric_cols, categorical_cols)
    rf_importances = rf_pipe.named_steps["clf"].feature_importances_
    top_rf = pd.Series(rf_importances, index=rf_feat_names).sort_values(ascending=False).head(5)
    print("\n--- Top 5 Features: RandomForest ---")
    print(top_rf.round(4))

    # 4. XGBClassifier with early stopping on validation set
    xgb_prep = build_preprocessor(numeric_cols, categorical_cols)
    X_train_xgb = xgb_prep.fit_transform(X_train)
    X_val_xgb = xgb_prep.transform(X_val)
    xgb_feat_names = get_feature_names(xgb_prep, numeric_cols, categorical_cols)

    if HAS_XGB:
        xgb_clf = XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            early_stopping_rounds=20,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        xgb_clf.fit(X_train_xgb, y_train, eval_set=[(X_val_xgb, y_val)], verbose=False)
        xgb_val_acc = accuracy_score(y_val, xgb_clf.predict(X_val_xgb))
        results.append(("XGBClassifier early-stop (acc)", f"{xgb_val_acc:.4f}"))
        top_xgb = pd.Series(xgb_clf.feature_importances_, index=xgb_feat_names).sort_values(ascending=False).head(5)
        print("\n--- Top 5 Features: XGBoost ---")
        print(top_xgb.round(4))
    else:
        hgb_clf = HistGradientBoostingClassifier(max_iter=200, random_state=RANDOM_STATE)
        hgb_clf.fit(X_train_xgb, y_train)
        hgb_val_acc = accuracy_score(y_val, hgb_clf.predict(X_val_xgb))
        results.append(("HistGradientBoosting fallback (acc)", f"{hgb_val_acc:.4f}"))
        print("\nNote: xgboost not installed; used HistGradientBoostingClassifier fallback.")

    # 5. Regression: LinearRegression, Ridge, Lasso predicting loan_amount
    if target_reg in df.columns:
        X_reg = df.drop(columns=[c for c in [target_reg, target_clf] if c in df.columns])
        y_reg = df[target_reg].astype(float)

        Xr_train, Xr_temp, yr_train, yr_temp = train_test_split(
            X_reg, y_reg, test_size=0.40, random_state=RANDOM_STATE
        )
        Xr_val, _, yr_val, _ = train_test_split(
            Xr_temp, yr_temp, test_size=0.50, random_state=RANDOM_STATE
        )

        reg_num = X_reg.select_dtypes(include=[np.number]).columns.tolist()
        reg_cat = [c for c in X_reg.columns if c not in reg_num]

        reg_models = {
            "LinearRegression (R2)": LinearRegression(),
            "Ridge alpha=10 (R2)": Ridge(alpha=10.0, random_state=RANDOM_STATE),
            "Lasso alpha=50 (R2)": Lasso(alpha=50.0, max_iter=5000, random_state=RANDOM_STATE),
        }

        print("\n--- Regression Coefficients Comparison (predicting loan_amount) ---")
        coef_rows = {}
        for label, estimator in reg_models.items():
            pipe = Pipeline([
                ("prep", build_preprocessor(reg_num, reg_cat)),
                ("reg", estimator),
            ])
            pipe.fit(Xr_train, yr_train)
            preds = pipe.predict(Xr_val)
            r2 = r2_score(yr_val, preds)
            rmse = np.sqrt(mean_squared_error(yr_val, preds))
            results.append((label, f"{r2:.4f} (RMSE {rmse:.1f})"))

            feat_names = get_feature_names(pipe.named_steps["prep"], reg_num, reg_cat)
            coefs = pipe.named_steps["reg"].coef_
            coef_rows[label] = pd.Series(coefs, index=feat_names)

            if isinstance(estimator, Lasso):
                zero_count = int(np.sum(np.isclose(coefs, 0.0, atol=1e-6)))
                print(f"Lasso zero coefficients: {zero_count} / {len(coefs)}")

        coef_df = pd.DataFrame(coef_rows).round(2)
        print(coef_df)

    # 6. K-Means for k = 2..8 on numeric columns
    cluster_cols = [c for c in ["income", "debt_to_income", "credit_score"] if c in df.columns]
    X_cluster = SimpleImputer(strategy="median").fit_transform(df[cluster_cols])
    X_cluster_scaled = StandardScaler().fit_transform(X_cluster)

    k_values = list(range(2, 9))
    inertias = []
    sil_scores = []

    for k in k_values:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        labels = km.fit_predict(X_cluster_scaled)
        inertias.append(km.inertia_)
        sil_scores.append(silhouette_score(X_cluster_scaled, labels))

    best_k = k_values[int(np.argmax(sil_scores))]
    best_sil = max(sil_scores)
    results.append((f"K-Means k={best_k} (silhouette)", f"{best_sil:.4f}"))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(k_values, inertias, marker="o")
    axes[0].set_title("Elbow Curve (Inertia)")
    axes[0].set_xlabel("k")
    axes[0].set_ylabel("Inertia")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(k_values, sil_scores, marker="s")
    axes[1].set_title("Silhouette Score vs k")
    axes[1].set_xlabel("k")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUTPUT_PLOT, dpi=150)
    plt.close()

    km_best = KMeans(n_clusters=best_k, n_init=10, random_state=RANDOM_STATE)
    seg_labels = km_best.fit_predict(X_cluster_scaled)
    seg_summary = df[cluster_cols].copy()
    seg_summary["segment"] = seg_labels
    print(f"\n--- K-Means Segment Summary (best k={best_k}, silhouette={best_sil:.4f}) ---")
    print(seg_summary.groupby("segment").agg(["count", "mean"]).round(2))

    # Submission results table
    print("\n| Model | Validation score |")
    print("|---|---|")
    for model_name, score in results:
        print(f"| {model_name} | {score} |")

    report_lines = [
        "# Task 3 Results — Supervised & Unsupervised Models",
        "",
        "| Model | Validation score |",
        "|---|---|",
    ]
    for model_name, score in results:
        report_lines.append(f"| {model_name} | {score} |")
    report_lines.extend([
        "",
        f"- Elbow & silhouette plot: `{OUTPUT_PLOT}`",
        f"- K-Means clustering features: `{cluster_cols}`",
    ])
    REPORT_PATH.write_text("\n".join(report_lines), encoding="utf-8")


if __name__ == "__main__":
    main()