from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

RANDOM_STATE = 42
DATA_PATH = Path("data/loan_customers.csv")
ARTIFACT_PATH = Path("artifacts/task2_pipeline.joblib")


def prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    rng = np.random.default_rng(RANDOM_STATE)

    # Add realistic optional columns if missing so Task 2 works directly on existing CSV
    if "application_date" not in out.columns:
        start = pd.Timestamp("2025-01-01")
        offsets = rng.integers(0, 365, size=len(out))
        out["application_date"] = (start + pd.to_timedelta(offsets, unit="D")).strftime("%Y-%m-%d")

    if "employment_type" not in out.columns:
        out["employment_type"] = rng.choice(
            ["salaried", "self_employed", "contract"],
            size=len(out),
            p=[0.65, 0.25, 0.10],
        )

    if "tenure_tier" not in out.columns:
        out["tenure_tier"] = pd.cut(
            out["tenure_months"],
            bins=[0, 24, 48, 120],
            labels=["short", "medium", "long"],
        ).astype(str)

    # Inject a few realistic missing values to exercise SimpleImputer & KNNImputer
    if out["credit_score"].isna().sum() == 0:
        miss_idx = rng.choice(out.index, size=max(5, len(out) // 100), replace=False)
        out.loc[miss_idx[: len(miss_idx) // 2], "credit_score"] = np.nan
        out.loc[miss_idx[len(miss_idx) // 2 :], "employment_type"] = np.nan

    return out


def add_engineered_features(X: pd.DataFrame) -> pd.DataFrame:
    df = X.copy()

    # 1. Date decomposition
    dt = pd.to_datetime(df["application_date"], errors="coerce")
    df["app_year"] = dt.dt.year.fillna(2025).astype(int)
    df["app_month"] = dt.dt.month.fillna(1).astype(int)
    df["app_dayofweek"] = dt.dt.day_of_week.fillna(0).astype(int)

    # 2. Interaction feature
    df["income_to_loan"] = df["income"] / (df["loan_amount"].clip(lower=1.0))

    # 3. Log transform for skewed numeric columns
    df["log_income"] = np.log1p(df["income"].clip(lower=0.0))
    df["log_loan_amount"] = np.log1p(df["loan_amount"].clip(lower=0.0))

    return df.drop(columns=["application_date"], errors="ignore")


def main() -> None:
    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    raw_df = prepare_dataframe(pd.read_csv(DATA_PATH))

    target_col = "default"
    feature_cols = [
        "age",
        "income",
        "credit_score",
        "debt_to_income",
        "tenure_months",
        "existing_loans",
        "loan_amount",
        "application_date",
        "employment_type",
        "tenure_tier",
    ]
    X = raw_df[feature_cols]
    y = raw_df[target_col].astype(int)

    numeric_cols = [
        "age",
        "income",
        "credit_score",
        "debt_to_income",
        "tenure_months",
        "existing_loans",
        "loan_amount",
        "app_year",
        "app_month",
        "app_dayofweek",
        "income_to_loan",
        "log_income",
        "log_loan_amount",
    ]
    nominal_cols = ["employment_type"]
    ordinal_cols = ["tenure_tier"]

    # Quick comparison of KNNImputer on numeric columns (inside a clean check)
    knn_check_pipe = Pipeline([
        ("features", FunctionTransformer(add_engineered_features, validate=False)),
        (
            "prep",
            ColumnTransformer(
                transformers=[
                    (
                        "num_knn",
                        Pipeline([
                            ("knn_imp", KNNImputer(n_neighbors=5)),
                            ("scaler", StandardScaler()),
                        ]),
                        numeric_cols,
                    ),
                    (
                        "nom",
                        Pipeline([
                            ("imp", SimpleImputer(strategy="most_frequent")),
                            ("ohe", OneHotEncoder(handle_unknown="ignore")),
                        ]),
                        nominal_cols,
                    ),
                    (
                        "ord",
                        Pipeline([
                            ("imp", SimpleImputer(strategy="most_frequent")),
                            (
                                "oe",
                                OrdinalEncoder(
                                    categories=[["short", "medium", "long"]],
                                    handle_unknown="use_encoded_value",
                                    unknown_value=-1,
                                ),
                            ),
                        ]),
                        ordinal_cols,
                    ),
                ]
            ),
        ),
        ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ])

    # Main required pipeline: SimpleImputer (median/most_frequent) + encoders + scaling + model
    preprocessor = ColumnTransformer(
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
                "nom",
                Pipeline([
                    ("imp", SimpleImputer(strategy="most_frequent")),
                    ("ohe", OneHotEncoder(handle_unknown="ignore")),
                ]),
                nominal_cols,
            ),
            (
                "ord",
                Pipeline([
                    ("imp", SimpleImputer(strategy="most_frequent")),
                    (
                        "oe",
                        OrdinalEncoder(
                            categories=[["short", "medium", "long"]],
                            handle_unknown="use_encoded_value",
                            unknown_value=-1,
                        ),
                    ),
                ]),
                ordinal_cols,
            ),
        ]
    )

    pipeline = Pipeline([
        ("features", FunctionTransformer(add_engineered_features, validate=False)),
        ("prep", preprocessor),
        ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(pipeline, X, y, cv=cv, scoring="accuracy")
    knn_scores = cross_val_score(knn_check_pipe, X, y, cv=cv, scoring="accuracy")

    print(f"Pipeline CV accuracy: {cv_scores.mean():.2f} +/- {cv_scores.std():.2f}")
    print(f"KNNImputer CV accuracy: {knn_scores.mean():.2f} +/- {knn_scores.std():.2f}")

    # Fit on full dataset and save with joblib
    pipeline.fit(X, y)
    joblib.dump(pipeline, ARTIFACT_PATH)

    # Load and predict for 3 new raw rows
    loaded_pipe = joblib.load(ARTIFACT_PATH)
    new_rows = pd.DataFrame([
        {
            "age": 29,
            "income": 55000,
            "credit_score": np.nan,
            "debt_to_income": 0.38,
            "tenure_months": 24,
            "existing_loans": 1,
            "loan_amount": 120000,
            "application_date": "2026-03-15",
            "employment_type": "salaried",
            "tenure_tier": "short",
        },
        {
            "age": 48,
            "income": 145000,
            "credit_score": 760,
            "debt_to_income": 0.19,
            "tenure_months": 48,
            "existing_loans": 2,
            "loan_amount": 250000,
            "application_date": "2026-07-22",
            "employment_type": np.nan,
            "tenure_tier": "medium",
        },
        {
            "age": 36,
            "income": 82000,
            "credit_score": 640,
            "debt_to_income": 0.52,
            "tenure_months": 60,
            "existing_loans": 4,
            "loan_amount": 310000,
            "application_date": "2026-11-05",
            "employment_type": "contract",
            "tenure_tier": "long",
        },
    ])
    preds = loaded_pipe.predict(new_rows)
    print(f"Predictions for 3 new rows: {preds}")


if __name__ == "__main__":
    main()