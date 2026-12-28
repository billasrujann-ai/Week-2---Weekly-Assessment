from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
DATA_PATH = Path("data/loan_customers.csv")
OUTPUT_DIR = Path("outputs")


def load_or_create_dataset() -> tuple[pd.DataFrame, pd.Series]:
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)

    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH)
    else:
        rng = np.random.default_rng(RANDOM_STATE)
        X_num, y = make_classification(
            n_samples=2000,
            n_features=6,
            n_informative=4,
            n_redundant=1,
            weights=[0.82, 0.18],
            flip_y=0.03,
            random_state=RANDOM_STATE,
        )
        df = pd.DataFrame(
            X_num,
            columns=[
                "age_scaled",
                "income_scaled",
                "credit_score_scaled",
                "dti_scaled",
                "tenure_scaled",
                "existing_loans_scaled",
            ],
        )
        df["age"] = np.clip((df["age_scaled"] * 10 + 38).round(0), 21, 68)
        df["income"] = np.clip((df["income_scaled"] * 25000 + 65000).round(0), 18000, 250000)
        df["credit_score"] = np.clip((df["credit_score_scaled"] * 75 + 680).round(0), 350, 850)
        df["debt_to_income"] = np.clip(df["dti_scaled"] * 0.12 + 0.32, 0.05, 0.85)
        df["tenure_months"] = rng.choice([12, 24, 36, 48, 60], size=len(df))
        df["existing_loans"] = rng.integers(0, 5, size=len(df))
        df["loan_amount"] = (
            df["income"] * 2.2
            + (df["credit_score"] - 600) * 180
            - df["debt_to_income"] * 45000
            + rng.normal(0, 18000, size=len(df))
        ).clip(5000, 500000).round(2)
        df["default"] = y
        df.to_csv(DATA_PATH, index=False)

    feature_cols = [
        "age",
        "income",
        "credit_score",
        "debt_to_income",
        "tenure_months",
        "existing_loans",
    ]
    return df[feature_cols], df["default"]


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    X, y = load_or_create_dataset()

    # 1. 60/20/20 stratified split (test set kept aside)
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=RANDOM_STATE
    )
    print(f"Split shapes -> train: {X_train.shape}, val: {X_val.shape}, test: {X_test.shape}")

    # 2. Decision Tree overfitting check
    depths = [1, 3, 5, 10, None]
    train_accs, val_accs = [], []
    print("\nDecision Tree accuracy:")
    for d in depths:
        clf = DecisionTreeClassifier(max_depth=d, random_state=RANDOM_STATE)
        clf.fit(X_train, y_train)
        tr_acc = accuracy_score(y_train, clf.predict(X_train))
        va_acc = accuracy_score(y_val, clf.predict(X_val))
        train_accs.append(tr_acc)
        val_accs.append(va_acc)
        print(f"Depth {str(d):>4}: train {tr_acc:.2f} val {va_acc:.2f}")

    labels = [str(d) for d in depths]
    plt.figure(figsize=(8, 4.5))
    plt.plot(labels, train_accs, marker="o", label="Train Accuracy")
    plt.plot(labels, val_accs, marker="s", label="Validation Accuracy")
    plt.title("Decision Tree Overfitting (max_depth)")
    plt.xlabel("max_depth")
    plt.ylabel("Accuracy")
    plt.ylim(0.5, 1.05)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plot_path = OUTPUT_DIR / "task1_dt_overfitting.png"
    plt.savefig(plot_path, dpi=150)
    plt.close()

    # 3. 5-fold CV for Logistic Regression
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    lr_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ])
    cv_scores = cross_val_score(lr_pipe, X_train, y_train, cv=cv, scoring="accuracy")
    print(f"\nCV: {cv_scores.mean():.2f} +/- {cv_scores.std():.2f}")

    # 4. Data leakage demo (scaling before split vs train-only scaling)
    leaky_scaler = StandardScaler()
    X_scaled_all = leaky_scaler.fit_transform(X)
    X_tr_l, X_va_l, y_tr_l, y_va_l = train_test_split(
        X_scaled_all, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    lr_leaky = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE).fit(X_tr_l, y_tr_l)
    leaky_acc = accuracy_score(y_va_l, lr_leaky.predict(X_va_l))

    scaler_clean = StandardScaler()
    X_tr_c = scaler_clean.fit_transform(X_train)
    X_va_c = scaler_clean.transform(X_val)
    lr_clean = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE).fit(X_tr_c, y_train)
    clean_acc = accuracy_score(y_val, lr_clean.predict(X_va_c))

    print(f"\nLeakage check -> scaled-before-split val acc: {leaky_acc:.2f} | train-only val acc: {clean_acc:.2f}")
    print(
        "Explanation: Fitting StandardScaler on full data leaks validation/test mean and variance into training. "
        "That creates an overly optimistic accuracy score that does not reflect real unseen data. "
        "Fitting only on train keeps evaluation honest and prevents distribution peeking. "
        "In production, unseen rows arrive one by one, so train-only pipeline scaling is required."
    )


if __name__ == "__main__":
    main()