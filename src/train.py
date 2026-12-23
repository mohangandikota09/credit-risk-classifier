import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from preprocess import add_features, build_preprocessor

DATA_PATH = "data/Loan_default.csv"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)


def main():
    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH)
    df = add_features(df)

    X = df.drop(columns=["Default"])
    y = df["Default"]

    # Stratified split to preserve default ratio
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # Compute imbalance ratio for XGBoost
    neg, pos = (y_train == 0).sum(), (y_train == 1).sum()
    scale_pos_weight = neg / pos

    preprocessor = build_preprocessor(X_train)

    models = {
        "LogisticRegression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=150, max_depth=12, class_weight="balanced", n_jobs=-1, random_state=42
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=42
        ),
    }

    best_name = None
    best_auc = 0.0
    best_pipeline = None

    for name, clf in models.items():
        print(f"\nTraining {name}...")
        pipe = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("classifier", clf)
        ])
        pipe.fit(X_train, y_train)

        y_prob = pipe.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_prob)
        print(f"{name} ROC-AUC: {auc:.4f}")

        if auc > best_auc:
            best_auc = auc
            best_name = name
            best_pipeline = pipe

    print(f"\nBest Model: {best_name} (ROC-AUC: {best_auc:.4f})")

    # Save best model and test split for evaluation
    joblib.dump(best_pipeline, os.path.join(MODEL_DIR, "credit_risk_model.joblib"))
    joblib.dump((X_test, y_test), os.path.join(MODEL_DIR, "test_data.joblib"))
    print("Saved model and test data to models/")


if __name__ == "__main__":
    main()