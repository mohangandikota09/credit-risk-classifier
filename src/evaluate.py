import joblib
import matplotlib.pyplot as plt
import numpy as np
import shap
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)

MODEL_PATH = "models/credit_risk_model.joblib"
TEST_DATA_PATH = "models/test_data.joblib"


def compute_ks_statistic(y_true, y_prob):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return float(np.max(tpr - fpr))


def main():
    pipeline = joblib.load(MODEL_PATH)
    X_test, y_test = joblib.load(TEST_DATA_PATH)

    y_prob = pipeline.predict_proba(X_test)[:, 1]
    threshold = 0.50
    y_pred = (y_prob >= threshold).astype(int)

    roc_auc = roc_auc_score(y_test, y_prob)
    pr_auc = average_precision_score(y_test, y_prob)
    gini = 2 * roc_auc - 1
    ks_stat = compute_ks_statistic(y_test, y_prob)

    print("=== Credit Risk Evaluation Metrics ===")
    print(f"ROC-AUC      : {roc_auc:.4f}")
    print(f"PR-AUC       : {pr_auc:.4f}")
    print(f"Gini Coeff   : {gini:.4f}")
    print(f"KS Statistic : {ks_stat:.4f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # Generate SHAP summary plot on a sample of 500 rows for speed
    print("Generating SHAP summary plot...")
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["classifier"]

    X_sample = X_test.sample(n=min(500, len(X_test)), random_state=42)
    X_transformed = preprocessor.transform(X_sample)
    feature_names = preprocessor.get_feature_names_out()

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_transformed)

    # Handle Random Forest returning a list/3D array vs XGBoost 2D array
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    elif shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_transformed, feature_names=feature_names, show=False)
    plt.tight_layout()
    plt.savefig("models/shap_summary.png", dpi=150)
    print("Saved SHAP plot to models/shap_summary.png")


if __name__ == "__main__":
    main()