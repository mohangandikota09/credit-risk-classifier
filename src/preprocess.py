import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-specific credit risk ratio features."""
    df = df.copy()
    
    # Drop ID column if present
    if "LoanID" in df.columns:
        df = df.drop(columns=["LoanID"])

    # Avoid division by zero with +1
    df["LoanToIncome"] = df["LoanAmount"] / (df["Income"] + 1)
    df["EstimatedInterestBurden"] = (df["LoanAmount"] * (df["InterestRate"] / 100.0)) / (df["Income"] + 1)
    df["EmploymentToAgeRatio"] = (df["MonthsEmployed"] / 12.0) / (df["Age"] + 1)
    df["HighRiskRateCredit"] = ((df["InterestRate"] > 15) & (df["CreditScore"] < 600)).astype(int)

    return df


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Build a ColumnTransformer for numeric and categorical features."""
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()

    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),
            ("cat", categorical_pipeline, categorical_cols)
        ]
    )
    return preprocessor