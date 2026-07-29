from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from utils.preprocessing import load_dataset, preprocess_data
from utils.feature_engineering import add_engineered_features
from utils.evaluation import calculate_metrics

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "credit_data.csv"
PROCESSED_PATH = ROOT / "data" / "processed_data.csv"
MODEL_PATH = ROOT / "models" / "credit_model.pkl"


def train_model():
    df = load_dataset(DATA_PATH)
    df = preprocess_data(df)
    df = add_engineered_features(df)

    target_column = "creditworthy"
    feature_columns = [
        "income",
        "debt_to_income_ratio",
        "credit_utilization",
        "payment_history",
        "late_payments",
        "loan_amount",
        "savings_balance",
        "employment_years",
        "income_to_loan_ratio",
        "payment_score",
        "risk_index",
    ]

    X = df[feature_columns]
    y = df[target_column]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", RandomForestClassifier(n_estimators=200, random_state=42)),
        ]
    )

    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict_proba(X_test)[:, 1]
    metrics = calculate_metrics(y_test, predictions)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": pipeline, "features": feature_columns, "metrics": metrics}, MODEL_PATH)

    df.to_csv(PROCESSED_PATH, index=False)

    print("Training complete.")
    print(metrics)


if __name__ == "__main__":
    train_model()
