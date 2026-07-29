from pathlib import Path
import argparse
import joblib
import pandas as pd

from utils.feature_engineering import add_engineered_features

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "credit_model.pkl"


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Train the model first by running python train_model.py")
    return joblib.load(MODEL_PATH)


def build_feature_frame(payload: dict) -> pd.DataFrame:
    df = pd.DataFrame([payload])
    df = add_engineered_features(df)
    return df


def predict_creditworthiness(payload: dict):
    model_bundle = load_model()
    model = model_bundle["model"]
    feature_columns = model_bundle["features"]

    feature_frame = build_feature_frame(payload)
    feature_frame = feature_frame[feature_columns]
    probability = float(model.predict_proba(feature_frame)[0, 1])
    prediction = int(probability >= 0.5)
    return prediction, probability


def main():
    parser = argparse.ArgumentParser(description="Predict creditworthiness")
    parser.add_argument("--income", type=float, required=True)
    parser.add_argument("--debt-to-income-ratio", type=float, required=True)
    parser.add_argument("--credit-utilization", type=float, required=True)
    parser.add_argument("--payment-history", type=float, required=True)
    parser.add_argument("--late-payments", type=float, required=True)
    parser.add_argument("--loan-amount", type=float, required=True)
    parser.add_argument("--savings-balance", type=float, required=True)
    parser.add_argument("--employment-years", type=float, required=True)
    args = parser.parse_args()

    payload = {
        "income": args.income,
        "debt_to_income_ratio": args.debt_to_income_ratio,
        "credit_utilization": args.credit_utilization,
        "payment_history": args.payment_history,
        "late_payments": args.late_payments,
        "loan_amount": args.loan_amount,
        "savings_balance": args.savings_balance,
        "employment_years": args.employment_years,
    }

    prediction, probability = predict_creditworthiness(payload)
    label = "Approved" if prediction == 1 else "Rejected"
    print(f"Prediction: {label} ({probability:.2%} probability)")


if __name__ == "__main__":
    main()
