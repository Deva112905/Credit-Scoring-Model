from pathlib import Path
import pandas as pd


def load_dataset(path: str | Path) -> pd.DataFrame:
    dataset = pd.read_csv(path)
    return dataset


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()

    numeric_columns = [
        "income",
        "debt_to_income_ratio",
        "credit_utilization",
        "payment_history",
        "late_payments",
        "loan_amount",
        "savings_balance",
        "employment_years",
        "creditworthy",
    ]

    for column in numeric_columns:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    for column in [
        "income",
        "debt_to_income_ratio",
        "credit_utilization",
        "payment_history",
        "late_payments",
        "loan_amount",
        "savings_balance",
        "employment_years",
    ]:
        cleaned[column] = cleaned[column].fillna(cleaned[column].median())

    cleaned["creditworthy"] = cleaned["creditworthy"].fillna(cleaned["creditworthy"].median()).astype(int)
    cleaned["creditworthy"] = cleaned["creditworthy"].clip(0, 1)
    return cleaned
