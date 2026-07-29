import pandas as pd


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    engineered = df.copy()
    engineered["income_to_loan_ratio"] = engineered["income"] / (engineered["loan_amount"].replace(0, 1))
    engineered["payment_score"] = engineered["payment_history"] - (0.5 * engineered["late_payments"])
    engineered["risk_index"] = (
        engineered["debt_to_income_ratio"]
        + engineered["credit_utilization"]
        + (engineered["late_payments"] / 10)
    )
    engineered["debt_to_income_ratio"] = engineered["debt_to_income_ratio"].clip(0, 1)
    engineered["credit_utilization"] = engineered["credit_utilization"].clip(0, 1)
    return engineered
