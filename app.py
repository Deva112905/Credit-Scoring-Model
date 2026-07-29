from flask import Flask, render_template, request

from predict import predict_creditworthiness

app = Flask(__name__)


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    if request.method == "POST":
        payload = {
            "income": float(request.form.get("income", 0)),
            "debt_to_income_ratio": float(request.form.get("debt_to_income_ratio", 0)),
            "credit_utilization": float(request.form.get("credit_utilization", 0)),
            "payment_history": float(request.form.get("payment_history", 0)),
            "late_payments": float(request.form.get("late_payments", 0)),
            "loan_amount": float(request.form.get("loan_amount", 0)),
            "savings_balance": float(request.form.get("savings_balance", 0)),
            "employment_years": float(request.form.get("employment_years", 0)),
        }
        prediction, probability = predict_creditworthiness(payload)
        result = {
            "prediction": "Approved" if prediction == 1 else "Rejected",
            "probability": round(probability * 100, 2),
        }
    return render_template("index.html", result=result)


if __name__ == "__main__":
    from waitress import serve

    serve(app, host="0.0.0.0", port=5000)
