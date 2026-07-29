# Credit Scoring Model

This project trains a binary classification model to predict whether an applicant is creditworthy based on financial attributes such as income, debt-to-income ratio, payment history, and loan details.

## Project Structure

- `app.py` – Flask web application
- `train_model.py` – Trains the machine learning model
- `predict.py` – Runs predictions from command line
- `requirements.txt` – Python dependencies
- `data/credit_data.csv` – Sample dataset
- `models/credit_model.pkl` – Trained model artifact

## Setup

1. Create and activate a virtual environment.
2. Install dependencies:
   `pip install -r requirements.txt`
3. Train the model:
   `python train_model.py`
4. Run the app in a production-style way:
   `waitress-serve --listen=127.0.0.1:8000 wsgi:app`

For local development, you can still run:
`python app.py`

## Model Metrics

The training script reports accuracy, precision, recall, F1-score, and ROC-AUC.
