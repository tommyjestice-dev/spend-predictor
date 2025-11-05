# Spend Predictor – Machine Learning Regression with FastAPI

Predicts monthly spending using time-based regression via a REST API.  
This project demonstrates how to prepare time-series features, train a regression model, and serve live predictions through a FastAPI backend.

---

## Live Demo
 [Spend Predictor on Render](https://your-render-url.onrender.com/predict)  
_(Deployed with FastAPI + Uvicorn)_

---

## Overview
Spend Predictor uses your historical transactions to forecast next month's total spend.  
The app:
1. Loads your transaction history from a CSV.
2. Generates time-based features (`lag1`, `lag2`, `rolling3`, etc.).
3. Trains a Ridge regression model on past months.
4. Serves predictions via a REST API endpoint `/predict`.

---

## Tech Stack
- **Python 3.11+**
- **FastAPI** – web framework for serving ML models  
- **scikit-learn** – Ridge regression for prediction  
- **pandas** – data handling  
- **joblib** – model persistence  
- **Uvicorn** – ASGI server  

---

## Project Structure
spend-predictor/
│
├── data/
│ └── transactions.csv
├── models/
│ ├── spend_model.joblib
│ └── model_meta.joblib
├── src/
│ ├── features.py
│ ├── train.py
│ ├── service.py
│ └── init.py
├── requirements.txt
└── README.md

yaml
Copy code

---

## ⚙️ Local Setup

Clone the repo and install dependencies:

```bash
git clone https://github.com/yourusername/spend-predictor.git
cd spend-predictor

# Create virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt

# Train model
python -m src.train

# Run server
python -m uvicorn src.service:app --reload
visit http://127.0.0.1:8000/predict

{
  "next_month": "2025-12",
  "predicted_total_spend": 1250.45,
  "notes": "Prediction made successfully."
} 
