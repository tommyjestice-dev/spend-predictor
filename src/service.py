from __future__ import annotations
import os
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from src.features import monthly_totals, add_time_features
from datetime import datetime

app = FastAPI(title="Sales Prediction Service", version="1.0")
DATA_PATH = os.path.join("data", "transactions.csv")
MODEL_PATH = os.path.join("models", "spend_model.joblib")
META_PATH = os.path.join("models", "model_meta.joblib") 
def _next_month_after(ts: pd.Timestamp) -> pd.Timestamp:
    """Return the first day Timestamp of the month after `ts`.

    Example: 2023-12-15 -> 2024-01-01
    """
    y, m = ts.year, ts.month
    nm = m + 1
    ny = y + 1 if nm > 12 else y
    nm = 1 if nm > 12 else nm
    return pd.Timestamp(year=ny, month=nm, day=1)


class PredictionRequest(BaseModel):
    next_month: str  # Expected format: 'YYYY-MM'
    predicted_total_spend: float
    notes: str | None = None


@app.get("/predict", response_model=PredictionRequest)
def get_prediction():
    if not os.path.exists(MODEL_PATH):
        raise HTTPException(status_code=404, detail="Model Not Trained.")
    if not os.path.exists(DATA_PATH):
        raise HTTPException(status_code=404, detail="Missing Data.")
    
    model = joblib.load(MODEL_PATH)
    meta = joblib.load(META_PATH)   
    features = meta["features"]

    df = pd.read_csv(DATA_PATH)
    df['date'] = pd.to_datetime(df['date'])
    m = monthly_totals(df)
    feat = add_time_features(m)

    if len(feat) < 1:
        raise HTTPException(status_code=400, detail="Insufficient data for prediction.")
    
    row = feat.iloc[[-1]][features]
    row.loc[:, 't'] = row['t'] + 1
    row.loc[:, 'month_num'] = ((row['month_num'] % 12) + 1)
    last_total = feat['total_spend'].iloc[-1]
    prev_total = feat['total_spend'].iloc[-2] if len(feat) > 1 else last_total
    roll3 = feat['total_spend'].iloc[-3:].mean() if len(feat) > 2 else (last_total + prev_total) / 2

    y_hat = float(model.predict(row)[0])
    nm = _next_month_after(m['month'].max())
    return PredictionRequest(
        next_month=nm.strftime('%Y-%m'),
        predicted_total_spend=round(y_hat, 2),
        notes="Prediction made successfully."
    )
