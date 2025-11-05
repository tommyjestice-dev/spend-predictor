# src/features.py
from __future__ import annotations
import pandas as pd

def monthly_totals(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["month"] = df["date"].dt.to_period("M").dt.to_timestamp()
    m = df.groupby("month", as_index=False)["amount"].sum().sort_values("month")
    m.rename(columns={"amount": "total_spend"}, inplace=True)
    return m

def add_time_features(m: pd.DataFrame) -> pd.DataFrame:
    m = m.copy()
    m["t"] = range(1, len(m) + 1)            
    m["lag1"] = m["total_spend"].shift(1)
    m["lag2"] = m["total_spend"].shift(2)
    m["roll3"] = m["total_spend"].rolling(3).mean()
    m["month_num"] = m["month"].dt.month     
    return m.dropna().reset_index(drop=True)

def train_test_split_time(df: pd.DataFrame, test_size: int = 1):
    if len(df) <= test_size:
        raise ValueError("Not enough history to make a test split.")
