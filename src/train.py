
from __future__ import annotations
import os
import joblib
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from src.features import monthly_totals, add_time_features, train_test_split_time

DATA_PATH = os.path.join("data", "transactions.csv")
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "spend_model.joblib")
META_PATH  = os.path.join(MODEL_DIR, "model_meta.joblib")

def load_data(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing data file: {path}")
    df = pd.read_csv(path)
    if not {"date", "amount"}.issubset(df.columns):
        raise ValueError("CSV must contain 'date' and 'amount' columns.")
    return df

def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    tx = load_data(DATA_PATH)
    m = monthly_totals(tx)
    feat = add_time_features(m)

    features = ["t", "lag1", "lag2", "roll3", "month_num"]
    target = "total_spend"

    train_df, test_df = train_test_split_time(feat, test_size=1)

    X_tr, y_tr = train_df[features], train_df[target]
    X_te, y_te = test_df[features], test_df[target]

    model = Ridge(alpha=1.0, random_state=42)
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    mae = mean_absolute_error(y_te, pred)

    print(f"Holdout MAE (last month): ${mae:,.2f}")

    joblib.dump(model, MODEL_PATH)
    joblib.dump(
        {
            "features": features,
            "last_month": m["month"].max().strftime("%Y-%m-%d"),
        },
        META_PATH,
    )
    print(f"Saved model to {MODEL_PATH}")

if __name__ == "__main__":
    main()

