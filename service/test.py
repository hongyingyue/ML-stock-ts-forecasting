# predict_demo.py
import requests
import sys
from typing import List
import yfinance as yf

API_BASE_URL = 'http://localhost:8080'


def check_health() -> None:
    print("🔍 Checking API health...")
    r = requests.get(f"{API_BASE_URL}/health", timeout=5)
    r.raise_for_status()
    data = r.json()
    print("✅ API is healthy")
    for k, v in data.items():
        print(f"  {k}: {v}")
    print()


def predict(last_values: List[float]) -> float:
    print(f"📈 Predicting next value from last_values={last_values}")
    r = requests.post(
        f"{API_BASE_URL}/predict",
        json={"last_values": last_values},
        timeout=5,
    )
    r.raise_for_status()
    pred = r.json()["prediction"]
    print(f"➡️  Prediction: {pred:.4f}\n")
    return pred


def forecast(last_values: List[float], n_steps: int = 7):
    print(f"🔮 Forecasting next {n_steps} steps from last_values={last_values}")
    r = requests.post(
        f"{API_BASE_URL}/forecast",
        json={"last_values": last_values, "n_steps": n_steps},
        timeout=5,
    )
    r.raise_for_status()
    preds = r.json()["predictions"]

    for i, v in enumerate(preds, 1):
        print(f"  t+{i}: {v:.4f}")
    print()
    return preds


def main(last_values):
    try:
        check_health()

        predict(last_values)
        forecast(last_values, n_steps=7)

    except requests.exceptions.ConnectionError:
        print("❌ Could not connect to API.")
        print("➡️  Is the server running?")
        print("   Run: uvicorn predict:app --reload")
        sys.exit(1)

    except Exception as e:
        print("❌ Error:", str(e))
        sys.exit(1)


if __name__ == "__main__":
    df = yf.download(
            "VFV.TO",
            period="5d",
            auto_adjust=True,
            progress=False
        )
    print("🔔 Latest prices")
    print(df, "\n")
    print("-" * 7)

    # last_values = [170.1699981689453, 171.89999389648438]
    last_values = df[("Close", "VFV.TO")].iloc[-2:].to_list()
    main(last_values)
