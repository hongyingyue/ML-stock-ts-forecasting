# predict_demo.py
import requests
import sys
from typing import List


API_BASE_URL = "http://127.0.0.1:9696"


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


def main():
    try:
        check_health()

        # Example inputs (must match lag, e.g. lag=2)
        last_values = [170.1699981689453, 171.89999389648438]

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
    main()
