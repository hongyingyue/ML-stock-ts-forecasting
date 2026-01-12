# predict.py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from typing import Tuple, Optional, List

from fastapi import FastAPI
from pydantic import BaseModel


# -------------------------
# Model (must match train.py)
# -------------------------
class MLPRegressor(nn.Module):
    def __init__(self, lag: int, hidden_sizes=(64,), dropout: float = 0.0):
        super().__init__()
        layers = []
        in_features = lag

        for h in hidden_sizes:
            layers.append(nn.Linear(in_features, h))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_features = h

        layers.append(nn.Linear(in_features, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# -------------------------
# Utils
# -------------------------
def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def forecast_next_n(
    model: nn.Module,
    last_values: np.ndarray,
    n_steps: int,
    device: torch.device,
) -> np.ndarray:
    """
    Recursive multi-step forecast for an autoregressive MLP.
    last_values: shape (lag,)
    returns: shape (n_steps,)
    """
    model.eval()
    window = np.asarray(last_values, dtype=np.float32).reshape(1, -1)
    preds = []

    with torch.no_grad():
        for _ in range(n_steps):
            x = torch.from_numpy(window).to(device)
            yhat = model(x).item()
            preds.append(yhat)

            window[0, :-1] = window[0, 1:]
            window[0, -1] = yhat

    return np.asarray(preds, dtype=np.float32)


# -------------------------
# FastAPI schemas
# -------------------------
class PredictOneRequest(BaseModel):
    last_values: List[float]  # length must equal lag


class ForecastRequest(BaseModel):
    last_values: List[float]  # length must equal lag
    n_steps: int = 7


# -------------------------
# Load model once (on startup)
# -------------------------
device = get_device()
ckpt_path = "../artifacts/mlp_best.pt"

ckpt = torch.load(ckpt_path, map_location=device)
params = ckpt["params"]

LAG = int(params["lag"])
hidden_sizes = tuple(params["hidden_sizes"])
dropout = float(params["dropout"])

model = MLPRegressor(lag=LAG, hidden_sizes=hidden_sizes, dropout=dropout).to(device)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()


# -------------------------
# FastAPI app
# -------------------------
app = FastAPI(title="VFV MLP Forecast API", version="1.0")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "device": str(device),
        "lag": LAG,
        "hidden_sizes": list(hidden_sizes),
        "dropout": dropout,
        "best_epoch": ckpt.get("best_epoch"),
        "best_val_loss": ckpt.get("best_val_loss"),
    }


@app.post("/predict")
def predict(req: PredictOneRequest):
    if len(req.last_values) != LAG:
        return {"error": f"last_values length must be {LAG}, got {len(req.last_values)}"}

    x = np.asarray(req.last_values, dtype=np.float32).reshape(1, -1)
    with torch.no_grad():
        yhat = model(torch.from_numpy(x).to(device)).item()

    return {"prediction": float(yhat)}


@app.post("/forecast")
def forecast(req: ForecastRequest):
    if len(req.last_values) != LAG:
        return {"error": f"last_values length must be {LAG}, got {len(req.last_values)}"}
    if req.n_steps <= 0 or req.n_steps > 365:
        return {"error": "n_steps must be between 1 and 365"}

    preds = forecast_next_n(
        model=model,
        last_values=np.asarray(req.last_values, dtype=np.float32),
        n_steps=req.n_steps,
        device=device,
    )
    return {"predictions": preds.tolist()}


# -------------------------
# Optional: CLI demo (keep if you want)
# -------------------------
def main() -> None:
    print("Loaded model params:", params)
    print(f"Device: {device}")
    print(f"Best epoch: {ckpt.get('best_epoch')}  Best val_loss: {ckpt.get('best_val_loss')}")


if __name__ == "__main__":
    main()
