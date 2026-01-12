# predict_onnx_api.py
import os
from typing import List, Optional

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel


# -------------------------
# Config
# -------------------------
ONNX_PATH = os.getenv("ONNX_PATH", "artifacts/mlp_best.onnx")
PROVIDERS = ["CPUExecutionProvider"]  # Mac/CPU default


# -------------------------
# Schemas
# -------------------------
class PredictOneRequest(BaseModel):
    last_values: List[float]  # must have length == lag


class ForecastRequest(BaseModel):
    last_values: List[float]  # must have length == lag
    n_steps: int = 7


# -------------------------
# Helpers
# -------------------------
def infer_lag_from_session(session: ort.InferenceSession) -> int:
    """
    If the ONNX input shape is (batch, lag) and lag is static, we can infer it.
    Otherwise, fallback to environment variable LAG or default 2.
    """
    shape = session.get_inputs()[0].shape  # e.g. ["batch_size", 2]
    if len(shape) == 2 and isinstance(shape[1], int):
        return shape[1]

    # fallback if exported with dynamic/unknown second dim
    env_lag = os.getenv("LAG")
    return int(env_lag) if env_lag is not None else 2


def forecast_next_n_onnx(
    session: ort.InferenceSession,
    input_name: str,
    last_values: np.ndarray,
    n_steps: int,
) -> np.ndarray:
    window = np.asarray(last_values, dtype=np.float32).reshape(1, -1)
    preds: List[float] = []

    for _ in range(n_steps):
        yhat = session.run(None, {input_name: window})[0].item()
        preds.append(float(yhat))

        window[0, :-1] = window[0, 1:]
        window[0, -1] = yhat

    return np.asarray(preds, dtype=np.float32)


# -------------------------
# Load ONNX once (startup)
# -------------------------
if not os.path.exists(ONNX_PATH):
    raise FileNotFoundError(
        f"ONNX model not found at {ONNX_PATH}. "
        "Export it from train.py first (artifacts/mlp_best.onnx)."
    )

session = ort.InferenceSession(ONNX_PATH, providers=PROVIDERS)
input_name = session.get_inputs()[0].name
LAG = infer_lag_from_session(session)


# -------------------------
# FastAPI app
# -------------------------
app = FastAPI(title="VFV MLP Forecast API (ONNX)", version="1.0")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "onnx_path": ONNX_PATH,
        "providers": session.get_providers(),
        "input_name": input_name,
        "lag": LAG,
    }


@app.post("/predict")
def predict(req: PredictOneRequest):
    if len(req.last_values) != LAG:
        raise HTTPException(status_code=400, detail=f"last_values length must be {LAG}")

    x = np.asarray(req.last_values, dtype=np.float32).reshape(1, -1)
    yhat = session.run(None, {input_name: x})[0].item()
    return {"prediction": float(yhat)}


@app.post("/forecast")
def forecast(req: ForecastRequest):
    if len(req.last_values) != LAG:
        raise HTTPException(status_code=400, detail=f"last_values length must be {LAG}")
    if req.n_steps <= 0 or req.n_steps > 365:
        raise HTTPException(status_code=400, detail="n_steps must be between 1 and 365")

    preds = forecast_next_n_onnx(
        session=session,
        input_name=input_name,
        last_values=np.asarray(req.last_values, dtype=np.float32),
        n_steps=req.n_steps,
    )
    return {"predictions": preds.tolist()}
