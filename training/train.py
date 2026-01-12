# train.py
import os
from dataclasses import dataclass
from typing import Dict, Tuple, Iterable, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim


# -------------------------
# Utils
# -------------------------
def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_recent_data(path: str, n_rows: int = 1000) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df = df.sort_values("Date")
    return df.tail(n_rows).reset_index(drop=True)


def create_dataset(series: Iterable[float], lookback: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Univariate time series -> supervised samples.
    X shape: (N, lookback)
    y shape: (N,)
    """
    arr = np.asarray(series, dtype=np.float32).reshape(-1)
    if len(arr) <= lookback:
        raise ValueError(f"Series length ({len(arr)}) must be > lookback ({lookback}).")

    X = np.lib.stride_tricks.sliding_window_view(arr, lookback)[:-1]
    y = arr[lookback:]
    return X.astype(np.float32), y.astype(np.float32)


def make_time_series_split(
    X: np.ndarray,
    y: np.ndarray,
    val_frac: float = 0.1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Chronological split: first (1-val_frac) for train, last val_frac for validation.
    """
    n = len(X)
    split = int((1.0 - val_frac) * n)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]
    return X_train, y_train, X_val, y_val


# -------------------------
# Model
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


@dataclass(frozen=True)
class Params:
    hidden_sizes: Tuple[int, ...] = (64,)
    dropout: float = 0.2
    lr: float = 1e-3
    weight_decay: float = 0.0
    batch_size: int = 64
    lag: int = 2
    val_frac: float = 0.1
    epochs: int = 200
    patience: int = 15
    min_delta: float = 0.0


# -------------------------
# Training (Early Stopping with validation split)
# -------------------------
def train_with_early_stopping(
    X: np.ndarray,
    y: np.ndarray,
    params: Params,
    device: Optional[torch.device] = None,
) -> Tuple[nn.Module, Dict[str, list], Dict[str, torch.Tensor], int, float, np.ndarray, np.ndarray]:
    """
    Trains using the last params.val_frac as validation (chronological).
    Early-stops on validation loss and restores best weights.

    Returns:
      model, history, best_state_dict, best_epoch, best_val_loss, X_val, y_val
    """
    if device is None:
        device = get_device()

    # split (keep X_val/y_val for plotting later)
    X_tr, y_tr, X_val, y_val = make_time_series_split(X, y, val_frac=params.val_frac)

    # to tensors
    X_tr_t = torch.from_numpy(X_tr).to(device)
    y_tr_t = torch.from_numpy(y_tr).view(-1, 1).to(device)
    X_val_t = torch.from_numpy(X_val).to(device)
    y_val_t = torch.from_numpy(y_val).view(-1, 1).to(device)

    # lightweight sequential batching (no DataLoader needed, but kept for clarity)
    # We'll do manual batching to avoid storing DataLoaders outside this function.
    n_train = X_tr_t.shape[0]
    n_val = X_val_t.shape[0]

    # model
    lag = X.shape[1]
    model = MLPRegressor(lag=lag, hidden_sizes=params.hidden_sizes, dropout=params.dropout).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=params.lr, weight_decay=params.weight_decay)

    history = {"loss": [], "val_loss": []}

    best_val_loss = float("inf")
    best_epoch = -1
    best_state_dict = None
    bad_epochs = 0

    for epoch in range(params.epochs):
        # ---- train ----
        model.train()
        train_sum = 0.0

        for start in range(0, n_train, params.batch_size):
            end = min(start + params.batch_size, n_train)
            xb = X_tr_t[start:end]
            yb = y_tr_t[start:end]

            optimizer.zero_grad(set_to_none=True)
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            optimizer.step()

            train_sum += loss.item() * (end - start)

        train_loss = train_sum / n_train

        # ---- validate ----
        model.eval()
        val_sum = 0.0
        with torch.no_grad():
            for start in range(0, n_val, params.batch_size):
                end = min(start + params.batch_size, n_val)
                xb = X_val_t[start:end]
                yb = y_val_t[start:end]
                preds = model(xb)
                loss = criterion(preds, yb)
                val_sum += loss.item() * (end - start)

        val_loss = val_sum / n_val

        history["loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        # print every 5 epochs (and epoch 1)
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(
                f"Epoch [{epoch+1:3d}/{params.epochs}] "
                f"loss={train_loss:.6f} "
                f"val_loss={val_loss:.6f}"
            )

        # ---- early stopping ----
        if val_loss < best_val_loss - params.min_delta:
            best_val_loss = val_loss
            best_epoch = epoch + 1  # 1-based
            best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= params.patience:
                print(
                    f"Early stopping at epoch {epoch+1}. "
                    f"Best epoch={best_epoch}, best val_loss={best_val_loss:.6f}"
                )
                break

    # restore best weights
    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)

    return model, history, best_state_dict, best_epoch, best_val_loss, X_val, y_val


def save_checkpoint(
    model: nn.Module,
    params: Params,
    best_epoch: int,
    best_val_loss: float,
    out_path: str = "../artifacts/mlp_best.pt",
) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "params": params.__dict__,
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
        },
        out_path,
    )
    print(f"Saved checkpoint: {out_path}")

def export_to_onnx(
    model: torch.nn.Module,
    lag: int,
    out_path: str = "../artifacts/mlp_best.onnx",
    device: Optional[torch.device] = None,
)-> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    if device is None:
        device = torch.device("cpu")

    model.eval()
    model = model.to(device)

    # Dummy input: (batch_size=1, lag)
    dummy_input = torch.randn(1, lag, device=device)

    torch.onnx.export(
        model,
        dummy_input,
        out_path,
        export_params=True,          # store trained weights
        opset_version=18,            # modern, safe default
        do_constant_folding=True,    # optimize
        input_names=["input"],
        output_names=["output"],
        dynamo=False,          # ✅ disable dynamo exporter
    )

    print(f"✅ ONNX model saved to: {out_path}")

def plot_losses(history: Dict[str, list]) -> None:
    plt.figure(figsize=(10, 6))
    plt.plot(history["loss"], label="train")
    plt.plot(history["val_loss"], label="val")
    plt.xlabel("Epoch")
    plt.ylabel("Loss (MSE)")
    plt.title("Training vs Validation Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig("../artifacts/loss_curve.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved plot to ../artifacts/loss_curve.png")


def plot_val_predictions(
    df: pd.DataFrame,
    params: Params,
    X: np.ndarray,
    y_val: np.ndarray,
    val_preds: np.ndarray,
) -> None:
    """
    Align validation dates properly:
      - y is aligned with df["Date"].iloc[lag:]
      - validation is the last val_frac portion of X/y
    """
    # y aligns to dates starting at index params.lag
    dates_for_y = df["Date"].iloc[params.lag:].reset_index(drop=True) if "Date" in df.columns else None

    split = int((1.0 - params.val_frac) * len(X))  # split in X/y space
    if dates_for_y is not None:
        val_dates = dates_for_y.iloc[split: split + len(y_val)]

        plt.figure(figsize=(16, 8))
        plt.rcParams.update({"font.size": 12})
        plt.plot(val_dates, y_val, "#0077be", label="Actual")
        plt.plot(val_dates, val_preds, "#ff8841", label="Predicted")
        plt.title("MLP Model – Validation Prediction vs Actual")
        plt.ylabel("VFV Index Price [in Dollar]")
        plt.xlabel("Date")
        plt.xticks(rotation=45)
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig("../artifacts/val_prediction.png", dpi=150, bbox_inches="tight")
        plt.close()
        print("Saved plot to ../artifacts/val_prediction.png")

    else:
        plt.figure(figsize=(16, 8))
        plt.rcParams.update({"font.size": 12})
        plt.plot(y_val, "#0077be", label="Actual")
        plt.plot(val_preds, "#ff8841", label="Predicted")
        plt.title("MLP Model – Validation Prediction vs Actual")
        plt.ylabel("VFV Index Price [in Dollar]")
        plt.xlabel("Time Steps [in Days]")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.savefig("../artifacts/val_prediction.png", dpi=150, bbox_inches="tight")
        plt.close()
        print("Saved plot to ../artifacts/val_prediction.png")


# -------------------------
# Main
# -------------------------
def main() -> None:
    set_seed(42)
    device = get_device()
    print("Device:", device)

    data_path = "data/raw_vfv.csv"
    df = load_recent_data(data_path, n_rows=1000)

    # Univariate (Close)
    close = df["Close"].to_numpy(dtype=np.float32)

    # Hyperparams (your current best)
    params = Params(
        hidden_sizes=(64,),
        dropout=0.2,
        lr=1e-3,
        weight_decay=0.0,
        batch_size=64,
        lag=2,
        val_frac=0.1,
        epochs=200,
        patience=15,
        min_delta=0.0,
    )

    X, y = create_dataset(close, lookback=params.lag)
    print(f"X shape: {X.shape}, y shape: {y.shape}")
    if "Date" in df.columns:
        print("Last 3 dates:", df["Date"].tail(3).dt.strftime("%Y-%m-%d").to_list())

    model, history, best_state, best_epoch, best_val, X_val, y_val = train_with_early_stopping(
        X=X,
        y=y,
        params=params,
        device=device,
    )

    save_checkpoint(
        model=model,
        params=params,
        best_epoch=best_epoch,
        best_val_loss=best_val,
        out_path="../artifacts/mlp_best.pt",
    )
    
    # ---- export ONNX ----
    export_to_onnx(
        model=model,
        lag=params.lag,
        out_path="../artifacts/mlp_best.onnx",
        device=torch.device("cpu"),  # export on CPU for portability
    )

    # ---- Plot losses ----
    plot_losses(history)

    # ---- Predict on validation set & plot ----
    model.eval()
    with torch.no_grad():
        X_val_t = torch.from_numpy(X_val).to(device)
        val_preds = model(X_val_t).cpu().numpy().ravel()

    plot_val_predictions(
        df=df,
        params=params,
        X=X,
        y_val=y_val.ravel(),
        val_preds=val_preds,
    )


if __name__ == "__main__":
    main()
