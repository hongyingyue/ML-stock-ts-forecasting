# ML-stock-ts-forecasting

ML Zoomcamp 2025 - Capstone Project

A machine learning project for forecasting VFV.TO (Vanguard S&P 500 Index ETF) stock prices using a Multi-Layer Perceptron (MLP) neural network. The model is trained on historical stock data and deployed as a FastAPI service with Kubernetes support.

- **What**: Forecast adjusted close for VFV.TO (Vanguard S&P 500 Index ETF) using a lightweight MLP.
- **Why**: Demonstrate an end-to-end ML workflow (data → training → ONNX export → FastAPI → Docker → Kubernetes) for time-series inference with reproducible environments.
- **Forecast horizon**: One-step predictions served via API; multi-step forecasts produced iteratively (default 7 steps).
- **Target usage**: Low-latency inference for dashboards or batch jobs, deployable on a laptop, container, or small Kubernetes cluster with autoscaling.


## Project Overview

This project implements an end-to-end ML pipeline for time series forecasting:

- **Training**: MLP model training with PyTorch, early stopping, and validation
- **Model Export**: Conversion to ONNX format for efficient inference
- **API Service**: FastAPI service for real-time predictions
- **Deployment**: Docker containerization and Kubernetes orchestration with auto-scaling

## Project Structure

```
ML-stock-ts-forecasting/
├── training/              # Model training code
│   ├── data/             # Data collection scripts
│   ├── train.py          # Main training script
│   └── pyproject.toml     # Training dependencies
├── service/               # FastAPI deployment service
│   ├── app.py            # FastAPI application
│   ├── Dockerfile        # Container image
│   ├── test.py           # API tests
│   └── pyproject.toml     # Service dependencies
├── k8s/                   # Kubernetes manifests
│   ├── deployment.yaml   # Deployment configuration
│   ├── service.yaml      # Service configuration
│   └── hpa.yaml          # Horizontal Pod Autoscaler
└── artifacts/             # Model artifacts (ONNX, checkpoints, plots)
```

## Getting Started

### Prerequisites

- Python 3.13+
- [uv](https://github.com/astral-sh/uv) package manager (recommended) or virtualenv/venv
- Docker (for containerization)
- kubectl and Kind (for Kubernetes deployment - optional)

### Virtual Environment Setup

This project uses separate virtual environments for training and service components. Choose one of the following approaches:

#### Option 1: Using uv (Recommended)

`uv` automatically manages virtual environments and is the recommended approach for this project.

**Install uv** (if not already installed):

```bash
# macOS/Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"

# Or via pip
pip install uv
```

**For Training**:

```bash
cd training
uv sync
```

This will:
- Create a virtual environment automatically
- Install all dependencies from `pyproject.toml`
- Lock dependencies in `uv.lock`

**For Service**:

```bash
cd service
uv sync
```

Run commands using `uv run`:
```bash
uv run python train.py        # Training
uv run uvicorn app:app ...    # Service
```

#### Option 2: Using venv/virtualenv

**For Training**:

```bash
cd training

# Create virtual environment
python -m venv venv

# Activate virtual environment
# On macOS/Linux:
source venv/bin/activate
# On Windows:
# venv\Scripts\activate

# Install dependencies
pip install -e .
# Or install from pyproject.toml:
pip install fastapi matplotlib nbformat numpy onnx onnxruntime onnxscript plotly pydantic statsmodels torch torchaudio torchvision uvicorn yfinance
```

**For Service**:

```bash
cd service

# Create virtual environment
python -m venv venv

# Activate virtual environment
# On macOS/Linux:
source venv/bin/activate
# On Windows:
# venv\Scripts\activate

# Install dependencies
pip install -e .
# Or install from pyproject.toml:
pip install fastapi numpy onnxruntime pydantic requests uvicorn
```

**Note**: Make sure to activate the appropriate virtual environment before running any scripts. With `uv`, you don't need to manually activate - just use `uv run` commands.

### 1. Getting the Data

Data source: Yahoo Finance via `yfinance` for ticker `VFV.TO` (Vanguard S&P 500 Index ETF). The script pulls the full available daily history with `auto_adjust=True`, so dividends, splits, and capital gains are reflected in the adjusted close and volume. Output is saved as a CSV for reproducible training runs.

Navigate to the training directory and download the stock data:

```bash
cd training/data
python get_data.py
```

This downloads all available history for ticker `VFV.TO` via `yfinance` and saves it to `data/raw_vfv.csv`. The script uses `auto_adjust=True` to handle dividends and splits automatically.

**Important Note**: ✅ Use adjusted prices (or returns), not raw prices

Raw prices have fake jumps caused by:
- Dividends
- Capital gains distributions
- Stock splits

These cause:
- Artificial drops
- Structural breaks
- Misleading model signals

### 2. Training the Model

Navigate to the training directory and install dependencies:

```bash
cd training
uv sync
```

Train the model:

```bash
uv run python train.py
```

This will:
- Load the stock data
- Create time series datasets with a lookback window (default: 2 days)
- Train an MLP model with early stopping
- Export the model to ONNX format (`artifacts/mlp_best.onnx`)
- Generate training plots (`artifacts/loss_curve.png`, `artifacts/val_prediction.png`)

The trained model checkpoint is saved to `artifacts/mlp_best.pt`.

### 3. Running the Service Locally

Navigate to the service directory:

```bash
cd service
uv sync
```

Make sure the ONNX model is available (copy from `artifacts/` if needed):

```bash
cp ../artifacts/mlp_best.onnx .
```

Run the FastAPI service:

```bash
uv run uvicorn app:app --host 0.0.0.0 --port 8080 --reload
```

The API will be available at `http://localhost:8080` with interactive docs at `http://localhost:8080/docs`.

#### API Endpoints

- `GET /health` - Health check endpoint
- `POST /predict` - Single-step prediction
  ```json
  {
    "last_values": [100.5, 101.2]
  }
  ```
- `POST /forecast` - Multi-step forecast
  ```json
  {
    "last_values": [100.5, 101.2],
    "n_steps": 7
  }
  ```

#### Testing the Service

```bash
uv run python test.py
```

## Deployment

### Docker Deployment

Build the Docker image:

```bash
cd service
docker build -t ts-forecaster:v1 .
```

Run the container:

```bash
docker run -it --rm -p 8080:8080 ts-forecaster:v1
```

### Kubernetes Deployment

For detailed Kubernetes deployment instructions, see [k8s/README.md](k8s/README.md).

Quick start:

1. **Create a Kind cluster**:
   ```bash
   kind create cluster --name mlzoomcamp
   ```

2. **Load the Docker image**:
   ```bash
   kind load docker-image ts-forecaster:v1 --name mlzoomcamp
   ```

3. **Deploy to Kubernetes**:
   ```bash
   kubectl apply -f k8s/deployment.yaml
   kubectl apply -f k8s/service.yaml
   kubectl apply -f k8s/hpa.yaml
   ```

4. **Access the service**:
   ```bash
   kubectl port-forward service/ts-forecaster 30080:8080
   ```

The service will be accessible at `http://localhost:30080`.

## Model Details

- **Architecture**: Multi-Layer Perceptron (MLP)
- **Input**: Last N days of adjusted closing prices (default: N=2)
- **Output**: Next day's predicted price
- **Training**: Early stopping with validation split (10%)
- **Optimization**: Adam optimizer with MSE loss
- **Inference**: ONNX Runtime for fast, portable predictions

## Development

### Training Parameters

Default hyperparameters (configurable in `train.py`):
- Hidden sizes: `(64,)`
- Dropout: `0.2`
- Learning rate: `1e-3`
- Batch size: `64`
- Lookback window: `2` days
- Validation fraction: `0.1`
- Early stopping patience: `15` epochs

### Project Dependencies

- **Training**: PyTorch, NumPy, Pandas, Matplotlib, ONNX
- **Service**: FastAPI, ONNX Runtime, Uvicorn, Pydantic
- **Deployment**: Docker, Kubernetes

## Documentation

- [Service README](service/README.md) - Detailed FastAPI service documentation
- [Kubernetes README](k8s/README.md) - Complete Kubernetes deployment guide

## License

This project is part of the ML Zoomcamp 2025 capstone project.
