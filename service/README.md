# ML Model Deployment

FastAPI service for stock time series forecasting using ONNX Runtime.

## Setup

Initialize the project:

```bash
uv sync
```

## Run Locally

```bash
uv run uvicorn app:app --host 0.0.0.0 --port 8080 --reload
```

## Test

```bash
uv run python test.py
```

## Docker

Build:

```bash
docker build -t ts-forecaster:v1 .
```

Run:

```bash
docker run -it --rm -p 8080:8080 ts-forecaster:v1
```