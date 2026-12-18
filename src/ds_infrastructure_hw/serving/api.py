"""FastAPI service for CIFAR-10 image classification."""

import json
import os
from io import BytesIO
from pathlib import Path
from typing import Annotated, Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from numpy.typing import NDArray
from PIL import Image, UnidentifiedImageError

TRITON_URL = os.getenv("TRITON_URL", "http://localhost:8000").rstrip("/")
MODEL_NAME = os.getenv("MODEL_NAME", "cifar10_classifier")
MODEL_VERSION = os.getenv("MODEL_VERSION", "1")

LABELS_PATH = Path(
    os.getenv(
        "LABELS_PATH",
        "model_repository/cifar10_classifier/labels.json",
    )
)
PREPROCESSING_PATH = Path(
    os.getenv(
        "PREPROCESSING_PATH",
        "model_repository/cifar10_classifier/preprocessing.json",
    )
)

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
IMAGE_SIZE = (32, 32)


def load_metadata() -> tuple[
    list[str],
    NDArray[np.float32],
    NDArray[np.float32],
]:
    """Load class labels and image normalization parameters."""
    labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    preprocessing = json.loads(PREPROCESSING_PATH.read_text(encoding="utf-8"))

    if not isinstance(labels, list) or not all(isinstance(label, str) for label in labels):
        raise ValueError("Invalid class labels")

    if not isinstance(preprocessing, dict):
        raise ValueError("Invalid preprocessing configuration")

    normalization = preprocessing.get("normalization")

    if not isinstance(normalization, dict):
        raise ValueError("Missing normalization configuration")

    mean_values = normalization.get("mean")
    std_values = normalization.get("std")

    if not isinstance(mean_values, list) or not isinstance(std_values, list):
        raise ValueError("Invalid normalization parameters")

    if len(mean_values) != 3 or len(std_values) != 3:
        raise ValueError("Expected three RGB normalization values")

    mean = np.asarray(mean_values, dtype=np.float32)
    std = np.asarray(std_values, dtype=np.float32)

    if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(std)):
        raise ValueError("Normalization values must be finite")

    if np.any(std <= 0):
        raise ValueError("Standard deviations must be positive")

    return labels, mean, std


LABELS, MEAN, STD = load_metadata()

app = FastAPI(
    title="CIFAR-10 Classification API",
    description="Image classification using Triton Inference Server",
    version="1.0.0",
)


def preprocess_image(data: bytes) -> NDArray[np.float32]:
    """Convert uploaded image to the model input format."""
    with Image.open(BytesIO(data)) as image:
        rgb = image.convert("RGB")
        resized = rgb.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
        pixels = np.asarray(resized, dtype=np.float32)

    pixels = pixels / np.float32(255.0)
    normalized = (pixels - MEAN) / STD

    channels_first = np.transpose(normalized, (2, 0, 1))
    batch = np.expand_dims(channels_first, axis=0)

    return np.ascontiguousarray(batch, dtype=np.float32)


def check_triton(url: str) -> bool:
    """Check whether a Triton endpoint is ready."""
    try:
        with urlopen(url, timeout=3) as response:
            return bool(response.status == 200)
    except (HTTPError, URLError, TimeoutError, OSError):
        return False


def infer(batch: NDArray[np.float32]) -> NDArray[np.float32]:
    """Send an inference request to Triton."""
    payload = {
        "inputs": [
            {
                "name": "images",
                "shape": list(batch.shape),
                "datatype": "FP32",
                "data": batch.reshape(-1).tolist(),
            }
        ],
        "outputs": [{"name": "logits"}],
    }

    request = Request(
        f"{TRITON_URL}/v2/models/{MODEL_NAME}/infer",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urlopen(request, timeout=30) as response:
            result = json.loads(response.read())
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise HTTPException(
            status_code=502,
            detail=f"Triton HTTP error: {detail}",
        ) from exc
    except (URLError, TimeoutError) as exc:
        raise HTTPException(
            status_code=502,
            detail="Cannot connect to Triton Inference Server",
        ) from exc

    if not isinstance(result, dict):
        raise HTTPException(status_code=502, detail="Invalid Triton response")

    outputs = result.get("outputs")

    if not isinstance(outputs, list):
        raise HTTPException(status_code=502, detail="Missing model outputs")

    output = next(
        (item for item in outputs if isinstance(item, dict) and item.get("name") == "logits"),
        None,
    )

    if not isinstance(output, dict):
        raise HTTPException(status_code=502, detail="Missing logits")

    values = output.get("data")

    if not isinstance(values, list):
        raise HTTPException(status_code=502, detail="Invalid logits")

    if len(values) != batch.shape[0] * len(LABELS):
        raise HTTPException(status_code=502, detail="Unexpected logits shape")

    return np.asarray(values, dtype=np.float32).reshape(
        batch.shape[0],
        len(LABELS),
    )


@app.get("/")
def root() -> dict[str, str]:
    """Return service information."""
    return {
        "service": "CIFAR-10 Classification API",
        "model": MODEL_NAME,
        "docs": "/docs",
    }


@app.get("/health")
def health() -> dict[str, str]:
    """Check API, Triton and model availability."""
    server_ready = check_triton(f"{TRITON_URL}/v2/health/ready")
    model_ready = check_triton(f"{TRITON_URL}/v2/models/{MODEL_NAME}/ready")

    if not server_ready or not model_ready:
        raise HTTPException(
            status_code=503,
            detail={
                "triton": server_ready,
                "model": model_ready,
            },
        )

    return {
        "status": "ok",
        "triton": "ready",
        "model": MODEL_NAME,
    }


@app.post("/predict")
async def predict(file: Annotated[UploadFile, File()]) -> dict[str, Any]:
    """Classify an uploaded image."""
    data = await file.read(MAX_UPLOAD_BYTES + 1)

    if not data:
        raise HTTPException(status_code=400, detail="Empty image")

    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 10 MB")

    try:
        batch = preprocess_image(data)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(
            status_code=400,
            detail="Invalid image file",
        ) from exc

    logits = infer(batch)[0]

    shifted = logits - np.max(logits)
    exponentials = np.exp(shifted)
    probabilities = exponentials / np.sum(exponentials)

    top_indices = np.argsort(probabilities)[::-1][:5]

    top_5 = [
        {
            "class_id": int(index),
            "class_name": LABELS[int(index)],
            "probability": round(float(probabilities[index]), 6),
        }
        for index in top_indices
    ]

    return {
        "filename": file.filename,
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "class_id": int(top_indices[0]),
        "class_name": LABELS[int(top_indices[0])],
        "probabilities": [float(p) for p in probabilities],
        "predicted_class": top_5[0]["class_name"],
        "confidence": top_5[0]["probability"],
        "top_5": top_5,
    }
