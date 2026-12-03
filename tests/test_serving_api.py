"""Tests for the CIFAR-10 FastAPI service."""

import io

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from ds_infrastructure_hw.serving import api

client = TestClient(api.app)


def make_png() -> bytes:
    """Create a small RGB test image."""
    image = Image.new("RGB", (64, 64), (128, 128, 128))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_root_endpoint() -> None:
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["model"] == api.MODEL_NAME
    assert response.json()["docs"] == "/docs"


def test_preprocess_image() -> None:
    batch = api.preprocess_image(make_png())

    assert batch.shape == (1, 3, 32, 32)
    assert batch.dtype == np.float32
    assert batch.flags.c_contiguous

    expected = (np.float32(128.0 / 255.0) - api.MEAN) / api.STD

    np.testing.assert_allclose(
        batch[0, :, 0, 0],
        expected,
        rtol=1e-5,
        atol=1e-5,
    )


def test_health_ready(monkeypatch) -> None:
    monkeypatch.setattr(
        api,
        "check_triton",
        lambda _url: True,
    )

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_health_not_ready(monkeypatch) -> None:
    responses = iter([True, False])

    monkeypatch.setattr(
        api,
        "check_triton",
        lambda _url: next(responses),
    )

    response = client.get("/health")

    assert response.status_code == 503


def test_predict_success(monkeypatch) -> None:
    def fake_infer(batch: np.ndarray) -> np.ndarray:
        assert batch.shape == (1, 3, 32, 32)

        logits = np.zeros(
            (batch.shape[0], len(api.LABELS)),
            dtype=np.float32,
        )
        logits[0, 2] = 5.0

        return logits

    monkeypatch.setattr(api, "infer", fake_infer)

    response = client.post(
        "/predict",
        files={
            "file": (
                "sample.png",
                make_png(),
                "image/png",
            )
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["filename"] == "sample.png"
    assert result["predicted_class"] == "bird"
    assert len(result["top_5"]) == 5
    assert result["top_5"][0]["class_id"] == 2
    assert 0.0 <= result["confidence"] <= 1.0


def test_predict_empty_file() -> None:
    response = client.post(
        "/predict",
        files={"file": ("empty.png", b"", "image/png")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Empty image"


def test_predict_invalid_image() -> None:
    response = client.post(
        "/predict",
        files={
            "file": (
                "invalid.png",
                b"this is not an image",
                "image/png",
            )
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid image file"


def test_predict_oversized_file() -> None:
    large_data = b"x" * (api.MAX_UPLOAD_BYTES + 1)

    response = client.post(
        "/predict",
        files={
            "file": (
                "large.png",
                large_data,
                "image/png",
            )
        },
    )

    assert response.status_code == 413
