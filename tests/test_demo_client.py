"""Tests for the Gradio demo HTTP client."""

import json
from io import BytesIO
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError, URLError

import pytest
from demo.client import DemoAPIError, predict_via_api

API_URL = "http://api:8080"


def mock_response(payload: object) -> MagicMock:
    response = MagicMock()
    response.read.return_value = json.dumps(payload).encode()
    context = MagicMock()
    context.__enter__.return_value = response
    return context


def test_successful_prediction() -> None:
    expected = {
        "model_name": "cifar10_classifier",
        "model_version": "1",
        "top_5": [
            {"class_name": "cat", "probability": 0.6},
            {"class_name": "dog", "probability": 0.2},
        ],
    }

    with patch(
        "demo.client.urlopen",
        return_value=mock_response(expected),
    ) as mocked:
        result = predict_via_api(b"fake-png-data", API_URL)

    assert result == expected

    request = mocked.call_args.args[0]
    assert request.full_url == f"{API_URL}/predict"
    assert request.get_method() == "POST"
    assert b"fake-png-data" in request.data
    assert b'name="file"' in request.data


def test_api_unavailable() -> None:
    with (
        patch(
            "demo.client.urlopen",
            side_effect=URLError("Connection refused"),
        ),
        pytest.raises(DemoAPIError, match="недоступен"),
    ):
        predict_via_api(b"image", API_URL)


def test_api_http_error() -> None:
    error = HTTPError(
        url=f"{API_URL}/predict",
        code=503,
        msg="Service Unavailable",
        hdrs=None,
        fp=BytesIO(b'{"detail":"Model is unavailable"}'),
    )

    with (
        patch("demo.client.urlopen", side_effect=error),
        pytest.raises(DemoAPIError, match="Model is unavailable"),
    ):
        predict_via_api(b"image", API_URL)


def test_invalid_json_response() -> None:
    context = MagicMock()
    context.__enter__.return_value.read.return_value = b"not-json"

    with (
        patch("demo.client.urlopen", return_value=context),
        pytest.raises(DemoAPIError, match="JSON"),
    ):
        predict_via_api(b"image", API_URL)


def test_missing_predictions() -> None:
    with (
        patch(
            "demo.client.urlopen",
            return_value=mock_response({"status": "ok"}),
        ),
        pytest.raises(DemoAPIError, match="список предсказаний"),
    ):
        predict_via_api(b"image", API_URL)


def test_empty_image() -> None:
    with pytest.raises(DemoAPIError, match="пустое"):
        predict_via_api(b"", API_URL)


def test_missing_api_url() -> None:
    with pytest.raises(DemoAPIError, match="PREDICT_API_URL"):
        predict_via_api(b"image", "")


def test_timeout_configured() -> None:
    with patch(
        "demo.client.urlopen",
        return_value=mock_response({"top_5": []}),
    ) as mocked:
        predict_via_api(b"image", API_URL, timeout=7)

    assert mocked.call_args.kwargs["timeout"] == 7
