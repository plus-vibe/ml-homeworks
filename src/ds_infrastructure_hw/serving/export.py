"""Export a trained CIFAR-10 checkpoint to ONNX."""

from __future__ import annotations

import argparse
import io
import json
import math
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import onnx
import onnxruntime as ort
import torch
import yaml

from ds_infrastructure_hw.experiments.models import build_model
from ds_infrastructure_hw.s3_client import get_bucket_name, get_s3_client

if TYPE_CHECKING:
    from mypy_boto3_s3.client import S3Client


DEFAULT_S3_PREFIX = "models/cifar10-simple-cnn/simple_cnn-lr0p003-batch_size64-seed42-6295b28f"

DEFAULT_OUTPUT = Path("model_repository/cifar10_classifier/1/model.onnx")


def read_s3_object(client: S3Client, bucket: str, key: str) -> bytes:
    """Download an S3 object and return its contents."""
    response = client.get_object(Bucket=bucket, Key=key)
    return response["Body"].read()


def parse_yaml(data: bytes, source: str) -> dict[str, Any]:
    """Parse a YAML mapping."""
    value = yaml.safe_load(data.decode("utf-8"))

    if not isinstance(value, dict):
        raise ValueError(f"Expected YAML mapping in {source}")

    return cast(dict[str, Any], value)


def parse_json(data: bytes, source: str) -> dict[str, Any]:
    """Parse a JSON mapping."""
    value = json.loads(data)

    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON mapping in {source}")

    return cast(dict[str, Any], value)


def require_mapping(value: Any, name: str) -> dict[str, Any]:
    """Validate a configuration section."""
    if not isinstance(value, dict):
        raise ValueError(f"Invalid configuration section: {name}")

    return cast(dict[str, Any], value)


def load_class_names(
    client: S3Client,
    bucket: str,
    data_prefix: str,
) -> list[str]:
    """Load CIFAR-10 class names from dataset annotations."""
    key = f"{data_prefix}/annotations/train.json"
    data = parse_json(read_s3_object(client, bucket, key), key)

    classes = data.get("classes")

    if (
        not isinstance(classes, list)
        or not classes
        or not all(isinstance(name, str) for name in classes)
    ):
        raise ValueError("Invalid class names in training annotations")

    return cast(list[str], classes)


def load_statistics(
    client: S3Client,
    bucket: str,
    data_prefix: str,
) -> tuple[list[float], list[float]]:
    """Load and validate RGB normalization statistics."""
    key = f"{data_prefix}/stats.json"
    data = parse_json(read_s3_object(client, bucket, key), key)

    def triplet(value: Any, name: str) -> list[float]:
        if not isinstance(value, list) or len(value) != 3:
            raise ValueError(f"Expected three values for {name}")

        if any(
            not isinstance(item, (int, float)) or not math.isfinite(float(item)) for item in value
        ):
            raise ValueError(f"Invalid values for {name}")

        result = [float(item) for item in value]

        if name == "std" and any(item <= 0 for item in result):
            raise ValueError("Standard deviations must be positive")

        return result

    return triplet(data.get("mean"), "mean"), triplet(data.get("std"), "std")


def get_model_parameters(
    config: dict[str, Any],
) -> tuple[str, list[int] | None]:
    """Extract model type and architecture parameters."""
    model_config = require_mapping(config.get("model"), "model")

    model_type = model_config.get("type")

    if not isinstance(model_type, str):
        raise ValueError("Invalid model type")

    params = require_mapping(
        model_config.get("params", {}),
        "model.params",
    )

    raw_channels = params.get("channels")

    if raw_channels is None:
        channels = None
    elif isinstance(raw_channels, list) and all(
        isinstance(value, int) and not isinstance(value, bool) for value in raw_channels
    ):
        channels = cast(list[int], raw_channels)
    else:
        raise ValueError("Invalid model channel configuration")

    return model_type, channels


def write_json(path: Path, value: Any) -> None:
    """Write formatted JSON metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def export_model(s3_prefix: str, output_path: Path) -> None:
    """Download, restore, export and validate the selected model."""
    client = get_s3_client()
    bucket = get_bucket_name()

    prefix = s3_prefix.strip("/")

    if not prefix:
        raise ValueError("S3 model prefix cannot be empty")

    print(f"Downloading model from s3://{bucket}/{prefix}/")

    config_data = read_s3_object(
        client,
        bucket,
        f"{prefix}/config.yaml",
    )
    config = parse_yaml(config_data, "config.yaml")

    data_config = require_mapping(config.get("data"), "data")
    data_prefix = data_config.get("s3_path")

    if not isinstance(data_prefix, str) or not data_prefix.strip("/"):
        raise ValueError("Invalid dataset S3 path in model configuration")

    data_prefix = data_prefix.strip("/")

    class_names = load_class_names(client, bucket, data_prefix)
    mean, std = load_statistics(client, bucket, data_prefix)

    model_type, channels = get_model_parameters(config)

    print(f"Model type: {model_type}")
    print(f"Number of classes: {len(class_names)}")

    checkpoint_data = read_s3_object(
        client,
        bucket,
        f"{prefix}/model.pt",
    )

    checkpoint = torch.load(
        io.BytesIO(checkpoint_data),
        map_location="cpu",
        weights_only=True,
    )

    if not isinstance(checkpoint, Mapping):
        raise ValueError("Invalid model checkpoint")

    state_dict = checkpoint.get("model_state_dict")

    if not isinstance(state_dict, Mapping):
        raise ValueError("Checkpoint does not contain model_state_dict")

    model = build_model(
        model_type=model_type,
        channels=channels,
        num_classes=len(class_names),
    )

    model.load_state_dict(cast(Mapping[str, torch.Tensor], state_dict))
    model.eval()

    print("Model weights loaded successfully.")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    dummy_input = torch.randn(1, 3, 32, 32)

    print("Exporting model to ONNX...")

    torch.onnx.export(
        model,
        (dummy_input,),
        str(output_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["images"],
        output_names=["logits"],
        dynamic_axes={
            "images": {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
    )

    print(f"ONNX model saved: {output_path}")

    print("Checking ONNX model...")

    onnx_model = onnx.load(str(output_path))
    onnx.checker.check_model(onnx_model)

    print("ONNX structure is valid.")

    print("Comparing PyTorch and ONNX Runtime predictions...")

    session = ort.InferenceSession(
        str(output_path),
        providers=["CPUExecutionProvider"],
    )

    input_name = session.get_inputs()[0].name

    for batch_size in (1, 4):
        generator = torch.Generator().manual_seed(42 + batch_size)

        test_input = torch.randn(
            batch_size,
            3,
            32,
            32,
            generator=generator,
        )

        with torch.inference_mode():
            pytorch_output = cast(
                torch.Tensor,
                model(test_input),
            ).numpy()

        onnx_output = session.run(
            None,
            {input_name: test_input.numpy()},
        )[0]

        np.testing.assert_allclose(
            pytorch_output,
            onnx_output,
            rtol=1e-4,
            atol=1e-5,
        )

        max_error = float(np.max(np.abs(pytorch_output - onnx_output)))

        print(f"Batch size {batch_size}: OK, max absolute error = {max_error:.8f}")

    model_root = output_path.parent.parent

    write_json(
        model_root / "labels.json",
        class_names,
    )

    write_json(
        model_root / "preprocessing.json",
        {
            "layout": "NCHW",
            "color_space": "RGB",
            "input_shape": ["N", 3, 32, 32],
            "pixel_range": [0.0, 1.0],
            "normalization": {
                "mean": mean,
                "std": std,
                "formula": "(x - mean) / std",
            },
        },
    )

    template = Path("configs/triton_cifar10.pbtxt")
    if not template.is_file():
        raise FileNotFoundError(f"Missing Triton template: {template}")

    config_path = model_root / "config.pbtxt"
    shutil.copyfile(template, config_path)
    print(f"Triton config saved: {config_path}")

    print("\nExport completed successfully.")
    print(f"Model: {output_path}")
    print(f"Labels: {model_root / 'labels.json'}")
    print(f"Preprocessing: {model_root / 'preprocessing.json'}")


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Export CIFAR-10 model to ONNX")

    parser.add_argument(
        "--s3-prefix",
        default=DEFAULT_S3_PREFIX,
        help="S3 prefix containing model.pt and config.yaml",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Destination ONNX model path",
    )

    args = parser.parse_args()

    export_model(args.s3_prefix, args.output)


if __name__ == "__main__":
    main()
