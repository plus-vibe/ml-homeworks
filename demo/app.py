"""Browser demo for the CIFAR-10 FastAPI service."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
from typing import Any

import gradio as gr
from PIL import Image, UnidentifiedImageError

from demo.client import DemoAPIError, predict_via_api

API_URL = os.getenv("PREDICT_API_URL", "")
LABELS_PATH = Path(
    os.getenv(
        "LABELS_PATH",
        "model_repository/cifar10_classifier/labels.json",
    )
)
EXAMPLES_DIR = Path(os.getenv("EXAMPLES_DIR", "demo/examples"))


def load_labels() -> list[str]:
    """Read class names exported from the dataset annotations."""
    data: Any = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not all(isinstance(value, str) for value in data):
        raise ValueError(f"Invalid labels: {LABELS_PATH}")
    return data


def classify(
    image_path: str | None,
) -> tuple[dict[str, float], Image.Image, str]:
    """Return top-5 confidence, a 32x32 preview and model metadata."""
    if not image_path:
        raise gr.Error("Сначала загрузите изображение PNG или JPEG.")

    try:
        with Image.open(image_path) as source:
            rgb = source.convert("RGB")
            preview = rgb.resize(
                (32, 32),
                Image.Resampling.BILINEAR,
            )
            buffer = io.BytesIO()
            rgb.save(buffer, format="PNG")
    except (
        UnidentifiedImageError,
        Image.DecompressionBombError,
        OSError,
        ValueError,
    ) as exc:
        raise gr.Error("Не удалось прочитать изображение.") from exc

    try:
        result = predict_via_api(buffer.getvalue(), API_URL)
    except DemoAPIError as exc:
        raise gr.Error(str(exc)) from None

    try:
        records = result["top_5"]
        if len(records) < 5:
            raise ValueError("Missing classes")

        scores = {str(item["class_name"]): float(item["probability"]) for item in records[:5]}

        if len(scores) != 5:
            raise ValueError("Duplicate classes")

        model_name = str(result["model_name"])
        model_version = str(result["model_version"])
    except (KeyError, TypeError, ValueError) as exc:
        raise gr.Error("Сервис вернул неполные данные о предсказании.") from exc

    metadata = f"**Модель:** `{model_name}`  \n**Версия:** `{model_version}`"

    return scores, preview, metadata


def create_demo() -> gr.Blocks:
    """Create Gradio UI without loading the ML model."""
    classes = load_labels()
    example_paths = sorted(EXAMPLES_DIR.glob("*.png"))

    with gr.Blocks(title="CIFAR-10 | Демонстрация") as demo:
        gr.Markdown(
            "# Распознавание изображений CIFAR-10\n"
            "Загрузите изображение или выберите готовый пример. "
            "Классификация выполняется через FastAPI и Triton."
        )

        gr.Markdown(
            "**Модель обучена различать только эти классы:** "
            + ", ".join(f"`{label}`" for label in classes)
            + "\n\nОбычные фотографии людей и других объектов "
            "не входят в эти классы. Модель всё равно выберет "
            "один из известных ей вариантов."
        )

        with gr.Row():
            with gr.Column(scale=1):
                source_image = gr.Image(
                    label="Перетащите PNG/JPEG или выберите файл",
                    type="filepath",
                    sources=["upload", "clipboard"],
                    height=320,
                )
                predict_button = gr.Button(
                    "Распознать изображение",
                    variant="primary",
                )
                preview_image = gr.Image(
                    label="Как модель видит картинку — 32×32",
                    interactive=False,
                    height=220,
                )

            with gr.Column(scale=1):
                predictions = gr.Label(
                    label="Топ-5 классов и уверенность",
                    num_top_classes=5,
                )
                model_info = gr.Markdown("Загрузите картинку, чтобы увидеть результат.")

        predict_button.click(
            fn=classify,
            inputs=[source_image],
            outputs=[predictions, preview_image, model_info],
        )

        if example_paths:
            gr.Markdown("### Примеры из тестовой выборки")
            gr.Examples(
                examples=[[str(path)] for path in example_paths],
                inputs=[source_image],
                outputs=[predictions, preview_image, model_info],
                fn=classify,
                cache_examples=False,
                run_on_click=True,
                label="Нажмите на пример для распознавания",
            )

    return demo


if __name__ == "__main__":
    create_demo().launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
        share=False,
        show_error=False,
        allowed_paths=[str(EXAMPLES_DIR.resolve())],
    )
