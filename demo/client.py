"""HTTP client for the existing FastAPI prediction wrapper."""

import json
import uuid
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class DemoAPIError(Exception):
    """A user-friendly API communication error."""


def predict_via_api(
    image: bytes,
    api_url: str,
    timeout: float = 10.0,
) -> dict[str, Any]:
    """Send PNG bytes to FastAPI as multipart/form-data."""
    if not api_url:
        raise DemoAPIError("Адрес API не настроен: PREDICT_API_URL.")

    if not image:
        raise DemoAPIError("Изображение пустое.")

    boundary = f"cifar-demo-{uuid.uuid4().hex}"
    prefix = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="image.png"\r\n'
        "Content-Type: image/png\r\n\r\n"
    ).encode()
    suffix = f"\r\n--{boundary}--\r\n".encode()

    request = Request(
        f"{api_url.rstrip('/')}/predict",
        data=prefix + image + suffix,
        headers={
            "Content-Type": f"multipart/form-data; boundary={boundary}",
        },
        method="POST",
    )

    try:
        with urlopen(request, timeout=timeout) as response:
            payload = response.read()
    except HTTPError as exc:
        detail = f"HTTP {exc.code}"
        try:
            error_body = json.loads(exc.read())
            if isinstance(error_body, dict):
                detail = str(error_body.get("detail", detail))
        except (ValueError, UnicodeError):
            pass
        raise DemoAPIError(f"Ошибка сервиса распознавания: {detail}") from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise DemoAPIError(
            "Сервис распознавания недоступен. Проверьте, что контейнер API запущен."
        ) from exc

    try:
        result = json.loads(payload)
    except (ValueError, UnicodeError) as exc:
        raise DemoAPIError("API вернул некорректный JSON.") from exc

    if not isinstance(result, dict):
        raise DemoAPIError("API вернул некорректный ответ.")

    if not isinstance(result.get("top_5"), list):
        raise DemoAPIError("API не вернул список предсказаний.")

    return result
