"""Copy five distinct CIFAR-10 test classes into the Git-tracked demo."""

import json
import re
import shutil
from pathlib import Path


def main() -> None:
    root = Path("data/processed/cifar10/v1")
    annotations = root / "annotations/test.json"
    output = Path("demo/examples")

    if not annotations.is_file():
        raise SystemExit(f"Missing {annotations}. Restore the local CIFAR-10 v1 test data first.")

    data = json.loads(annotations.read_text(encoding="utf-8"))
    classes = data["classes"]

    records = None
    for name in ("images", "records", "samples", "items", "annotations"):
        value = data.get(name)
        if (
            isinstance(value, list)
            and value
            and isinstance(value[0], dict)
            and "file_name" in value[0]
            and "label" in value[0]
        ):
            records = value
            break

    if records is None:
        raise SystemExit("Unknown annotation schema. Keys: " + ", ".join(data.keys()))

    output.mkdir(parents=True, exist_ok=True)
    found: set[str] = set()

    for record in records:
        raw_label = record["label"]
        class_name = classes[raw_label] if isinstance(raw_label, int) else str(raw_label)

        if class_name in found:
            continue

        source = root / "images/test" / record["file_name"]
        if not source.is_file():
            continue

        safe_name = re.sub(r"[^a-z0-9_-]", "_", class_name.lower())
        destination = output / f"{len(found) + 1:02d}_{safe_name}.png"
        shutil.copyfile(source, destination)

        found.add(class_name)
        print(f"{class_name:12s} -> {destination}")

        if len(found) == 5:
            break

    if len(found) != 5:
        raise SystemExit(f"Only {len(found)} distinct examples found.")


if __name__ == "__main__":
    main()
