"""Shared test configuration."""

import os
from pathlib import Path

FIXTURES = Path(__file__).parent / "fixtures"

os.environ["LABELS_PATH"] = str(FIXTURES / "labels.json")
os.environ["PREPROCESSING_PATH"] = str(FIXTURES / "preprocessing.json")
