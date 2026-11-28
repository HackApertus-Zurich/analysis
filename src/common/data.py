"""Dataset loading and small helpers shared by the relevance and summarize stages."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from common.paths import DATASET

_FILE_DOCKET = re.compile(r"Export_(\d[A-Z])_(\d+)_(\d{4})")


def load_dataset(path: Path = DATASET) -> pd.DataFrame:
    """Load the parquet and keep one row per judgement (`duplicate_of IS NULL`)."""
    df = pd.read_parquet(path)
    return df[df["duplicate_of"].isna()].reset_index(drop=True)


def docket_from_filename(name: str) -> str | None:
    """`Export_8C_176_2025 3.html` -> `8C_176/2025`."""
    m = _FILE_DOCKET.search(name)
    return f"{m[1]}_{m[2]}/{m[3]}" if m else None


def as_str(v) -> str:
    """String value, with None and NaN mapped to the empty string."""
    return v if isinstance(v, str) else ""
