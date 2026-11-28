"""Repository paths used by every stage."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "dataset" / "bger_2025-07_2026-06.parquet"
JUDGEMENTS = ROOT / "judgements"
CACHE_DIR = ROOT / ".cache" / "llm"
OUTPUTS = ROOT / "outputs"
