"""Cấu hình đường dẫn và hằng số dùng chung cho dự án phân cụm sinh viên."""

from pathlib import Path

RANDOM_STATE: int = 42
UCI_ID: int = 697

ROOT: Path = Path(__file__).resolve().parent.parent
DATA_RAW: Path = ROOT / "data" / "raw"
DATA_PROCESSED: Path = ROOT / "data" / "processed"
FIGURES_DIR: Path = ROOT / "figures"
DOCS_DIR: Path = ROOT / "docs"
