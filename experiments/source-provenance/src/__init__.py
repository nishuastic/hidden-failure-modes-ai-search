from __future__ import annotations

from pathlib import Path

from dotenv import load_dotenv

_SRC = Path(__file__).resolve().parent
IDEA_ROOT = _SRC.parent
PROJECT_ROOT = next(p for p in _SRC.parents if (p / ".git").exists())
DATA_DIR = IDEA_ROOT / "data"
RESULTS_DIR = IDEA_ROOT / "results"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"

load_dotenv(PROJECT_ROOT / ".env")
