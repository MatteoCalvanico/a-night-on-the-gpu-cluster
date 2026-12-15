"""Rende importabili src/ e third_party/ quando si lancia uno script di experiments/."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
for folder in ("src", "third_party"):
    sys.path.insert(0, str(ROOT / folder))
