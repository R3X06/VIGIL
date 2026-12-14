"""Regenerate METRICS.md from artifacts/*.json."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from vigil.metrics_md import render  # noqa: E402

if __name__ == "__main__":
    (ROOT / "METRICS.md").write_text(render(ROOT / "artifacts") + "\n", encoding="utf-8")
    print("Wrote METRICS.md")
