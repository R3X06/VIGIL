"""Write a shift compliance report from an existing events.json.

  python scripts/make_report.py runs/videos/clip01/events.json
  python scripts/make_report.py runs/videos/clip01          (the folder works too)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from vigil.config import load_config  # noqa: E402
from vigil.report import write_report  # noqa: E402

if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    path = Path(sys.argv[1])
    if path.is_dir():
        path = path / "events.json"
    if not path.exists():
        sys.exit(f"No such file: {path}")
    doc = json.loads(path.read_text(encoding="utf-8"))
    md, res, unknown = write_report(doc, load_config().llm)
    (path.parent / "report.md").write_text(md, encoding="utf-8")
    print(md)
    cost = f"~${res.cost_usd:.4f}" if res.cost_usd is not None else "cost unknown"
    print(f"\n[{res.model}: {res.input_tokens} in / {res.output_tokens} out, {res.latency_s:.1f}s, {cost}]")
    if unknown:
        print(f"WARNING: report cites event IDs that do not exist: {unknown}")
