"""Generate leaderboard CSV, Markdown table, and comparison figures in reports/."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.compare import generate_comparison_report


def main() -> None:
    out_dir = generate_comparison_report()
    print(f"Comparison report and figures generated in: {out_dir}")


if __name__ == "__main__":
    main()
