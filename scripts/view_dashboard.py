#!/usr/bin/env python3
"""
Launch an interactive dashboard to explore trial results.

Starts a Panel web server that displays per-node metric comparisons,
module rankings, and the trial configuration.

Usage:
    python scripts/view_dashboard.py --trial_dir project_dir/0
    python scripts/view_dashboard.py --trial_dir project_dir/0 --port 8080
    python scripts/view_dashboard.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.dashboard import run_dashboard

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--trial_dir",
        type=str,
        required=True,
        help="Path to the completed trial directory.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=7690,
        help="Port for the dashboard server (default: 7690).",
    )
    args = parser.parse_args()

    logger.info("Launching dashboard for trial: %s", args.trial_dir)
    run_dashboard(trial_dir=args.trial_dir, port=args.port)


if __name__ == "__main__":
    main()
