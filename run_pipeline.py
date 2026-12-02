"""Convenience entry point to run the SupeRR Selector Round 1 pipeline."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from superr_pressure.cli import main

if __name__ == "__main__":
    main()
