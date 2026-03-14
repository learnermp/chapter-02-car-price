"""Pytest configuration.

This module makes sure the `src/` package directory is on sys.path so tests can import `car_price`
without installing the package.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
