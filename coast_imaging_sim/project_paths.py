"""
Imaging simulator path bridge.

This module exposes shared project paths from COAST-Core while allowing the
imaging simulator package to be executed directly from the source tree.
"""

from __future__ import annotations

import sys
from pathlib import Path


CORE_MODULE_DIR = Path(__file__).resolve().parents[2] / "COAST-Core"
if str(CORE_MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_MODULE_DIR))

from coast_core.paths import (  # noqa: E402
    IMAGING_RUNS_DIR,
    PLANNER_RUNS_DIR,
    PROJECT_ROOT,
    RUNS_DIR,
    SPECTRAL_FLUX_DENSITY_PATH,
    SPACECRAFT_ASSET_DIR,
    WAVELENGTH_PATH,
    latest_planner_run,
    resolve_spacecraft_dir,
)
