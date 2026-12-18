"""GGA competition entrypoint exposing `Agent` for both local `gga.game`/`gga.runner` and Kaggle."""
from __future__ import annotations

import os
import sys

_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.agent.router import Agent  # noqa: E402,F401

__all__ = ["Agent"]
