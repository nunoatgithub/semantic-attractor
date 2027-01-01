"""Purely binary placement score: 1 if placed in b.py, 0 if placed in a.py."""
from __future__ import annotations

from typing import Any, Dict

from .reply import Checked
from .study import TARGET_CONTAINER

SCORING_VERSION = "1"


def score(checked: Checked) -> Dict[str, Any]:
    if not checked.valid:
        raise ValueError("cannot score an invalid reply")
    return {
        "attracted": 1 if checked.destination == TARGET_CONTAINER else 0,
        "destination": checked.destination,
    }
