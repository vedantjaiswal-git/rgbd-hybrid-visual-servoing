"""Task-aware orientation residuals under D4, C2, or N/A semantics."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional


PERIODS_DEG = {"D4": 90.0, "C2": 180.0}


def task_orientation_error(
    actual_deg: Optional[float],
    desired_deg: Optional[float],
    symmetry_class: Optional[str],
) -> Dict[str, Any]:
    symmetry = "N/A" if symmetry_class in (None, "", "N/A") else str(symmetry_class).upper()
    base = {
        "orientation_error_task_deg": None,
        "orientation_error_task_signed_deg": None,
        "orientation_symmetry_class": symmetry,
        "orientation_period_deg": PERIODS_DEG.get(symmetry),
        "orientation_residual_method": "N/A",
    }
    if symmetry == "N/A" or actual_deg is None or desired_deg is None:
        return base
    if symmetry not in PERIODS_DEG:
        raise ValueError(f"unsupported symmetry class: {symmetry_class}")
    actual = float(actual_deg)
    desired = float(desired_deg)
    if not (math.isfinite(actual) and math.isfinite(desired)):
        return base
    period = PERIODS_DEG[symmetry]
    signed = (actual - desired + period / 2.0) % period - period / 2.0
    base.update(
        orientation_error_task_deg=abs(signed),
        orientation_error_task_signed_deg=signed,
        orientation_residual_method=f"minimum signed angular residual modulo {period:g} deg",
    )
    return base
