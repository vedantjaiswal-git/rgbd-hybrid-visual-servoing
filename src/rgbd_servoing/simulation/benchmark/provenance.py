"""Evidence checks that exclude predictions from actual-state records."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


def sha256_file(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    file_path = Path(path)
    if not file_path.is_file():
        return None
    digest = hashlib.sha256()
    with file_path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_actual_state_provenance(
    *,
    source_actual_state: Optional[str],
    source_robot_q: Any,
    source_image: Optional[str],
    source_depth: Optional[str],
    source_mask: Optional[str],
) -> Dict[str, Any]:
    reasons: List[str] = []
    label = str(source_actual_state or "").strip()
    if not label:
        reasons.append("MISSING_ACTUAL_STATE_LABEL")
    if "pred" in label.lower() or "candidate" in label.lower():
        reasons.append("PREDICTED_OR_CANDIDATE_STATE_IS_NOT_ACTUAL_EVIDENCE")
    if not isinstance(source_robot_q, (list, tuple)) or len(source_robot_q) != 6:
        reasons.append("MISSING_EXACT_SETTLED_ARM6_STATE")
    else:
        try:
            q = [float(v) for v in source_robot_q]
            if not all(math.isfinite(v) for v in q):
                reasons.append("NONFINITE_SETTLED_ARM6_STATE")
        except (TypeError, ValueError):
            reasons.append("INVALID_SETTLED_ARM6_STATE")
    for label_name, value in (
        ("RGB", source_image), ("DEPTH", source_depth), ("MASK", source_mask)
    ):
        if not value or not Path(value).is_file():
            reasons.append(f"MISSING_ACTUAL_{label_name}")
        elif "pred" in Path(value).name.lower() or "candidate" in Path(value).name.lower():
            reasons.append(f"PREDICTED_{label_name}_IS_NOT_ACTUAL_EVIDENCE")
    return {
        "provenance_valid": not reasons,
        "provenance_failure_reasons": reasons,
        "source_hashes": {
            "image_sha256": sha256_file(source_image),
            "depth_sha256": sha256_file(source_depth),
            "mask_sha256": sha256_file(source_mask),
        },
    }
