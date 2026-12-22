"""Export checked-in schema/column artifacts from the canonical Python contract."""

from __future__ import annotations

import json
from pathlib import Path

from .schema import BOOLEAN_FIELDS, INTEGER_FIELDS, LIST_FIELDS, NUMBER_FIELDS, RESULT_COLUMNS, SCHEMA_VERSION


def schema_document():
    properties = {}
    for field in RESULT_COLUMNS:
        types = ["null", "string"]
        if field in BOOLEAN_FIELDS:
            types = ["null", "boolean"]
        elif field in INTEGER_FIELDS:
            types = ["null", "integer"]
        elif field in NUMBER_FIELDS:
            types = ["null", "number"]
        elif field in LIST_FIELDS:
            types = ["null", "array"]
        properties[field] = {"type": types}
    properties["schema_version"] = {"const": SCHEMA_VERSION}
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "phase1_result_schema.json",
        "title": "Phase-1 uniform benchmark per-sample result",
        "type": "object",
        "additionalProperties": False,
        "required": list(RESULT_COLUMNS),
        "properties": properties,
    }


def main() -> int:
    root = Path(__file__).resolve().parent
    (root / "phase1_result_schema.json").write_text(json.dumps(schema_document(), indent=2) + "\n", encoding="utf-8")
    (root / "phase1_result_columns.txt").write_text("\n".join(RESULT_COLUMNS) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
