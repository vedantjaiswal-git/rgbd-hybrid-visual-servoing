"""Uniform, read-only Phase-1 benchmark infrastructure."""

from .schema import SCHEMA_VERSION, new_result_record, validate_result_record

__all__ = ["SCHEMA_VERSION", "new_result_record", "validate_result_record"]
