"""Deterministic financial tools (fact loading and exact Decimal calculations)."""

from finrag.tools.calculator import calculate_metric
from finrag.tools.fact_store import load_reports

__all__ = ["calculate_metric", "load_reports"]
