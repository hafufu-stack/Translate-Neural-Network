"""Shared serialization utilities for structured tnn_toolkit dataclass reports."""
from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
import json
import math
from typing import Any

import numpy as np
import torch


def sanitize_for_json(obj: Any) -> Any:
    """Recursively convert tensors, NumPy types, and non-finite floats into RFC-8259 JSON values.

    Args:
        obj: Arbitrary Python, NumPy, or PyTorch object.

    Returns:
        JSON-serializable structure with NaN/Inf floats converted to ``None``.
    """
    if is_dataclass(obj) and not isinstance(obj, type):
        return sanitize_for_json(asdict(obj))
    if isinstance(obj, torch.Tensor):
        return sanitize_for_json(obj.detach().cpu().tolist())
    if isinstance(obj, np.ndarray):
        return sanitize_for_json(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(v) for v in obj]
    return obj


@dataclass
class SerializableReport:
    """Base dataclass providing ``.to_dict()`` and ``.to_json()`` serialization."""

    def to_dict(self) -> dict[str, Any]:
        """Convert this report into a clean, JSON-ready Python dictionary."""
        return sanitize_for_json(asdict(self))

    def to_json(self, indent: int | None = 2) -> str:
        """Serialize this report into an RFC-8259 compliant JSON string.

        Args:
            indent: Indentation spaces for pretty-printing, or ``None`` for compact JSON.

        Returns:
            JSON string representation.
        """
        return json.dumps(self.to_dict(), indent=indent)
