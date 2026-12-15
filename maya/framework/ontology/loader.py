"""Ontology loading helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_ontology(path: Path) -> dict[str, Any]:
    def unique_fields(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError(f"Duplicate JSON field in {path}")
        return obj

    data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_fields)
    if not isinstance(data, dict):
        raise ValueError(f"Ontology at {path} must be a JSON object.")
    return data
