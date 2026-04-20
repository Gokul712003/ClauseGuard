"""
ClauseGuard JSON exporter.

Writes a fully-serialised :class:`ClauseGuardReport` to
``./outputs/{stem}_{date}.json``. The JSON is emitted via
``report.model_dump(mode='json')`` (not ``model_dump_json``) so
downstream tooling can round-trip the file back through Pydantic
without any custom decoders — every ``datetime``, ``Enum`` and
``Path`` has already been lowered to a JSON-native primitive.

Single public entrypoint: :func:`export_json`.
"""

from __future__ import annotations

import json

from clauseguard.exports.markdown import _build_output_path
from clauseguard.models.schemas import ClauseGuardReport


# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------


# Kept identical to ``clauseguard.exports.markdown`` — two indent levels
# is the universal default for machine-readable JSON reports and is
# what ``pydantic.BaseModel.model_dump_json(indent=...)`` used to print.
_JSON_INDENT = 2


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def export_json(report: ClauseGuardReport, pdf_path: str) -> str:
    """Serialise *report* and write it to
    ``./outputs/{stem}_{YYYY-MM-DD}.json``; return the absolute path.

    ``mode='json'`` is passed to :meth:`BaseModel.model_dump` so the
    resulting dict is JSON-native: datetimes become ISO-8601 strings,
    enums become their ``.value``, and nested models are flattened
    recursively. ``default=str`` in :func:`json.dumps` is a belt-and-
    braces catch for anything an unusual field type might still
    leave behind (e.g. ``Path``), so the call never raises.
    """
    out_path = _build_output_path(pdf_path, "json")
    payload = report.model_dump(mode="json")
    out_path.write_text(
        json.dumps(payload, indent=_JSON_INDENT, default=str, ensure_ascii=False),
        encoding="utf-8",
        newline="\n",
    )
    return str(out_path.resolve())


__all__ = ["export_json"]
