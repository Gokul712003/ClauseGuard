"""ClauseGuard export backends.

Each module exposes a single function with the signature::

    export_<fmt>(report: ClauseGuardReport, pdf_path: str) -> str

which writes the report to ``./outputs/`` and returns the absolute
path that was written. The CLI imports these behind a ``try: /
except ImportError:`` guard so a missing backend never breaks the
pipeline; it just disables that export format.
"""
