"""
ClauseGuard — pipeline-stage cache.

Layout on disk::

    .clauseguard_cache/
        <md5-of-pdf-bytes>/
            agent1.json        # ExtractedClauseList
            agent2.json        # ScoredClauseList
            agent3.json        # MissingClauseList
            agent4.json        # PowerBalanceReport

One directory per input contract, one JSON file per completed agent stage.
Files are Pydantic `.model_dump_json()` output; on load they are re-validated
against the supplied model class so a schema change invalidates stale caches
automatically (and logs a warning rather than crashing the pipeline).

This module is deliberately dumb: it does not know *what* stages exist, it
does not chain loads, it does not decide when to skip. Agents ask
`exists()` / `load()` and call the LLM themselves on a miss.
"""

from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path
from typing import Type, TypeVar

from pydantic import BaseModel, ValidationError
from rich.console import Console
from rich.table import Table

# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------

CACHE_DIR = Path(".clauseguard_cache")

# The canonical set of stage names. `save` / `load` accept any string to
# avoid coupling this file to the agent module ordering, but anything
# outside this set triggers a warning (never a hard failure) so typos
# are loud.
VALID_STAGES: frozenset[str] = frozenset({"agent1", "agent2", "agent3", "agent4"})

# MD5 hex digests are 32 lowercase hex chars. Used to validate directory
# names before we treat them as cache entries in `list_all`.
_MD5_RE = re.compile(r"^[0-9a-f]{32}$")

_console = Console(stderr=True)

T = TypeVar("T", bound=BaseModel)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _entry_dir(md5: str) -> Path:
    """Return the directory where `md5`'s cached stages live."""
    return CACHE_DIR / md5


def _stage_file(md5: str, stage: str) -> Path:
    """Return the file path for a specific stage within an entry."""
    return _entry_dir(md5) / f"{stage}.json"


def _warn_unknown_stage(stage: str) -> None:
    if stage not in VALID_STAGES:
        _console.print(
            f"[yellow]cache warning:[/yellow] unknown stage name "
            f"{stage!r}; expected one of {sorted(VALID_STAGES)}."
        )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def save(md5: str, stage: str, data: BaseModel) -> None:
    """
    Persist `data` (any Pydantic model) as `{stage}.json` under
    `.clauseguard_cache/{md5}/`. Creates the entry directory on demand.

    Overwrites silently: the pipeline always runs end-to-end, so the most
    recent save for a stage is definitionally the right one.
    """
    _warn_unknown_stage(stage)
    entry = _entry_dir(md5)
    entry.mkdir(parents=True, exist_ok=True)
    path = _stage_file(md5, stage)
    path.write_text(data.model_dump_json(indent=2), encoding="utf-8")


def load(md5: str, stage: str, model_class: Type[T]) -> T | None:
    """
    Load `{md5}/{stage}.json` and re-validate it against `model_class`.

    Returns:
        The re-validated Pydantic instance on success, or `None` if:
        - the file does not exist
        - the file is not parseable JSON (corruption)
        - the JSON does not match `model_class`'s schema (stale after a
          schemas change)

    All failure modes are logged to stderr via rich as yellow warnings.
    This function never raises.
    """
    _warn_unknown_stage(stage)
    path = _stage_file(md5, stage)
    if not path.is_file():
        return None

    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        _console.print(
            f"[yellow]cache warning:[/yellow] could not read "
            f"[bold]{path}[/bold] ({exc.__class__.__name__}: {exc}); ignoring."
        )
        return None

    try:
        return model_class.model_validate_json(raw)
    except ValidationError as exc:
        err_count = len(exc.errors())
        _console.print(
            f"[yellow]cache warning:[/yellow] [bold]{path}[/bold] does not "
            f"match schema for {model_class.__name__} "
            f"({err_count} validation error{'s' if err_count != 1 else ''}); "
            f"ignoring cached value."
        )
        return None
    except json.JSONDecodeError as exc:
        _console.print(
            f"[yellow]cache warning:[/yellow] [bold]{path}[/bold] is not "
            f"valid JSON ({exc.msg} at line {exc.lineno} col {exc.colno}); "
            f"ignoring."
        )
        return None


def exists(md5: str, stage: str) -> bool:
    """Return True if a cache file exists for `{md5}/{stage}`."""
    return _stage_file(md5, stage).is_file()


def clear(md5: str) -> None:
    """Delete the entry directory for `md5` and everything inside it.
    No-op if the directory does not exist."""
    entry = _entry_dir(md5)
    if entry.exists():
        shutil.rmtree(entry)


def clear_all() -> None:
    """Delete the entire `.clauseguard_cache/` directory. No-op if absent."""
    if CACHE_DIR.exists():
        shutil.rmtree(CACHE_DIR)


def list_all() -> dict[str, list[str]]:
    """
    Scan the cache directory and return a mapping of:

        md5 -> [sorted list of stage names present]

    Only directories whose names are valid MD5 hex digests and whose
    children are `.json` files with recognised stage names are reported.
    Everything else is ignored (robust against stray `.DS_Store`, partial
    writes, or manual tampering).
    """
    result: dict[str, list[str]] = {}
    if not CACHE_DIR.is_dir():
        return result

    for entry in sorted(CACHE_DIR.iterdir()):
        if not entry.is_dir():
            continue
        if not _MD5_RE.match(entry.name):
            continue
        stages = [
            f.stem
            for f in sorted(entry.glob("*.json"))
            if f.stem in VALID_STAGES
        ]
        result[entry.name] = stages
    return result


# ---------------------------------------------------------------------------
# CLI: `python -m clauseguard.utils.cache list`
# ---------------------------------------------------------------------------


def _cmd_list() -> int:
    """Render the cache contents as a rich table; exit 0."""
    console = Console()
    entries = list_all()
    if not entries:
        console.print(
            f"[dim]cache empty[/dim] ({CACHE_DIR.resolve()} does not exist "
            f"or contains no recognised entries)."
        )
        return 0

    table = Table(title=f"ClauseGuard cache @ {CACHE_DIR.resolve()}")
    table.add_column("md5", style="cyan", no_wrap=True)
    for stage in sorted(VALID_STAGES):
        table.add_column(stage, justify="center")

    for md5, stages in entries.items():
        row = [md5]
        for stage in sorted(VALID_STAGES):
            row.append("[green]OK[/green]" if stage in stages else "[dim]-[/dim]")
        table.add_row(*row)

    console.print(table)
    console.print(
        f"\n{len(entries)} cached contract{'s' if len(entries) != 1 else ''}."
    )
    return 0


def main(argv: list[str]) -> int:
    """Dispatch the `list` subcommand. Only one subcommand exists today."""
    args = argv[1:]
    if not args or args[0] == "list":
        return _cmd_list()
    Console(stderr=True).print(
        f"[red]unknown subcommand:[/red] {args[0]!r}. "
        "Supported: [bold]list[/bold]."
    )
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
