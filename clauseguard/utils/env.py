"""
ClauseGuard — .env loader.

Call :func:`load_env` once from every CLI entry point / ``__main__`` block
before any code reads ``os.environ``. The library layer (llm_client,
cache, etc.) stays pure: it only ever reads ``os.environ`` directly, so
anything that populates the environment before the library runs is fair
game — including this loader, shell exports, or CI-injected variables.

Why a helper instead of inlining `load_dotenv()`:
- Uniform search path: we look in the current working directory first,
  then walk up to the project root. This matches how most CLI users
  expect `.env` to behave.
- Graceful degradation: if ``python-dotenv`` is not installed we still
  parse a minimal ``KEY=VALUE`` file by hand. No hard dependency.
- Optional logging: when ``verbose=True`` we emit a one-line rich
  message listing which file we loaded (or that we found none). Useful
  for smoke tests.
"""

from __future__ import annotations

import os
from pathlib import Path

from rich.console import Console

_console = Console(stderr=True)


def _find_env_file(start: Path) -> Path | None:
    """Walk from ``start`` upward looking for a ``.env`` file."""
    cur = start.resolve()
    for candidate in [cur, *cur.parents]:
        env = candidate / ".env"
        if env.is_file():
            return env
    return None


def _manual_parse(path: Path) -> int:
    """Minimal ``KEY=VALUE`` parser used when python-dotenv is absent.
    Skips blanks and ``#`` comments; supports quoted values. Returns the
    number of variables that were set into ``os.environ``."""
    set_count = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if "=" not in stripped:
            continue
        key, _, value = stripped.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if not key or key in os.environ:
            continue
        os.environ[key] = value
        set_count += 1
    return set_count


def load_env(verbose: bool = False) -> Path | None:
    """
    Load the nearest ``.env`` file into ``os.environ`` (non-overriding).

    Returns the path that was loaded, or ``None`` if no ``.env`` was
    found. Variables already set in the environment take precedence over
    the file — so a shell export still wins.
    """
    env_file = _find_env_file(Path.cwd())
    if env_file is None:
        if verbose:
            _console.print("[dim].env: no file found[/dim]")
        return None

    try:
        from dotenv import load_dotenv

        load_dotenv(env_file, override=False)
    except ImportError:
        _manual_parse(env_file)

    if verbose:
        _console.print(f"[dim].env loaded from {env_file}[/dim]")
    return env_file


__all__ = ["load_env"]
