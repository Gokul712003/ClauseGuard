"""Enable ``python -m clauseguard ...`` invocation.

Delegates directly to :func:`clauseguard.cli.main` so the package
behaves identically whether it is invoked as ``python -m clauseguard``
or (once ``pyproject.toml`` registers a console_scripts entry) as the
bare ``clauseguard`` command.
"""

from __future__ import annotations

import sys

from clauseguard.cli import main

if __name__ == "__main__":
    sys.exit(main())
