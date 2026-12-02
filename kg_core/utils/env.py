"""
utils/env.py — .env file loading for KG-CORE.

Searches for a `.env` file (current working directory first, then the
repository root) and exports its `KEY=VALUE` pairs into `os.environ`
without overriding variables that are already set.

No third-party dependency is required: a minimal parser is built in, and
`python-dotenv` is used instead when it happens to be installed.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List

_ENV_FILENAMES = (".env",)


def _candidate_paths() -> List[Path]:
    """Directories searched for a .env file, in priority order."""
    candidates = [Path.cwd() / ".env"]
    # repository root (two levels above this package: kg_core/utils/env.py)
    repo_root = Path(__file__).resolve().parent.parent.parent
    candidates.append(repo_root / ".env")
    # deduplicate, keep order
    seen, out = set(), []
    for p in candidates:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            out.append(rp)
    return out


def _parse_env_file(path: Path) -> Dict[str, str]:
    """Parse KEY=VALUE lines.  Handles 'export ' prefixes, inline comments,
    and single/double-quoted values.  No interpolation."""
    values: Dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        # drop inline comments outside quotes
        for q in ("'", '"'):
            if q not in value:
                cut = value.find(" #")
                if cut != -1:
                    value = value[:cut].rstrip()
        if key:
            values[key] = value
    return values


def load_env(override: bool = False) -> Dict[str, str]:
    """
    Load every .env file found and export its keys into os.environ.

    Parameters
    ----------
    override : bool
        When True, values from .env replace variables already present in
        os.environ.  Default False: real environment variables win.

    Returns
    -------
    dict
        The key/value pairs that were loaded (for logging/tests).
    """
    loaded: Dict[str, str] = {}
    try:  # use python-dotenv when available (identical semantics)
        from dotenv import load_dotenv as _dotenv_load

        for path in _candidate_paths():
            if path.is_file():
                _dotenv_load(dotenv_path=path, override=override)
                loaded.update(_parse_env_file(path))
        return loaded
    except ImportError:
        pass

    for path in _candidate_paths():
        if not path.is_file():
            continue
        for key, value in _parse_env_file(path).items():
            if override or key not in os.environ:
                os.environ[key] = value
                loaded[key] = value
    return loaded


def get_env(key: str, default: str = None) -> str:
    """os.environ.get after .env files have been loaded."""
    return os.environ.get(key, default)
