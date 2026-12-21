"""Load experiment configs from TOML.

A config lives in `<root>/configs/<name>.toml`. Paths inside it are relative to `<root>`.
A file `<name>.local.toml` in the same folder overrides single values. It is gitignored, so
private column names and file locations stay out of the repo.
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


class Config:
    """Read-only view of one config file plus the project root."""

    def __init__(self, values: dict[str, Any], root: Path, path: Path):
        self.values = values
        self.root = root
        self.path = path

    def __getitem__(self, key: str) -> Any:
        return self.values[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.values.get(key, default)

    def file(self, *keys: str) -> Path:
        """Absolute path for the value found under `keys`."""
        value: Any = self.values
        for key in keys:
            value = value[key]
        return self.root / value


def load_config(path: str | Path) -> Config:
    path = Path(path).resolve()
    values = tomllib.loads(path.read_text())
    local = path.with_suffix(".local.toml")
    if local.exists():
        values = _merge(values, tomllib.loads(local.read_text()))
    root = path.parent.parent if path.parent.name == "configs" else path.parent
    return Config(values, root, path)
