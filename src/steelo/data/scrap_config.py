"""Scrap supplier pricing config.

Provides the multiplier applied to the BOF hot_metal unit cost (from
Environment.avg_boms) to derive scrap suppliers' production cost each
simulated year, consumed by finalise_iteration() in service_layer/handlers.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class ScrapConfig:
    """Scrap supplier pricing parameters."""

    hot_metal_peg_ratio: float = 0.90


def load_scrap_config(path: Path) -> ScrapConfig:
    """Load scrap pricing config from a YAML file.

    If `path` does not exist, returns `ScrapConfig()` with its default
    `hot_metal_peg_ratio` — mirrors the logging_config.yaml precedent in
    bootstrap.py (optional repo-root file customises behaviour when present,
    built-in default applies otherwise).

    If `path` exists but is not a YAML mapping, or `hot_metal_peg_ratio` is
    present but not a positive number, raises ValueError — a present-but-broken
    file is never silently coerced to the default.
    """
    path = Path(path)
    if not path.exists():
        return ScrapConfig()

    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"Scrap config file {path} must contain a YAML mapping, got {type(data).__name__}")

    ratio = data.get("hot_metal_peg_ratio", ScrapConfig.hot_metal_peg_ratio)
    _validate_ratio(ratio, path)
    return ScrapConfig(hot_metal_peg_ratio=float(ratio))


def _validate_ratio(value: object, path: Path) -> None:
    # bool is a subclass of int, so isinstance(True, (int, float)) is True - exclude it explicitly.
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise ValueError(f"'hot_metal_peg_ratio' in {path} must be a positive number, got {value!r}")
