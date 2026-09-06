"""Load config.yaml into plain dicts.

Deliberately minimal: this lab is meant to be read and edited by an AI
researcher, not to grow its own configuration framework. If you need a
second camera/model preset, copy config.yaml to e.g. config.gpu.yaml and
pass it with `python run.py --config config.gpu.yaml`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not config_path.is_file():
        raise FileNotFoundError(
            f"config file not found: {config_path}\n"
            "Copy config.yaml (see the repo root) and point --config at it, "
            "or edit config.yaml in place."
        )
    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{config_path} must contain a YAML mapping at the top level")
    data.setdefault("camera", {})
    data.setdefault("server", {})
    data.setdefault("plugin", {})
    return data
