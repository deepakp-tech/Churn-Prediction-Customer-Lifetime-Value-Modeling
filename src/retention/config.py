"""Load config.yaml and resolve its paths."""
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG = Path("config.yaml")


def load_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Read the YAML config and turn every entry under `paths` into an absolute Path.

    Paths are resolved relative to the config file, so the pipeline works from any
    working directory and on both Windows and Linux.
    """
    path = Path(path).resolve()
    with path.open(encoding="utf-8") as f:
        config = yaml.safe_load(f)
    base = path.parent
    config["paths"] = {key: base / value for key, value in config["paths"].items()}
    return config
