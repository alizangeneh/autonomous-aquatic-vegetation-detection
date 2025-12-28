from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional


def project_root() -> Path:
    """
    Returns project root directory assuming standard layout:
      <root>/src/utils/io.py
    """
    return Path(__file__).resolve().parents[2]


def default_config_path() -> Path:
    return project_root() / "src" / "config" / "default.yaml"


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def read_text(path: Path, encoding: str = "utf-8") -> str:
    return path.read_text(encoding=encoding)


def write_text(path: Path, content: str, encoding: str = "utf-8") -> None:
    ensure_dir(path.parent)
    path.write_text(content, encoding=encoding)


def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(read_text(path))


def write_json(path: Path, payload: Dict[str, Any], indent: int = 2) -> None:
    write_text(path, json.dumps(payload, indent=indent))


def load_yaml_if_available(path: Path) -> Dict[str, Any]:
    """
    Load YAML config if PyYAML is installed. If not installed or file missing,
    returns an empty dict safely.
    """
    if not path.exists():
        return {}

    try:
        import yaml  # type: ignore
    except Exception:
        return {}

    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        return {}
    return data


def get_cfg(path: Optional[Path] = None) -> Dict[str, Any]:
    """
    Convenience wrapper to load config from a given path.
    If path is None, tries default config path.
    """
    cfg_path = path if path is not None else default_config_path()
    return load_yaml_if_available(cfg_path)


def resolve_path(cfg: Dict[str, Any], dotted_key: str, fallback: str) -> Path:
    """
    Resolve a path from config using a dotted key, e.g. "paths.interim_dir".
    Falls back to `fallback` if key does not exist.
    """
    cur: Any = cfg
    for part in dotted_key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return Path(fallback).expanduser().resolve()
        cur = cur[part]
    if not isinstance(cur, str) or not cur.strip():
        return Path(fallback).expanduser().resolve()
    return Path(cur).expanduser().resolve()


def prepare_output_dirs(cfg: Dict[str, Any]) -> Dict[str, Path]:
    """
    Create and return commonly used output directories.
    """
    output_dir = resolve_path(cfg, "project.output_dir", "reports")
    figures_dir = resolve_path(cfg, "paths.figures_dir", str(output_dir / "figures"))
    checkpoints_dir = resolve_path(cfg, "paths.checkpoints_dir", str(output_dir / "checkpoints"))
    logs_dir = resolve_path(cfg, "paths.logs_dir", str(output_dir / "logs"))

    for p in (output_dir, figures_dir, checkpoints_dir, logs_dir):
        ensure_dir(p)

    return {
        "output_dir": output_dir,
        "figures_dir": figures_dir,
        "checkpoints_dir": checkpoints_dir,
        "logs_dir": logs_dir,
    }
