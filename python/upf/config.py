"""Configuration loading and path helpers."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]


def load_config(path: str | os.PathLike | None = None) -> dict:
    """Read config/config.yaml (or `path`) and resolve relative paths against the repository root."""
    path = Path(path) if path else REPO / "config" / "config.yaml"
    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    base = Path(cfg.get("root", REPO))
    for key, rel in cfg["paths"].items():
        p = Path(rel)
        cfg["paths"][key] = p if p.is_absolute() else base / p
    for key in ("processed", "results", "figures"):
        Path(cfg["paths"][key]).mkdir(parents=True, exist_ok=True)
    return cfg


def rng(cfg: dict, offset: int = 0) -> np.random.Generator:
    """Reproducible generator; `offset` gives an independent stream for each analysis."""
    return np.random.default_rng(cfg["seed"] + offset)


def out(cfg: dict, name: str) -> Path:
    return Path(cfg["paths"]["results"]) / name


def processed(cfg: dict, name: str) -> Path:
    return Path(cfg["paths"]["processed"]) / name


def fig_path(cfg: dict, name: str) -> Path:
    return Path(cfg["paths"]["figures"]) / name


def config_arg(argv: list[str]) -> str | None:
    """First command-line argument, if any, is the config file."""
    return argv[1] if len(argv) > 1 else None
