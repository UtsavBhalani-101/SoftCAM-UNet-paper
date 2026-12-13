"""Shared run-folder and metric serialization for project launchers."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

import yaml


def apply_yaml_defaults(parser: Any) -> None:
    """Load --config defaults, leaving explicit CLI options higher priority."""
    probe, _ = parser.parse_known_args()
    config_path = Path(probe.config)
    try:
        values = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        parser.error(f"Cannot read config {config_path}: {exc}")
    if not isinstance(values, dict):
        parser.error(f"Config must contain a YAML mapping: {config_path}")
    parser.set_defaults(**values)


def prepare_run(run_dir: Path, config: dict[str, Any]) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "logs").mkdir(exist_ok=True)
    (run_dir / "figures").mkdir(exist_ok=True)
    with (run_dir / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2, sort_keys=True, default=str)
        handle.write("\n")
    return run_dir / "logs" / "train.md"


def write_metrics(run_dir: Path, model: str, return_code: int, output: str) -> dict[str, Any]:
    final_match = re.search(
        r"FINAL:\s*QWK=(?P<qwk>[0-9.eE+-]+),\s*Acc=(?P<accuracy>[0-9.eE+-]+),"
        r"(?:\s*Dice=(?P<dice>[0-9.eE+-]+),)?\s*AUC=(?P<auc>[0-9.eE+-]+)",
        output,
    )
    dice_by_grade_match = re.findall(r"Per-grade classification Dice:\s*\[([^\]]+)\]", output)
    best_match = re.findall(r"Best validation QWK:\s*([0-9.eE+-]+)\s+at epoch\s+(\d+)", output)
    final = {
        "qwk": float(final_match.group("qwk")) if final_match else None,
        "accuracy": float(final_match.group("accuracy")) if final_match else None,
        "classification_dice_macro": (
            float(final_match.group("dice")) if final_match and final_match.group("dice") else None
        ),
        "classification_dice_per_grade": (
            [float(value) for value in dice_by_grade_match[-1].split()]
            if dice_by_grade_match else None
        ),
        "macro_auc": float(final_match.group("auc")) if final_match else None,
    }
    metrics: dict[str, Any] = {
        "schema_version": 1,
        "model": model,
        "status": "completed" if return_code == 0 else "failed",
        "exit_code": return_code,
        "validation": {
            "final_checkpoint": final,
            "best_qwk": float(best_match[-1][0]) if best_match else None,
            "best_qwk_epoch": int(best_match[-1][1]) if best_match else None,
        },
        "paper_reported": {},
        "notes": "Null values mean the launcher did not find that metric in trainer output.",
    }
    with (run_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, sort_keys=True)
        handle.write("\n")

    heatmaps = run_dir / "heatmaps"
    figures = run_dir / "figures"
    if heatmaps.is_dir():
        destination = figures / "heatmaps"
        suffix = 2
        while destination.exists():
            destination = figures / f"heatmaps_{suffix}"
            suffix += 1
        shutil.move(str(heatmaps), str(destination))
    return metrics
