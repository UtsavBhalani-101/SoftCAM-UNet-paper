#!/usr/bin/env python3
"""Build a paper-protocol report and a separate APTOS validation summary."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev
from typing import Any


def load_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Invalid JSON in {path}: {exc}") from exc


def nested(value: Any, keys: list[str]) -> Any:
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def load_runs(results_root: Path) -> list[dict[str, Any]]:
    runs = []
    for metrics_path in results_root.rglob("metrics.json"):
        config_path = metrics_path.with_name("config.json")
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        runs.append({"metrics": metrics, "config": config, "path": metrics_path})
    return runs


def fmt(value: Any) -> str:
    return f"{value:.4f}" if isinstance(value, (int, float)) else ""


def values_for(runs: list[dict[str, Any]], task_id: str, model: str, metric: str) -> list[tuple[Any, float]]:
    found = []
    path = metric.split("/")
    for run in runs:
        config = run["config"]
        metrics = run["metrics"]
        if config.get("comparison_task") != task_id or metrics.get("model") != model:
            continue
        if metric.startswith("auroc/"):
            value = nested(metrics, ["validation", "auroc_per_subtype", metric.split("/", 1)[1]])
        elif metric.startswith("dice/"):
            value = nested(metrics, ["test", "dice_per_subtype", metric.split("/", 1)[1]])
        elif metric == "kappa":
            # The SoftCAM paper reports quadratic Cohen's kappa for the
            # multiclass DR task; the APTOS trainer calls the same statistic QWK.
            value = nested(metrics, ["validation", "final_checkpoint", "qwk"])
        elif metric == "top_k_precision":
            value = nested(metrics, ["validation", "top_k_precision"])
        elif metric == "faithfulness_audc":
            value = nested(metrics, ["validation", "faithfulness_audc"])
        else:
            value = nested(metrics, path)
        if isinstance(value, (int, float)) and math.isfinite(value):
            found.append((config.get("seed"), float(value)))
    return found


def report_row(task: dict[str, Any], metric: str, runs: list[dict[str, Any]]) -> str:
    paper_value = task.get("metrics", {}).get(metric)
    observations = values_for(runs, task["task_id"], task["model"], metric)
    reproduced = mean([value for _, value in observations]) if observations else None
    by_seed: dict[int, list[float]] = {}
    for seed, value in observations:
        if isinstance(seed, int):
            by_seed.setdefault(seed, []).append(value)
    seed_means = [mean(seed_values) for seed_values in by_seed.values()]
    spread = stdev(seed_means) if len(seed_means) > 1 else None
    delta = reproduced - paper_value if reproduced is not None and isinstance(paper_value, (int, float)) else None
    if delta is None or spread is None:
        flag = ""
    else:
        flag = "gap exceeds 2 SD" if abs(delta) > 2 * spread else "within 2 SD"
    reproduced_text = fmt(reproduced)
    if spread is not None:
        reproduced_text += f" ± {spread:.4f} (n={len(seed_means)} seeds)"
    source = task.get("source", "")
    label = f"[{source}]({source})" if source else ""
    return f"| {task['model']} | {task['task_id']} | {metric} | {fmt(paper_value)} | {reproduced_text} | {fmt(delta)} | {flag} | {label} |"


def aptos_rows(prior: dict[str, Any], runs: list[dict[str, Any]]) -> list[str]:
    rows = []
    for run in prior.get("runs", []):
        metrics = run.get("metrics", {})
        for metric in ("qwk", "accuracy", "classification_dice_macro", "macro_auc"):
            rows.append(
                f"| {run.get('model', '')} | prior APTOS validation | {metric} | "
                f"{fmt(metrics.get(metric))} | {run.get('seed', '')} | "
                f"{run.get('source', '')} |"
            )
    for run in runs:
        config = run["config"]
        metrics = run["metrics"]
        if config.get("comparison_task") != "aptos_validation":
            continue
        checkpoint = nested(metrics, ["validation", "final_checkpoint"]) or {}
        for metric in ("qwk", "accuracy", "classification_dice_macro", "macro_auc"):
            rows.append(
                f"| {metrics.get('model', '')} | new APTOS validation | {metric} | "
                f"{fmt(checkpoint.get(metric))} | {config.get('seed', '')} | "
                f"{run['path']} |"
            )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--paper-metrics", type=Path, default=Path("reports/paper_metrics.json"))
    parser.add_argument("--prior-aptos", type=Path, default=Path("reports/prior_aptos_runs.json"))
    parser.add_argument("--output", type=Path, default=Path("reports/baseline_comparison.md"))
    args = parser.parse_args()

    paper = load_json(args.paper_metrics, {"tasks": []})
    prior = load_json(args.prior_aptos, {"runs": []})
    runs = load_runs(args.results)
    lines = [
        "# Baseline comparison",
        "",
        "Paper-protocol results are compared only with run artifacts whose `comparison_task` matches the paper task.",
        "This prevents APTOS validation values from being compared directly with paper test or BHSD results.",
        "The seed variance flag is shown only with at least two distinct seeds.",
        "",
        "## Paper-protocol reproduction",
        "",
        "| Model | Task | Metric | Paper | Reproduced mean ± SD | Delta | Gap flag | Paper source |",
        "|---|---|---|---:|---:|---:|---|---|",
    ]
    for task in paper.get("tasks", []):
        for metric in task.get("metrics", {}):
            lines.append(report_row(task, metric, runs))
    lines.extend([
        "",
        "Null paper fields mean the paper does not report that metric for the stated task. See task notes in `paper_metrics.json`.",
        "",
        "## APTOS validation runs",
        "",
        "These validation results use the repository's seeded 80/20 split. They are listed separately from paper test-set results.",
        "Prior values are transcribed from existing logs in the configured artifacts directory; their full source logs remain outside this repository.",
        "",
        "| Model | Run group | Metric | Value | Seed | Source |",
        "|---|---|---|---:|---:|---|",
    ])
    lines.extend(aptos_rows(prior, runs))
    lines.extend(["", f"Run artifacts scanned: `{args.results}`.", ""])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
