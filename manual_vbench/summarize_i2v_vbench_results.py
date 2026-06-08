#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize watermarked-vs-clean VBench-I2V results.")
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args()


def latest_result(eval_results_dir: Path) -> Path | None:
    candidates = sorted(eval_results_dir.glob("*_eval_results.json"))
    return candidates[-1] if candidates else None


def extract_metric_means(result_path: Path) -> dict[str, float | None]:
    data = json.loads(result_path.read_text(encoding="utf-8"))
    metrics: dict[str, float | None] = {}
    for key, value in data.items():
        if isinstance(value, list) and value:
            try:
                metrics[key] = float(value[0])
            except Exception:
                metrics[key] = None
        else:
            metrics[key] = None
    return metrics


def load_manifest(bundle_root: Path) -> dict:
    manifest = bundle_root / "meta/manifest.json"
    if not manifest.exists():
        return {}
    return json.loads(manifest.read_text(encoding="utf-8"))


def main() -> None:
    args = parse_args()
    output_root = args.output_root.resolve()
    groups = {
        "watermarked": sorted(output_root.glob("watermarked_i2v*_vbench")),
        "clean": sorted(output_root.glob("clean_i2v*_vbench")),
    }

    summary = {"output_root": str(output_root), "groups": {}, "delta_watermarked_minus_clean": {}}
    group_metrics: dict[str, dict[str, float | None]] = {}

    for group, candidates in groups.items():
        if not candidates:
            summary["groups"][group] = {"error": "bundle not found"}
            continue
        bundle_root = candidates[-1]
        manifest = load_manifest(bundle_root)
        result_path = latest_result(bundle_root / "eval_results")
        if result_path is None:
            summary["groups"][group] = {
                "bundle_root": str(bundle_root),
                "num_samples": manifest.get("num_samples"),
                "eval_results_json": None,
                "metrics": {},
            }
            group_metrics[group] = {}
            continue
        metrics = extract_metric_means(result_path)
        summary["groups"][group] = {
            "bundle_root": str(bundle_root),
            "num_samples": manifest.get("num_samples"),
            "eval_results_json": str(result_path),
            "metrics": metrics,
        }
        group_metrics[group] = metrics

    wm = group_metrics.get("watermarked", {})
    clean = group_metrics.get("clean", {})
    for metric in sorted(set(wm) | set(clean)):
        wm_value = wm.get(metric)
        clean_value = clean.get(metric)
        if wm_value is None or clean_value is None:
            summary["delta_watermarked_minus_clean"][metric] = None
        else:
            summary["delta_watermarked_minus_clean"][metric] = float(wm_value) - float(clean_value)

    summary_json = output_root / "metric_summary.json"
    summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    summary_csv = output_root / "metric_summary.csv"
    rows = [["metric", "watermarked", "clean", "delta_watermarked_minus_clean"]]
    for metric in sorted(set(wm) | set(clean)):
        rows.append(
            [
                metric,
                "" if wm.get(metric) is None else f"{wm[metric]:.10f}",
                "" if clean.get(metric) is None else f"{clean[metric]:.10f}",
                ""
                if summary["delta_watermarked_minus_clean"].get(metric) is None
                else f"{summary['delta_watermarked_minus_clean'][metric]:.10f}",
            ]
        )
    with summary_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerows(rows)

    print(f"wrote {summary_json}")
    print(f"wrote {summary_csv}")


if __name__ == "__main__":
    main()
