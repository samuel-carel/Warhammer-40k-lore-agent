"""Recompute heuristic metrics from recorded responses without another model run."""

import argparse
import json
from pathlib import Path

from .report import create_report
from .run import baseline_status, score, summarize


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    directory = args.directory
    dataset = json.loads((Path(__file__).parent / "scenarios.json").read_text(encoding="utf-8"))
    raw_path = directory / "raw.jsonl"
    records = [json.loads(line) for line in raw_path.read_text(encoding="utf-8").splitlines()]
    if [record["scenario"] for record in records] != dataset:
        raise ValueError("Recorded scenarios do not match the current dataset; rerun the evaluation.")
    for record in records:
        scenario = record["scenario"]
        baseline = record["baseline"]
        if baseline["status"] != "error":
            baseline["status"] = baseline_status(baseline["answer"], scenario["request"])
        baseline["score"] = score(scenario, baseline["status"], baseline["answer"], baseline["trace"])
        harness = record["harness"]
        harness["score"] = score(scenario, harness["status"], harness["answer"], harness["trace"], harness["sources"])
    raw_path.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records), encoding="utf-8")
    metrics_path = directory / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics["metrics"] = summarize(records)
    metrics["note"] = "Heuristic status and term checks, not factual correctness; inspect raw outputs and traces."
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    create_report(directory, metrics["model"])
    print(json.dumps(metrics["metrics"], indent=2))


if __name__ == "__main__":
    main()
