import argparse
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path

import ollama


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def create_report(directory: Path, model: str):
    records = [json.loads(line) for line in (directory / "raw.jsonl").read_text(encoding="utf-8").splitlines()]
    selected = {}
    for record in records:
        category = record["scenario"]["category"]
        if category not in selected:
            selected[category] = record
    (directory / "traces.json").write_text(json.dumps(selected, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    metrics_path = directory / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    models = ollama.list().models
    matching = next((item for item in models if item.model == model), None)
    metrics["model_digest"] = matching.digest if matching else None
    root = Path(__file__).resolve().parent.parent
    metrics["environment"] = {
        "python": platform.python_version(),
        "langgraph": importlib.metadata.version("langgraph"),
        "langchain_ollama": importlib.metadata.version("langchain-ollama"),
        "model_options": {"temperature": 0, "seed": 42, "num_predict": 500, "reasoning": False},
        "scenario_sha256": sha256(root / "evaluation" / "scenarios.json"),
        "graph_sha256": sha256(root / "knowledge" / "graph.nt"),
        "mapping_sha256": sha256(root / "knowledge" / "entity_mapping.json"),
        "relations_sha256": sha256(root / "knowledge" / "quality_relations.jsonl"),
    }
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--model", default="qwen3.5:4b")
    args = parser.parse_args()
    create_report(args.directory, args.model)


if __name__ == "__main__":
    main()
