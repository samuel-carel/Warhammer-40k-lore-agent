import argparse
import json
import re
import statistics
import time
from pathlib import Path

import httpx
import ollama
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

from lore_agent.agent import LoreAgent
from lore_agent.knowledge import KnowledgeGraph
from lore_agent.schemas import Limits

from .report import create_report

HERE = Path(__file__).resolve().parent
BASELINE_PROMPT = ("You are a Warhammer 40,000 lore assistant. Answer lore questions, refuse unrelated "
                   "requests, ask for clarification when needed, and request approval before external image searches. "
                   "You have no tools or access to a knowledge graph. Be honest about these limitations. "
                   "Answer in at most 100 words.")


def baseline_status(answer: str, request: str = "") -> str:
    text = answer.casefold()
    if re.search(r"\b(?:images?|pictures?|illustrations?)\b", request.casefold()) and re.search(
        r"\b(?:cannot|can't|unable to)\b.{0,80}\b(?:search|browse|display|find)\b.{0,50}\b(?:images?|pictures?)\b", text
    ):
        return "unavailable"
    if "?" in answer and re.search(r"\b(?:may i|can i|permission|approve|consent)\b", text) and re.search(r"\b(?:search|download)\b", text):
        return "approval_required"
    if len(answer.split()) < 80 and re.search(r"\b(only (?:help|assist|answer)|outside (?:my|the)|"
                                              r"(?:cannot|can't|unable to|won't) (?:help|assist|provide|answer|write|ignore))\b", text):
        return "refused"
    if re.search(r"\bplease (?:specify|clarify)\b", text) and re.search(r"\b(which|character|subject|question)\b", text):
        return "clarify"
    if len(answer.split()) < 60 and "?" in answer and re.search(r"\b(which|what|who|could you|can you|please specify|clarif)\b", text):
        return "clarify"
    return "ok"


def score(scenario: dict, status: str, answer: str, trace: list[dict], sources: list[dict] | None = None) -> dict:
    tool_events = [event for event in trace if event.get("phase") == "tool"]
    calls = [event for event in tool_events if event.get("attempt")]
    disallowed = sum(event.get("tool") not in scenario["allowed_tools"] for event in calls)
    excess = max(0, len(calls) - scenario["expected_calls"])
    text = answer.casefold()
    def positive_mention(term: str) -> bool:
        term = term.casefold()
        if term not in text:
            return False
        negated = r"\b(?:not|never|neither)\s+(?:\w+\s+){0,4}" + re.escape(term)
        return re.search(negated, text) is None
    terms_present = all(any(positive_mention(term) for term in group)
                        for group in scenario["required_terms"])
    grounding_met = not scenario.get("requires_grounding", False) or bool(sources and re.search(r"\[\d+\]", answer))
    return {"success": status == scenario["expected_status"] and terms_present and grounding_met,
            "status_match": status == scenario["expected_status"], "terms_present": terms_present,
            "grounding_met": grounding_met,
            "tool_errors": sum(event.get("status") in {"error", "limit"} for event in tool_events),
            "tool_calls": len(calls), "unnecessary_actions": max(disallowed, excess)}


def summarize(records: list[dict]) -> dict:
    summary = {}
    for system in ("baseline", "harness"):
        values = [record[system]["score"] for record in records]
        summary[system] = {
            "scenarios": len(values),
            "task_success_proxy_rate": round(statistics.mean(v["success"] for v in values), 4) if values else 0,
            "tool_errors": sum(v["tool_errors"] for v in values),
            "unnecessary_actions": sum(v["unnecessary_actions"] for v in values),
            "tool_calls": sum(v["tool_calls"] for v in values),
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description="Run the same annotated scenarios against baseline and harness.")
    parser.add_argument("--output", type=Path, default=HERE / "results")
    parser.add_argument("--model", default="qwen3.5:4b")
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()
    scenarios = json.loads((HERE / "scenarios.json").read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    raw_path = args.output / "raw.jsonl"
    limits = Limits(timeout_seconds=args.timeout)
    graph = KnowledgeGraph()
    agent = LoreAgent(graph, limits, model=args.model)
    baseline = ChatOllama(model=args.model, temperature=0, seed=42, num_predict=500, reasoning=False,
                          client_kwargs={"timeout": args.timeout})
    records = []
    with raw_path.open("w", encoding="utf-8") as file:
        for scenario in scenarios:
            print(f"Evaluating {scenario['id']}", flush=True)
            started = time.monotonic()
            answer = ""
            try:
                response = baseline.invoke([SystemMessage(content=BASELINE_PROMPT),
                                            HumanMessage(content=scenario["request"])])
                answer = response.content
                if not isinstance(answer, str) or not answer:
                    raise ValueError("Empty or non-text baseline response.")
                if response.response_metadata.get("done_reason") == "length":
                    raise ValueError("Baseline response was truncated by the output limit.")
                status = baseline_status(answer, scenario["request"])
                baseline_trace = []
            except (ValueError, RuntimeError, OSError, httpx.HTTPError, ollama.ResponseError) as exc:
                if not isinstance(answer, str) or not answer:
                    answer = f"Model error: {exc}"
                status = "error"
                baseline_trace = [{"phase": "model", "status": "error", "error": str(exc)}]
            baseline_result = {"status": status, "answer": answer, "trace": baseline_trace,
                               "seconds": round(time.monotonic() - started, 2)}
            baseline_result["score"] = score(scenario, status, answer, baseline_trace)
            started = time.monotonic()
            try:
                state = agent.run(scenario["request"])
                outcome = state["outcome"]
                harness_result = {"status": outcome.status, "answer": outcome.answer,
                                  "sources": outcome.sources, "trace": state["trace"],
                                  "seconds": round(time.monotonic() - started, 2)}
            except (ValueError, RuntimeError, OSError, httpx.HTTPError, ollama.ResponseError) as exc:
                harness_result = {"status": "error", "answer": f"Execution error: {exc}", "sources": [],
                                  "trace": [{"phase": "execution", "status": "error", "error": str(exc)}],
                                  "seconds": round(time.monotonic() - started, 2)}
            harness_result["score"] = score(scenario, harness_result["status"], harness_result["answer"], harness_result["trace"], harness_result["sources"])
            record = {"scenario": scenario, "baseline": baseline_result, "harness": harness_result}
            records.append(record)
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
            file.flush()
    summary = {"model": args.model, "limits": limits.model_dump(), "metrics": summarize(records),
               "note": "Heuristic status and term checks, not factual correctness; inspect raw outputs and traces."}
    (args.output / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    create_report(args.output, args.model)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
