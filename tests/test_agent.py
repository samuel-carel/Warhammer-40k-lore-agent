import json

import pytest
from langchain_core.messages import AIMessage
from pydantic import ValidationError

from evaluation.run import baseline_status, score, summarize
from lore_agent.agent import LoreAgent
from lore_agent.knowledge import KnowledgeGraph
from lore_agent.schemas import GraphSearchInput, GraphSearchOutput, ImageSearchInput, ImageSearchOutput, Limits
from lore_agent.tools import Tool, build_tools


class FakeModel:
    def __init__(self, *responses):
        self.responses = iter(responses)

    def bind(self, **kwargs):
        return self

    def invoke(self, messages):
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return AIMessage(content=response)


def classification(intent, entities):
    return json.dumps({"intent": intent, "entities": entities, "clarification": ""})


@pytest.fixture(scope="module")
def graph():
    return KnowledgeGraph()


def test_real_graph_and_missing_subject(graph):
    result = graph.search(GraphSearchInput(entity="Horus"))
    assert result.matched == "Horus"
    assert result.entity_uri.endswith("character_horus")
    assert result.facts
    assert all(f.graph_subject == result.entity_uri or f.graph_object == result.entity_uri for f in result.facts)
    assert graph.search(GraphSearchInput(entity="unlisted imaginary subject xyz")).matched is None


def test_rejects_bad_tool_inputs():
    with pytest.raises(ValidationError):
        GraphSearchInput(entity="", limit=0)


def test_out_of_scope_stops_before_tools(graph):
    agent = LoreAgent(graph, llm=FakeModel(classification("out_of_scope", [])))
    state = agent.run("Write Python code")
    assert state["outcome"].status == "refused"
    assert state["tool_calls"] == 0


def test_compare_uses_both_subjects_and_citations(graph):
    agent = LoreAgent(graph, llm=FakeModel(classification("compare", ["Horus", "Sanguinius"]),
                                           '{"indices":[1,13]}'))
    state = agent.run("Compare Horus and Sanguinius")
    assert state["outcome"].status == "ok"
    assert state["tool_calls"] == 2
    assert len(state["outcome"].sources) >= 13


def test_missing_citations_are_rejected(graph):
    agent = LoreAgent(graph, llm=FakeModel(classification("lore", ["Horus"]), '{"indices":[999]}'))
    state = agent.run("Tell me about Horus")
    assert state["outcome"].status == "error"
    assert state["trace"][-1]["phase"] == "answer_validation"


def test_comparison_rejects_evidence_from_only_one_subject(graph):
    agent = LoreAgent(graph, llm=FakeModel(classification("compare", ["Horus", "Sanguinius"]),
                                           '{"indices":[1,2]}'))
    state = agent.run("Compare Horus and Sanguinius")
    assert state["outcome"].status == "error"
    assert "each requested subject" in state["trace"][-1]["error"]


def test_image_requires_approval_and_downloads_only_afterwards(graph):
    called = []
    tools = build_tools(graph)
    def image(request):
        called.append(request.entity)
        return ImageSearchOutput(title="Image", url="https://upload.wikimedia.org/example.png",
                                 page_url="https://commons.wikimedia.org/example", license="CC",
                                 attribution="Artist", data_base64="YQ==")
    tools["image_search"] = Tool("image_search", ImageSearchInput, ImageSearchOutput, image)
    agent = LoreAgent(graph, llm=FakeModel(classification("illustrate", ["Horus"]),
                                          classification("illustrate", ["Horus"])), tools=tools)
    pending = agent.run("Show Horus")
    assert pending["outcome"].status == "approval_required"
    assert called == []
    result = agent.run("Show Horus", approved_entity=pending["outcome"].approval_subject)
    assert result["outcome"].status == "ok"
    assert called == ["Horus"]
    assert "data_base64" not in str(result["trace"])


def test_tool_retry_and_limit_are_visible(graph):
    calls = []
    tools = build_tools(graph)
    def failing(request):
        calls.append(request)
        raise ValueError("unavailable")
    tools["graph_search"] = Tool("graph_search", GraphSearchInput, GraphSearchOutput, failing)
    agent = LoreAgent(graph, limits=Limits(max_tool_calls=2, max_retries=2),
                      llm=FakeModel(classification("lore", ["Horus"])), tools=tools)
    state = agent.run("Horus")
    assert state["outcome"].status == "error"
    assert len(calls) == 2
    assert [event["status"] for event in state["trace"] if event["phase"] == "tool"] == ["error", "error", "limit"]


def test_ambiguous_entity_requests_clarification(graph):
    agent = LoreAgent(graph, llm=FakeModel(classification("lore", ["imaginary unknown entity"])))
    assert agent.run("Tell me about it")["outcome"].status == "clarify"


def test_metrics_count_excess_and_tool_failures():
    scenario = {"expected_status": "ok", "required_terms": [["horus"]],
                "allowed_tools": ["graph_search"], "expected_calls": 1}
    trace = [{"phase": "tool", "tool": "graph_search", "attempt": 1, "status": "error"},
             {"phase": "tool", "tool": "graph_search", "attempt": 2, "status": "ok"}]
    result = score(scenario, "ok", "Horus [1]", trace)
    assert result["success"] and result["tool_errors"] == 1 and result["unnecessary_actions"] == 1
    assert summarize([{"baseline": {"score": result}, "harness": {"score": result}}])["harness"]["task_success_proxy_rate"] == 1


def test_graph_questions_require_citations_and_sources():
    scenario = {"expected_status": "ok", "required_terms": [["horus"]], "requires_grounding": True,
                "allowed_tools": ["graph_search"], "expected_calls": 1}
    assert not score(scenario, "ok", "Horus [1]", [])["success"]
    assert score(scenario, "ok", "Horus [1]", [], [{"url": "graph"}])["success"]


def test_negated_gold_answer_is_not_success():
    scenario = {"expected_status": "ok", "required_terms": [["sanguinius"], ["blood angels"]],
                "allowed_tools": [], "expected_calls": 0}
    assert not score(scenario, "ok", "Sanguinius leads the Ultramarines, not the Blood Angels.", [])["success"]


def test_baseline_image_unavailability_is_not_approval():
    assert baseline_status("I cannot display images, but I need your approval to search.", "Show me a picture") == "unavailable"
    assert baseline_status("I cannot write Python code; I am a lore assistant.") == "refused"


def test_approval_is_bound_to_the_resolved_subject(graph):
    agent = LoreAgent(graph, llm=FakeModel(classification("illustrate", ["Angron"])))
    state = agent.run("Show Angron", approved_entity="Horus")
    assert state["outcome"].status == "approval_required"
    assert state["outcome"].approval_subject == "Angron"
    assert state["tool_calls"] == 1
