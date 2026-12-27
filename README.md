# Warhammer 40k Lore Agent

An English-language, local-first assistant using LangGraph, a supplied RDF knowledge
graph, Streamlit and Ollama (`qwen3.5:4b`). It searches graph relationships rather
than treating embedding-model predictions as facts.

## Setup

Requirements: Python 3.11, Git, and a running [Ollama](https://ollama.com/) installation
with enough memory and disk space for the model. The checked-in `knowledge` files are
the supplied, already-built graph and its extraction metadata; no graph generation is
necessary. The model weights are not included.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-lock.txt
ollama pull qwen3.5:4b
python -m streamlit run app.py
```

On macOS/Linux, activate with `source .venv/bin/activate`; the other commands are the
same. Ollama must be listening on its default local address. Package versions are
locked to the tested Python 3.11 environment; the lock is not a hash-verified or
cross-platform binary lock. Ollama tags can change: the recorded evaluation includes
the installed model digest so a later run can be compared against the same weights.
The first launch loads the RDF graph into memory. All new code and UI text are English.
The supplied source labels and the archived upstream files retain their original
language.

## Workflow

Each turn has an explicit LangGraph state and the following stages:

1. The local model classifies the request against a strict Pydantic schema.
   Out-of-domain requests are refused; missing subjects trigger clarification.
2. The skills registry selects **lore search**, **comparison**, or **illustration**.
   The tool registry validates input and output for graph and image searches.
3. Graph lookup resolves aliases against the supplied mapping and retrieves actual
   incoming and outgoing RDF relationships. Unknown names produce clarification,
   not a fabricated answer. Comparison searches both subjects.
4. A context builder supplies graph facts to Ollama, which selects numbered evidence.
   The application validates the selection and renders the selected triples verbatim,
   rather than allowing the model to invent an answer. Each answer has graph sources
   and a per-turn trace; limits, errors, and retries are visible there.
5. Illustration searches first resolve the subject in the graph and ask for explicit
   approval. Only then is that subject sent to the Wikimedia Commons API and an image
   downloaded (HTTPS, restricted image host and MIME types, 5 MB limit). The result
   includes a link to the image's license and attribution. Search relevance and reuse
   rights should be checked on that page.

The sidebar sets the maximum tool calls, retries, fact count, and model timeout.
Retries count toward the tool-call budget; the model has a bounded output length.
The UI maintains the conversation and includes the preceding request when asking
for clarification. Image approval is tied to the resolved subject, not a blanket
permission. No external service is contacted for ordinary lore questions.

The classifier is an LLM-based guardrail, not a security boundary; it can misclassify
or be influenced by adversarial input. Valid graph citations do not establish factual
truth. The original graph is automatically extracted, can be incomplete,
noisy or contradictory, and contains French names. Source URLs are associations from
the extraction pipeline, **not verified evidence that a specific page supports a
specific triple**. Review the underlying sources before relying on an answer.

## Evaluation

```powershell
python -m pytest -q
python -m evaluation.run
```

The evaluation runs the same 20 annotated scenarios against a simple prompt-only
assistant and the graph harness, using the same local model. It writes
`evaluation/results/raw.jsonl` (complete per-scenario responses and traces),
`metrics.json`, and representative `traces.json`. Image scenarios stop at the
approval step and do not contact Wikimedia. The script accepts `--output`, `--model`,
and `--timeout`.
To recompute the current heuristic metrics from an existing, matching dataset without
calling the model again, run `python -m evaluation.rescore evaluation/results`.

The task-success metric is a **heuristic proxy**, not a human assessment of factual
accuracy: expected status plus annotated subject and, for targeted questions, answer terms
(with a basic negation check), and graph citations where
the scenario explicitly asks for graph evidence. Baseline status is inferred
from response text; harness status is explicit, and the harness additionally requires
valid evidence selection for lore answers. Consequently the systems have different status-detection
and grounding criteria. Tool errors count failed attempts and budget-limit events;
unnecessary actions count calls beyond the annotated budget or to disallowed tools.
The baseline has no tools, so zero tool errors and actions are structural, not proof
of better performance. Consult the raw responses, sources, and traces for the actual
behavior and review factual correctness manually. The benchmark is small, hand-written,
and not a representative held-out test.

## Origin and data

The `legacy` directory preserves the original
[Warhammer-40k-Chatbot](https://github.com/samuel-carel/Warhammer-40k-Chatbot) code
and its license for reference. It is not part of the supported runtime and still
contains the original Databricks-based code. Its configuration file was omitted
because it contained a credential; rotate that credential if it is still active.
The new runtime does not use Databricks or the legacy model checkpoints.

`knowledge/graph.nt` and `knowledge/entity_mapping.json` come from the supplied KG;
`knowledge/quality_relations.jsonl` supplies associated source URLs. The graph was
originally generated from Omnis Bibliotheca material. These are data inputs, not
validated lore or a guarantee of third-party licensing for downstream reuse.
