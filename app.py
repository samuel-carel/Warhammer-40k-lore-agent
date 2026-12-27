import base64
import json

import streamlit as st

from lore_agent.agent import LoreAgent
from lore_agent.knowledge import KnowledgeGraph
from lore_agent.schemas import Limits

st.set_page_config(page_title="Warhammer 40k Lore Agent", page_icon="📚")
st.title("Warhammer 40k Lore Agent")
st.caption("Graph-grounded answers from a locally hosted model. Extracted graph claims can be wrong.")


@st.cache_resource
def load_graph():
    return KnowledgeGraph()


with st.sidebar:
    st.header("Execution limits")
    tool_calls = st.number_input("Maximum tool calls", min_value=0, max_value=12, value=4)
    retries = st.number_input("Retries per operation", min_value=0, max_value=2, value=1)
    facts = st.number_input("Graph facts per subject", min_value=1, max_value=20, value=12)
    timeout = st.number_input("Model timeout (seconds)", min_value=5, max_value=600, value=120)
    st.caption("Model: Ollama qwen3.5:4b. Image searches contact Wikimedia only after approval.")
    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.session_state.pending_clarification = None
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_clarification" not in st.session_state:
    st.session_state.pending_clarification = None


def execute(request: str, approved_entity: str | None = None):
    limits = Limits(max_tool_calls=tool_calls, max_retries=retries, max_facts=facts,
                    timeout_seconds=timeout)
    try:
        agent = LoreAgent(load_graph(), limits)
        with st.spinner("Running the local agent..."):
            state = agent.run(request, approved_entity=approved_entity)
        outcome = state["outcome"].model_dump()
        st.session_state.messages.append({"role": "assistant", "outcome": outcome,
                                          "trace": state["trace"], "request": request})
        st.session_state.pending_clarification = request if outcome["status"] == "clarify" else None
    except (OSError, ValueError, RuntimeError) as exc:
        st.session_state.messages.append({"role": "assistant", "request": request,
            "outcome": {"status": "error", "answer": f"Unable to run the agent: {exc}", "sources": [], "image": None},
            "trace": [{"phase": "startup", "status": "error", "error": str(exc)}]})


for index, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.markdown(message["content"])
            continue
        outcome = message["outcome"]
        st.markdown(outcome["answer"])
        if outcome["image"]:
            image = outcome["image"]
            st.image(base64.b64decode(image["data_base64"]), caption=image["title"])
            st.write(f"License: {image['license']}; attribution: {image['attribution']}")
            st.link_button("Image description and license", image["page_url"])
        if outcome["sources"]:
            with st.expander("Sources from the knowledge graph"):
                for number, source in enumerate(outcome["sources"], 1):
                    st.write(f"[{number}] {source['label']}")
                    if source["url"]:
                        st.caption(f"Graph subject identifier: {source['url']}")
                    if source["detail"].startswith("{"):
                        detail = json.loads(source["detail"])
                        st.caption(f"Graph object identifier: {detail['object']}")
                        for url in detail.get("provenance", []):
                            st.markdown(f"- Extraction provenance: {url}")
                st.caption("Provenance records are automatically collected page associations, not verified support for each claim.")
        with st.expander("Show trace"):
            st.json(message["trace"])
        if outcome["status"] == "approval_required":
            if st.button("Approve Wikimedia search and download", key=f"approve-{index}"):
                execute(message["request"], approved_entity=outcome["approval_subject"])
                st.rerun()

if prompt := st.chat_input("Ask about Warhammer 40,000 lore"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    previous = st.session_state.pending_clarification
    request = f"Original request: {previous}\nUser clarification: {prompt}" if previous else prompt
    execute(request)
    st.rerun()
