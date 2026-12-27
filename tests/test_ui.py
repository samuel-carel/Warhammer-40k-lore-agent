import base64
import json
from io import BytesIO
from pathlib import Path

from PIL import Image
from streamlit.testing.v1 import AppTest

from lore_agent.agent import LoreAgent
from lore_agent.schemas import SkillOutput


def test_sources_and_trace_are_displayed(monkeypatch):
    source = {"label": "Horus is an ally of Abaddon", "url": "http://example.test/horus",
              "detail": json.dumps({"object": "http://example.test/abaddon", "provenance": []})}
    def fake_run(self, request, approved_entity=None):
        return {"outcome": SkillOutput(status="ok", answer="Graph claim [1]", sources=[source]),
                "trace": [{"phase": "test", "status": "ok"}]}

    monkeypatch.setattr(LoreAgent, "run", fake_run)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run(timeout=30)
    app.chat_input[0].set_value("Horus lore").run(timeout=30)
    assert not app.exception
    assert {expander.label for expander in app.expander} >= {"Sources from the knowledge graph", "Show trace"}
    assert any("Graph object identifier" in caption.value for caption in app.caption)


def test_image_approval_round_trip(monkeypatch):
    buffer = BytesIO()
    Image.new("RGB", (1, 1)).save(buffer, format="PNG")
    image = {"title": "Example image", "url": "https://upload.wikimedia.org/example.png",
             "page_url": "https://commons.wikimedia.org/wiki/File:Example.png",
             "license": "Example license", "attribution": "Example author",
             "data_base64": base64.b64encode(buffer.getvalue()).decode("ascii")}
    calls = []

    def fake_run(self, request, approved_entity=None):
        calls.append(approved_entity)
        if approved_entity is None:
            outcome = SkillOutput(status="approval_required", answer="Approve image search?",
                                  approval_subject="Horus")
        else:
            outcome = SkillOutput(status="ok", answer="Image result.", image=image)
        return {"outcome": outcome, "trace": [{"phase": "test", "status": "ok"}]}

    monkeypatch.setattr(LoreAgent, "run", fake_run)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run(timeout=30)
    app.chat_input[0].set_value("Show Horus").run(timeout=30)
    assert calls == [None]
    next(button for button in app.button if button.label == "Approve Wikimedia search and download").click().run(timeout=30)
    assert calls == [None, "Horus"]
    assert not app.exception
    assert any("Image result." in item.value for item in app.markdown)
