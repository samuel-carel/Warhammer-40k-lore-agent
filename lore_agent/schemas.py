from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Classification(StrictModel):
    intent: Literal["lore", "compare", "illustrate", "out_of_scope", "clarify"]
    entities: list[str] = Field(default_factory=list, max_length=4)
    clarification: str = ""


class EvidenceSelection(StrictModel):
    indices: list[int] = Field(min_length=1, max_length=8)


class SkillInput(StrictModel):
    request: str = Field(min_length=1, max_length=4000)
    entities: list[str] = Field(default_factory=list, max_length=4)


class SkillOutput(StrictModel):
    status: Literal["ok", "clarify", "approval_required", "error", "refused"]
    answer: str
    sources: list[dict[str, str]] = Field(default_factory=list)
    image: dict[str, str] | None = None
    approval_subject: str | None = None


class GraphSearchInput(StrictModel):
    entity: str = Field(min_length=1, max_length=150)
    limit: int = Field(default=8, ge=1, le=20)


class Fact(StrictModel):
    subject: str
    predicate: str
    object: str
    graph_subject: str
    graph_object: str
    provenance: list[str] = Field(default_factory=list)


class GraphSearchOutput(StrictModel):
    query: str
    matched: str | None
    entity_uri: str = ""
    candidates: list[str] = Field(default_factory=list)
    facts: list[Fact] = Field(default_factory=list)


class ImageSearchInput(StrictModel):
    entity: str = Field(min_length=1, max_length=150)


class ImageSearchOutput(StrictModel):
    title: str
    url: str
    page_url: str
    license: str
    attribution: str
    data_base64: str


class Limits(StrictModel):
    max_tool_calls: int = Field(default=4, ge=0, le=12)
    max_retries: int = Field(default=1, ge=0, le=2)
    max_facts: int = Field(default=12, ge=1, le=20)
    timeout_seconds: int = Field(default=120, ge=5, le=600)
