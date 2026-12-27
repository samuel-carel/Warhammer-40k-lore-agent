from dataclasses import dataclass

from .schemas import SkillInput, SkillOutput


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    tools: tuple[str, ...]
    input_schema: type = SkillInput
    output_schema: type = SkillOutput


SKILLS = {
    "lore": Skill("lore", "Find grounded facts about a single entity.", ("graph_search",)),
    "compare": Skill("compare", "Compare two entities using retrieved facts.", ("graph_search",)),
    "illustrate": Skill("illustrate", "Ground an entity, then find an attributed illustration after approval.",
                        ("graph_search", "image_search")),
}
