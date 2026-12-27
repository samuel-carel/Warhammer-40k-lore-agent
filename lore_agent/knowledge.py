import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

from rdflib import Graph, URIRef

from .schemas import Fact, GraphSearchInput, GraphSearchOutput

ROOT = Path(__file__).resolve().parent.parent
ONTOLOGY = "http://warhammer40k.org/ontology#"
DATA = "http://warhammer40k.org/data#"
PREDICATES = {
    "EST_MEMBRE_DE": "memberOf", "DIRIGE": "leads",
    "EST_ENNEMI_DE": "enemyOf", "EST_ALLIE_DE": "allyOf",
    "A_PARTICIPE_A": "participatedIn", "S_EST_DEROULE_A": "tookPlaceAt",
    "EST_SITUE_A": "locatedIn", "MANIE": "wields", "A_CREE": "createdBy",
    "VENERE": "worships", "CONTROLE": "controls",
    "EST_SOUS_GROUPE_DE": "subgroupOf", "EST_ORIGINAIRE_DE": "originatesFrom",
    "A_VAINCU": "defeated", "A_TRAHI": "betrayed",
}


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.casefold())
    return re.sub(r"[^a-z0-9]+", " ", "".join(c for c in text if not unicodedata.combining(c))).strip()


class KnowledgeGraph:
    def __init__(self, directory: Path = ROOT / "knowledge"):
        self.graph = Graph()
        self.graph.parse(directory / "graph.nt", format="nt")
        with (directory / "entity_mapping.json").open(encoding="utf-8") as file:
            mapping = json.load(file)
        self.mapping = {normalize(name): identifier for name, identifier in mapping.items()}
        self.labels = {}
        for subject, _, label in self.graph.triples((None, URIRef(ONTOLOGY + "name"), None)):
            self.labels[str(subject)] = str(label)
        self.provenance = defaultdict(list)
        with (directory / "quality_relations.jsonl").open(encoding="utf-8") as file:
            for line in file:
                record = json.loads(line)
                source = self.mapping.get(normalize(record["source"]))
                target = self.mapping.get(normalize(record["target"]))
                predicate = PREDICATES.get(record["relation"])
                if source and target and predicate:
                    key = (DATA + source, predicate, DATA + target)
                    for url in record.get("source_urls", []):
                        if url.startswith("https://omnis-bibliotheca.com/") and url not in self.provenance[key]:
                            self.provenance[key].append(url)

    def search(self, request: GraphSearchInput) -> GraphSearchOutput:
        query = normalize(request.entity)
        identifier = self.mapping.get(query)
        if not identifier:
            candidates = sorted({self.labels.get(DATA + value, name) for name, value in self.mapping.items()
                                 if len(query) >= 3 and (query in name or name in query)})
            return GraphSearchOutput(query=request.entity, matched=None, candidates=candidates[:8])
        subject = URIRef(DATA + identifier)
        found = []
        for s, p, o in list(self.graph.triples((subject, None, None))) + list(self.graph.triples((None, None, subject))):
            predicate = str(p).removeprefix(ONTOLOGY)
            if not str(p).startswith(ONTOLOGY) or predicate not in PREDICATES.values() or not isinstance(o, URIRef):
                continue
            found.append(Fact(
                subject=self.labels.get(str(s), str(s).split("#")[-1]),
                predicate=predicate,
                object=self.labels.get(str(o), str(o).split("#")[-1]),
                graph_subject=str(s),
                graph_object=str(o),
                provenance=self.provenance.get((str(s), predicate, str(o)), [])[:3],
            ))
        found.sort(key=lambda f: (f.graph_subject != str(subject), f.predicate, f.object.casefold(), f.subject.casefold()))
        groups = defaultdict(list)
        for fact in found:
            groups[(fact.graph_subject != str(subject), fact.predicate)].append(fact)
        ordered = []
        while groups:
            for key in list(groups):
                ordered.append(groups[key].pop(0))
                if not groups[key]:
                    del groups[key]
        return GraphSearchOutput(query=request.entity, matched=self.labels.get(str(subject), request.entity),
                                 entity_uri=str(subject), facts=ordered[:request.limit])
