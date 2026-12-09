"""Read saved entity spans and classify pairs without running an entity model."""

from itertools import islice
from types import SimpleNamespace

from .graph import DocumentGraph
from .models.relation_evidence import restrict
from .models.relations import RelationExtractor
from .models.resources import TAXONOMY
from .models.schema import AXES
from .segments import text_windows


class RelationStage:
    def __init__(self, device, weights=None):
        self.model = RelationExtractor(device, weights)
        self.catalog = {row["path_id"]: row for row in TAXONOMY["paths"]}

    def __call__(self, obj):
        if obj.get("format") != "semiconductor.entities/1" or obj.get(
            "entity_mode"
        ) not in {"hybrid", "reference"}:
            raise ValueError(
                "Expected a document from the entity pipeline in semiconductor.entities/1 format."
            )
        sections = [SimpleNamespace(**s) for s in obj["sections"]]
        if any(s.id != f"S{i + 1}" for i, s in enumerate(sections)):
            raise ValueError("Section IDs are missing or out of order.")
        doc = SimpleNamespace(doc_type=obj["doc_type"], sections=sections)
        graph = DocumentGraph(obj["entity_mode"], self.catalog)
        expected = (
            (i, offset, text)
            for i, s in enumerate(sections)
            for offset, text in text_windows(s.text, obj["entity_mode"] == "reference")
        )
        chunks = zip(expected, obj["windows"], strict=True)
        while batch := list(islice(chunks, 12)):
            fragments = []
            for (i, offset, text), w in batch:
                if (w["section_index"], w["offset"], w["length"]) != (
                    i,
                    offset,
                    len(text),
                ):
                    raise ValueError("Window boundary differs from its source section.")
                entities = w["entities"]
                ids = {e["entity_id"] for e in entities}
                if len(ids) != len(entities):
                    raise ValueError("Duplicate window entity ID.")
                frag_id = f"S{i + 1}-{offset}"
                for e in entities:
                    a, b = e["start_char"], e["end_char"]
                    if not (
                        e["doc_id"] == frag_id
                        and e["ev_id"] == "E1"
                        and e["axis_id"] in AXES
                        and 0 <= a < b <= len(text)
                        and e["surface"] == text[a:b]
                    ):
                        raise ValueError(
                            "Entity span or type is inconsistent with the source."
                        )
                    if (
                        e.get("path_id") is not None
                        and e["path_id"] not in self.catalog
                    ):
                        raise ValueError(
                            "Entity taxonomy differs from this relation package."
                        )
                fragments.append(
                    {
                        "document": [{"doc_id": frag_id, "source_type": doc.doc_type}],
                        "evidence": [{"ev_id": "E1", "quote": text}],
                        "entity": entities,
                        "keyword_classification": entities,
                    }
                )
            self.model.annotate(fragments)
            for ((i, offset, text), _), fragment in zip(batch, fragments, strict=True):
                graph.add(doc, i, offset, text, restrict(fragment))
        mentions, relations = graph.finish()
        if mentions != obj["mentions"]:
            raise ValueError(
                "Document mentions disagree with the saved window entities."
            )
        return {
            key: obj[key] for key in ("doc_id", "doc_type", "entity_mode", "sections")
        } | {"mentions": mentions, "relations": relations, "warnings": obj["warnings"]}
