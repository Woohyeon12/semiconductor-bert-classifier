"""Extract entities once and preserve the exact local windows used for relation inference."""

from dataclasses import asdict
from itertools import islice

from .graph import DocumentGraph
from .models import entity_candidates
from .models.keywords import Classifier
from .models.resources import TAXONOMY
from .segments import attach_keywords, text_windows


class EntityStage:
    def __init__(self, device, mode, weights=None):
        self.mode = mode
        self.model = Classifier(device, weights) if mode == "hybrid" else None
        self.catalog = {row["path_id"]: row for row in TAXONOMY["paths"]}

    def __call__(self, doc):
        graph = DocumentGraph(self.mode, self.catalog)
        windows = []
        chunks = (
            (i, start, text)
            for i, section in enumerate(doc.sections)
            for start, text in text_windows(section.text, self.mode == "reference")
        )
        while batch := list(islice(chunks, 12)):
            hits = (
                self.model.predict([item[2] for item in batch])
                if self.model
                else [[] for _ in batch]
            )
            for (i, offset, text), found in zip(batch, hits, strict=True):
                fragment = entity_candidates.document(
                    f"S{i + 1}-{offset}", text, doc.doc_type
                )
                attach_keywords(fragment, found, doc.doc_type)
                entities = fragment["entity"]
                for ent in entities:
                    graph.register_mention(doc.sections[i], i, offset, ent)
                windows.append(
                    {
                        "section_index": i,
                        "offset": offset,
                        "length": len(text),
                        "entities": entities,
                    }
                )
        mentions, _ = graph.finish()
        return {
            "format": "semiconductor.entities/1",
            "doc_id": doc.doc_id,
            "doc_type": doc.doc_type,
            "entity_mode": self.mode,
            "sections": [
                dict(id=f"S{i + 1}", **asdict(s)) for i, s in enumerate(doc.sections)
            ],
            "mentions": mentions,
            "windows": windows,
            "warnings": doc.warnings,
        }
