import re
from .models.keyword_model import AXES, PATHS


def text_windows(text, reference):
    """Keep original offsets across overlapping windows; reference mode uses whole fields."""
    if reference or len(text) <= 2300:
        yield 0, text
        return
    start = 0
    while start < len(text):
        end = min(len(text), start + 2300)
        if end < len(text):
            breaks = list(re.finditer(r"\n+|[.!?。](?=\s)", text[end - 480 : end]))
            if breaks:
                end = end - 480 + breaks[-1].end()
        yield start, text[start:end]
        if end == len(text):
            return
        start = end - 420


def attach_keywords(fragment, hits, source_type):
    """Merge mentions on their source span and label before constructing relation pairs."""
    entities = fragment["entity"]
    text = fragment["evidence"][0]["quote"]
    by_span = {(e["start_char"], e["end_char"], e["axis_id"]): e for e in entities}
    for hit in hits:
        start, end = hit["start"], hit["end"]
        axis = AXES[int(hit["axis"])]
        path = PATHS[int(hit["idx"])] if hit["idx"] is not None else {}
        key = (start, end, axis)
        entity = by_span.get(key)
        if entity is None:
            entity = {
                "doc_id": fragment["document"][0]["doc_id"],
                "entity_id": f"K{len(entities) + 1}",
                "ev_id": "E1",
                "axis_id": axis,
                "start_char": start,
                "end_char": end,
                "surface": text[start:end],
                "name": path.get("name", text[start:end]),
                "path_id": path.get("path_id"),
                "origin": hit["source"],
                "source": source_type,
            }
            if hit["parent"]:
                entity["parent_id"] = "nested"
            entities.append(entity)
            by_span[key] = entity
        if path:
            entity.update(
                name=path["name"],
                path_id=path["path_id"],
                concept_id=path["concept_id"],
            )
        entity.update(
            keyword_method=hit["source"],
            span_score=hit["span_score"],
            path_score=hit["path_score"],
        )
    fragment["keyword_classification"] = entities
    fragment["document"][0]["source_type"] = source_type
