"""Resolve source evidence to document-level mentions and deduplicate directed relations."""

import re
import unicodedata

from .evidence import english_positions, evidence_context, generic_title_material


def normalized_surface(text):
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


def node(mention):
    return [
        mention["type"],
        mention["concept_id"] or normalized_surface(mention["surface"]),
    ]


def mention_rank(mention):
    return (
        mention["relation_candidate"],
        bool(mention["path_id"]),
        mention["span_score"] or 0,
    )


def evidence_rank(evidence):
    return evidence["direction_source"] == "relation_model", evidence[
        "model_candidate_margin"
    ]


def checked_span(text, offset, item, field):
    start, end = offset + item["start_char"], offset + item["end_char"]
    if not 0 <= start < end <= len(text) or text[start:end] != item[field]:
        raise ValueError(f"{field} disagrees with section text at {start}:{end}.")
    return start, end


def links_process_to_substrate(edge, positions, offsets, text):
    # In “process forms film on wafer”, the film is the product and the wafer is its substrate.
    if edge["predicate_id"] != "FORMS":
        return False
    head_end = offsets[edge["subject_id"]][1]
    return any(
        right == edge["object_id"]
        and is_product
        and head_end <= offsets[left][0]
        and not re.search(r"[.!?;\n]", text[head_end : offsets[left][0]])
        for (left, right), is_product in positions.items()
    )


class DocumentGraph:
    def __init__(self, mode, catalog):
        self.hybrid = mode == "hybrid"
        self.catalog = catalog
        self.mentions = {}
        self.accepted = {}

    def register_mention(self, section, index, offset, entity):
        start, end = checked_span(section.text, offset, entity, "surface")
        key = (index, start, end, entity["axis_id"])
        path = self.catalog.get(entity.get("path_id"), {})
        mention = {
            "section_id": f"S{index + 1}",
            "start": start,
            "end": end,
            "surface": entity["surface"],
            "type": entity["axis_id"],
            "path_id": entity.get("path_id"),
            "concept_id": path.get("concept_id"),
            "name": entity.get("name", entity["surface"]),
            "method": entity.get("keyword_method", entity["origin"]),
            "span_score": entity.get("span_score"),
            "path_score": entity.get("path_score"),
            "relation_candidate": not entity.get("parent_id")
            and entity["origin"] != "review_unlinked",
        }
        previous = self.mentions.get(key)
        if previous is None or mention_rank(mention) > mention_rank(previous):
            self.mentions[key] = mention
        return key

    def add(self, document, index, offset, text, fragment):
        section = document.sections[index]
        entities = fragment["entity"]
        keys = {
            e["entity_id"]: self.register_mention(section, index, offset, e)
            for e in entities
        }
        positions = english_positions(text, entities) if self.hybrid else {}
        offsets = {e["entity_id"]: (e["start_char"], e["end_char"]) for e in entities}
        for edge in fragment["relation"]:
            predicate = edge["predicate_id"]
            if self.hybrid and generic_title_material(
                predicate, edge["tail"], section.kind, edge["quote"]
            ):
                continue
            if links_process_to_substrate(edge, positions, offsets, text):
                continue
            subject, obj = edge["subject_id"], edge["object_id"]
            reverse = predicate == "ON_SUBSTRATE" and (obj, subject) in positions
            head, tail = (
                (keys[obj], keys[subject]) if reverse else (keys[subject], keys[obj])
            )
            start, end = checked_span(section.text, offset, edge, "quote")
            evidence = {
                "section_id": f"S{index + 1}",
                "location": section.location,
                "start": start,
                "end": end,
                "quote": edge["quote"],
                "model_candidate_margin": edge["margin"],
                "direction_source": "explicit_english_on_phrase"
                if reverse
                else "relation_model",
                "margin": None if reverse else edge["margin"],
                "review_required": edge["review_required"],
                "context": evidence_context(
                    document.doc_type, section.kind, edge["quote"]
                ),
                "polarity": edge["polarity"],
                "modality": edge["modality"],
            }
            key = (head, predicate, tail)
            previous = self.accepted.get(key)
            if previous is None or evidence_rank(evidence) > evidence_rank(previous):
                self.accepted[key] = evidence

    def finish(self):
        mentions = [self.mentions[k] for k in sorted(self.mentions)]
        for index, mention in enumerate(mentions, 1):
            mention["id"] = f"M{index}"
        edges = {}
        for (head_key, predicate, tail_key), evidence in sorted(self.accepted.items()):
            head, tail = self.mentions[head_key], self.mentions[tail_key]
            if self.hybrid:
                key = (tuple(node(head)), predicate, tuple(node(tail)))
            else:
                key = (
                    normalized_surface(head["surface"]),
                    predicate,
                    normalized_surface(tail["surface"]),
                )
            if key not in edges:
                edges[key] = {
                    "id": f"R{len(edges) + 1}",
                    "head": head["surface"],
                    "predicate_id": predicate,
                    "tail": tail["surface"],
                    "head_node": node(head),
                    "tail_node": node(tail),
                    "evidence": [],
                }
            edges[key]["evidence"].append(
                dict(evidence, subject_mention=head["id"], object_mention=tail["id"])
            )
        return mentions, list(edges.values())
