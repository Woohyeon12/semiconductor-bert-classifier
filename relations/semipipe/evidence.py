"""Resolve the explicit English '[film] on [substrate]' construction in document mode."""

import re

ON_PHRASE = re.compile(
    r"\s+(?:(?:(?:was|is|were|are|has been|had been)\s+)?"
    r"(?:formed|deposited|grown|coated|patterned|fabricated)\s+)?"
    r"(?:on(?:\s+top\s+of)?|onto|atop|over)\s+"
    r"(?:(?:a|an|the)\s+)?(?:(?:silicon|sapphire|glass|polished|patterned|oxidized|"
    r"single[- ]crystal|n[- ]type|p[- ]type|Si|GaN|SiC|SiO2)\s+){0,3}",
    re.I,
)
FORM_WORD = re.compile(
    r"\b(?:form(?:ed|ing|s)?|deposit(?:ed|ing|s)?|grow(?:n|ing|s)?|grew)\b", re.I
)
REQUIREMENT = re.compile(
    r"목표|요구|하여야|해야|충족|shall\b|must\b|target\b|required\b", re.I
)
COMPOSITION = re.compile(
    r"재질|함유|주성분|(?:으?로|으로서)\s*(?:구성|이루|제조)|made\s+(?:from|of)|compos(?:ed|ition)|consist",
    re.I,
)


def generic_title_material(predicate, target, kind, snippet):
    return (
        kind == "title"
        and predicate == "MADE_OF"
        and target.strip().casefold() in {"반도체", "semiconductor", "semiconductors"}
        and not COMPOSITION.search(snippet)
    )


def english_positions(text, entities):
    if not re.search(r"\b(?:on|onto|atop|over)\b", text, re.I):
        return {}
    structure = sorted(
        (e for e in entities if e["axis_id"] == "STRUCT" and not e.get("parent_id")),
        key=lambda e: e["start_char"],
    )
    pairs = {}
    for i, left in enumerate(structure):
        for j in range(i + 1, len(structure)):
            right = structure[j]
            gap = right["start_char"] - left["end_char"]
            if gap > 85:
                break
            if gap > 0 and ON_PHRASE.fullmatch(
                text[left["end_char"] : right["start_char"]]
            ):
                before = text[max(0, left["start_char"] - 95) : left["start_char"]]
                clause = re.split(r"[.!?;\n]", before)[-1]
                pairs[(left["entity_id"], right["entity_id"])] = bool(
                    FORM_WORD.search(clause)
                )
    return pairs


def evidence_context(doc_type, kind, quote):
    if doc_type == "rfp":
        return "requirement_or_target" if REQUIREMENT.search(quote) else "rfp_statement"
    if doc_type == "patent":
        return "patent_claim" if kind == "claims" else "patent_statement"
    return "paper_statement"
