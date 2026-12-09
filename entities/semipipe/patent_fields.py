"""Patent field reader used for the 388,454-record export."""

import ast
import html
import json
import re

TAG = re.compile(r"</?[a-zA-Z_][a-zA-Z0-9_.:-]*(?:\s[^<>\n]{0,500})?\s*/?>")

CLAIM_START = re.compile(r"(?:\r?\n)+(?=\s*(?:청구항\s*)?\d{1,4}\s*[.)]\s*)")


def clean(value):
    return " ".join(
        TAG.sub(" ", html.unescape(value or ""))
        .replace("\\n", " ")
        .replace("\x00", " ")
        .split()
    )


def claim_values(obj):
    if isinstance(obj, list):
        for value in obj:
            yield from claim_values(value)
    elif isinstance(obj, dict):
        if isinstance(obj.get("claim"), str):
            yield obj["claim"]
        else:
            for value in obj.values():
                if isinstance(value, (list, dict)):
                    yield from claim_values(value)


def get_claims(record):
    raw = record.get("claims")
    obj = raw
    if (
        isinstance(raw, str)
        and raw.lstrip().startswith(("{", "["))
        and len(raw) < 1_000_000
    ):
        try:
            obj = json.loads(raw)
        except (ValueError, RecursionError):
            try:
                obj = ast.literal_eval(raw)
            except (ValueError, SyntaxError, RecursionError):
                obj = None
    values = list(claim_values(obj))
    if values:
        return values
    text = record.get("claims_text") or (raw if isinstance(raw, str) else "")
    return CLAIM_START.split(text.replace("\\n", "\n"))


def document_fields(row, index):
    source = row["sources"]
    name = source["patent_master"][0]
    fields = {
        "title": [
            clean(name.get("invention_title") or name.get("invention_eng_title"))
        ],
        "abstract": [
            clean(v.get("abs_cont") or v.get("content"))
            for v in source.get("patent_abstract", [])
        ],
        "claims": [
            clean(text)
            for record in source.get("patent_claims", [])
            for text in get_claims(record)
        ],
    }
    return {
        "index": index,
        "application": str(row["applicate_number"]),
        "fields": {
            k: list(dict.fromkeys(t for t in values if t))
            for k, values in fields.items()
        },
    }
