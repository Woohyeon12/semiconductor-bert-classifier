"""Parse documents into named evidence sections with local character coordinates."""

import gzip
import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from .patent_fields import document_fields

TYPES = {"paper", "rfp", "patent"}
SUPPORTED = {".jsonl", ".json", ".txt", ".md", ".pdf", ".docx", ".hwpx"}


@dataclass
class Section:
    kind: str
    text: str
    location: str


@dataclass
class Document:
    doc_id: str
    doc_type: str
    sections: list[Section]
    warnings: list[str] = field(default_factory=list)

    def fingerprint(self):
        data = json.dumps(asdict(self), ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(data.encode()).hexdigest()


def field_texts(value):
    if value is None:
        return []
    items = value if isinstance(value, list) else [value]
    out = []
    for item in items:
        if isinstance(item, dict):
            item = item.get("text", item.get("claim"))
        if not isinstance(item, str):
            raise ValueError("A section or claim must have a string text field.")
        if item.strip():
            out.append(item)
    return out


def structured(row, fallback, default_type=None):
    if not isinstance(row, dict):
        raise ValueError("A JSON record must be an object.")
    app = row.get("application_number", row.get("applicate_number"))
    doc_type = (
        row.get("doc_type")
        or row.get("source_type")
        or default_type
        or ("patent" if app else None)
    )
    if doc_type not in TYPES:
        raise ValueError("Set doc_type to paper, rfp or patent, or supply --type.")
    doc_id = str(row.get("doc_id") or app or fallback)
    if not doc_id.strip():
        raise ValueError("Empty document ID.")
    sections = []

    def add(kind, values):
        for i, text in enumerate(values, 1):
            sections.append(Section(kind, text, f"{kind}[{i}]"))

    if doc_type == "patent" and "sources" in row:
        if not app:
            raise ValueError("Raw patent record needs an application number.")
        record = dict(row, applicate_number=app)
        for kind, vals in document_fields(record, 0)["fields"].items():
            add(kind, vals)
    else:
        for name in ("title", "abstract", "claims", "requirements", "deliverables"):
            add(name, field_texts(row.get(name)))
        for i, item in enumerate(row.get("sections", []), 1):
            if isinstance(item, str):
                item = {"text": item}
            if not isinstance(item, dict) or not isinstance(item.get("text"), str):
                raise ValueError(f"Invalid section {i} in {doc_id}.")
            if item["text"].strip():
                sections.append(
                    Section(
                        str(item.get("kind") or item.get("name") or "body"),
                        item["text"],
                        str(item.get("location") or f"sections[{i}]"),
                    )
                )
        add("text", field_texts(row.get("text")))
    if not sections:
        raise ValueError(f"{doc_id}: no readable text sections.")
    return Document(doc_id, doc_type, sections)


def own_paragraph_text(element):
    parts = []

    def visit(node):
        for child in node:
            tag = child.tag.rsplit("}", 1)[-1]
            if tag == "p":
                continue
            if tag == "t":
                parts.append("".join(child.itertext()))
            elif tag in ("br", "lineBreak", "cr"):
                parts.append("\n")
            elif tag in ("tab", "tabChar"):
                parts.append("\t")
            else:
                visit(child)

    visit(element)
    return "".join(parts)


def office_sections(path):
    with ZipFile(path) as archive:
        if path.suffix.lower() == ".docx":
            names = ["word/document.xml"]
        else:
            names = sorted(
                (
                    x
                    for x in archive.namelist()
                    if re.fullmatch(r"Contents/section\d+\.xml", x, re.I)
                ),
                key=lambda x: int(re.search(r"(\d+)\.xml$", x, re.I).group(1)),
            )
        for name in names:
            root = ET.fromstring(archive.read(name))
            paras = (node for node in root.iter() if node.tag.rsplit("}", 1)[-1] == "p")
            for i, para in enumerate(paras, 1):
                text = own_paragraph_text(para)
                if text.strip():
                    yield Section("paragraph", text, f"{name}#p{i}")


def read_file(path, relative, default_type):
    fmt = path.suffix.lower()
    if fmt in (".jsonl", ".json", ".gz"):
        opener = gzip.open if fmt == ".gz" else open
        with opener(path, "rt", encoding="utf-8-sig") as stream:
            if fmt == ".json":
                value = json.load(stream)
                rows = value if isinstance(value, list) else [value]
            else:
                rows = (json.loads(line) for line in stream if line.strip())
            for i, row in enumerate(rows, 1):
                yield structured(row, f"{relative}#{i}", default_type)
        return
    if default_type not in TYPES:
        raise ValueError(
            f"{relative}: specify --type paper|rfp|patent or use a subfolder named paper, rfp or patent."
        )
    warnings = []
    if fmt == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(path)
        if reader.is_encrypted and not reader.decrypt(""):
            raise ValueError(
                f"{relative}: password-protected PDF. Supply an unlocked copy."
            )
        sections = []
        for i, page in enumerate(reader.pages, 1):
            text = page.extract_text() or ""
            if text.strip():
                sections.append(Section("page", text, f"page {i}"))
            else:
                warnings.append(
                    f"Page {i} has no text layer; OCR is required for this page."
                )
    elif fmt in (".docx", ".hwpx"):
        sections = list(office_sections(path))
    elif fmt in (".txt", ".md"):
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            text = stream.read()
        sections = [Section("text", text, relative)] if text.strip() else []
    else:
        raise ValueError(
            f"Unsupported input {relative}. Save binary HWP as HWPX or a text PDF."
        )
    if not sections:
        raise ValueError(
            f"{relative}: no readable text. Supply OCR text for scanned documents."
        )
    yield Document(relative, default_type, sections, warnings)


def input_files(path):
    if path.is_file():
        if path.suffix.lower() == ".gz" and not path.name.lower().endswith(".jsonl.gz"):
            raise ValueError("Compressed input must be JSONL.GZ.")
        return [(path, path.name)]
    if not path.is_dir():
        raise FileNotFoundError(path)
    files = [
        (p, p.relative_to(path).as_posix())
        for p in sorted(path.rglob("*"))
        if p.is_file()
        and (
            p.suffix.lower() in SUPPORTED
            or p.name.lower().endswith(".jsonl.gz")
            or p.suffix.lower() == ".hwp"
        )
    ]
    if not files:
        raise ValueError(f"No supported files in {path}.")
    return files


def read_documents(files, default_type=None):
    for path, relative in files:
        parent_types = [
            p.lower() for p in Path(relative).parts[:-1] if p.lower() in TYPES
        ]
        yield from read_file(
            path, relative, default_type or (parent_types[-1] if parent_types else None)
        )
