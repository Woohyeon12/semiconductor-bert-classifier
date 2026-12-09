"""Resolve all assets within the extracted package."""

import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / "weights"
RESOURCES = ROOT / "resources"


def read_json(name):
    return json.loads((RESOURCES / name).read_text(encoding="utf-8"))


CONFIG = read_json("settings.json")
TAXONOMY = read_json("taxonomy.json")
SCHEMA = read_json("relation_schema.json")


def load_weights(name, override=None):
    return torch.load(
        override or (WEIGHTS / f"{name}.pt"),
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )


def load_tokenizer():
    tokenizer = Tokenizer.from_file(str(WEIGHTS / "tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    return tokenizer
