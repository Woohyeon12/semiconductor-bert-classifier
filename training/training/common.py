"""Read the packaged training snapshots, load verified resources and save atomically."""

import gzip
import hashlib
import json
import os
from itertools import islice
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def hash_file(path):
    with path.open("rb") as reader:
        return hashlib.file_digest(reader, "sha256").hexdigest()


def check(paths):
    files = read_json(ROOT / "checksums.json")
    for path in paths:
        relative = path.relative_to(ROOT).as_posix()
        if hash_file(path) != files[relative]:
            raise ValueError(f"Checksum mismatch for {relative}")


def dataset(model, name, limit=None):
    path = ROOT / "data" / model / (name + ".jsonl.gz")
    check([path])
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in islice(stream, limit)]


def save_tensor(path, obj):
    temp = path.with_suffix(".tmp")
    torch.save(obj, temp)
    os.replace(temp, path)


def save_json(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    os.replace(temp, path)


def state(module):
    return {name: param.detach().cpu() for name, param in module.state_dict().items()}


def capture_rng(device):
    return {
        "cpu": torch.get_rng_state(),
        "device": torch.cuda.get_rng_state() if device == "cuda" else None,
    }


def restore_rng(items, device):
    torch.set_rng_state(items["cpu"])
    if device == "cuda":
        torch.cuda.set_rng_state(items["device"])
