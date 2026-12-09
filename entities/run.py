"""Run one independent inference stage with per-document commits and atomic JSONL export."""

import argparse
import hashlib
import json
import os
import time
from contextlib import closing
from pathlib import Path

import torch

from semipipe.storage import digest, json_line, manifest, open_db, single_writer, verify

ROOT = Path(__file__).resolve().parent
STAGE = "entities"


def main():
    parser = argparse.ArgumentParser(description=f"Semiconductor {STAGE} inference")
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("verify", help="verify packaged files against SHA-256")
    run = sub.add_parser("run")
    run.add_argument("--input", required=True, type=Path)
    run.add_argument("--output", required=True, type=Path)
    run.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    run.add_argument(
        "--weights", type=Path, help="optional head ensemble produced by training"
    )
    run.add_argument("--type", choices=("paper", "rfp", "patent"), dest="doc_type")
    run.add_argument("--entity-mode", choices=("hybrid", "reference"), default="hybrid")
    a = parser.parse_args()
    if a.action == "verify":
        verify()
        return
    started = time.perf_counter()
    source = a.input.resolve(strict=True)
    out = a.output.resolve()
    if source.is_dir() and (out == source or source in out.parents):
        parser.error("Output must be outside the input directory.")
    if source.is_file() and source == out / (STAGE + ".jsonl"):
        parser.error("Output would overwrite the source file.")
    if a.weights and not a.weights.is_file():
        parser.error("Missing head weights file.")
    device = (
        ("cuda" if torch.cuda.is_available() else "cpu")
        if a.device == "auto"
        else a.device
    )
    torch.set_num_threads(min(3, torch.get_num_threads()))
    from semipipe.documents import input_files, read_documents
    from semipipe.entity_stage import EntityStage

    files = input_files(source)
    records = (
        (d.doc_id, d.fingerprint(), d) for d in read_documents(files, a.doc_type)
    )
    init = lambda: EntityStage(device, a.entity_mode, a.weights)
    conf = {
        "stage": STAGE,
        "device": device,
        "type": getattr(a, "doc_type", None),
        "mode": getattr(a, "entity_mode", None),
        "trained_head": digest(a.weights) if a.weights else None,
    }
    h = hashlib.sha256(json_line(conf).encode())
    for name in sorted(manifest()):
        if name.startswith(("weights/", "resources/", "semipipe/")) or name == "run.py":
            h.update(json_line([name, digest(ROOT / name)]).encode())
    for path, name in files:
        h.update(json_line([name, digest(path)]).encode())
    out.mkdir(parents=True, exist_ok=True)
    with single_writer(out), closing(open_db(out, h.hexdigest())) as db:
        model = None
        count = processed = 0
        for seq, (doc_id, fp, record) in enumerate(records):
            count += 1
            prev = db.execute(
                "SELECT doc_id,input_sha256 FROM documents WHERE seq=?", (seq,)
            ).fetchone()
            if prev:
                if prev != (doc_id, fp):
                    raise ValueError("Input changed since the last commit.")
                continue
            if model is None:
                model = init()
            prediction = model(record)
            with db:
                db.execute(
                    "INSERT INTO documents VALUES(?,?,?,?)",
                    (seq, doc_id, fp, json_line(prediction)),
                )
            processed += 1
        rows, mentions, edges = 0, 0, 0
        path = out / (STAGE + ".jsonl")
        tmp = out / (path.name + ".tmp")
        with tmp.open("w", encoding="utf-8", newline="\n") as stream:
            for seq, raw in db.execute("SELECT seq,result FROM documents ORDER BY seq"):
                if seq != rows:
                    raise ValueError("Non-contiguous checkpoint.")
                obj = json.loads(raw)
                mentions += len(obj["mentions"])
                edges += len(obj.get("relations", []))
                stream.write(raw + "\n")
                rows += 1
        if rows != count:
            raise ValueError("Input document count changed.")
        os.replace(tmp, path)
        stats = {
            "stage": STAGE,
            "documents": rows,
            "mentions": mentions,
            "computed_this_run": processed,
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "device": device,
        }
        tmp = out / "summary.json.tmp"
        tmp.write_text(json.dumps(stats, indent=2), encoding="utf-8")
        os.replace(tmp, out / "summary.json")
        print(json.dumps(stats))


if __name__ == "__main__":
    main()
