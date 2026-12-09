"""Fit one model from the included starting checkpoints and labeled splits."""

import argparse
import json
import time
from pathlib import Path

import torch

from training.common import ROOT, check, hash_file, read_json, save_json
from training.lock import single_writer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    commands.add_parser("verify", help="check all packaged files and data")
    fit = commands.add_parser("fit", help="train one model")
    fit.add_argument("model", choices=("entities", "relations"))
    fit.add_argument("--output", type=Path, required=True)
    fit.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    fit.add_argument(
        "--smoke",
        action="store_true",
        help="one short pass on a real subset, including parameter updates",
    )
    a = p.parse_args()
    manifest = read_json(ROOT / "checksums.json")
    if a.command == "verify":
        check([ROOT / name for name in manifest])
        print(f"Verified {len(manifest)} files.")
        return
    out = a.output.resolve()
    if out == ROOT or any(
        out.is_relative_to(ROOT / n)
        for n in (
            "weights",
            "data",
            "inventory",
            "resources",
            "records",
            "semipipe",
            "training",
        )
    ):
        p.error("Select a separate output directory for checkpoints.")
    device = (
        ("cuda" if torch.cuda.is_available() else "cpu")
        if a.device == "auto"
        else a.device
    )
    torch.set_num_threads(min(3, torch.get_num_threads()))
    check(
        [
            ROOT / n
            for n in manifest
            if n.startswith(
                ("weights/", "resources/", "training/", "semipipe/", "records/")
            )
            or n == "run.py"
        ]
    )
    signature = {
        "model": a.model,
        "smoke": a.smoke,
        "device": device,
        "release": hash_file(ROOT / "checksums.json"),
    }
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with single_writer(out):
        stamp = out / "run_config.json"
        if stamp.exists() and read_json(stamp) != signature:
            p.error("This directory belongs to a different training configuration.")
        if not stamp.exists() and any(p.name != ".writer.lock" for p in out.iterdir()):
            p.error("Select a new or matching training output directory.")
        save_json(stamp, signature)
        if a.model == "entities":
            from training.entity_fit import fit
        else:
            from training.relation_fit import fit
        fit(out, device, a.smoke)
        print(
            json.dumps(
                {
                    "model": a.model,
                    "mode": "smoke" if a.smoke else "full",
                    "seconds": round(time.perf_counter() - started, 2),
                    "weights": str(out / (a.model + ".pt")),
                },
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
