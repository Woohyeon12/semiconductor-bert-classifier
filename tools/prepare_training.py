"""Restore the offline training assets from the matching local training.zip."""
import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1] / "training"
LOCAL_DIRS = {"data", "inventory", "records", "weights"}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def restore(archive):
    expected = json.loads((ROOT / "checksums.json").read_text(encoding="utf-8"))
    assets = {name: sha for name, sha in expected.items() if name.split("/", 1)[0] in LOCAL_DIRS}
    restored = existing = 0
    with ZipFile(archive) as bundle:
        original = json.loads(bundle.read("training/checksums.json"))
        if not assets or any(original.get(name) != sha for name, sha in assets.items()):
            raise ValueError("The training archive does not match this classifier.")
        for name, sha in assets.items():
            path = ROOT / name
            if not path.resolve().is_relative_to(ROOT) or path.is_symlink():
                raise ValueError(f"Unexpected training path: {name}")
            if path.exists():
                if digest(path) != sha:
                    raise ValueError(f"Existing file differs from the expected snapshot: {name}")
                existing += 1
                continue
            path.parent.mkdir(exist_ok=True, parents=True)
            temp = None
            try:
                with bundle.open("training/" + name) as reader, tempfile.NamedTemporaryFile(
                    dir=path.parent, delete=False
                ) as writer:
                    temp = Path(writer.name)
                    h = hashlib.sha256()
                    while chunk := reader.read(1024 * 1024):
                        h.update(chunk)
                        writer.write(chunk)
                if h.hexdigest() != sha:
                    raise ValueError(f"Checksum mismatch for {name}")
                os.replace(temp, path)
                restored += 1
            finally:
                if temp is not None:
                    temp.unlink(missing_ok=True)
    print(f"Training assets verified: {restored} restored, {existing} already present.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    restore(parser.parse_args().archive)
