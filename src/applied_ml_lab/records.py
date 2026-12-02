"""Canonical fingerprints, append-only checkpoints and atomic publications."""

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def arrays_digest(*arrays):
    checksum = hashlib.sha256()
    for array in arrays:
        array = np.ascontiguousarray(array, dtype=array.dtype.newbyteorder("<"))
        checksum.update(canonical([array.dtype.str, array.shape]))
        checksum.update(array.tobytes())
    return checksum.hexdigest()


def write_json(path, value):
    with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            handle.write(json.dumps(value, indent=2, allow_nan=False).encode() + b"\n")
            handle.close()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def append(path, value):
    with path.open("ab") as handle:
        handle.write(canonical(value) + b"\n")


def read_json(path):
    return json.loads(path.read_text())


def read_rows(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def run_directory(path):
    """Accept an individual run or the root that publishes its latest summary."""
    path = Path(path)
    if (path / "plan.json").is_file():
        return path
    return path / read_json(path / "run-summary.json")["run_directory"]
