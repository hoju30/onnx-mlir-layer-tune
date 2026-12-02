"""Atomic local snapshots and content-addressed JSON artifacts."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from .contracts import ContractError, canonical_json, digest


class ArtifactStore:
    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "artifacts").mkdir(exist_ok=True)

    def write(self, name: str, value):
        if Path(name).name != name or name in {".", ".."}:
            raise ValueError("Snapshot name must be a single filename")
        data = canonical_json(value) + "\n"
        fd, temporary = tempfile.mkstemp(prefix=".pending-", dir=self.root)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.root / name)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def put(self, value) -> str:
        key = digest(value)
        path = self.root / "artifacts" / f"{key}.json"
        if not path.exists():
            # Store artifacts with the same atomic writer in their own directory.
            fd, temporary = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as stream:
                    stream.write(canonical_json(value) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, path)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
        return f"sha256:{key}"

    def get(self, ref: str):
        key = ref.removeprefix("sha256:")
        if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
            raise ContractError("INVALID_ARTIFACT", "Invalid content-addressed reference")
        value = json.loads((self.root / "artifacts" / f"{key}.json").read_text())
        if digest(value) != key:
            raise ContractError("INVALID_ARTIFACT", "Artifact checksum mismatch")
        return value

    def save_trace(self, events: list[dict]):
        # Complete trace is atomically regenerated from the committed state.
        fd, temporary = tempfile.mkstemp(prefix=".trace-", dir=self.root)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                for event in events:
                    stream.write(canonical_json(event) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.root / "agent_trace.jsonl")
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
