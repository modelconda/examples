#!/usr/bin/env python3
"""Exercise the embedded doc-summarizer executable from a clean prefix."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

MODEL_SHA256 = "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db"
MODEL_SIZE = 491400032
PROMPT = (
    "Conda installs packages together with their dependencies. "
    "It can manage Python and native libraries in the same environment."
)


def _environment(prefix: Path, *, offline: bool) -> dict[str, str]:
    env = os.environ.copy()
    env["CONDA_SHIP_PREFIX"] = str(prefix)
    env["CONDA_MODEL_CACHE"] = str(prefix / "conda-model-cache")
    if offline:
        env["DOC_SUMMARIZER_OFFLINE"] = "1"
    else:
        env.pop("DOC_SUMMARIZER_OFFLINE", None)
    return env


def _run(executable: Path, prefix: Path, text: str, *, offline: bool) -> float:
    env = _environment(prefix, offline=offline)
    started = time.monotonic()
    completed = subprocess.run(
        [str(executable), text],
        check=True,
        env=env,
        stdout=subprocess.PIPE,
        text=True,
    )
    if not completed.stdout.strip():
        raise RuntimeError("doc-summarizer produced no output")
    print(completed.stdout, end="")
    return time.monotonic() - started


def _unique_file_bytes(root: Path) -> int:
    seen: set[tuple[int, int]] = set()
    total = 0
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        details = path.stat()
        identity = (details.st_dev, details.st_ino)
        if identity in seen:
            continue
        seen.add(identity)
        total += details.st_size
    return total


def _exercise(executable: Path, prefix: Path, *, with_model: bool) -> dict[str, object]:
    env = _environment(prefix, offline=True)
    started = time.monotonic()
    help_result = subprocess.run(
        [str(executable), "--help"],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    bootstrap_seconds = time.monotonic() - started
    if "usage: doc-summarizer" not in help_result.stdout:
        raise RuntimeError(help_result.stdout)

    pointer = prefix / "share" / "conda-model" / "qwen2.5-0.5b" / "conda-model.json"
    data = json.loads(pointer.read_text(encoding="utf-8"))
    model = pointer.parent / data["files"][0]["filename"]
    result: dict[str, object] = {
        "artifact_bytes": executable.stat().st_size,
        "bootstrap_seconds": round(bootstrap_seconds, 3),
        "prefix_bytes_after_bootstrap": _unique_file_bytes(prefix),
        "model_bytes": 0,
    }
    if not with_model:
        if model.exists():
            raise RuntimeError(f"thin executable unexpectedly installed {model}")
        return result

    cold_seconds = _run(executable, prefix, PROMPT, offline=False)
    if model.stat().st_size != MODEL_SIZE:
        raise RuntimeError(f"unexpected model size: {model.stat().st_size}")
    digest = hashlib.sha256()
    with model.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != MODEL_SHA256:
        raise RuntimeError(f"unexpected model checksum: {model}")

    data["files"][0]["source_url"] = "https://127.0.0.1:9/unreachable"
    pointer.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    warm_seconds = _run(executable, prefix, PROMPT, offline=True)
    result.update(
        {
            "cold_model_seconds": round(cold_seconds, 3),
            "warm_model_seconds": round(warm_seconds, 3),
            "prefix_bytes_after_model": _unique_file_bytes(prefix),
            "model_bytes": MODEL_SIZE,
        }
    )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--executable",
        type=Path,
        required=True,
        help="embedded executable to test",
    )
    parser.add_argument(
        "--with-model",
        action="store_true",
        help="download the GGUF, run inference, then prove warm offline reuse",
    )
    parser.add_argument(
        "--prefix",
        type=Path,
        help="managed prefix to keep instead of a temporary prefix",
    )
    args = parser.parse_args(argv)
    executable = args.executable.resolve()
    if not executable.is_file():
        raise FileNotFoundError(executable)

    if args.prefix is not None:
        prefix = args.prefix.resolve()
        prefix.parent.mkdir(parents=True, exist_ok=True)
        result = _exercise(executable, prefix, with_model=args.with_model)
    else:
        with tempfile.TemporaryDirectory(
            prefix="doc-summarizer-standalone-"
        ) as temporary:
            result = _exercise(
                executable,
                Path(temporary) / "prefix",
                with_model=args.with_model,
            )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
