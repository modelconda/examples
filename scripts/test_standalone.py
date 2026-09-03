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
OFFLINE_PROXY = "http://127.0.0.1:9"
PROMPT = (
    "Conda installs packages together with their dependencies. "
    "It can manage Python and native libraries in the same environment."
)


def _environment(prefix: Path, *, offline: bool) -> dict[str, str]:
    env = os.environ.copy()
    env["CONDA_SHIP_PREFIX"] = str(prefix)
    env["CONDA_MODEL_CACHE"] = str(prefix / "conda-model-cache")
    env["RATTLER_CACHE_DIR"] = str(prefix / "rattler-cache")
    if offline:
        env["DOC_SUMMARIZER_OFFLINE"] = "1"
        for name in (
            "ALL_PROXY",
            "HTTPS_PROXY",
            "HTTP_PROXY",
            "all_proxy",
            "https_proxy",
            "http_proxy",
        ):
            env[name] = OFFLINE_PROXY
        env["NO_PROXY"] = ""
        env["no_proxy"] = ""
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


def _verify_model(model: Path) -> None:
    if model.stat().st_size != MODEL_SIZE:
        raise RuntimeError(f"unexpected model size: {model.stat().st_size}")
    digest = hashlib.sha256()
    with model.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != MODEL_SHA256:
        raise RuntimeError(f"unexpected model checksum: {model}")


def _assert_package_owns_model(prefix: Path, model: Path) -> None:
    records = list((prefix / "conda-meta").glob("qwen2.5-0.5b-gguf-weights-*.json"))
    if len(records) != 1:
        raise RuntimeError(f"unexpected model weight package records: {records}")
    record = json.loads(records[0].read_text(encoding="utf-8"))
    owned = {path.replace("\\", "/") for path in record.get("files", [])}
    relative_model = model.relative_to(prefix).as_posix()
    if relative_model not in owned:
        raise RuntimeError(f"model is not package-owned: {relative_model}")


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


def _exercise(
    executable: Path,
    prefix: Path,
    *,
    with_model: bool,
    expect_packaged_model: bool,
) -> dict[str, object]:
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
        if expect_packaged_model:
            _verify_model(model)
            _assert_package_owns_model(prefix, model)
            if any((prefix / "conda-model-cache").glob("*.gguf")):
                raise RuntimeError(
                    "packaged model unexpectedly populated the runtime cache"
                )
            data["files"][0]["source_url"] = "https://127.0.0.1:9/unreachable"
            pointer.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
            offline_seconds = _run(executable, prefix, PROMPT, offline=True)
            result.update(
                {
                    "model_bytes": MODEL_SIZE,
                    "offline_model_seconds": round(offline_seconds, 3),
                    "prefix_bytes_with_model": _unique_file_bytes(prefix),
                }
            )
            return result
        if model.exists():
            raise RuntimeError(f"thin executable unexpectedly installed {model}")
        return result

    cold_seconds = _run(executable, prefix, PROMPT, offline=False)
    _verify_model(model)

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
    model_mode = parser.add_mutually_exclusive_group()
    model_mode.add_argument(
        "--with-model",
        action="store_true",
        help="download the GGUF, run inference, then prove warm offline reuse",
    )
    model_mode.add_argument(
        "--expect-packaged-model",
        action="store_true",
        help="require a package-owned GGUF and run the first inference offline",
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
        result = _exercise(
            executable,
            prefix,
            with_model=args.with_model,
            expect_packaged_model=args.expect_packaged_model,
        )
    else:
        with tempfile.TemporaryDirectory(
            prefix="doc-summarizer-standalone-"
        ) as temporary:
            result = _exercise(
                executable,
                Path(temporary) / "prefix",
                with_model=args.with_model,
                expect_packaged_model=args.expect_packaged_model,
            )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
