from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import report_writer
from conda_model_runtime import dispatch

if TYPE_CHECKING:
    from typing import Any


@pytest.mark.parametrize(
    "argv,stdin", [(["First", "note."], ""), ([], "First note.\n")]
)
def test_report_writer_delegates_to_runtime(
    argv: list[str], stdin: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []
    monkeypatch.setattr(report_writer.sys, "stdin", io.StringIO(stdin))
    monkeypatch.setattr(report_writer.cli, "main", lambda args: calls.append(args) or 7)

    assert report_writer.main(argv) == 7
    assert calls == [
        ["run", "gemma-2-27b", f"{report_writer.INSTRUCTION}\n\nFirst note."]
    ]


@pytest.mark.parametrize("argv,expected", [(["--help"], 0), (["-h"], 0), ([], 2)])
def test_report_writer_usage_does_not_load_model(
    argv: list[str],
    expected: int,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(report_writer.sys, "stdin", io.StringIO("  \n"))
    monkeypatch.setattr(
        report_writer.cli,
        "main",
        lambda args: pytest.fail("unexpected model invocation"),
    )

    assert report_writer.main(argv) == expected
    captured = capsys.readouterr()
    assert report_writer.USAGE in (captured.out if expected == 0 else captured.err)


def test_report_writer_preserves_engine_failure_without_activation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    prefix = tmp_path / "application"
    command_dir = prefix / ("Scripts" if os.name == "nt" else "bin")
    model_dir = prefix / "share" / "conda-model" / report_writer.MODEL_ID
    model_dir.mkdir(parents=True)
    payload = b"test weights"
    weights = model_dir / "weights.gguf"
    weights.write_bytes(payload)
    revision = "1" * 40
    pointer = {
        "schema_version": 2,
        "model_id": report_writer.MODEL_ID,
        "format": "gguf",
        "quant": "q4_k_m",
        "engine": "llamacpp-engine",
        "task": "text-generation",
        "license": "MIT",
        "source_revision": revision,
        "weights_subpath": weights.name,
        "files": [
            {
                "filename": weights.name,
                "source_url": f"https://example.invalid/{revision}/{weights.name}",
                "source_sha256": sha256(payload).hexdigest(),
                "size_bytes": len(payload),
            }
        ],
    }
    (model_dir / "conda-model.json").write_text(json.dumps(pointer), encoding="utf-8")
    descriptor_dir = prefix / "share" / "conda-model" / "engines" / "llamacpp-engine"
    descriptor_dir.mkdir(parents=True)
    descriptor = (
        Path(__file__).resolve().parents[2]
        / "recipes"
        / "llamacpp-engine"
        / "conda-model-engine.json"
    )
    (descriptor_dir / descriptor.name).write_text(
        descriptor.read_text(encoding="utf-8"), encoding="utf-8"
    )
    monkeypatch.setenv("CONDA_PREFIX", str(tmp_path / "unrelated-environment"))
    monkeypatch.delenv("CONDA_MODEL_PREFIX", raising=False)
    monkeypatch.setattr(sys, "argv", [str(command_dir / "report-writer")])

    materialized = []

    def existing_weights(pointer_path: str, selected_prefix: str, model: str) -> str:
        materialized.append((Path(pointer_path), Path(selected_prefix), model))
        return str(weights)

    monkeypatch.setattr(report_writer.cli, "_ensure_present", existing_weights)
    engine = command_dir / "llama-cli"
    monkeypatch.setattr(
        dispatch,
        "_executable",
        lambda selected, name: str(engine) if name == "llama-cli" else None,
    )
    engine_script = tmp_path / "failing_engine.py"
    engine_script.write_text(
        'import sys\nprint("engine test failure", file=sys.stderr)\nraise SystemExit(7)\n',
        encoding="utf-8",
    )
    run = subprocess.run
    calls = []

    def run_engine(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(argv)
        assert argv[0] == str(engine)
        return run([sys.executable, str(engine_script), *argv[1:]], **kwargs)

    monkeypatch.setattr(dispatch.subprocess, "run", run_engine)

    assert report_writer.main(["A note."]) == 7
    assert "engine test failure" in capfd.readouterr().err
    assert materialized == [
        (model_dir / "conda-model.json", prefix, report_writer.MODEL_ID)
    ]
    assert calls[0][1:3] == ["-m", str(weights)]
