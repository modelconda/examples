from __future__ import annotations

import hashlib
import json
import os
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
from contextlib import contextmanager, suppress
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "apps" / "model-swap"))

from model_swap import (
    DescriptorError,
    InventoryError,
    PolicyError,
    discover,
    load_policy,
    render,
)
from model_swap.__main__ import _supervise, main

_FAKE_SERVER = """\
import argparse
import json
import os
import signal
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True)
parser.add_argument("--host", required=True)
parser.add_argument("--port", required=True, type=int)
args, extra = parser.parse_known_args()
name = Path(args.model).stem
record = Path(os.environ["FAKE_SERVER_RECORD"])
(record / (name + ".json")).write_text(json.dumps({"pid": os.getpid(), "model": args.model, "extra": extra}))

def stop(signum, frame):
    (record / (name + ".signal")).write_text(str(signum))
    (record / (name + ".done")).write_text("stopped")
    raise SystemExit(0)

signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def respond(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/v1/models", "/health"):
            self.respond(200, {"data": [{"id": name}], "status": "ok"})
        else:
            self.respond(404, {"error": "not found"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
        expected = os.environ.get("FAKE_REQUEST_MODEL", "id")
        expected = args.model if expected == "weights" else name.removeprefix("model ")
        if body.get("model") != expected:
            self.respond(400, {"error": "incorrect model"})
            return
        if self.path == "/v1/chat/completions":
            self.respond(200, {"choices": [{"message": {"role": "assistant", "content": name}}]})
        else:
            self.respond(404, {"error": "not found"})

with HTTPServer((args.host, args.port), Handler) as server:
    server.serve_forever()
"""


@pytest.fixture
def prefix(tmp_path):
    root = tmp_path / "prefix with spaces"
    (root / "bin").mkdir(parents=True)
    cm = root / "bin" / "cm"
    cm.write_text('#!/bin/sh\nexec /bin/cat "$(dirname "$0")/inventory.json"\n')
    cm.chmod(0o755)
    server = root / "bin" / "server"
    server.write_text("#!/bin/sh\nexit 0\n")
    server.chmod(0o755)
    descriptor = root / "share" / "conda-model" / "engines" / "test-engine"
    descriptor.mkdir(parents=True)
    (descriptor / "conda-model-engine.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "engine": "test-engine",
                "runtime": "stub-runtime",
                "serve": {
                    "text": {
                        "binary": "server",
                        "args": [
                            "--model",
                            "${WEIGHTS}",
                            "--host",
                            "${HOST}",
                            "--port",
                            "${PORT}",
                        ],
                        "protocol": "openai",
                        "request_model": "${MODEL_ID}",
                        "endpoint": "/v1",
                    },
                    "decision": {
                        "protocol": "systemone/v1",
                        "binary": "server",
                        "args": [],
                        "endpoint": "/v1/systemone",
                    },
                    "fixed": {
                        "binary": "server",
                        "args": [],
                        "protocol": "openai",
                        "request_model": "${MODEL_ID}",
                        "endpoint": "/v1",
                        "extra_args": False,
                    },
                },
            }
        )
    )
    return root


def inventory(prefix, models):
    (prefix / "bin" / "inventory.json").write_text(
        json.dumps({"inventory_version": 1, "models": models})
    )


def model(name="a", **kwargs):
    return {
        "model_id": name,
        "engine": "test-engine",
        "task": "text",
        "weights_path": "/weights/a file",
        "weights_present": True,
        "engine_args": ["--ctx-size", "1024"],
        "size_bytes": 100,
        "gpu_mem_floor": 2,
        **kwargs,
    }


def descriptor(prefix):
    return (
        prefix
        / "share"
        / "conda-model"
        / "engines"
        / "test-engine"
        / "conda-model-engine.json"
    )


@pytest.mark.posix(reason="the cm fixture is a POSIX shell script")
def test_classification_and_fetch_hint(prefix):
    inventory(
        prefix,
        [
            model(),
            model("absent", weights_present=False),
            model("decision", task="decision"),
            model("none", task="other"),
        ],
    )
    result = discover(prefix)
    assert [x["model_id"] for x in result["served"]] == ["a"]
    assert "cm fetch absent" in result["skipped"][0]["reason"]
    assert result["skipped"][0]["size_bytes"] == 100
    assert "protocol" in result["skipped"][1]["reason"]
    assert "no serve" in result["skipped"][2]["reason"]


@pytest.mark.posix(reason="the cm fixture is a POSIX shell script")
def test_inventory_size_check_does_not_verify_or_fetch(prefix, tmp_path, monkeypatch):
    model_dir = prefix / "share" / "conda-model" / "a"
    model_dir.mkdir()
    weights = model_dir / "a.gguf"
    weights.write_bytes(b"corrupt")
    revision = "a" * 40
    pointer = {
        "schema_version": 2,
        "model_id": "a",
        "format": "gguf",
        "quant": "q4",
        "engine": "test-engine",
        "task": "text",
        "license": "MIT",
        "source_revision": revision,
        "weights_subpath": weights.name,
        "files": [
            {
                "filename": weights.name,
                "source_url": f"https://example.invalid/{revision}/a.gguf",
                "source_sha256": hashlib.sha256(b"correct").hexdigest(),
                "size_bytes": len(b"correct"),
            }
        ],
    }
    (model_dir / "conda-model.json").write_text(json.dumps(pointer))
    engine_path = descriptor(prefix)
    engine_data = json.loads(engine_path.read_text())
    engine_data["serve"] = {"text": engine_data["serve"]["text"]}
    engine_path.write_text(json.dumps(engine_data))
    cm = prefix / "bin" / "cm"
    cm.write_text('#!/bin/sh\nexec "$FAKE_CM_PYTHON" -m conda_model_runtime.cli "$@"\n')
    monkeypatch.setenv("FAKE_CM_PYTHON", sys.executable)
    monkeypatch.setenv("CONDA_MODEL_PREFIX", str(prefix))
    runtime = Path(__file__).resolve().parents[2] / "runtime"
    monkeypatch.setenv("PYTHONPATH", str(runtime))
    cache = tmp_path / "cache"
    monkeypatch.setenv("CONDA_MODEL_CACHE", str(cache))
    result = discover(prefix)
    assert [item["model_id"] for item in result["served"]] == ["a"]
    assert result["served"][0]["weights_present"] is True
    assert weights.read_bytes() == b"corrupt"
    assert not cache.exists()


@pytest.fixture
def conflicting_cm_prefixes(prefix, tmp_path, monkeypatch):
    other = tmp_path / "other prefix"
    for root, payload in ((prefix, b"target!"), (other, b"foreign")):
        model_dir = root / "share" / "conda-model" / "a"
        model_dir.mkdir(parents=True)
        revision = "a" * 40
        pointer = {
            "schema_version": 2,
            "model_id": "a",
            "format": "gguf",
            "quant": "q4",
            "engine": "test-engine",
            "task": "text",
            "license": "MIT",
            "source_revision": revision,
            "weights_subpath": "a.gguf",
            "files": [
                {
                    "filename": "a.gguf",
                    "source_url": f"https://example.invalid/{revision}/a.gguf",
                    "source_sha256": hashlib.sha256(payload).hexdigest(),
                    "size_bytes": len(payload),
                }
            ],
        }
        (model_dir / "conda-model.json").write_text(json.dumps(pointer))
        (model_dir / "a.gguf").write_bytes(payload)
    engine_path = descriptor(prefix)
    engine_data = json.loads(engine_path.read_text())
    engine_data["serve"] = {"text": engine_data["serve"]["text"]}
    engine_path.write_text(json.dumps(engine_data))
    other_engine = other / "share" / "conda-model" / "engines" / "test-engine"
    other_engine.mkdir(parents=True)
    (other_engine / "conda-model-engine.json").write_text(json.dumps(engine_data))
    cm = prefix / "bin" / "cm"
    cm.write_text('#!/bin/sh\nexec "$FAKE_CM_PYTHON" -m conda_model_runtime.cli "$@"\n')
    cache = tmp_path / "cache"
    runtime = Path(__file__).resolve().parents[2] / "runtime"
    monkeypatch.setenv("FAKE_CM_PYTHON", sys.executable)
    monkeypatch.setenv("PYTHONPATH", str(runtime))
    monkeypatch.setenv("CONDA_MODEL_PREFIX", str(other))
    monkeypatch.setenv("CONDA_MODEL_CACHE", str(cache))
    return prefix, other, cache


@pytest.mark.posix(reason="the cm fixture is a POSIX shell script")
@pytest.mark.parametrize("relative", [False, True], ids=["absolute", "relative"])
def test_discovery_ignores_inherited_cm_prefix(
    conflicting_cm_prefixes, monkeypatch, relative
):
    prefix, other, cache = conflicting_cm_prefixes
    if relative:
        monkeypatch.chdir(prefix.parent)
        selected = Path(prefix.name)
    else:
        selected = prefix
    result = discover(selected)
    assert [item["model_id"] for item in result["served"]] == ["a"]
    target_weights = prefix / "share" / "conda-model" / "a" / "a.gguf"
    assert Path(result["served"][0]["weights_path"]) == target_weights
    rendered = render(selected)
    cmd = rendered["models"]["a"]["cmd"]
    assert str(target_weights) in cmd
    assert str(other / "share" / "conda-model" / "a" / "a.gguf") not in cmd
    target_weights.unlink()
    result = discover(selected)
    assert result["served"] == []
    assert [item["model_id"] for item in result["skipped"]] == ["a"]
    assert "cm fetch a" in result["skipped"][0]["reason"]
    assert os.environ["CONDA_MODEL_PREFIX"] == str(other)
    assert os.environ["CONDA_MODEL_CACHE"] == str(cache)
    assert not cache.exists()


@pytest.mark.posix(reason="the cm fixture is a POSIX shell script")
@pytest.mark.parametrize("fetch_args", [[], ["a"]], ids=["missing", "explicit"])
def test_fetch_ignores_inherited_cm_prefix(
    conflicting_cm_prefixes, monkeypatch, fetch_args, capfd
):
    prefix, other, cache = conflicting_cm_prefixes
    if not fetch_args:
        (prefix / "share" / "conda-model" / "a" / "a.gguf").unlink()
        digest = hashlib.sha256(b"target!").hexdigest()
        cache.mkdir()
        (cache / ".conda-model-cache-v1").write_text("owned by conda-model-runtime\n")
        (cache / f"{digest}.gguf").write_bytes(b"target!")
    proxy = prefix / "bin" / "llama-swap"
    proxy.write_text("#!/bin/sh\nexit 0\n")
    proxy.chmod(0o755)
    monkeypatch.setattr(
        sys,
        "argv",
        ["model-swap", "--prefix", str(prefix), "up", "--fetch", *fetch_args],
    )
    assert main() == 0
    assert (
        str(prefix / "share" / "conda-model" / "a" / "a.gguf") in capfd.readouterr().out
    )
    assert (
        prefix / "share" / "conda-model" / "a" / "a.gguf"
    ).read_bytes() == b"target!"
    assert (other / "share" / "conda-model" / "a" / "a.gguf").read_bytes() == b"foreign"
    digest = hashlib.sha256(b"target!").hexdigest()
    other_digest = hashlib.sha256(b"foreign").hexdigest()
    stamps = [path.name for path in (cache / "verified").iterdir()]
    assert any(name.startswith(digest + "-") for name in stamps)
    assert not any(name.startswith(other_digest + "-") for name in stamps)
    assert os.environ["CONDA_MODEL_PREFIX"] == str(other)
    assert os.environ["CONDA_MODEL_CACHE"] == str(cache)


@pytest.mark.posix(reason="the cm fixture is a POSIX shell script")
@pytest.mark.parametrize("command", ["models", "config", "up"])
def test_only_launch_verifies_present_models(prefix, monkeypatch, command):
    inventory(prefix, [model("a"), model("b"), model("missing", weights_present=False)])
    original_run = subprocess.run
    calls = []
    launches = []

    def run(argv, **kwargs):
        if argv[1] == "fetch":
            calls.append((argv, kwargs))
            return subprocess.CompletedProcess(argv, 0)
        return original_run(argv, **kwargs)

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(
        "model_swap.__main__._supervise", lambda argv: launches.append(argv) or 0
    )
    monkeypatch.setattr(sys, "argv", ["model-swap", "--prefix", str(prefix), command])
    assert main() == 0
    assert [argv[2] for argv, _ in calls] == (["a", "b"] if command == "up" else [])
    assert all(
        argv[0] == str(prefix / "bin" / "cm")
        and kwargs["env"]["CONDA_MODEL_PREFIX"] == str(prefix)
        and kwargs["check"]
        for argv, kwargs in calls
    )
    assert bool(launches) == (command == "up")


@pytest.mark.posix(reason="the cm fixture is a POSIX shell script")
@pytest.mark.parametrize("fetch_args", [["--fetch"], ["--fetch", "missing", "missing"]])
def test_fetch_missing_once_before_launch(prefix, monkeypatch, fetch_args):
    inventory(prefix, [model("a"), model("missing", weights_present=False)])
    original_run = subprocess.run
    calls = []
    launches = []

    def run(argv, **kwargs):
        if argv[1] == "fetch":
            calls.append(argv[2])
            if argv[2] == "missing":
                inventory(prefix, [model("a"), model("missing")])
            return subprocess.CompletedProcess(argv, 0)
        return original_run(argv, **kwargs)

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(
        "model_swap.__main__._supervise", lambda argv: launches.append(argv) or 0
    )
    monkeypatch.setattr(
        sys, "argv", ["model-swap", "--prefix", str(prefix), "up", *fetch_args]
    )
    assert main() == 0
    assert calls == ["missing", "a"]
    assert len(launches) == 1


@pytest.mark.posix(reason="the cm fixture is a POSIX shell script")
@pytest.mark.parametrize("fetch_args", [[], ["--fetch", "missing"]])
@pytest.mark.parametrize("failure", ["exit", "oserror"])
def test_fetch_failure_prevents_launch(
    prefix, monkeypatch, capsys, fetch_args, failure
):
    inventory(prefix, [model("a"), model("missing", weights_present=False)])
    original_run = subprocess.run
    launches = []

    def run(argv, **kwargs):
        if argv[1] == "fetch":
            if failure == "oserror":
                raise OSError("unavailable")
            raise subprocess.CalledProcessError(1, argv)
        return original_run(argv, **kwargs)

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(
        "model_swap.__main__._supervise", lambda argv: launches.append(argv)
    )
    monkeypatch.setattr(
        sys, "argv", ["model-swap", "--prefix", str(prefix), "up", *fetch_args]
    )
    assert main() == 1
    assert (
        "could not fetch model " + ("missing" if fetch_args else "a")
        in capsys.readouterr().err
    )
    assert launches == []


@pytest.mark.posix(reason="the cm and server fixtures are POSIX shell scripts")
def test_render_order_and_policy(prefix, tmp_path):
    inventory(prefix, [model()])
    policy_file = tmp_path / "policy.yaml"
    policy_file.write_text(
        yaml.safe_dump(
            {
                "ttl": 60,
                "models": {"a": {"ttl": 10, "engine_args": ["--threads", "4"]}},
                "llama_swap": {"startPort": 12000},
            }
        )
    )
    config = render(prefix, load_policy(policy_file))
    entry = config["models"]["a"]
    assert config["globalTTL"] == 60 and config["startPort"] == 12000
    assert entry["ttl"] == 10 and entry["checkEndpoint"] == "/v1/models"
    assert "'" + str(prefix / "bin" / "server") + "'" in entry["cmd"]
    assert "'/weights/a file'" in entry["cmd"]
    assert "'${PORT}'" in entry["cmd"]
    assert entry["cmd"].index("--ctx-size") < entry["cmd"].index("--threads")


@pytest.mark.posix(reason="the cm fixture is a POSIX shell script")
@pytest.mark.parametrize("flag", ["--served-model-name", "--alias", "-a"])
@pytest.mark.parametrize("equals", [False, True], ids=["split", "equals"])
@pytest.mark.parametrize("operation", [discover, render], ids=["models", "config"])
def test_pointer_request_model_override_rejected(prefix, flag, equals, operation):
    args = [f"{flag}=custom"] if equals else [flag, "custom"]
    inventory(prefix, [model(engine_args=["--ctx-size", "1024", *args])])
    with pytest.raises(InventoryError, match="request model name") as exc:
        operation(prefix)
    assert f"({flag})" in str(exc.value)


@pytest.mark.posix(reason="the cm fixture is a POSIX shell script")
@pytest.mark.parametrize("command", ["models", "config", "up"])
@pytest.mark.parametrize("equals", [False, True], ids=["split", "equals"])
def test_cli_rejects_pointer_alias_before_launch(
    prefix, monkeypatch, capsys, command, equals
):
    args = ["-a=custom"] if equals else ["-a", "custom"]
    inventory(prefix, [model(engine_args=args)])
    launches = []
    monkeypatch.setattr(
        "model_swap.__main__._supervise", lambda argv: launches.append(argv)
    )
    monkeypatch.setattr(sys, "argv", ["model-swap", "--prefix", str(prefix), command])
    assert main() == 1
    captured = capsys.readouterr()
    assert (
        "pointer engine_args must not override the request model name (-a)"
        in captured.err
    )
    assert captured.out == ""
    assert launches == []


@pytest.mark.posix(reason="the cm fixture is a POSIX shell script")
@pytest.mark.parametrize("equals", [False, True], ids=["split", "equals"])
def test_installed_pointer_alias_is_rejected_by_model_swap(prefix, monkeypatch, equals):
    args = ["-a=custom"] if equals else ["-a", "custom"]
    model_dir = prefix / "share" / "conda-model" / "a"
    model_dir.mkdir()
    weights = model_dir / "a.gguf"
    weights.write_bytes(b"weights")
    revision = "a" * 40
    pointer = {
        "schema_version": 2,
        "model_id": "a",
        "format": "gguf",
        "quant": "q4",
        "engine": "test-engine",
        "task": "text",
        "license": "MIT",
        "source_revision": revision,
        "weights_subpath": weights.name,
        "engine_args": args,
        "files": [
            {
                "filename": weights.name,
                "source_url": f"https://example.invalid/{revision}/a.gguf",
                "source_sha256": hashlib.sha256(b"weights").hexdigest(),
                "size_bytes": len(b"weights"),
            }
        ],
    }
    (model_dir / "conda-model.json").write_text(json.dumps(pointer))
    engine_path = descriptor(prefix)
    data = json.loads(engine_path.read_text())
    data["serve"] = {"text": data["serve"]["text"]}
    engine_path.write_text(json.dumps(data))
    cm = prefix / "bin" / "cm"
    cm.write_text('#!/bin/sh\nexec "$FAKE_CM_PYTHON" -m conda_model_runtime.cli "$@"\n')
    monkeypatch.setenv("FAKE_CM_PYTHON", sys.executable)
    runtime = Path(__file__).resolve().parents[2] / "runtime"
    monkeypatch.setenv("PYTHONPATH", str(runtime))
    result = subprocess.run(
        [str(cm), "list", "--json"],
        env={**os.environ, "CONDA_MODEL_PREFIX": str(prefix)},
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(result.stdout)["models"][0]["engine_args"] == args
    with pytest.raises(InventoryError, match=r"request model name \(-a\)"):
        render(prefix)


@pytest.mark.posix(reason="the cm fixture is a POSIX shell script")
@pytest.mark.parametrize("flag", ["--served-model-name", "--alias", "-a"])
@pytest.mark.parametrize("equals", [False, True], ids=["split", "equals"])
def test_policy_request_model_override_preserved(prefix, tmp_path, flag, equals):
    args = [f"{flag}=custom"] if equals else [flag, "custom"]
    inventory(prefix, [model()])
    path = tmp_path / "policy.yaml"
    path.write_text(yaml.safe_dump({"models": {"a": {"engine_args": args}}}))
    policy = load_policy(path)
    assert [item["model_id"] for item in discover(prefix, policy)["served"]] == ["a"]
    cmd = shlex.split(render(prefix, policy)["models"]["a"]["cmd"])
    assert cmd[-2 - len(args) :] == ["--ctx-size", "1024", *args]


@pytest.mark.parametrize(
    "data",
    [
        {"llama_swap": {"models": {"a": {"cmd": "bad"}}}},
        {"ttl": 1, "llama_swap": {"globalTTL": 2}},
        {"models": {"a": {"engine_args": ["--host=0.0.0.0"]}}},
        {"models": {"a": {"engine_args": ["${PORT}"]}}},
        {"unknown": 1},
    ],
)
def test_policy_rejects_unsafe_values(tmp_path, data):
    path = tmp_path / "policy.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(PolicyError):
        load_policy(path)


def test_duplicate_policy_keys_rejected(tmp_path):
    path = tmp_path / "policy.yaml"
    path.write_text("ttl: 1\nttl: 2\n")
    with pytest.raises(PolicyError):
        load_policy(path)


@pytest.mark.posix(reason="the cm fixture is a POSIX shell script")
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("runtime", "\x00"),
        ("module", "bad-module"),
        ("run", {"decision": "python"}),
        ("run", {"unknown": "python"}),
        ("chat", {"decision": "python"}),
        ("binary", "../server"),
        ("args", ["${BAD}"]),
        ("args", ["${PORT"]),
        ("protocol", "\x00"),
        ("endpoint", "/\x00"),
        ("auth", {"env": "bad-name"}),
        ("auth", {"flag": "x", "env": "X"}),
        ("extra_args", 1),
        ("request_model", ""),
        ("request_model", "${PORT}"),
        ("request_model", "prefix${WEIGHTS}"),
        ("request_model", "\ud800"),
    ],
)
def test_invalid_known_descriptor_fields(prefix, field, value):
    inventory(prefix, [model()])
    path = descriptor(prefix)
    data = json.loads(path.read_text())
    target = (
        data
        if field in {"runtime", "module", "run", "chat"}
        else data["serve"]["decision"]
    )
    target[field] = value
    path.write_text(json.dumps(data))
    with pytest.raises(DescriptorError):
        discover(prefix)


@pytest.mark.posix(reason="the cm fixture is a POSIX shell script")
@pytest.mark.parametrize("request_model", ["${MODEL_ID}", "${WEIGHTS}", "upstream"])
def test_request_model_render(prefix, request_model):
    inventory(prefix, [model()])
    path = descriptor(prefix)
    data = json.loads(path.read_text())
    data["serve"]["text"]["request_model"] = request_model
    data["future"] = True
    data["serve"]["text"]["future"] = True
    path.write_text(json.dumps(data))
    entry = render(prefix)["models"]["a"]
    expected = {"${MODEL_ID}": None, "${WEIGHTS}": "/weights/a file"}.get(
        request_model, request_model
    )
    assert entry.get("useModelName") == expected


@pytest.mark.posix(reason="the cm fixture is a POSIX shell script")
def test_missing_request_model_is_skipped(prefix):
    inventory(prefix, [model()])
    path = descriptor(prefix)
    data = json.loads(path.read_text())
    del data["serve"]["text"]["request_model"]
    path.write_text(json.dumps(data))
    result = discover(prefix)
    assert not result["served"]
    assert "request_model" in result["skipped"][0]["reason"]


@pytest.mark.posix(reason="the cm fixture is a POSIX shell script")
def test_extra_args_false(prefix, tmp_path):
    inventory(prefix, [model(task="fixed")])
    path = tmp_path / "policy.yaml"
    path.write_text("models:\n  a:\n    engine_args: [--threads, '4']\n")
    result = discover(prefix, load_policy(path))
    assert "does not accept" in result["skipped"][0]["reason"]


@pytest.mark.posix(reason="the cm fixture is a POSIX shell script")
def test_missing_descriptor(prefix):
    inventory(prefix, [model()])
    descriptor(prefix).unlink()
    with pytest.raises(DescriptorError):
        discover(prefix)


@pytest.mark.posix(reason="the cm and server fixtures are POSIX shell scripts")
def test_unknown_macro(prefix):
    inventory(prefix, [model()])
    path = descriptor(prefix)
    data = json.loads(path.read_text())
    data["serve"]["text"]["args"].append("${UNSAFE}")
    path.write_text(json.dumps(data))
    with pytest.raises(DescriptorError):
        render(prefix)


@pytest.mark.posix(reason="the fixture requires POSIX shell and symlinks")
def test_symlink_descriptor_rejected(prefix, tmp_path):
    inventory(prefix, [model()])
    path = descriptor(prefix)
    target = tmp_path / "descriptor.json"
    target.write_text(path.read_text())
    path.unlink()
    os.symlink(target, path)
    with pytest.raises(DescriptorError):
        discover(prefix)


@pytest.mark.posix(reason="the cm fixture is a POSIX shell script")
def test_model_swap_reports_missing_proxy(prefix, tmp_path, monkeypatch):
    inventory(prefix, [])
    app = Path(__file__).resolve().parents[2] / "apps" / "model-swap"
    monkeypatch.setenv("PYTHONPATH", str(app))
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    result = subprocess.run(
        [sys.executable, "-m", "model_swap", "--prefix", str(prefix), "up"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    assert "could not start llama-swap" in result.stderr
    assert "Traceback" not in result.stderr
    assert not list(tmp_path.glob("model-swap-*"))


@pytest.mark.posix(reason="the cm and proxy fixtures are POSIX shell scripts")
@pytest.mark.parametrize("exit_code", [0, 23])
def test_model_swap_propagates_proxy_exit_status(
    prefix, tmp_path, monkeypatch, exit_code
):
    inventory(prefix, [])
    proxy = prefix / "bin" / "llama-swap"
    proxy.write_text(f"#!/bin/sh\nexit {exit_code}\n")
    proxy.chmod(0o755)
    app = Path(__file__).resolve().parents[2] / "apps" / "model-swap"
    monkeypatch.setenv("PYTHONPATH", str(app))
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    result = subprocess.run(
        [sys.executable, "-m", "model_swap", "--prefix", str(prefix), "up"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == exit_code
    assert not list(tmp_path.glob("model-swap-*"))


@pytest.mark.posix(reason="signal forwarding uses POSIX process groups")
def test_supervisor_forwards_signal_received_during_spawn(monkeypatch):
    handlers = {}
    sent = []

    class Child:
        pid = 12345

        def wait(self, timeout=None):
            return 0

        def poll(self):
            return 0

    child = Child()
    monkeypatch.setattr(signal, "getsignal", lambda sig: signal.SIG_DFL)
    monkeypatch.setattr(
        signal, "signal", lambda sig, handler: handlers.update({sig: handler})
    )
    monkeypatch.setattr(os, "killpg", lambda pid, sig: sent.append((pid, sig)))

    def spawn(argv, start_new_session):
        assert start_new_session is True
        handlers[signal.SIGTERM](signal.SIGTERM, None)
        return child

    monkeypatch.setattr(subprocess, "Popen", spawn)
    assert _supervise(["proxy"]) == 128 + signal.SIGTERM
    assert sent == [(child.pid, signal.SIGTERM)]
    assert handlers == {signal.SIGINT: signal.SIG_DFL, signal.SIGTERM: signal.SIG_DFL}


@pytest.mark.posix(reason="signal forwarding uses POSIX process groups")
def test_supervisor_kills_unresponsive_child(monkeypatch):
    handlers = {}
    sent = []
    waits = []

    class Child:
        pid = 12345
        running = True

        def wait(self, timeout=None):
            waits.append(timeout)
            if timeout is not None:
                raise subprocess.TimeoutExpired("proxy", timeout)
            self.running = False
            return -signal.SIGKILL

        def poll(self):
            return None if self.running else -signal.SIGKILL

    child = Child()
    monkeypatch.setattr(signal, "getsignal", lambda sig: signal.SIG_DFL)
    monkeypatch.setattr(
        signal, "signal", lambda sig, handler: handlers.update({sig: handler})
    )
    monkeypatch.setattr(os, "killpg", lambda pid, sig: sent.append((pid, sig)))
    monkeypatch.setattr("model_swap.__main__.time.monotonic", lambda: 0)
    monkeypatch.setattr("model_swap.__main__._SHUTDOWN_TIMEOUT", 0)

    def spawn(argv, start_new_session):
        handlers[signal.SIGTERM](signal.SIGTERM, None)
        return child

    monkeypatch.setattr(subprocess, "Popen", spawn)
    assert _supervise(["proxy"]) == 128 + signal.SIGTERM
    assert sent == [(child.pid, signal.SIGTERM), (child.pid, signal.SIGKILL)]
    assert waits == [0.1, None]
    assert handlers == {signal.SIGINT: signal.SIG_DFL, signal.SIGTERM: signal.SIG_DFL}


@pytest.fixture
def swap_process(prefix, tmp_path, monkeypatch):
    prefix.rename(prefix.with_name("prefix with spaces and 'quote'"))
    prefix = prefix.with_name("prefix with spaces and 'quote'")
    executable = Path(sys.prefix) / "bin" / "llama-swap"
    if not executable.is_file() or not os.access(executable, os.X_OK):
        if os.environ.get("PIXI_ENVIRONMENT_NAME") in {"dev", "compat310", "compat314"}:
            pytest.fail("the development environment must provide llama-swap")
        pytest.skip("llama-swap is not installed")
    version = subprocess.run(
        [str(executable), "-version"], capture_output=True, text=True, check=True
    )
    assert "version: v262 " in version.stdout
    shutil.copy2(executable, prefix / "bin" / "llama-swap")
    server = prefix / "bin" / "server"
    server.write_text(
        '#!/bin/sh\nexec "$FAKE_SERVER_PYTHON" "$FAKE_SERVER_SCRIPT" "$@"\n'
    )
    script = tmp_path / "stub-server.py"
    script.write_text(_FAKE_SERVER)
    record = tmp_path / "server-record"
    record.mkdir()
    monkeypatch.setenv("FAKE_SERVER_PYTHON", sys.executable)
    monkeypatch.setenv("FAKE_SERVER_SCRIPT", str(script))
    monkeypatch.setenv("FAKE_SERVER_RECORD", str(record))
    monkeypatch.delenv("CONDA_MODEL_PREFIX", raising=False)
    monkeypatch.delenv("CONDA_MODEL_CACHE", raising=False)
    app = Path(__file__).resolve().parents[2] / "apps" / "model-swap"
    monkeypatch.setenv("PYTHONPATH", str(app))
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    inventory(
        prefix,
        [
            model("a", weights_path=str(tmp_path / "model a.gguf")),
            model("b", weights_path=str(tmp_path / "model b.gguf")),
        ],
    )

    @contextmanager
    def start(request_model="${MODEL_ID}"):
        data = json.loads(descriptor(prefix).read_text())
        data["serve"]["text"]["request_model"] = request_model
        descriptor(prefix).write_text(json.dumps(data))
        monkeypatch.setenv(
            "FAKE_REQUEST_MODEL", "weights" if request_model == "${WEIGHTS}" else "id"
        )
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            upstream_port = sock.getsockname()[1]
        policy_file = tmp_path / "test-policy.yaml"
        policy_file.write_text(
            yaml.safe_dump({"llama_swap": {"startPort": upstream_port}})
        )
        logfile = tmp_path / "swap.log"
        with logfile.open("w+") as log:
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "model_swap",
                    "--prefix",
                    str(prefix),
                    "up",
                    "--policy",
                    str(policy_file),
                    "--listen",
                    f"127.0.0.1:{port}",
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                yield process, f"http://127.0.0.1:{port}", record, tmp_path
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait(timeout=5)
                log.flush()
                log.seek(0)
                output = log.read()
                for path in record.glob("*.json"):
                    if not path.with_suffix(".done").exists():
                        pid = json.loads(path.read_text())["pid"]
                        with suppress(ProcessLookupError):
                            os.kill(pid, signal.SIGKILL)
                print(output, file=sys.stderr)

    return start


def _request(url, model_id=None):
    if model_id is None:
        request = Request(url)
    else:
        body = json.dumps(
            {"model": model_id, "messages": [{"role": "user", "content": "hi"}]}
        ).encode()
        request = Request(url, data=body, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=10) as response:
        return json.load(response)


def _wait_for_proxy(process, url):
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        if process.poll() is not None:
            pytest.fail(f"model-swap exited before readiness: {process.returncode}")
        try:
            return _request(url + "/running")
        except URLError:
            time.sleep(0.05)
    pytest.fail("model-swap did not become ready")


def _wait_for_exit(pid):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.05)
    pytest.fail(f"child process {pid} survived shutdown")


@pytest.mark.posix(reason="signal forwarding uses POSIX process groups")
def test_supervisor_stops_nonresponsive_process_and_removes_config(
    prefix, tmp_path, monkeypatch
):
    inventory(prefix, [])
    pid_path = tmp_path / "stubborn.pid"
    proxy = prefix / "bin" / "llama-swap"
    proxy.write_text(
        '#!/bin/sh\ntrap "" TERM INT\nprintf "%s" "$$" > "$STUBBORN_PID"\n'
        "while :; do sleep 1; done\n"
    )
    proxy.chmod(0o755)
    monkeypatch.setenv("STUBBORN_PID", str(pid_path))
    app = Path(__file__).resolve().parents[2] / "apps" / "model-swap"
    monkeypatch.setenv("PYTHONPATH", str(app))
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    code = (
        "import model_swap.__main__ as app; "
        "app._SHUTDOWN_TIMEOUT = 0.2; raise SystemExit(app.main())"
    )
    process = subprocess.Popen(
        [sys.executable, "-c", code, "--prefix", str(prefix), "up"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    pid = None
    try:
        deadline = time.monotonic() + 10
        while not pid_path.exists() and time.monotonic() < deadline:
            assert process.poll() is None
            time.sleep(0.05)
        assert pid_path.exists()
        pid = int(pid_path.read_text())
        assert list(tmp_path.glob("model-swap-*/config.yaml"))
        process.send_signal(signal.SIGTERM)
        assert process.wait(timeout=5) == 128 + signal.SIGTERM
        _wait_for_exit(pid)
        assert not list(tmp_path.glob("model-swap-*"))
    finally:
        if process.poll() is None:
            process.send_signal(signal.SIGTERM)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                if pid is not None:
                    with suppress(ProcessLookupError):
                        os.killpg(pid, signal.SIGKILL)
                process.kill()
                process.wait(timeout=5)
        process.communicate(timeout=5)


@pytest.mark.posix(reason="llama-swap and its fake server require POSIX")
@pytest.mark.parametrize(
    "stop_signal", [signal.SIGTERM, signal.SIGINT], ids=["term", "interrupt"]
)
@pytest.mark.parametrize(
    "request_model", ["${MODEL_ID}", "${WEIGHTS}"], ids=["passthrough", "rewrite"]
)
def test_real_llama_swap_swaps_and_stops(swap_process, stop_signal, request_model):
    with swap_process(request_model) as (process, url, record, tmp_path):
        assert _wait_for_proxy(process, url)["running"] == []
        configs = list(tmp_path.glob("model-swap-*/config.yaml"))
        assert len(configs) == 1
        for name in ("a", "b"):
            response = _request(url + "/v1/chat/completions", name)
            assert response["choices"][0]["message"]["content"] == f"model {name}"
            running = _request(url + "/running")["running"]
            assert [(item["model"], item["state"]) for item in running] == [
                (name, "ready")
            ]
            args = json.loads((record / f"model {name}.json").read_text())
            assert args["extra"] == ["--ctx-size", "1024"]
            if name == "b":
                assert int((record / "model a.signal").read_text()) == signal.SIGTERM
                _wait_for_exit(json.loads((record / "model a.json").read_text())["pid"])
        pid = json.loads((record / "model b.json").read_text())["pid"]
        process.send_signal(stop_signal)
        assert process.wait(timeout=15) == 128 + stop_signal
        assert int((record / "model b.signal").read_text()) == signal.SIGTERM
        _wait_for_exit(pid)
        with pytest.raises(URLError):
            _request(url + "/running")
        assert not configs[0].parent.exists()
