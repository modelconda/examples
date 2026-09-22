from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from typing import Any, NoReturn


@pytest.fixture
def embedding_server(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> tuple[ModuleType, Any]:
    # Starting and stopping the server does not use the optional vector operations.
    for name in ("faiss", "numpy"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    path = Path(__file__).resolve().parent.parent / "apps" / "notes-qa" / "app.py"
    spec = importlib.util.spec_from_file_location("notes_qa", path)
    app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)
    monkeypatch.setattr(app, "_free_port", lambda: 12345)
    executable = tmp_path / "bin" / "llama-server"
    executable.parent.mkdir()
    executable.touch()
    return app, app._EmbeddingServer(str(tmp_path), "model.gguf")


@pytest.fixture
def server_process(
    monkeypatch: pytest.MonkeyPatch,
    embedding_server: tuple[ModuleType, Any],
    request: pytest.FixtureRequest,
) -> tuple[Any, list[str | tuple[str, float | None]], bool]:
    app, _ = embedding_server
    stubborn = request.param
    calls = []

    class Process:
        running = True

        def poll(self) -> int | None:
            return None if self.running else 0

        def terminate(self) -> None:
            calls.append("terminate")
            if not stubborn:
                self.running = False

        def wait(self, timeout: float | None = None) -> int:
            calls.append(("wait", timeout))
            if self.running:
                raise subprocess.TimeoutExpired("llama-server", timeout)
            return 0

        def kill(self) -> None:
            calls.append("kill")
            self.running = False

    process = Process()
    monkeypatch.setattr(app.subprocess, "Popen", lambda *args, **kwargs: process)
    return process, calls, stubborn


@pytest.mark.parametrize(
    "server_process", [False, True], indirect=True, ids=["terminate", "kill"]
)
@pytest.mark.parametrize("failure", ["timeout", "interrupt"])
def test_server_startup_failure_stops_and_reaps_process(
    embedding_server: tuple[ModuleType, Any],
    server_process: tuple[Any, list[str | tuple[str, float | None]], bool],
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    app, server = embedding_server
    process, calls, stubborn = server_process
    if failure == "timeout":
        monkeypatch.setattr(app, "SERVER_BOOT_TIMEOUT", 0)
        expected = RuntimeError
    else:

        def interrupt(*args: object, **kwargs: object) -> NoReturn:
            raise KeyboardInterrupt

        monkeypatch.setattr(app.urllib.request, "urlopen", interrupt)
        expected = KeyboardInterrupt

    with pytest.raises(expected):
        with server:
            pytest.fail("server startup should fail")

    assert process.running is False
    expected_calls = ["terminate", ("wait", 10)]
    if stubborn:
        expected_calls.extend(("kill", ("wait", None)))
    assert calls == expected_calls
