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
    path = Path(__file__).resolve().parents[2] / "apps" / "notes-qa" / "app.py"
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
        expected = app.EmbeddingServerError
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


@pytest.fixture
def app(embedding_server: tuple[ModuleType, Any]) -> ModuleType:
    return embedding_server[0]


@pytest.mark.parametrize(
    "index,chunks", [(True, None), (False, "[]"), (True, "[]"), (True, "[")]
)
def test_incomplete_store_refuses_to_load(app, tmp_path, monkeypatch, index, chunks):
    from types import SimpleNamespace

    assert app._load_store(str(tmp_path)) == (None, [])
    if index:
        (tmp_path / "index.faiss").touch()
    if chunks is not None:
        (tmp_path / "chunks.json").write_text(chunks)
    monkeypatch.setattr(
        app.faiss, "read_index", lambda _: SimpleNamespace(ntotal=1), raising=False
    )
    with pytest.raises(app.NotesQaError, match="notes-qa index"):
        app._load_store(str(tmp_path))


def test_binary_file_with_text_extension_is_skipped(
    app: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "notes.txt"
    path.write_bytes(b"%PDF-1.4\n\x00\x01binary")

    assert app._read_document(str(path)) is None
    assert "binary content, not text" in capsys.readouterr().err


def test_text_is_cleaned_of_control_characters(app: ModuleType, tmp_path: Path) -> None:
    path = tmp_path / "notes.md"
    # Bytes, not write_text: Windows text mode would turn each "\n" into "\r\n".
    path.write_bytes(b"tab\there\r\nbell\x07 and form\x0cfeed\n")

    assert app._read_document(str(path)) == "tab\there\r\nbell and formfeed\n"


def test_pdf_text_is_cleaned_of_nul(
    app: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(app, "_read_pdf", lambda path: "Quarterly\x00 report")

    assert app._read_document("report.pdf") == "Quarterly report"


def test_ask_on_stale_binary_store_names_files_and_fix(
    app: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class Index:
        ntotal = 2

        def search(
            self, qvec: object, k: int
        ) -> tuple[list[list[float]], list[list[int]]]:
            return [[1.0, 0.5]], [[0, 1]]

    meta = [
        {"source": "/docs/report.pdf", "text": "%PDF-1.4\x00garbage"},
        {
            "source": "/docs/notes.md",
            "text": "The platform team owns the build pipeline.",
        },
    ]
    monkeypatch.setattr(app, "_load_store", lambda store: (Index(), meta))
    monkeypatch.setattr(app, "_ensure_weights", lambda prefix, model_id: __file__)

    class Server:
        def __init__(self, *args: object) -> None:
            pass

        def __enter__(self) -> Server:
            return self

        def __exit__(self, *exc: object) -> None:
            pass

        def embed(self, texts: list[str]) -> list[list[float]]:
            return [[0.0]]

    monkeypatch.setattr(app, "_EmbeddingServer", Server)
    monkeypatch.setattr(
        app.dispatch, "_run_llamacpp", lambda *a: pytest.fail("must not generate")
    )
    store = str(tmp_path / ".notes-qa")
    monkeypatch.setenv("NOTES_QA_STORE", store)

    with pytest.raises(app.StaleStoreError) as excinfo:
        app.cmd_ask(["Who owns the build pipeline?"])
    assert excinfo.value.sources == ["/docs/report.pdf"]
    assert f"Delete {store}" in str(excinfo.value)


def test_main_reports_notes_qa_errors_without_traceback(
    app: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail(argv: list[str]) -> int:
        raise app.StaleStoreError("/store", ["/docs/report.pdf"])

    monkeypatch.setitem(app._COMMANDS, "ask", fail)

    assert app.main(["ask", "q"]) == 1
    err = capsys.readouterr().err
    assert "holds binary data" in err
    assert "Traceback" not in err
