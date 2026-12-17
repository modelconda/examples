#!/usr/bin/env python
"""notes-qa -- a tiny local RAG tool that ships its whole stack as conda dependencies.

This is the APPLICATION half of the `notes-qa` consumer package. Everything it needs arrives in the
ONE solve that `conda install notes-qa` runs:

  - bge-small-en        the EMBEDDING model (retrieval)     -- our channel, pinned + sha256-verified
  - qwen2.5-0.5b        the CHAT model (generation)         -- our channel
  - llamacpp-engine     ONE engine (real llama.cpp)         -- pkgs/main, serves both models
  - faiss-cpu           the vector store                    -- pkgs/main, an ordinary conda edge

SCOPE, on purpose: this is APPLICATION code, not runtime/plugin code. The conda-model runtime and
plugin stay "one thing per engine" -- their `run`/`chat`/`serve` verbs each hand off a single model
to a single native binary and reimplement nothing (see runtime/conda_model_core/dispatch.py). RAG
is a PIPELINE over two models plus an index, so its orchestration lives HERE, in the package that
declares that pipeline as its dependency graph -- not in the shared runtime.

The embedding step is the one genuinely awkward piece: current llama.cpp on pkgs/main ships no
`llama-embedding` CLI -- embeddings are only available from `llama-server --embeddings`. Rather than
teach the runtime a long-lived daemon verb (which would cross the no-daemon scope line the project
argues for), THIS app owns a TRANSIENT server: it boots `llama-server` on a private loopback port,
drains the embeddings it needs, and kills it within the single `notes-qa` invocation. That is
ordinary application subprocess management, not a daemon the user runs and maintains.

Weights are materialized lazily by the shared runtime (`ensure_weights`, check-first + idempotent)
and generation is delegated to llama.cpp's own binary via the runtime's `_run_llamacpp` -- so this
app reimplements neither fetching nor inference; it only wires retrieval to generation.

Usage:
  notes-qa index <file-or-dir> [<file-or-dir> ...]   # embed docs -> build/refresh the vector store
  notes-qa ask "your question"                        # retrieve top-k chunks -> answer with the chat model
  notes-qa status                                     # show where the store lives and how many chunks

The store lives at $NOTES_QA_STORE (default ./.notes-qa): `index.faiss` + `chunks.json`.
"""

from __future__ import annotations

import glob
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

import faiss  # from pkgs/main (faiss-cpu); brings numpy with it
import numpy as np

# The runtime is in the same env (llamacpp-engine -> conda-model-core), so we import its fetch +
# generation primitives directly rather than reimplementing them. This is the same "single-source the
# mechanism" move the plugin makes (plugin/conda_model/fetch.py re-exports the runtime's).
from conda_model_core import dispatch
from conda_model_core.ensure import ensure_weights
from conda_model_core.exceptions import (
    InvalidPromptError,
    ModelMaterializationError,
    PointerValidationError,
)

EMBED_MODEL_ID = (
    "bge-small-en"  # retrieval model_id (see build_channel.build_model_pkg)
)
CHAT_MODEL_ID = "qwen2.5-0.5b"  # generation model_id
CHUNK_CHARS = 800  # ~paragraph-sized windows; small models have small context
CHUNK_OVERLAP = 120  # carry a little context across a hard split
TOP_K = 4  # chunks stuffed into the answer prompt
SERVER_BOOT_TIMEOUT = (
    120  # seconds to wait for llama-server to load the embedding model
)
MSG = "notes-qa"

TEXT_EXTS = (".txt", ".md", ".markdown", ".rst", ".text")  # read as UTF-8 text
PDF_EXTS = (".pdf",)  # extracted via pypdf (pkgs/main)
SUPPORTED_EXTS = TEXT_EXTS + PDF_EXTS
BINARY_SNIFF_BYTES = (
    8192  # a NUL in the first 8 KiB marks a "text" file as binary (git's rule)
)

# C0 control characters other than tab, newline, and carriage return. They carry no meaning for
# retrieval, and a NUL cannot be passed to llama.cpp on its argv.
_CONTROL_CHARS = {c: None for c in range(0x20) if chr(c) not in "\t\n\r"}


class NotesQaError(Exception):
    """Base for every expected notes-qa failure. The message is shown to the user as-is."""


class EmbeddingServerError(NotesQaError):
    """The transient llama-server could not be started or did not answer an embeddings request."""


class StaleStoreError(NotesQaError):
    """The store holds chunks that cannot be sent to the chat model (binary data from an old index)."""

    def __init__(self, store: str, sources: list[str]) -> None:
        self.store = store
        self.sources = sources
        listed = "\n".join(f"    - {s}" for s in sources)
        super().__init__(
            f"{MSG}: the store at {store} holds binary data, not text, from:\n{listed}\n"
            "  It was likely indexed by an older notes-qa that read these files as raw bytes.\n"
            f"  Delete {store} and run `notes-qa index` again."
        )


def _err(msg: str) -> None:
    print(msg, file=sys.stderr)


def _clean_text(text: str) -> str:
    """Drop control characters (including NUL) that extraction or a stray byte can leave behind."""
    return text.translate(_CONTROL_CHARS)


def _self_prefix() -> str:
    """The install prefix. The bin/notes-qa launcher exports CONDA_MODEL_PREFIX (it knows the true
    prefix from its own $PREFIX/bin location); fall back to walking up from this file if run directly."""
    env = os.environ.get("CONDA_MODEL_PREFIX")
    if env:
        return env
    # <prefix>/share/notes-qa/app.py -> three dirnames to <prefix>.
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _store_dir() -> str:
    return os.environ.get("NOTES_QA_STORE") or os.path.join(os.getcwd(), ".notes-qa")


def _pointer_path(prefix: str, model_id: str) -> str:
    return os.path.join(prefix, "share", "conda-model", model_id, "conda-model.json")


def _ensure_weights(prefix: str, model_id: str) -> str:
    """Materialize a model's weights via the shared runtime and return the absolute path (idempotent)."""
    ptr = _pointer_path(prefix, model_id)
    if not os.path.isfile(ptr):
        _err(f"{MSG}: no pointer for {model_id} at {ptr}")
        _err(
            f"  is {model_id} installed? `conda install notes-qa` pulls it as a dependency."
        )
        return ""
    try:
        return ensure_weights(ptr, prefix)
    except (PointerValidationError, ModelMaterializationError, OSError) as exc:
        _err(f"{MSG}: failed to materialize weights for {model_id}: {exc}")
        return ""


# --------------------------------------------------------------------------------------------------
# Embedding via a TRANSIENT llama-server (--embeddings). Owned start-to-kill within one invocation.


def _free_port() -> int:
    """Grab a free loopback port. Small TOCTOU window (we close before llama-server binds), acceptable
    for a local one-shot tool."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _EmbeddingServer:
    """Context manager around `llama-server --embeddings`: boot on a private port, wait until healthy,
    hand back the base URL, and ALWAYS terminate on exit. This is the app owning a transient
    subprocess -- not a daemon lifecycle the runtime exposes as a verb."""

    def __init__(self, prefix: str, weights: str):
        self.prefix = prefix
        self.weights = weights
        self.port = _free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        self.proc: subprocess.Popen | None = None

    def __enter__(self) -> _EmbeddingServer:
        server = os.path.join(self.prefix, "bin", "llama-server")
        if not os.path.isfile(server):
            raise EmbeddingServerError(
                f"{MSG}: llama-server not found at {server}\n"
                "  the engine (llamacpp-engine -> llama.cpp) is not installed in this environment."
            )
        argv = [
            server,
            "-m",
            self.weights,
            "--embeddings",
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
        ]
        _err(
            f"{MSG}: starting embedding server on {self.base} (llama-server --embeddings)"
        )
        # Inherit stderr so llama.cpp's own load logs pass through untouched (native-engine output is
        # not ours to reformat); its stdout is just request logging, which we drop.
        try:
            self.proc = subprocess.Popen(argv, stdout=subprocess.DEVNULL)
        except OSError as exc:
            raise EmbeddingServerError(
                f"{MSG}: could not start llama-server: {exc}"
            ) from exc
        healthy = False
        try:
            self._wait_healthy()
            healthy = True
        finally:
            # Startup failed (timeout, early exit, Ctrl-C): reap the server before the error propagates.
            if not healthy:
                self._stop()
        return self

    def _wait_healthy(self) -> None:
        deadline = time.monotonic() + SERVER_BOOT_TIMEOUT
        health = f"{self.base}/health"
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise EmbeddingServerError(
                    f"{MSG}: embedding server exited early (rc={self.proc.returncode})"
                )
            try:
                with urllib.request.urlopen(health, timeout=2) as resp:
                    if resp.status == 200:
                        return
            except (urllib.error.URLError, OSError):
                pass  # not up yet (connection refused) or still loading (503) -> keep polling
            time.sleep(0.5)
        raise EmbeddingServerError(
            f"{MSG}: embedding server did not become healthy within {SERVER_BOOT_TIMEOUT}s"
        )

    def embed(self, texts: list[str]) -> np.ndarray:
        """POST to the OpenAI-compatible /v1/embeddings endpoint; return L2-normalized float32 vectors
        (so a flat inner-product index computes cosine similarity)."""
        payload = json.dumps({"input": texts, "model": EMBED_MODEL_ID}).encode()
        req = urllib.request.Request(
            f"{self.base}/v1/embeddings",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                body = json.load(resp)
        except (urllib.error.URLError, OSError) as exc:  # HTTPError is a URLError
            raise EmbeddingServerError(
                f"{MSG}: embeddings request failed: {exc}"
            ) from exc
        except json.JSONDecodeError as exc:
            raise EmbeddingServerError(
                f"{MSG}: embedding server returned invalid JSON ({exc.msg})"
            ) from exc
        try:
            # OpenAI shape preserves input order in `data`; sort by index to be safe.
            rows = sorted(body["data"], key=lambda d: d.get("index", 0))
            embeddings = [r["embedding"] for r in rows]
        except (KeyError, TypeError, AttributeError) as exc:
            raise EmbeddingServerError(
                f"{MSG}: embedding server response is missing data[].embedding"
            ) from exc
        if len(embeddings) != len(texts):
            raise EmbeddingServerError(
                f"{MSG}: embedding server returned {len(embeddings)} vector(s) for {len(texts)} input(s)"
            )
        vecs = np.asarray(embeddings, dtype="float32")
        faiss.normalize_L2(vecs)
        return vecs

    def __exit__(self, *exc: object) -> None:
        self._stop()

    def _stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()


# --------------------------------------------------------------------------------------------------
# Chunking + store I/O


def _iter_input_files(paths: list[str]):
    """Expand each arg into indexable files (text/markdown + PDF).

    A DIRECTORY walks recursively and keeps only SUPPORTED_EXTS. A directly-named FILE is also held to
    SUPPORTED_EXTS -- so a stray `.pdf` is now extracted (below), and an unsupported binary (e.g. a
    `.docx`) gets an honest skip rather than being read as mojibake and embedded as garbage."""
    for p in paths:
        if os.path.isdir(p):
            for f in sorted(glob.glob(os.path.join(p, "**", "*"), recursive=True)):
                if os.path.isfile(f) and f.lower().endswith(SUPPORTED_EXTS):
                    yield f
        elif os.path.isfile(p):
            if p.lower().endswith(SUPPORTED_EXTS):
                yield p
            else:
                _err(
                    f"{MSG}: skipping {p} (unsupported type; index {', '.join(SUPPORTED_EXTS)})"
                )
        else:
            _err(f"{MSG}: skipping {p} (not a file or directory)")


def _read_pdf(path: str) -> str:
    """Extract text from a PDF with pypdf (pkgs/main, pure-Python -> installs on every FAISS_SUBDIR).

    Imported LAZILY so a text-only index run never pays the import, and so a missing pypdf produces a
    clear message rather than a startup ImportError. Page text is joined with blank lines; a
    scanned/image-only PDF yields little or nothing (no OCR here, by design) -- the caller's
    empty-chunk guard reports it."""
    try:
        from pypdf import PdfReader
        from pypdf.errors import DependencyError, PyPdfError
    except ImportError:
        _err(
            f"{MSG}: cannot read {path}: pypdf is not installed "
            f"(it is a dependency of notes-qa; reinstall the package)."
        )
        return ""
    try:
        reader = PdfReader(path)
        return "\n\n".join((page.extract_text() or "") for page in reader.pages)
    except (
        PyPdfError
    ) as exc:  # malformed, truncated, or encrypted (FileNotDecryptedError) PDFs
        _err(f"{MSG}: could not extract text from {path} ({type(exc).__name__}: {exc})")
        return ""
    except (
        DependencyError
    ) as exc:  # e.g. an AES-encrypted PDF needs the optional cryptography lib
        _err(f"{MSG}: could not decrypt {path} ({exc})")
        return ""
    except OSError as exc:
        _err(f"{MSG}: could not read {path} ({exc})")
        return ""


def _read_text(path: str) -> str | None:
    """Read a text/markdown file as UTF-8. A file with a NUL in its first bytes is binary whatever
    its extension says: skip it with a message rather than embed raw bytes as "text"."""
    try:
        with open(path, "rb") as fh:
            data = fh.read()
    except OSError as exc:
        _err(f"{MSG}: could not read {path} ({exc})")
        return None
    if b"\x00" in data[:BINARY_SNIFF_BYTES]:
        _err(f"{MSG}: skipping {path} (binary content, not text)")
        return None
    return data.decode("utf-8", errors="replace")


def _read_document(path: str) -> str | None:
    """Read one input file to plain text. PDF -> pypdf extraction; everything else -> UTF-8 text.
    Control characters (including NUL) are stripped so every chunk can reach the chat model.
    Returns None on an unreadable or binary file (already reported) so the caller can skip it."""
    text = _read_pdf(path) if path.lower().endswith(PDF_EXTS) else _read_text(path)
    return None if text is None else _clean_text(text)


def _chunk(text: str) -> list[str]:
    """Fixed-width character windows with a little overlap. Deliberately simple -- the point is the
    dependency graph, not a state-of-the-art splitter."""
    text = text.strip()
    if not text:
        return []
    step = max(1, CHUNK_CHARS - CHUNK_OVERLAP)
    return [text[i : i + CHUNK_CHARS] for i in range(0, len(text), step)]


def _load_store(store: str):
    idx_path = os.path.join(store, "index.faiss")
    meta_path = os.path.join(store, "chunks.json")
    if not os.path.exists(idx_path) and not os.path.exists(meta_path):
        return None, []
    rebuild = f"{MSG}: incomplete store at {store}. Move it aside and run `notes-qa index` again."
    if not (os.path.isfile(idx_path) and os.path.isfile(meta_path)):
        raise NotesQaError(rebuild)
    try:
        index = faiss.read_index(idx_path)
        with open(meta_path) as fh:
            meta = json.load(fh)
    except (RuntimeError, ValueError, OSError) as exc:
        raise NotesQaError(f"{rebuild} ({exc})") from exc
    if not isinstance(meta, list) or len(meta) != index.ntotal:
        raise NotesQaError(rebuild)
    return index, meta


def _save_store(store: str, index, meta: list[dict]) -> None:
    os.makedirs(store, exist_ok=True)
    faiss.write_index(index, os.path.join(store, "index.faiss"))
    with open(os.path.join(store, "chunks.json"), "w") as fh:
        json.dump(meta, fh, indent=2)


# --------------------------------------------------------------------------------------------------
# Commands


def cmd_index(argv: list[str]) -> int:
    if not argv:
        _err("usage: notes-qa index <file-or-dir> [<file-or-dir> ...]")
        return 2
    prefix = _self_prefix()
    store = _store_dir()

    # Gather + chunk first, so we boot the embedding server only if there is real work to do.
    new_meta: list[dict] = []
    for path in _iter_input_files(argv):
        content = _read_document(
            path
        )  # PDF -> pypdf; text -> UTF-8. None on unreadable (reported).
        if content is None:
            continue
        for chunk in _chunk(content):
            new_meta.append({"source": os.path.abspath(path), "text": chunk})
    if not new_meta:
        _err(f"{MSG}: no text chunks found in the given inputs")
        return 1

    index, meta = _load_store(store)
    weights = _ensure_weights(prefix, EMBED_MODEL_ID)
    if not weights or not os.path.isfile(weights):
        return 1

    with _EmbeddingServer(prefix, weights) as srv:
        _err(
            f"{MSG}: embedding {len(new_meta)} chunk(s) from {len(set(m['source'] for m in new_meta))} file(s)"
        )
        vecs = srv.embed([m["text"] for m in new_meta])

    if index is None:
        index = faiss.IndexFlatIP(
            vecs.shape[1]
        )  # inner product on normalized vecs == cosine
    elif index.d != vecs.shape[1]:
        _err(
            f"{MSG}: existing store has dim {index.d} but new vectors are {vecs.shape[1]} -- "
            f"delete {store} to rebuild"
        )
        return 1
    index.add(vecs)
    meta.extend(new_meta)
    _save_store(store, index, meta)
    print(
        f"{MSG}: indexed {len(new_meta)} chunk(s); store now holds {index.ntotal} (at {store})"
    )
    return 0


def cmd_ask(argv: list[str]) -> int:
    if not argv:
        _err('usage: notes-qa ask "your question"')
        return 2
    question = " ".join(argv).strip()
    prefix = _self_prefix()
    store = _store_dir()

    index, meta = _load_store(store)
    if index is None or not meta:
        _err(f"{MSG}: no index at {store} -- run `notes-qa index <files>` first")
        return 1

    embed_weights = _ensure_weights(prefix, EMBED_MODEL_ID)
    if not embed_weights or not os.path.isfile(embed_weights):
        return 1

    with _EmbeddingServer(prefix, embed_weights) as srv:
        qvec = srv.embed([question])
    k = min(TOP_K, index.ntotal)
    scores, ids = index.search(qvec, k)
    hits = [meta[i] for i in ids[0] if 0 <= i < len(meta)]
    if not hits:
        _err(f"{MSG}: nothing retrieved")
        return 1
    # Text is cleaned at index time now, but a store built by an older notes-qa can hold raw file
    # bytes. Name the files and the fix rather than send binary to the chat model.
    stale = sorted({h["source"] for h in hits if "\x00" in h["text"]})
    if stale:
        raise StaleStoreError(store, stale)

    context = "\n\n".join(f"[{j + 1}] {h['text']}" for j, h in enumerate(hits))
    prompt = (
        "You are a helpful assistant. Answer the QUESTION using ONLY the CONTEXT below. "
        "If the context does not contain the answer, say you don't know.\n\n"
        f"CONTEXT:\n{context}\n\nQUESTION: {question}\n\nANSWER:"
    )

    chat_weights = _ensure_weights(prefix, CHAT_MODEL_ID)
    if not chat_weights or not os.path.isfile(chat_weights):
        return 1

    srcs = sorted(set(h["source"] for h in hits))
    _err(
        f"{MSG}: retrieved {len(hits)} chunk(s) from {len(srcs)} file(s); generating with {CHAT_MODEL_ID}"
    )
    # Delegate generation to llama.cpp's own binary via the shared runtime -- no reimplemented inference.
    try:
        return dispatch._run_llamacpp(prefix, chat_weights, prompt)
    except InvalidPromptError as exc:
        _err(f"{MSG}: cannot ask {CHAT_MODEL_ID}: {exc}")
        return 1


def cmd_status(argv: list[str]) -> int:
    store = _store_dir()
    index, meta = _load_store(store)
    if index is None:
        print(
            f"{MSG}: no store at {store} (run `notes-qa index <files>` to create one)"
        )
        return 0
    srcs = sorted(set(m["source"] for m in meta))
    print(f"{MSG}: store at {store}")
    print(f"  chunks: {index.ntotal}   dim: {index.d}   files: {len(srcs)}")
    for s in srcs:
        print(f"    - {s}")
    return 0


_COMMANDS = {"index": cmd_index, "ask": cmd_ask, "status": cmd_status}


def main(argv: list[str]) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        _err(__doc__.strip())
        return 0 if argv else 2
    cmd = _COMMANDS.get(argv[0])
    if cmd is None:
        _err(f"{MSG}: unknown command {argv[0]!r} (expected: index, ask, status)")
        return 2
    try:
        return cmd(argv[1:])
    except NotesQaError as exc:
        _err(str(exc))
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
