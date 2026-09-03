"""A model-specific application that reuses the conda-model runtime."""

from __future__ import annotations

import sys

from conda_model_runtime import cli

MODEL_ID = "qwen2.5-0.5b"
INSTRUCTION = (
    "You are a concise summarizer. Summarize the following text in 1-2 sentences."
)
USAGE = 'usage: doc-summarizer "text to summarize"   (or pipe text on stdin)'


def main(argv: list[str] | None = None) -> int:
    """Summarize arguments or standard input with the packaged model."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ("-h", "--help"):
        print(USAGE)
        return 0

    text = " ".join(argv) if argv else sys.stdin.read()
    text = text.strip()
    if not text:
        print(USAGE, file=sys.stderr)
        return 2

    return cli.main(["run", MODEL_ID, f"{INSTRUCTION}\n\n{text}"])
