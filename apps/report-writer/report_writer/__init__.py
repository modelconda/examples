"""Write a report using the installed model and shared runtime."""

from __future__ import annotations

import sys

from conda_model_runtime import cli

MODEL_ID = "gemma-2-27b"
INSTRUCTION = (
    "You are a technical writer. Write a short report from the following notes."
)
USAGE = 'usage: report-writer "notes to summarize"   (or pipe notes on stdin)'


def main(argv: list[str] | None = None) -> int:
    """Read notes and preserve the runtime's diagnostics and exit status."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ("-h", "--help"):
        print(USAGE)
        return 0

    text = (" ".join(argv) if argv else sys.stdin.read()).strip()
    if not text:
        print(USAGE, file=sys.stderr)
        return 2

    return cli.main(["run", MODEL_ID, f"{INSTRUCTION}\n\n{text}"])
