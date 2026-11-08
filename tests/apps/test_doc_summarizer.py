from __future__ import annotations

import io

import doc_summarizer


def test_doc_summarizer_reuses_runtime_cli(monkeypatch):
    called = []
    monkeypatch.setattr(
        doc_summarizer.cli, "main", lambda argv: called.append(argv) or 0
    )

    assert doc_summarizer.main(["A", "short", "document."]) == 0
    assert called == [
        [
            "run",
            doc_summarizer.MODEL_ID,
            f"{doc_summarizer.INSTRUCTION}\n\nA short document.",
        ]
    ]


def test_doc_summarizer_reads_standard_input(monkeypatch):
    called = []
    monkeypatch.setattr(doc_summarizer.sys, "stdin", io.StringIO("Piped text.\n"))
    monkeypatch.setattr(
        doc_summarizer.cli, "main", lambda argv: called.append(argv) or 0
    )

    assert doc_summarizer.main([]) == 0
    assert called[0][2].endswith("\n\nPiped text.")


def test_doc_summarizer_rejects_empty_input(monkeypatch, capsys):
    monkeypatch.setattr(doc_summarizer.sys, "stdin", io.StringIO(""))

    assert doc_summarizer.main([]) == 2
    assert doc_summarizer.USAGE in capsys.readouterr().err


def test_doc_summarizer_help_does_not_run_model(monkeypatch, capsys):
    monkeypatch.setattr(
        doc_summarizer.cli,
        "main",
        lambda argv: (_ for _ in ()).throw(AssertionError(argv)),
    )

    assert doc_summarizer.main(["--help"]) == 0
    assert doc_summarizer.USAGE in capsys.readouterr().out
