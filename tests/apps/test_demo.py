"""The demo must not report success when its prerequisites are missing."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("bash") is None,
    reason="recording checks require POSIX Bash, not the Windows WSL shim",
)
def test_demo_requires_preparation_before_recording(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    script = tmp_path / "demos" / "demo.sh"
    script.parent.mkdir()
    shutil.copyfile(root / "demos" / "demo.sh", script)
    result = subprocess.run(
        ["bash", str(script), "application"], capture_output=True, text=True
    )
    assert result.returncode != 0
    assert "demo-prepare" in result.stderr
