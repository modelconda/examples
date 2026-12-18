"""The demo script must refuse to run outside the pixi `demo` environment."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("bash") is None,
    reason="recording checks require POSIX Bash, not the Windows WSL shim",
)
def test_demo_requires_the_demo_environment(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    script = tmp_path / "demos" / "demo.sh"
    script.parent.mkdir()
    shutil.copyfile(root / "demos" / "demo.sh", script)
    result = subprocess.run(
        ["bash", str(script), "prepare"],
        capture_output=True,
        text=True,
        env={"PATH": os.defpath},
    )
    assert result.returncode != 0
    assert "pixi run --locked -e demo demo-prepare" in result.stderr
