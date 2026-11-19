from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import suppress
from pathlib import Path

import yaml

from . import AppError, InventoryError, _cm_env, discover, load_policy, render

_SHUTDOWN_TIMEOUT = 10.0


def _supervise(argv: list[str]) -> int:
    received = None
    child = None
    interrupted_at = None
    forwarded = False
    killed = False
    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}

    def stop(signum, frame):
        nonlocal received, interrupted_at, forwarded
        if received is None:
            received = signum
            interrupted_at = time.monotonic()
            if child is not None:
                forwarded = True
                with suppress(ProcessLookupError):
                    os.killpg(child.pid, signum)

    try:
        for sig in handlers:
            signal.signal(sig, stop)
        if received is not None:
            return 128 + received
        try:
            child = subprocess.Popen(argv, start_new_session=True)
        except OSError as exc:
            raise AppError("could not start llama-swap") from exc
        while True:
            if received is not None and not forwarded:
                forwarded = True
                with suppress(ProcessLookupError):
                    os.killpg(child.pid, received)
            try:
                result = child.wait(timeout=0.1)
                break
            except subprocess.TimeoutExpired:
                if (
                    interrupted_at is not None
                    and time.monotonic() - interrupted_at >= _SHUTDOWN_TIMEOUT
                ):
                    break
        if received is not None:
            if child.poll() is None:
                with suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGKILL)
                killed = True
            return 128 + received
        return result
    finally:
        try:
            if child is not None and child.poll() is None:
                if not killed:
                    with suppress(ProcessLookupError):
                        os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        finally:
            for sig, handler in handlers.items():
                signal.signal(sig, handler)


def main() -> int:
    parser = argparse.ArgumentParser(prog="model-swap")
    parser.add_argument("--prefix", default=sys.prefix)
    commands = parser.add_subparsers(dest="command", required=True)
    models = commands.add_parser("models")
    models.add_argument("--json", action="store_true")
    config = commands.add_parser("config")
    config.add_argument("--policy")
    up = commands.add_parser("up")
    up.add_argument("--policy")
    up.add_argument("--listen", default="127.0.0.1:8080")
    up.add_argument("--fetch", nargs="*", default=None)
    args = parser.parse_args()
    prefix = Path(args.prefix).absolute()
    try:
        policy = load_policy(getattr(args, "policy", None))
        if args.command == "models":
            result = discover(prefix, policy)
            if args.json:
                print(json.dumps(result))
            else:
                for status in ("served", "skipped"):
                    for model in result[status]:
                        reason = f"; {model['reason']}" if status == "skipped" else ""
                        print(
                            f"{model['model_id']}: {status}; size_bytes={model.get('size_bytes')}; gpu_mem_floor={model.get('gpu_mem_floor')}{reason}"
                        )
            return 0
        fetched = set()

        def fetch(name: str) -> None:
            if not name or name.startswith("-"):
                raise InventoryError("invalid model ID for fetch")
            if name in fetched:
                return
            try:
                subprocess.run(
                    [str(prefix / "bin" / "cm"), "fetch", name],
                    env=_cm_env(prefix),
                    check=True,
                )
            except (OSError, subprocess.CalledProcessError) as exc:
                raise InventoryError(f"could not fetch model {name}") from exc
            fetched.add(name)

        if args.command == "up" and args.fetch is not None:
            names = args.fetch or [
                model["model_id"]
                for model in discover(prefix, policy)["skipped"]
                if not model["weights_present"]
            ]
            for name in names:
                fetch(name)
        if args.command == "up":
            for model in discover(prefix, policy)["skipped"]:
                print(
                    f"{model['model_id']}: {model['reason']} (size_bytes={model.get('size_bytes')})",
                    file=sys.stderr,
                )
        configuration = render(prefix, policy)
        data = yaml.safe_dump(configuration, sort_keys=False)
        if args.command == "config":
            print(data, end="")
            return 0
        for name in configuration["models"]:
            fetch(name)
        with tempfile.TemporaryDirectory(prefix="model-swap-") as directory:
            path = Path(directory) / "config.yaml"
            path.write_text(data, encoding="utf-8")
            return _supervise(
                [
                    str(prefix / "bin" / "llama-swap"),
                    "-config",
                    str(path),
                    "-listen",
                    args.listen,
                ]
            )
    except AppError as exc:
        print(f"model-swap: {exc}", file=sys.stderr)
        return 1
    except (OSError, UnicodeError):
        print("model-swap: could not write configuration", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
