from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

import yaml


class AppError(Exception):
    pass


class InventoryError(AppError):
    pass


class DescriptorError(AppError):
    pass


class PolicyError(AppError):
    pass


_COMPONENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")
_MACRO = re.compile(r"\$\{([^}]+)\}")
_FORBIDDEN = {
    "--host",
    "--port",
    "--api-key",
    "--api-key-file",
    "--ssl-key-file",
    "--ssl-cert-file",
    "-m",
    "--model",
}


def _component(value: object) -> bool:
    return (
        isinstance(value, str)
        and bool(_COMPONENT.fullmatch(value))
        and value not in {".", ".."}
    )


def _args(value: object, error: type[AppError]) -> list[str]:
    if not isinstance(value, list) or any(
        not isinstance(arg, str) or not arg or "\x00" in arg or "${" in arg
        for arg in value
    ):
        raise error("engine_args must be a list of non-empty literal strings")
    for arg in value:
        if arg.split("=", 1)[0] in _FORBIDDEN:
            raise error(
                "engine_args must not set binding, authentication, TLS, or model selection"
            )
    return value


def _mapping(value: object, label: str) -> dict:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise PolicyError(f"{label} must be a mapping with string keys")
    return value


def _ttl(value: object) -> int:
    if type(value) is not int or value < 0:
        raise PolicyError("ttl must be a non-negative integer")
    return value


class _PolicyLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        result = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str) or key in result:
                raise PolicyError("policy mappings require unique string keys")
            result[key] = self.construct_object(value_node, deep=deep)
        return result


def load_policy(path: str | Path | None) -> dict:
    if path is None:
        return {}
    try:
        with open(path, encoding="utf-8") as stream:
            policy = yaml.load(stream, Loader=_PolicyLoader)
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise PolicyError("could not read policy as valid YAML") from exc
    policy = _mapping(policy, "policy")
    if set(policy) - {"ttl", "models", "llama_swap"}:
        raise PolicyError("policy contains unknown fields")
    if "ttl" in policy:
        _ttl(policy["ttl"])
    models = _mapping(policy.get("models", {}), "policy models")
    for name, options in models.items():
        if not _component(name):
            raise PolicyError("invalid policy model ID")
        options = _mapping(options, f"policy model {name}")
        if set(options) - {"ttl", "engine_args"}:
            raise PolicyError(f"unknown policy fields for model {name}")
        if "ttl" in options:
            _ttl(options["ttl"])
        if "engine_args" in options:
            _args(options["engine_args"], PolicyError)
    passthrough = _mapping(policy.get("llama_swap", {}), "llama_swap")
    if "models" in passthrough or ("ttl" in policy and "globalTTL" in passthrough):
        raise PolicyError("llama_swap cannot override generated models or globalTTL")
    return policy


def _binary(prefix: Path, binary: str) -> str:
    if binary == "${PYTHON}":
        binary = "python"
    elif not _component(binary):
        raise DescriptorError(
            "descriptor binary must be an executable name or ${PYTHON}"
        )
    root = prefix.resolve()
    for directory in ("bin", "Library/bin", "Scripts"):
        for name in (binary, binary + ".exe"):
            candidate = prefix / directory / name
            if candidate.is_file() and os.access(candidate, os.X_OK):
                if not candidate.resolve().is_relative_to(root):
                    raise DescriptorError(
                        "engine executable resolves outside the prefix"
                    )
                return str(candidate)
    raise DescriptorError(f"engine executable {binary} not found in prefix")


def _descriptor(prefix: Path, engine: str) -> dict:
    if not _component(engine):
        raise DescriptorError("invalid engine name")
    path = (
        prefix
        / "share"
        / "conda-model"
        / "engines"
        / engine
        / "conda-model-engine.json"
    )
    try:
        for part in (path, *path.relative_to(prefix).parents):
            if isinstance(part, Path) and part != path:
                part = prefix / part
            if part.is_symlink():
                raise DescriptorError("descriptor path must not contain symlinks")
        with path.open(encoding="utf-8") as stream:
            descriptor = json.load(stream)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise DescriptorError(f"could not read engine descriptor for {engine}") from exc
    if (
        not isinstance(descriptor, dict)
        or type(descriptor.get("schema_version")) is not int
        or descriptor["schema_version"] != 1
        or descriptor.get("engine") != engine
        or not isinstance(descriptor.get("serve"), dict)
    ):
        raise DescriptorError(f"invalid engine descriptor for {engine}")
    return descriptor


def _cm_env(prefix: str | Path) -> dict[str, str]:
    return {**os.environ, "CONDA_MODEL_PREFIX": str(Path(prefix).absolute())}


def discover(prefix: str | Path, policy: dict | None = None) -> dict:
    prefix = Path(prefix).absolute()
    policy = policy or {}
    try:
        result = subprocess.run(
            [str(prefix / "bin" / "cm"), "list", "--json"],
            env=_cm_env(prefix),
            capture_output=True,
            text=True,
            check=True,
        )
        inventory = json.loads(result.stdout)
    except (
        OSError,
        UnicodeError,
        subprocess.SubprocessError,
        json.JSONDecodeError,
    ) as exc:
        raise InventoryError("could not obtain a valid model inventory") from exc
    if (
        not isinstance(inventory, dict)
        or type(inventory.get("inventory_version")) is not int
        or inventory["inventory_version"] != 1
        or not isinstance(inventory.get("models"), list)
    ):
        raise InventoryError("unsupported or invalid model inventory")
    served, skipped = [], []
    seen = set()
    for model in inventory["models"]:
        if (
            not isinstance(model, dict)
            or not _component(model.get("model_id"))
            or not _component(model.get("engine"))
            or not isinstance(model.get("task"), str)
            or type(model.get("weights_present")) is not bool
            or not isinstance(model.get("weights_path"), str)
        ):
            raise InventoryError("invalid model inventory entry")
        name = model["model_id"]
        if name in seen:
            raise InventoryError("duplicate model ID in inventory")
        seen.add(name)
        descriptor = _descriptor(prefix, model["engine"])
        entry = descriptor["serve"].get(model["task"])
        override = policy.get("models", {}).get(name, {})
        reason = None
        if entry is None:
            reason = "no serve entry"
        elif not isinstance(entry, dict) or not isinstance(entry.get("protocol"), str):
            raise DescriptorError(f"invalid serve entry for {name}")
        elif entry["protocol"] != "openai":
            reason = f"unsupported protocol: {entry['protocol']}"
        elif not model["weights_present"]:
            reason = f"weights absent; run cm fetch {name}"
        elif entry.get("extra_args", True) is False and override.get("engine_args"):
            reason = "engine does not accept policy engine_args"
        record = dict(model)
        if reason:
            record["reason"] = reason
            skipped.append(record)
        else:
            build_entry(prefix, model, entry, override)
            served.append(record)
    return {"served": served, "skipped": skipped}


def build_entry(
    prefix: str | Path,
    model: dict,
    descriptor_entry: dict,
    overrides: dict | None = None,
) -> dict:
    prefix = Path(prefix).absolute()
    overrides = overrides or {}
    binary = descriptor_entry.get("binary")
    args = descriptor_entry.get("args")
    endpoint = descriptor_entry.get("endpoint")
    if (
        not isinstance(binary, str)
        or not isinstance(args, list)
        or any(not isinstance(arg, str) or "\x00" in arg for arg in args)
        or not isinstance(endpoint, str)
        or not endpoint.startswith("/")
        or "${" in endpoint
        or any(c in endpoint for c in "\r\n\x00")
        or type(descriptor_entry.get("extra_args", True)) is not bool
    ):
        raise DescriptorError("invalid serve descriptor")
    executable = _binary(prefix, binary)
    python = (
        _binary(prefix, "${PYTHON}") if any("${PYTHON}" in arg for arg in args) else ""
    )
    replacements = {
        "PREFIX": str(prefix),
        "WEIGHTS": model["weights_path"],
        "PYTHON": python,
        "HOST": "127.0.0.1",
        "PORT": "${PORT}",
    }

    def substitute(arg: str) -> str:
        def replace(match: re.Match) -> str:
            if match[1] not in replacements:
                raise DescriptorError("unsupported descriptor placeholder")
            return replacements[match[1]]

        value = _MACRO.sub(replace, arg)
        if "${" in value.replace("${PORT}", ""):
            raise DescriptorError(
                "unsupported or unterminated macro in launch argument"
            )
        return value

    argv = [
        executable,
        *(substitute(arg) for arg in args),
        *_args(model.get("engine_args", []), InventoryError),
        *_args(overrides.get("engine_args", []), PolicyError),
    ]
    if any("${" in arg for arg in [executable, model["weights_path"], str(prefix)]):
        raise DescriptorError("paths must not contain llama-swap macros")
    result = {
        "cmd": " ".join("'" + arg.replace("'", "'\\''") + "'" for arg in argv),
        "proxy": "http://127.0.0.1:${PORT}",
        "checkEndpoint": endpoint.rstrip("/") + "/models",
    }
    if "ttl" in overrides:
        result["ttl"] = _ttl(overrides["ttl"])
    return result


def render(prefix: str | Path, policy: dict | None = None) -> dict:
    policy = policy or {}
    found = discover(prefix, policy)
    config = dict(policy.get("llama_swap", {}))
    if "ttl" in policy:
        config["globalTTL"] = policy["ttl"]
    config["models"] = {}
    for model in found["served"]:
        entry = _descriptor(Path(prefix).absolute(), model["engine"])["serve"][
            model["task"]
        ]
        config["models"][model["model_id"]] = build_entry(
            prefix, model, entry, policy.get("models", {}).get(model["model_id"], {})
        )
    return config
