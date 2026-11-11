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


def _args(value: object, error: type[AppError], *, pointer: bool = False) -> list[str]:
    if not isinstance(value, list) or any(
        not isinstance(arg, str) or not arg or "\x00" in arg or "${" in arg
        for arg in value
    ):
        raise error("engine_args must be a list of non-empty literal strings")
    for arg in value:
        flag = arg.split("=", 1)[0]
        if flag in _FORBIDDEN:
            raise error(
                "engine_args must not set binding, authentication, TLS, or model selection"
            )
        if pointer and flag in {"--served-model-name", "--alias", "-a"}:
            raise error(
                f"pointer engine_args must not override the request model name ({flag})"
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


def _text(value: object, *, empty: bool = False) -> bool:
    return (
        isinstance(value, str)
        and (empty or bool(value.strip()))
        and not any(ord(char) == 0 or 0xD800 <= ord(char) <= 0xDFFF for char in value)
    )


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
    if not _text(descriptor.get("runtime")):
        raise DescriptorError(f"invalid engine runtime for {engine}")
    module = descriptor.get("module")
    if "module" in descriptor and (
        not isinstance(module, str)
        or not re.fullmatch(
            r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*", module
        )
    ):
        raise DescriptorError(f"invalid engine module for {engine}")
    modes = {
        "run": {
            "text-generation": {"python", "llama-cli", "mlx-generate", "vllm-generate"},
            "decision": {"python", "systemone-server"},
            "text-to-image": {"python"},
            "speech-to-text": {"whisper-cli"},
            "image-text-to-text": {"llama-mtmd"},
        },
        "chat": {"text-generation": {"llama-cli", "mlx-chat"}},
    }
    for field, allowed in modes.items():
        if field in descriptor:
            value = descriptor[field]
            if not isinstance(value, dict) or any(
                not isinstance(mode, str)
                or mode not in allowed.get(task, set())
                or (mode == "python" and module is None)
                for task, mode in value.items()
            ):
                raise DescriptorError(f"invalid engine {field} for {engine}")
    for task, entry in descriptor["serve"].items():
        if not _text(task) or not isinstance(entry, dict):
            raise DescriptorError(f"invalid serve entry for {engine}")
        if (
            not isinstance(entry.get("binary"), str)
            or not entry["binary"].strip()
            or (entry["binary"] != "${PYTHON}" and not _component(entry["binary"]))
            or not isinstance(entry.get("args"), list)
            or any(
                not _text(arg, empty=True)
                or "${" in re.sub(r"\$\{(?:PYTHON|PREFIX|WEIGHTS|HOST|PORT)\}", "", arg)
                for arg in entry["args"]
            )
        ):
            raise DescriptorError(f"invalid serve entry for {engine}")
        if (
            not _text(entry.get("protocol"))
            or not _text(entry.get("endpoint"))
            or not entry["endpoint"].startswith("/")
        ):
            raise DescriptorError(f"invalid serve entry for {engine}")
        if "extra_args" in entry and type(entry["extra_args"]) is not bool:
            raise DescriptorError(f"invalid serve entry for {engine}")
        if "auth" in entry:
            auth = entry["auth"]
            if not isinstance(auth, dict) or ("flag" in auth) == ("env" in auth):
                raise DescriptorError(f"invalid authentication for {engine}")
            key = "flag" if "flag" in auth else "env"
            if not _text(auth[key]) or (
                key == "env" and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", auth[key])
            ):
                raise DescriptorError(f"invalid authentication for {engine}")
        if "request_model" in entry:
            value = entry["request_model"]
            if not _text(value) or (
                "${" in value and value not in {"${WEIGHTS}", "${MODEL_ID}"}
            ):
                raise DescriptorError(f"invalid request_model for {engine}")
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
        elif "request_model" not in entry:
            reason = f"engine does not declare request_model; upgrade {model['engine']}"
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
        *_args(model.get("engine_args", []), InventoryError, pointer=True),
        *_args(overrides.get("engine_args", []), PolicyError),
    ]
    if any("\n" in arg or "\r" in arg for arg in argv):
        raise DescriptorError("launch arguments cannot contain newlines")
    if any("${" in arg for arg in [executable, model["weights_path"], str(prefix)]):
        raise DescriptorError("paths must not contain llama-swap macros")
    result = {
        "cmd": " ".join("'" + arg.replace("'", "'\\''") + "'" for arg in argv),
        "proxy": "http://127.0.0.1:${PORT}",
        "checkEndpoint": endpoint.rstrip("/") + "/models",
    }
    request_model = descriptor_entry.get("request_model")
    if (
        not isinstance(request_model, str)
        or not request_model.strip()
        or "\x00" in request_model
        or (
            "${" in request_model and request_model not in {"${WEIGHTS}", "${MODEL_ID}"}
        )
    ):
        raise DescriptorError("invalid request_model")
    resolved_model = {
        "${WEIGHTS}": model["weights_path"],
        "${MODEL_ID}": model["model_id"],
    }.get(request_model, request_model)
    if any(c in resolved_model for c in "\r\n\x00") or "${" in resolved_model:
        raise DescriptorError(
            "request model cannot contain llama-swap macros or newlines"
        )
    if resolved_model != model["model_id"]:
        result["useModelName"] = resolved_model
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
