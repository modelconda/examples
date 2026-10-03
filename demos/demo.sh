#!/usr/bin/env bash
# Shared executable checks and commands for the documentation tapes.
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
prefix="$root/demos/.env/application"
model_prefix="$root/demos/.env/model"
manifest="$root/examples/workspace/conda.toml"
export CONDA_MODEL_NO_PREFETCH=1

case "${1:-}" in
    prepare|application|workspace|check) ;;
    *) printf 'usage: bash demos/demo.sh prepare|application|workspace|check\n' >&2; exit 2 ;;
esac

if [[ ! -f channel/noarch/repodata.json ]]; then
    printf 'Build the local channel first: pixi run --locked -e package build-channel\n' >&2
    exit 1
fi
if [[ "$1" != prepare ]] && {
    [[ ! -f "$prefix/conda-meta/history" ]] ||
    [[ ! -f "$model_prefix/conda-meta/history" ]] ||
    [[ ! -f examples/workspace/.conda/envs/runtime/conda-meta/history ]] ||
    [[ ! -f examples/workspace/conda.lock ]]
}; then
    printf 'Prepare the demo first: pixi run --locked -e workspace demo-prepare\n' >&2
    exit 1
fi
command -v conda >/dev/null || {
    printf 'Run this script with pixi run --locked -e workspace bash demos/demo.sh\n' >&2
    exit 1
}

case "$1" in
    prepare)
        conda workspace --help >/dev/null
        conda model --help >/dev/null
        conda create -y --prefix "$model_prefix" --solver libmamba --override-channels \
            -c ./channel -c https://repo.anaconda.com/pkgs/main python=3.13
        conda model install -y -p "$model_prefix" qwen2.5-0.5b --format gguf \
            --quant q4_k_m --solver libmamba --override-channels \
            -c ./channel -c https://repo.anaconda.com/pkgs/main
        conda model fetch -p "$model_prefix" qwen2.5-0.5b
        conda create -y --prefix "$prefix" --solver libmamba --override-channels \
            -c ./channel -c https://repo.anaconda.com/pkgs/main python=3.13 doc-summarizer
        conda run --no-capture-output --prefix "$prefix" cm fetch qwen2.5-0.5b
        conda workspace --file "$manifest" install -e runtime -y
        conda task --file "$manifest" run -e runtime fetch
        ;;
    application)
        conda list --prefix "$prefix" --json | python -c '
import json, sys
names = {"doc-summarizer", "qwen2.5-0.5b", "llamacpp-engine", "llama.cpp", "conda-model-runtime"}
records = [r for r in json.load(sys.stdin) if r["name"] in names]
assert {r["name"] for r in records} == names
for r in records:
    print(r["name"], r["version"], r["build_string"])
'
        conda run --no-capture-output --prefix "$prefix" python -c '
import pathlib, sys
p = pathlib.Path(sys.prefix) / "share/conda-model/qwen2.5-0.5b/conda-model.json"
print(p.read_text())
'
        conda run --no-capture-output --prefix "$prefix" doc-summarizer \
            "Conda installs applications together with their dependencies. This prototype includes a model and its inference engine in that same dependency graph."
        ;;
    workspace)
        cat "$manifest"
        conda task --file "$manifest" list
        conda task --file "$manifest" run -e runtime summarize
        conda workspace --file "$manifest" install -e runtime --locked -y
        ;;
    check)
        conda model list -p "$model_prefix"
        conda model info -p "$model_prefix" qwen2.5-0.5b
        output=$(conda model run -p "$model_prefix" qwen2.5-0.5b "Say hello in one sentence.")
        [[ -n "$output" ]] || { printf 'Model produced no output\n' >&2; exit 1; }
        output=$(conda run --prefix "$prefix" doc-summarizer "Conda installs dependencies together.")
        [[ -n "$output" ]] || { printf 'Application produced no output\n' >&2; exit 1; }
        conda workspace --file "$manifest" install -e runtime --locked -y
        output=$(conda task --file "$manifest" run -e runtime summarize)
        [[ -n "$output" ]] || { printf 'Workspace task produced no output\n' >&2; exit 1; }
        printf 'Application inference and locked workspace task completed.\n'
        ;;
esac
