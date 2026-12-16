# Your first application

Install `doc-summarizer` with its model and run it on synthetic text. The
application uses the manager-neutral `conda-model-core` and runs without the optional
`conda model` plugin.

In the [model tutorial](https://modelconda.org/tutorials/first-model/), you select the model through the plugin.
Here, the application recipe selects it. The
[package graph](https://modelconda.org/explanation/architecture/#the-package-graph) shows the dependencies.

## Prerequisites

- A checkout of this repository and [Pixi](https://pixi.sh/).
- A supported locked build host: Linux x86-64, Windows x86-64, or Apple Silicon.
- Network access for package downloads and the first model fetch.
- Space for an environment and the **491 MB** Qwen GGUF weight file.

Run commands from the repository root. Conda below runs from the isolated package
environment, not your base environment. Accept the applicable Anaconda channel
terms if conda requests them. Do not substitute a third-party runtime channel.
On Windows use a Bash shell for the multi-line commands below.
Linux ARM64 inference is covered by the project's native CI, but the checked-in
Pixi build environment does not yet lock that platform.

## Build the local channel

```bash
pixi run --locked --environment package build-channel
```

This builds `./channel` from the checked-in recipes. It does not install the
application or fetch its model weight. The full recipe catalog can take time to
build. Prepare it before a recording.

## Install the application

```bash
pixi run --locked --environment package conda create -y \
  --prefix ./demos/.env/application --solver libmamba \
  --override-channels -c ./channel -c https://repo.anaconda.com/pkgs/main \
  python=3.13 doc-summarizer
```

The recipe selects Qwen's GGUF Q4_K_M build explicitly. It brings in
`conda-model-core`, `qwen2.5-0.5b`, `model-format`, `llamacpp-engine`, and
`llama.cpp`. You do not install or match the engine by hand.

```bash
pixi run --locked --environment package conda list \
  --prefix ./demos/.env/application
```

## Fetch and verify the model

```bash
pixi run --locked --environment package conda run --no-capture-output \
  --prefix ./demos/.env/application cm fetch qwen2.5-0.5b
```

The installed schema-v2 pointer pins an immutable revision, an exact byte count,
and a SHA-256 digest. `fetch` checks the downloaded bytes against that metadata.
An incomplete or mismatched download fails verification. The normal model package
contains the pointer, without the weights.

## Summarize text

```bash
pixi run --locked --environment package conda run --no-capture-output \
  --prefix ./demos/.env/application doc-summarizer \
  "Conda installs applications together with their dependencies. This prototype includes a model and its inference engine in that same dependency graph."
```

The installed llama.cpp runtime generates the text, and wording varies between
runs. Qwen 0.5B was chosen for its small size. This example does not measure
model quality.

Subsequent runs reuse verified model files. This is different from a clean,
offline first launch: the normal package contains a pointer, not the weight.
See [materialization](https://modelconda.org/conda-model/how-it-works/#materialization-and-failures) for cache
verification and cleanup rules.

## Next steps

- [Use conda-workspaces](../how-to/use-workspaces.md) to declare the environment and tasks.
- [Use Pixi without the plugin](https://modelconda.org/conda-model/pixi/).
- [Author a model package](https://modelconda.org/recipes/package-authoring/).
- [Regenerate terminal recordings](https://modelconda.org/conda-model/how-to/documentation/#record-terminal-demos).
