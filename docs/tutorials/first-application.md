# Your first application

Install `doc-summarizer`, an application that depends on a model, and run it on a short text.

In [your first model](https://modelconda.github.io/tutorials/first-model/), you picked the model
yourself. Here the application's package picks it for you. The
[package graph](https://modelconda.github.io/explanation/architecture/#the-package-graph) shows
how the dependencies connect.

{{ application_demo }}

## Before you start

You need conda 25.5 or newer. If you don't have conda yet, install
[Miniforge](https://conda-forge.org/download/). The packages run on Linux (x86-64 and ARM64),
Windows (x86-64), and macOS on Apple Silicon.

The application uses Qwen 2.5 0.5B, which downloads **491 MB** of weights on first use.
It doesn't need the `conda model` plugin.

## Install the application

```bash
conda create -n summarize --override-channels -c modelconda -c conda-forge \
  python=3.13 doc-summarizer
```

The `doc-summarizer` package depends on Qwen's GGUF Q4_K_M build, so conda also installs
`qwen2.5-0.5b`, `model-format`, `llamacpp-engine`, llama.cpp, and `conda-model-core`. You don't
pick or match the engine yourself. Check what came with it:

```bash
conda list -n summarize
```

## Download the weights

Activate the environment and fetch the weights with `cm`, which comes with `conda-model-core`:

```bash
conda activate summarize
cm fetch qwen2.5-0.5b
```

The model package contains a pointer that pins the weight file's revision, size, and SHA-256
digest. `cm fetch` checks the download against them and fails if anything doesn't match. If you
installed the plugin in the first tutorial, `conda model fetch -n summarize qwen2.5-0.5b` does the
same thing.

## Summarize text

```bash
doc-summarizer "Conda installs applications together with their dependencies. This prototype includes a model and its inference engine in that same dependency graph."
```

llama.cpp generates the summary, so the wording changes from run to run. Qwen 0.5B is here for its
small size, not its quality.

Later runs reuse the verified weights. See
[materialization](https://modelconda.github.io/conda-model/how-it-works/#materialization-and-failures)
for how the cache is checked and cleaned up.

## Next steps

- [Use conda-workspaces](../how-to/use-workspaces.md) to declare the environment and its tasks in
  a manifest.
- [Author a model package](https://modelconda.github.io/recipes/package-authoring/).
- Run the same packages [with pixi](https://modelconda.github.io/conda-model/pixi/) instead of
  conda.
