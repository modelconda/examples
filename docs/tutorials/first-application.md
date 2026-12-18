# Your first application

Install `doc-summarizer`, an application that depends on a model, and run it on a short text. Each
step has commands for conda and for pixi.

In [your first model](https://modelconda.github.io/tutorials/first-model/), you picked the model
yourself. Here the application's package picks it for you. The
[package graph](https://modelconda.github.io/explanation/architecture/#the-package-graph) shows
how the dependencies connect.

{{ application_demo }}

## Before you start

::::{tab-set}
:sync-group: tool

:::{tab-item} conda
:sync: conda

You need conda 25.5 or newer with conda-forge as its channel. If you don't have conda yet,
install [Miniforge](https://conda-forge.org/download/), which sets that up. If your conda uses the
defaults channel instead, write `--override-channels -c modelconda -c conda-forge` where this page
says `-c modelconda`.

The application doesn't need the `conda model` plugin.
:::

:::{tab-item} pixi
:sync: pixi

You need [pixi](https://pixi.sh/latest/installation/).
:::
::::

The packages run on Linux (x86-64 and ARM64), Windows (x86-64), and macOS on Apple Silicon. The
application uses Qwen 2.5 0.5B, which downloads **491 MB** of weights on first use.

## Install the application

::::{tab-set}
:sync-group: tool

:::{tab-item} conda
:sync: conda

```bash
conda create -n summarize -c modelconda doc-summarizer
conda list -n summarize
```
:::

:::{tab-item} pixi
:sync: pixi

```bash
pixi init summarize -c modelconda -c conda-forge
cd summarize
pixi add doc-summarizer
pixi list
```
:::
::::

The `doc-summarizer` package depends on Qwen's GGUF Q4_K_M build, so `qwen2.5-0.5b`,
`model-format`, `llamacpp-engine`, llama.cpp, and `conda-model-core` come with it. You don't pick
or match the engine yourself.

## Download the weights

::::{tab-set}
:sync-group: tool

:::{tab-item} conda
:sync: conda

```bash
conda activate summarize
cm fetch qwen2.5-0.5b
```

If you installed the plugin in the first tutorial, `conda model fetch -n summarize qwen2.5-0.5b`
does the same thing.
:::

:::{tab-item} pixi
:sync: pixi

```bash
pixi run cm fetch qwen2.5-0.5b
```
:::
::::

`cm` comes with `conda-model-core`. The model package contains a pointer that pins the weight
file's revision, size, and SHA-256 digest, and `cm fetch` fails if the download doesn't match.

## Summarize text

::::{tab-set}
:sync-group: tool

:::{tab-item} conda
:sync: conda

```bash
doc-summarizer "Conda installs applications together with their dependencies. This prototype includes a model and its inference engine in that same dependency graph."
```
:::

:::{tab-item} pixi
:sync: pixi

```bash
pixi run doc-summarizer "Conda installs applications together with their dependencies. This prototype includes a model and its inference engine in that same dependency graph."
```
:::
::::

llama.cpp generates the summary, so the wording changes from run to run. Qwen 0.5B is here for its
small size, not its quality.

Later runs reuse the verified weights. See
[materialization](https://modelconda.github.io/conda-model/how-it-works/#materialization-and-failures)
for how the cache is checked and cleaned up.

## Next steps

- [Use a workspace](../how-to/use-workspaces.md) to declare the environment and its tasks in a
  manifest.
- [Author a model package](https://modelconda.github.io/recipes/package-authoring/).
