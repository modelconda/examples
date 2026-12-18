# Use a workspace

A workspace manifest declares an application's environment and the tasks that run in it. This
guide runs the application from [your first application](../tutorials/first-application.md) from
such a manifest, with the [conda-workspaces](https://conda-incubator.github.io/conda-workspaces/)
plugin for conda or with pixi. Both read the same manifest format.
[The three-interface graph](https://modelconda.github.io/explanation/architecture/#three-interfaces-one-core-package)
explains why the tasks use `cm`.

{{ workspace_demo }}

## Get the manifest

Download [the example manifest](https://github.com/modelconda/examples/blob/main/examples/workspace/conda.toml)
into a new directory, and run the commands below from that directory. It declares one environment,
`runtime`, with `doc-summarizer` from the `modelconda` channel and conda-forge, and two tasks:

```toml
[tasks]
fetch = { cmd = "cm fetch qwen2.5-0.5b", description = "Fetch and verify the pinned model" }
summarize = { cmd = "doc-summarizer '...'", description = "Summarize synthetic text with the packaged model" }
```

::::{tab-set}
:sync-group: tool

:::{tab-item} conda
:sync: conda

Keep the file name `conda.toml`, and install conda-workspaces into your base environment:

```bash
conda install -n base -c conda-forge "conda-workspaces>=0.14"
```

The plugin only manages the workspace. Nothing from it goes into the model environment.
:::

:::{tab-item} pixi
:sync: pixi

Save the file as `pixi.toml`. You need [pixi](https://pixi.sh/latest/installation/).
:::
::::

## Install the environment

::::{tab-set}
:sync-group: tool

:::{tab-item} conda
:sync: conda

```bash
conda workspace install -e runtime -y
```

This solves the environment, writes the result to `conda.lock`, and installs it.
:::

:::{tab-item} pixi
:sync: pixi

```bash
pixi install -e runtime
```

This solves the environment, writes the result to `pixi.lock`, and installs it.
:::
::::

## Run the tasks

::::{tab-set}
:sync-group: tool

:::{tab-item} conda
:sync: conda

```bash
conda task list
conda task run -e runtime fetch
conda task run -e runtime summarize
```
:::

:::{tab-item} pixi
:sync: pixi

```bash
pixi task list
pixi run -e runtime fetch
pixi run -e runtime summarize
```
:::
::::

`fetch` downloads the weights and checks them against the model's pointer. `summarize` then runs
the application. Neither task needs the `conda model` plugin.

## Reinstall the locked builds

::::{tab-set}
:sync-group: tool

:::{tab-item} conda
:sync: conda

```bash
conda workspace install -e runtime --locked -y
```
:::

:::{tab-item} pixi
:sync: pixi

```bash
pixi install -e runtime --frozen
```
:::
::::

This installs exactly the builds in the lock file without solving again. The lock covers Linux
(x86-64 and ARM64), Windows (x86-64), and macOS on Apple Silicon. Commit it in your own project to
reinstall the same builds elsewhere.

## Limits

The lock fixes the package builds, and the model's pointer fixes the weight files. Neither makes
the weights available offline before the first `fetch`. The environment also has no GPU memory
check, since that comes from the `conda model` plugin.
