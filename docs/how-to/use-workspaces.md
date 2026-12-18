# Use conda-workspaces

The [conda-workspaces plugin](https://conda-incubator.github.io/conda-workspaces/) adds
project environments, tasks, and lock files to conda. This guide runs the application from
[your first application](../tutorials/first-application.md) from a manifest that declares its
environment and tasks.
[The three-interface graph](https://modelconda.github.io/explanation/architecture/#three-interfaces-one-core-package)
explains why the tasks use `cm`.

{{ workspace_demo }}

## Install conda-workspaces

Install the plugin into your base environment:

```bash
conda install -n base -c conda-forge "conda-workspaces>=0.14"
```

The plugin only manages the workspace. Nothing from it goes into the model environment.

## Get the manifest

Save [the example manifest](https://github.com/modelconda/examples/blob/main/examples/workspace/conda.toml)
as `conda.toml` in a new directory, and run the commands below from that directory. It declares
one environment, `runtime`, with `doc-summarizer` from the `modelconda` channel and conda-forge,
and two tasks:

```toml
[tasks]
fetch = { cmd = "cm fetch qwen2.5-0.5b", description = "Fetch and verify the pinned model" }
summarize = { cmd = "doc-summarizer '...'", description = "Summarize synthetic text with the packaged model" }
```

## Install the environment

```bash
conda workspace install -e runtime -y
```

This solves the environment, writes the result to `conda.lock` next to the manifest, and installs
it.

## Run the tasks

```bash
conda task list
conda task run -e runtime fetch
conda task run -e runtime summarize
```

`fetch` downloads the weights and checks them against the model's pointer. `summarize` then runs
the application. Neither task needs the `conda model` plugin.

## Reinstall the locked builds

```bash
conda workspace install -e runtime --locked -y
```

`--locked` installs exactly the builds in `conda.lock` without solving again. The lock covers
Linux (x86-64 and ARM64), Windows (x86-64), and macOS on Apple Silicon. Commit it in your own
project to reinstall the same builds elsewhere.

## Limits

The lock fixes the package builds, and the model's pointer fixes the weight files. Neither makes
the weights available offline before the first `fetch`. The environment also has no GPU memory
check, since that comes from the `conda model` plugin.
