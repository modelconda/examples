# Use conda-workspaces

The [conda-workspaces plugin](https://conda-incubator.github.io/conda-workspaces/)
adds project-scoped environments, tasks, and locks to conda. Use it to run the
application from the tutorial with a declared environment and repeatable tasks.
Read [the three-interface graph](https://modelconda.org/explanation/architecture/#three-interfaces-one-core-package)
to see why workspace tasks can use `cm` while the host also provides `conda model`.

{{ workspace_demo }}

The recording uses the prepared Apple Silicon example and a local lock.
Follow the commands below to prepare it yourself. The lock has not been published
as a cross-platform artifact.

## Prepare the tool host

The `workspace` Pixi environment keeps conda and conda-workspaces separate from
base and the application environment. Neither model channel depends on this
tooling plugin.
The released conda-workspaces wheel is installed from PyPI into that tooling host
because it is not available on pkgs/main. Its lockfile and activation dependencies
come from pkgs/main. No PyPI packages are added to the model environment.

Build `./channel` first as described in [the tutorial](../tutorials/first-application.md).
Then inspect [the example manifest](https://github.com/modelconda/examples/blob/main/examples/workspace/conda.toml).

```bash
pixi run --locked --environment workspace conda workspace \
  --file "$PWD/examples/workspace/conda.toml" install -e runtime -y
```

Run these commands from the repository root. In conda-workspaces 0.11.0, conda
resolves relative channel paths from the invoking directory, not the manifest
directory. `./channel` is therefore the repository's local channel. The example
uses only that channel and pkgs/main for the application graph.
Use the absolute manifest path shown here: the released plugin can resolve task
prefixes incorrectly when given a relative path containing directories.

## Run declared tasks

```bash
pixi run --locked --environment workspace conda task \
  --file "$PWD/examples/workspace/conda.toml" list
pixi run --locked --environment workspace conda task \
  --file "$PWD/examples/workspace/conda.toml" run -e runtime fetch
pixi run --locked --environment workspace conda task \
  --file "$PWD/examples/workspace/conda.toml" run -e runtime summarize
```

`fetch` downloads and verifies the weights before `summarize` runs inference.
Neither task relies on conda-model being installed into the tooling host.

## Reinstall from the local lock

```bash
pixi run --locked --environment workspace conda workspace \
  --file "$PWD/examples/workspace/conda.toml" install -e runtime --locked -y
```

:::{warning}
This example initially targets **osx-arm64**, the recording host. Its generated
`conda.lock` contains local package URLs and is deliberately ignored by Git.
It is not a published, portable lock and must be regenerated for another checkout.
Change the target platform and build the matching native channel before trying
another host. Cross-platform solving does not prove inference on that hardware.
:::

## Limits

Workspace locking fixes package artifacts. The model pointer fixes the remote
weight bytes. This does not add a VRAM reporter to a plugin-free application
environment, provide weight attestations, or make thin-pointer packages work
offline before fetching.

Workspace OCI images require HTTP(S) package URLs reachable from the builder.
This example's local channel cannot be used directly for an image. Packaging
weights for offline first inference is separate work.
