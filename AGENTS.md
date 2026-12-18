# AGENTS.md

Guidance for AI agents working in this repository.

The applications here are consumers of ModelConda. Each one depends on a model package and on
`conda-model-core >=0.2,<0.3`, and imports only the core names listed as stable for 0.2 in
conda-model's
[how it works](https://modelconda.github.io/conda-model/how-it-works/#where-the-code-lives-and-the-plugincore-split).

Recipes for the published applications live in `modelconda/recipes`. A change that alters a
recipe's rendered output needs a build-number bump there, under the rules in that repository's
`AGENTS.md`.

`model-swap` is an example, not a product. Don't publish it, and retire it once llama-swap
discovers conda-model environments itself.

The standalone manifests in `standalone/` pin exact `doc-summarizer` and `qwen2.5-0.5b-weights`
builds. Update them whenever those builds change in `modelconda/recipes`.

Run `pixi run --locked --environment dev check` before every commit.
