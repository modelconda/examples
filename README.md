# ModelConda examples

Applications that depend on ModelConda models. Each one installs its model, the matching inference
engine, and the runtime in a single conda solve, then runs the model through `conda-model-core`.

| Directory | What it does |
| --- | --- |
| `apps/doc-summarizer` | Summarizes a text file with Qwen 2.5 0.5B |
| `apps/report-writer` | Drafts a report from notes with Gemma 2 27B |
| `apps/notes-qa` | Answers questions over a folder of notes, with BGE embeddings for retrieval and Qwen 2.5 0.5B for the answers |
| `apps/model-swap` | Serves every installed chat model behind one llama-swap endpoint. It is never published as a package, and it goes away once llama-swap discovers conda-model environments itself |
| `standalone/` | Pixi manifests that build `doc-summarizer` as a single executable, with and without the model weights inside |
| `examples/workspace` | A conda-workspaces project that declares an application environment and its tasks |

The recipes for these applications live in
[modelconda/recipes](https://github.com/modelconda/recipes), except `model-swap`, whose recipe is
here because it is not published.

## Develop

```bash
pixi run --locked --environment dev check
pixi run --locked --environment docs docs
```

The tests stub the models and engines, so they run without weights. Until `conda-model-core` 0.2.0
is released, the workspace installs it from the `modelconda/conda-model` repository.

The standalone workflows build the whole channel from `modelconda/recipes`. They need the published
`modelconda` channel and stay off until it exists.
