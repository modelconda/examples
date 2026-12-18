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

The tests stub the models and engines, so they run without weights. Until `conda-model-core` 0.2.0 is on a channel, the workspace installs it from its `v0.2.0` tag.

The standalone workflows build the whole channel from `modelconda/recipes`. They need the published
`modelconda` channel and stay off until it exists.

## Record the terminal demos

The first-application tutorial embeds `demos/recordings/application.gif`, and the workspaces guide
embeds `demos/recordings/workspace.gif`. Both are recorded from the tapes in `demos/` on Apple
Silicon. The `demo` environment provides conda, conda-workspaces, and VHS.

```bash
pixi run --locked --environment demo demos
pixi run --locked --environment demo demo-check
cp demos/generated/*.gif demos/recordings/
```

`demos` fills the package and weight caches under `/tmp/modelconda-demos` and installs a copy of
the example workspace there, then records. The recordings run real inference, so they need network access the first time
and about 500 MB for the weights. `demo-check` fails if a transcript in `demos/generated/` shows your user name,
home directory or checkout path. The transcripts miss short-lived output, so watch each GIF before
copying it.
