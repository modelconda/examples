# ModelConda examples

Applications that depend on ModelConda models. Each one installs its model, the matching inference
engine, and the runtime in a single conda solve, then runs the model through `conda-model-core`.

- `doc-summarizer` summarizes a text file with Qwen 2.5 0.5B.
- `report-writer` drafts a report from notes with Gemma 2 27B.
- `notes-qa` answers questions over a folder of notes, with BGE embeddings for retrieval and Qwen
  2.5 0.5B for the answers.
- `model-swap` serves every installed chat model behind one llama-swap endpoint.

```{toctree}
:hidden:

tutorials/index
how-to/index
```
