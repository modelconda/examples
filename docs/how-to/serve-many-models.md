# Serve many models

Choose a router based on the servers you want to run:

- **llama-swap** starts and stops separate engine servers and routes requests between them. The
  `model-swap` reference implementation below generates its configuration from the installed
  inventory, model pointers and engine descriptors. Native llama-swap discovery is proposed in
  conda-model-poc#80.
- **llama.cpp router** routes compatible models through llama.cpp itself. A model-less
  `conda model serve` hand-off that discovers installed models and generates its router preset is
  proposed, not implemented; see conda-model-poc#83.
  The example below does not configure or start the llama.cpp router.

Both approaches leave residency and routing policy to the serving tool, not conda-model. The rest
of this page demonstrates one llama-swap integration, not a required interface for every deployment.

## llama-swap example: model-swap

`model-swap` does not depend on a particular model: install it alongside the models you want to
serve. It generates a llama-swap configuration; llama-swap starts and stops the engine servers.

### Install and inspect

`model-swap` is an example and isn't published to the `modelconda` channel. Its recipe needs
`llama-swap` from `pkgs/main`, so build it from [`recipes/model-swap`](https://github.com/modelconda/examples/tree/main/recipes/model-swap)
into `./channel` with rattler-build, then create an environment from that channel and `defaults`:

```bash
conda create -n model-library --override-channels -c ./channel -c defaults \
  model-swap 'qwen2.5-0.5b[build=gguf_q4km_*]' 'gemma-2-2b[build=gguf_q4km_*]'
conda activate model-library
model-swap models
model-swap models --json
```

The listing distinguishes models that can be served from those skipped and why. It reports declared
`size_bytes` and `gpu_mem_floor` as inventory facts, not measured memory use. Installs are lazy:
missing weights are skipped with a `cm fetch <model>` hint. Inventory presence checks use file type
and size, not hashes; `models` and `config` do not verify weight integrity.

Before launching the proxy, `model-swap up` runs `cm fetch` for every model in the generated
configuration. This hashes every present weight file in full, ignoring verification stamps. If a file
is missing or corrupt, `cm fetch` repairs it from the verified cache or downloads it if needed; a
failed fetch prevents the proxy from starting. This can take time and may require network access even
without `--fetch`. Weights are not downloaded on a request.

By default, models whose weights are absent at discovery are skipped. To fetch missing models before
starting, use `--fetch`:

```bash
model-swap up --fetch
```

With no IDs, `--fetch` fetches models reported missing by inventory before generating the config.
Alternatively, pass specific installed model IDs after `--fetch`. Fetching a model does not guarantee
it is eligible for serving; protocol and descriptor checks still apply. The default listener is
`127.0.0.1:8080`. In another terminal, request each model by its installed ID:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen2.5-0.5b","messages":[{"role":"user","content":"Name a color."}]}'
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"gemma-2-2b","messages":[{"role":"user","content":"Name a color."}]}'
curl -s http://127.0.0.1:8080/running
```

Without a policy, llama-swap's default group keeps one model resident at a time. The second request
can unload the first model; inspect `/running` and the proxy log. Stop the foreground process with
Ctrl-C. Newly installed models appear on the next `up`, not by hot reload. The app uses its own
environment by default; activation or `conda run -n model-library model-swap up` selects it.

### Model names in requests

Clients request the installed model ID. The engine's `request_model` descriptor field declares the
name its server expects: the local weights path, the installed ID or a literal name. When it differs
from the installed ID, `model-swap` sets llama-swap's `useModelName` to rewrite the forwarded request.
The response is not rewritten; an engine may return its upstream name, including a local weights path,
in the response `model` field. An OpenAI serve entry without `request_model` is skipped with an
`engine does not declare request_model; upgrade <engine>` hint; upgrade the engine package rather
than guessing a name. To preserve this mapping, `model-swap` rejects pointer `engine_args` containing
`--served-model-name`, `--alias` or `-a`, including their `=value` forms.

### Set a residency policy

The following `policy.yaml` makes the one-at-a-time group explicit and unloads an idle model after
600 seconds. Both listed models must be present in the generated configuration before starting:

```yaml
ttl: 600
llama_swap:
  routing:
    router:
      use: group
      settings:
        groups:
          local:
            swap: true
            exclusive: true
            members:
              - qwen2.5-0.5b
              - gemma-2-2b
```

```bash
model-swap config --policy policy.yaml
model-swap up --policy policy.yaml --fetch
```

`config` prints the consumer's generated hand-off for inspection; `up` regenerates it. Policy may
also set per-model `ttl` and tuning `engine_args`, applied after model-required pointer arguments.
Policy `engine_args` are deliberate deployment overrides: flags that change the server's API model
name, such as `--served-model-name`, `--alias` or `-a`, can invalidate the descriptor's request
mapping. The `llama_swap` block passes supported proxy settings through. The generated `cmd`, `proxy`,
`checkEndpoint` and `useModelName` are owned by the app and cannot be replaced by policy. Avoid
putting secrets in a policy file: use llama-swap's `apiKeys` with environment macros for proxy
authentication. The proxy defaults to no API key; upstream engines bind to loopback without one.
Secure the deployment before exposing a non-loopback listener with `--listen`.

### Example limitations

- This example supports Unix (`linux-64`, `linux-aarch64`, `osx-arm64`) on the main channel only.
  Windows command parsing is not verified. The conda-forge gap is tracked in
  conda-model-poc#79.
- Only descriptor entries with `protocol: openai` are served. Decision and other protocols are
  skipped. The verified llama-swap 262 binary routes `/v1/systemone`, but rejects
  `capabilities.out: [decisions]`; that does not make decision serving part of this example.
- llama-swap 262 supports group and matrix routing, but rejects a capacity router. Choose allowed
  combinations manually; neither the inventory's weight sizes nor `gpu_mem_floor` determine actual
  GPU fit. Context, concurrency and KV cache also matter. The planned DGX Spark exercise still needs
  to record which inventory facts were sufficient, which policy numbers were chosen by hand, and
  what `__gpu_mem` reported; no run or results are claimed here.
- Readiness is derived as `<descriptor endpoint>/models`; descriptors do not declare a health
  endpoint. `/v1/models` readiness has not been verified for every supported engine.
- Launch paths and arguments cannot contain a literal `${`, which llama-swap interprets as a macro;
  `request_model` values cannot contain it after substitution either. Launch arguments containing
  newlines or carriage returns are also rejected.
