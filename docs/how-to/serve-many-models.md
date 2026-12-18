# Serve many models

Two routers can serve several installed models behind one endpoint:

- llama-swap starts and stops a separate engine server for each model and routes requests between
  them. The `model-swap` example below generates its configuration from the installed inventory,
  model pointers, and engine descriptors. Native model discovery in llama-swap is proposed in #6.
- The llama.cpp router routes compatible models through llama.cpp itself. A `conda model serve`
  without a model argument, which would find the installed models and write the router preset, is
  proposed in modelconda/conda-model#10 but not implemented. This page doesn't set up the llama.cpp
  router.

With either router, the serving tool decides which models stay loaded and how requests are routed.
conda-model only supplies the installed models. The rest of this page walks through one llama-swap
integration. Other deployments can integrate differently.

## llama-swap example: model-swap

`model-swap` doesn't depend on any particular model. Install it next to the models you want to
serve. It writes a llama-swap configuration, and llama-swap starts and stops the engine servers.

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

The listing shows which models can be served, and which are skipped and why. It reports each
model's declared `size_bytes` and `gpu_mem_floor` from the inventory. These are declared values, and
`model-swap` doesn't measure memory use. Installs are lazy, so a model whose weights are missing is
skipped with a `cm fetch <model>` hint. The inventory only checks each weight file's type and size,
so `models` and `config` don't verify the weights' integrity.

Before it starts the proxy, `model-swap up` runs `cm fetch` for every model in the generated
configuration. That hashes every weight file in full and ignores earlier verification records. If a
file is missing or corrupt, `cm fetch` restores it from the verified cache or downloads it again, and
if a fetch fails, the proxy doesn't start. This can take a while and may need network access, even
without `--fetch`. Requests never trigger a download.

By default, models whose weights are missing when `model-swap` looks for them are skipped. To fetch
them before starting, use `--fetch`:

```bash
model-swap up --fetch
```

Without model IDs, `--fetch` fetches every model the inventory reports as missing, then writes the
configuration. You can also list specific installed model IDs after `--fetch`. A fetched model still
has to pass the protocol and descriptor checks before it's served. The proxy listens on
`127.0.0.1:8080` by default. In another terminal, request each model by its installed ID:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen2.5-0.5b","messages":[{"role":"user","content":"Name a color."}]}'
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"gemma-2-2b","messages":[{"role":"user","content":"Name a color."}]}'
curl -s http://127.0.0.1:8080/running
```

Without a policy, llama-swap's default group keeps one model loaded at a time, so the second request
can unload the first model. Check `/running` and the proxy log to see what's loaded. Stop the
foreground process with Ctrl-C. Models you install later show up on the next `up`, since there's no
hot reload. `model-swap` uses its own environment by default. Activate it, or run
`conda run -n model-library model-swap up`.

### Model names in requests

Clients request a model by its installed ID. The engine descriptor's `request_model` field says
which name the engine's server expects: the local weights path, the installed ID, or a fixed name.
When that differs from the installed ID, `model-swap` sets llama-swap's `useModelName` so the
forwarded request carries the name the engine expects. Responses aren't rewritten, so an engine may
return its own name, possibly a local weights path, in the response's `model` field.

An OpenAI serve entry without `request_model` is skipped with the hint
`engine does not declare request_model; upgrade <engine>`. Upgrade the engine package instead of
guessing a name. To keep this mapping intact, `model-swap` rejects pointer `engine_args` that contain
`--served-model-name`, `--alias`, or `-a`, including their `=value` forms.

### Set a residency policy

This `policy.yaml` makes the one-at-a-time group explicit and unloads a model after 600 seconds
without requests. Both listed models must be in the generated configuration before you start:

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

`config` prints the generated configuration so you can inspect it, and `up` generates it again
before starting. A policy can also set a `ttl` and tuning `engine_args` per model. Those are applied
after the arguments the model's pointer requires.

Policy `engine_args` are deliberate deployment overrides. Flags that change the model name the server
reports, such as `--served-model-name`, `--alias`, or `-a`, can break the descriptor's request
mapping. The `llama_swap` block passes supported proxy settings through to llama-swap. The generated
`cmd`, `proxy`, `checkEndpoint`, and `useModelName` belong to `model-swap`, and a policy can't replace
them.

Keep secrets out of policy files. For proxy authentication, use llama-swap's `apiKeys` with
environment macros. The proxy requires no API key by default, and the engines behind it listen on
loopback without one. Secure the deployment before you expose a listener on another address with
`--listen`.

### Example limitations

- This example runs on Unix (`linux-64`, `linux-aarch64`, `osx-arm64`) from the main channel only.
  Command parsing on Windows hasn't been verified. The conda-forge gap is tracked in #9.
- Only descriptor entries with `protocol: openai` are served, and decision and other protocols are
  skipped. The verified llama-swap 262 binary routes `/v1/systemone` but rejects
  `capabilities.out: [decisions]`, so decision serving isn't part of this example.
- llama-swap 262 supports group and matrix routing but rejects a capacity router. Choose which models
  can run together by hand. Neither the inventory's weight sizes nor `gpu_mem_floor` tell you whether
  models actually fit in GPU memory, since context length, concurrency, and the KV cache also count.
  A planned run on a DGX Spark still has to record which inventory facts were enough, which policy
  numbers were chosen by hand, and what `__gpu_mem` reported. No results are claimed here.
- Readiness is checked at `<descriptor endpoint>/models`, because descriptors don't declare a health
  endpoint. `/v1/models` hasn't been verified as a readiness check for every supported engine.
- Launch paths and arguments can't contain a literal `${`, which llama-swap reads as a macro, and
  neither can `request_model` values after substitution. Launch arguments that contain newlines or
  carriage returns are rejected too.
