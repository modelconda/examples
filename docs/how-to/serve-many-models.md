:orphan:

# Serve many models with model-swap

`model-swap` is an example consumer that builds a llama-swap configuration from the installed
inventory, model pointers and engine descriptors. It does not depend on any particular model:
install it alongside the models you want to serve. llama-swap starts and stops their engine servers;
conda-model does not manage their residency.

## Install and inspect

Build the main channel as described in the [first-model tutorial](../tutorials/first-model.md), then
create an environment from that channel and `defaults`:

```bash
conda create -n model-library --override-channels -c ./channel -c defaults \
  model-swap 'qwen2.5-0.5b[build=gguf_q4km_*]' 'gemma-2-2b[build=gguf_q4km_*]'
conda activate model-library
model-swap models
model-swap models --json
```

The listing distinguishes models that can be served from those skipped and why. It reports declared
`size_bytes` and `gpu_mem_floor` as inventory facts, not measured memory use. Installs are lazy:
missing weights are skipped with a `cm fetch <model>` hint. The inventory checks only file sizes;
`model-swap up` does not verify hashes before launching an engine. `cm fetch <model>` fully verifies
existing files and repairs mismatches, downloading them if necessary. After manually placing or
changing weights, fetch the affected model explicitly before serving it. To fetch missing models
before starting, use `--fetch`:

```bash
model-swap up --fetch
```

This fetches missing models before launching the proxy, not on a request. To fetch and verify
specific models, including files already present, pass their IDs after `--fetch`. The default listener
is `127.0.0.1:8080`. In another terminal, request
each model by its installed ID:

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

## Set a residency policy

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
The `llama_swap` block passes supported proxy settings through. The generated `cmd`, `proxy` and
`checkEndpoint` are owned by the app and cannot be replaced by policy. Avoid putting secrets in a
policy file: use llama-swap's `apiKeys` with environment macros for proxy authentication. The proxy
defaults to no API key; upstream engines bind to loopback without one. Secure the deployment before
exposing a non-loopback listener with `--listen`.

## Limits

- This example supports Unix (`linux-64`, `linux-aarch64`, `osx-arm64`) on the main channel only.
  Windows command parsing is not verified. The conda-forge gap is tracked in
  [#79](https://github.com/modelconda/examples/issues/79).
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
