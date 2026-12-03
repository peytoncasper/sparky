<div align="center">
  <h1>Sparky</h1>
  <img src="assets/sparky.png" alt="Sparky" width="210" />
</div>

Sparky drafts the first token of a completion, then abstains when it is not confident.

The checkpoints in `weights/` are 10M-parameter two-tap drafters distilled from a 0.5B teacher on DeepSeek traffic (`6.4 MB` in `Q4_0`, `11.1 MB` in `Q8_0`).

Python trains the model and writes a `.spky` file. The Cloudflare worker runs that file. The inference code is the C engine in `c/`, compiled to WebAssembly.

## Benchmarks

### Accuracy on 18,641 held-out requests, in time order

Prose (3,124) and struct (187) are the content channel. Reasoning (8,243) was required to abstain. Tool calls were 7,087.

| File | Quant | Size | Emit precision | Prose coverage / precision | Struct coverage / precision | Reasoning leaks | Tool leaks | Early exits |
| :--- | :--- | ---: | :--- | :--- | :--- | :--- | :--- | ---: |
| `sparky-10m-q8.spky` | Q8_0 | 11.09 MB | 96.46% (109 / 113) | 0.90% / 100.00% (28/28) | 44.92% / 96.43% (81/84) | 0 / 8,243 | 1 / 7,087 (99.99%) | 45.1% |
| `sparky-10m-q4.spky` | Q4_0 | 6.40 MB | 95.71% (134 / 140) | 1.76% / 100.00% (55/55) | 44.92% / 94.05% (79/84) | 0 / 8,243 | 1 / 7,087 (99.99%) | 49.3% |
| `sparky-10m-q8-highcov.spky` | Q8_0 | 11.09 MB | 96.49% (220 / 228) | 4.29% / 99.25% (133/134) | 48.66% / 95.60% (87/91) | 1 / 8,243 | 2 / 7,087 (99.97%) | 36.4% |
| `sparky-10m-q4-highcov.spky` | Q4_0 | 6.40 MB | 95.26% (241 / 253) | 5.06% / 98.10% (155/158) | 48.66% / 94.51% (86/91) | 1 / 8,243 | 3 / 7,087 (99.96%) | 38.3% |

### Worker latency at seq=32, final tap

Measured on the worker. The bundle is 110.8 KiB (44.3 KiB gzip), cold start is 4–7 ms, `exit_layer=8`, and `d_model=256`. Compute time is wall time minus the round trip. On these files `early_layer=3` (0-indexed), so the early tap runs layers `0..3` (`exit_layer=4` of 8).

| File | Quant | Size | Abstain before the first layer | Final-tap compute | Wall p50 |
| :--- | :--- | ---: | :--- | :--- | :--- |
| `sparky-10m-q4.spky` and `-highcov` | Q4_0 | 6.40 MB | < 0.01 ms (53.2 ms round trip) | ~24.0 ms | 77.2 ms (min 70.8 ms) |
| `sparky-10m-q8.spky` and `-highcov` | Q8_0 | 11.09 MB | < 0.01 ms (44.9 ms round trip) | ~26.4 ms | 71.3 ms (min 57.8 ms) |

## What a request does

1. Before the first layer:
   - `tool_choice` of `"required"` or a named function abstains (`forced_tool_choice`).
   - A bare aggregator (`openrouter`, `hf_router`, `aggregator`) abstains (`ambiguous_provider`). `openrouter:host_a` continues. A creator slug such as `deepseek/deepseek-chat` is not a host.
   - An unknown `(model, provider, thinking mode)` bucket abstains (`uncalibrated_bucket`). `reasoning_effort` of `low`, `medium`, or `high` uses the `enabled` bucket.
2. Early, layers `0 .. early_layer`. The router and the residual projection score the three channels and the token.
3. With tools, the early score only abstains (`early_tool_wait`). It does not emit content or reasoning. Without tools, it emits when the content or reasoning score clears its bucket threshold and beats the other channel.
4. Final. If nothing was emitted, the remaining layers run from the saved hidden state. Content and reasoning are scored again, including when the request has tools.

## `.spky`

The file holds the transformer (grouped-query attention, SwiGLU, RMSNorm, NeoX RoPE), the early and final routers, the early residual, an optional output-head LoRA, and the calibrator. The big matrices are fp32, Q8_0, or Q4_0. Norms, biases, routers, the residual, and the LoRA stay fp32. `vocab_out` may differ from `vocab_size`.

The calibrator is a logistic regression on 13 features:

`router logits (3), log p, log(1-p), margin, has_tools, is_turn1, log(1+n_msgs), last_is_user, last_is_tool, has_json_schema, temp<=0.1`

Model, provider, and thinking mode pick the threshold. They are not features.

The trainer counts an emit as correct when the decoded token is a non-empty prefix of the logged text. `H` counts for `Hello`. `0.995` is the threshold target on that label. The engine's own refit compares token ids. A prompt longer than the limit keeps the first half of its tokens and the last half.

## Repository

```text
weights/           10M .spky files
python/sparky/     model, trainer, calibrator, Python server, exporter
c/                 engine and tests
edge/cloudflare/   worker
```

## Engine

```bash
cd c
make test
make test-asan
make wasm
```

`make wasm` writes `c/build/sparky.wasm`.

## Worker

The checked-in binary, `edge/cloudflare/src/sparky.wasm`, is 78 KB. `npm run build:wasm` rebuilds it from `c/`.

```bash
cd edge/cloudflare
npm install
npm run build:wasm
npx wrangler deploy

curl -X POST "https://<your-worker>.workers.dev/weights?shard=deepseek-primary" \
  -H "Authorization: Bearer $SPARKY_AUTH_TOKEN" \
  --data-binary @../../weights/sparky-10m-q4.spky
```

`POST /weights` accepts a `.spky` file up to 32 MB and stores it in R2. `POST /draft` needs `token_ids` from that file's tokenizer (the custom 8192/512 tokenizer for the checkpoints in `weights/` is not checked into this repository). `prompt` and `messages` are read as UTF-8 bytes, which are not model tokens. `provider` and `upstream_model` come from the JSON body. The Python server accepts those fields, or `X-Sparky-Provider` and `X-Sparky-Upstream-Model`.

## Python

```bash
cd python
pip install -e ".[dev]"
pip install -e ".[torch,dev]"
pytest -v
```

```bash
python -m sparky.server --checkpoint /path/to/version_dir --device cpu --port 8090
python -m sparky.trainer --data /path/to/obs.jsonl --prod-dir /path/to/prod_dir --device cuda
```

## License

MIT. See [LICENSE](LICENSE).
