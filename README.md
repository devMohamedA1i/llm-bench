# ai-llm-bench

An asyncio CLI that measures time-to-first-token (TTFT), decode throughput, inter-token latency, request rate, and process memory delta across one or more OpenAI-compatible chat-completions endpoints.

Built in Python for local AI, LLM, and RAG engineering workflows—designed to run offline with deterministic tests and zero paid API dependencies.

## Problem

LLM endpoints are judged by the experience they deliver, not only by their price. A provider can report a fast average latency while hiding a slow first token, and a local model can look quick until concurrency turns its decode loop into a queue. Generic load testers also miss the two measurements that matter most for streaming chat: the delay before useful text appears and the steady pace of tokens after it starts.

`ai-llm-bench` sends real streaming `/chat/completions` requests, parses the SSE stream, and reports the full picture: TTFT percentiles, total latency, output tokens, decode tokens per second, inter-token p50/p95, successful requests per second, failure categories, and the process RSS change caused by the run. It never fabricates samples; failed requests are counted and reported as failures.

## Quickstart

### 1. Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Describe your endpoints

Create `endpoints.json` with one entry per endpoint. `model` is required. Use `env:VARIABLE` for secrets so keys stay out of the file.

```json
{
  "endpoints": [
    {
      "name": "ollama",
      "base_url": "http://localhost:11434/v1",
      "model": "llama3.2",
      "timeout": 120
    },
    {
      "name": "openai",
      "base_url": "https://api.openai.com/v1",
      "model": "gpt-4o-mini",
      "api_key": "env:OPENAI_API_KEY"
    }
  ]
}
```

### 3. Run the benchmark

```bash
export OPENAI_API_KEY="sk-..."
ai-llm-bench --config endpoints.json --runs 5 --warmup 1
```

```text
ai-llm-bench | runs=5 warmup=1 concurrency=1 max_tokens=128 timeout=60s
prompt: Explain in three short paragraphs why time-to-first-token matters for interactive LLM...

Endpoint  Model        Req  OK  Err  TTFT p50  TTFT p95  Lat p50  Lat p95  tok/s  ITL p50  ITL p95  Req/s  RSS delta
--------  -----------  ---  --  ---  --------  --------  -------  -------  -----  -------  -------  -----  ---------
ollama    llama3.2       5   5    0     142.9     143.6    257.2    258.0   46.9     21.3     22.4   3.90        0 B
openai    gpt-4o-mini    5   5    0     283.1     283.2    354.9    356.3   61.2     16.3     17.3   2.82  +48.0 KiB

durations in ms; ITL = inter-token latency; tok/s excludes TTFT; RSS delta = process RSS before/after each endpoint run
```

## Architecture

```text
CLI (argparse)
  └── config: JSON endpoints + --endpoint/--model/--api-key overrides
        └── BenchmarkEngine (asyncio)
              ├── sequential per endpoint, for isolated RSS deltas
              ├── warmup requests (unmeasured)
              ├── measured requests behind an asyncio.Semaphore
              ├── SSEParser: incremental fields, CRLF/LF/CR, multi-line data, [DONE]
              └── RequestSample → metrics → aligned table or JSON
```

| Module | Responsibility |
| --- | --- |
| `ai_llm_bench.cli` | argparse interface, exit codes, table and JSON rendering |
| `ai_llm_bench.config` | JSON config, `NAME=VALUE` parsing, env secrets, validation |
| `ai_llm_bench.engine` | `httpx.AsyncClient` streaming, timeouts, concurrency, RSS sampling |
| `ai_llm_bench.sse` | chunk-boundary-safe Server-Sent Events parser |
| `ai_llm_bench.metrics` | percentiles, inter-token latency, throughput, aggregation |
| `ai_llm_bench.models` | typed endpoints, settings, samples, report schema |

Endpoints are benchmarked one after another so each RSS delta belongs to a single endpoint; requests inside an endpoint run concurrently. Each request uses `stream: true`, reads only the response body, and stops at `data: [DONE]` or end of stream. There are no retries: a failure is measured as a failure.

### Metric definitions

| Metric | Definition |
| --- | --- |
| TTFT | Time from request start to the first non-empty `choices[].delta.content` chunk. |
| Total latency | Time from request start to the end of the SSE stream. |
| Output tokens | `usage.completion_tokens` when the server reports it, otherwise the number of non-empty content deltas. |
| tok/s | `(output_tokens - 1) / (last_token_time - first_token_time)`; decode speed only, so TTFT is not double-counted. |
| ITL p50/p95 | Percentiles over every gap between successive content deltas across successful requests. |
| Req/s | Successful measured requests divided by the endpoint's wall-clock benchmark duration. |
| RSS delta | Process resident set size after the measured phase minus before it; warmups are excluded. |

A timed-out, HTTP-error, malformed-stream, or content-free request is a failure and contributes to `Err` and the failure breakdown instead of the latency distributions.

## Usage

### CLI endpoints

`--endpoint NAME=URL` is repeatable, and `--model` supplies the required model. `--model MODEL` without a name sets a default for every endpoint that has no per-endpoint model. `--api-key NAME=KEY` accepts the key directly or as `env:VARIABLE`.

```bash
ai-llm-bench \
  --endpoint ollama=http://localhost:11434/v1 \
  --model ollama=llama3.2 \
  --endpoint openai=https://api.openai.com/v1 \
  --model openai=gpt-4o-mini \
  --api-key openai=env:OPENAI_API_KEY \
  --runs 10 \
  --warmup 2 \
  --concurrency 4 \
  --max-tokens 256 \
  --seed 7
```

CLI values override matching values from `--config`, which is useful for changing a model or injecting a key without editing the file. Endpoint names must be unique. A base URL may be the API root (`https://api.openai.com/v1`) or the complete `.../chat/completions` URL. Per-endpoint `headers` and `timeout` are config-file fields.

### JSON output

`--json` prints a stable schema (`schema_version: 1`) for dashboards and regression checks. Each endpoint includes request counts, duration, requests per second, millisecond distributions, token totals, memory before/after, error counts, and every raw sample.

```json
{
  "schema_version": 1,
  "tool": "ai-llm-bench",
  "settings": {
    "runs": 5,
    "warmup": 1,
    "concurrency": 1,
    "prompt": "Explain in three short paragraphs why time-to-first-token matters for interactive LLM applications, and name one technique that reduces it.",
    "max_tokens": 128,
    "timeout_s": 60.0,
    "seed": null
  },
  "endpoints": [
    {
      "name": "ollama",
      "base_url": "http://localhost:11434/v1",
      "model": "llama3.2",
      "requests": {
        "total": 5,
        "succeeded": 5,
        "failed": 0,
        "success_rate": 1.0
      },
      "duration_s": 1.274068,
      "requests_per_second": 3.924,
      "ttft_ms": {"p50": 142.963, "p95": 143.287, "mean": 142.968},
      "latency_ms": {"p50": 254.633, "p95": 256.194, "mean": 254.654},
      "inter_token_latency_ms": {"p50": 21.198, "p95": 22.218, "mean": 21.041},
      "tokens_per_second": {"p50": 47.66, "p95": 48.367, "mean": 47.535},
      "output_tokens": {"total": 30, "mean": 6.0},
      "memory": {
        "rss_before_bytes": 30932992,
        "rss_after_bytes": 30998528,
        "delta_bytes": 65536
      },
      "errors": {},
      "samples": [
        {
          "success": true,
          "ttft_ms": 142.963,
          "latency_ms": 254.633,
          "output_tokens": 6,
          "token_chunks": 6,
          "tokens_per_second": 47.66,
          "used_usage": true,
          "error_kind": null,
          "error_message": null
        }
      ]
    }
  ]
}
```

The sample array is truncated above; real output contains one object per measured request and one endpoint object per configured endpoint.

### CI and Docker

`--fail-on-error` exits `1` when any measured request fails, which turns a benchmark into a regression gate. Configuration mistakes exit `2`. Interrupts exit `130`.

```bash
ai-llm-bench --config endpoints.json --runs 3 --fail-on-error
```

The repository ships a multi-stage, non-root image:

```bash
docker build -t ai-llm-bench .
docker run --rm \
  -v "$PWD/endpoints.json:/etc/ai-llm-bench/endpoints.json:ro" \
  --network host \
  ai-llm-bench --config /etc/ai-llm-bench/endpoints.json --runs 3
```

On Docker Desktop, replace `localhost` in endpoint URLs with `host.docker.internal`. The container runs as the unprivileged `bench` user and installs only runtime dependencies.

## Development

```bash
pip install -e ".[dev]"
ruff check .
ruff format --check .
pytest -q
```

The test suite uses `httpx.MockTransport` and local SSE fixtures, so it needs no network access.

## License

Apache-2.0. Copyright 2026 Mohamed Ali. See [LICENSE](LICENSE).
