# llm-inference-bench

**Should you self-host your LLM or use an API? Measure it on your hardware, your prompts and your prices.**

For teams in KSA, the Gulf and other regulated markets, the self-hosting question usually starts with data residency, not cost. Once you have to self-host, the next questions are *how fast* and *how much per token*. This tool answers both for any OpenAI-compatible endpoint: a self-hosted [vLLM](https://github.com/vllm-project/vllm) server, Ollama, or a hosted API.

## What it measures

| Metric | Why it matters |
|---|---|
| **TTFT p50 / p95** (time to first token) | What users *feel* in a chat UI. p95 is what your unhappiest users get. |
| **End-to-end latency p50 / p95** | What a batch job or agent step waits for. |
| **Decode tokens/s per request** | Streaming speed once generation starts. |
| **Aggregate tokens/s** | Total throughput across concurrent users. This is what determines self-hosted cost. |
| **Cost per 1K output tokens** | Self-hosted: GPU $/hour ÷ measured throughput. API: blended input + output list prices. Comparable on the same axis. |

Each target runs at several concurrency levels (default 1, 4, 16), because self-hosted economics depend on utilization: a GPU serving one user at a time is expensive per token, while the same GPU batching 16 users can be much cheaper.

## Quickstart

```bash
pip install -e ".[dev]"

# 1. Self-hosted vLLM (NVIDIA GPU)
docker compose -f docker-compose.vllm.yml up -d

# 2. Set your real prices and endpoints in configs/example.yaml
# 3. Run
export HOSTED_API_KEY=...        # only if you benchmark a hosted API
llm-bench run --config configs/example.yaml --targets vllm-local,hosted-api
```

Results are printed as a Markdown table and saved to `results/<timestamp>.json` and `.md`.

## Trust the harness first

A benchmark is only useful if the harness is accurate. `llm-bench mock-server` runs an OpenAI-compatible streaming server with **known** timings (50 ms to first token, 4 ms per token), and the test suite checks that the harness recovers them over real HTTP streaming.

```bash
llm-bench mock-server --port 8901 &
llm-bench run --targets mock --requests 16
```

Sample harness check on a laptop, 13 Dec 2026 (mock server, **not a model benchmark**):

| Concurrency | TTFT p50 (ms) | Decode tok/s per request | Aggregate tok/s |
|---|---|---|---|
| 1 | 55.6 | 217.5 | 180.3 |
| 4 | 55.4 | 226.1 | 756.3 |
| 16 | 74.7 | 207.2 | 735.7 |

The harness recovers the configured 50 ms TTFT and about 250 tok/s decode. At concurrency 16 the mock server's own threading saturates, which shows up as a higher p95 TTFT. That's exactly the kind of queueing effect you want to see on a real GPU too.

## Results on real hardware

| Target | GPU / provider | Concurrency | TTFT p95 (ms) | Aggregate tok/s | $ per 1K output tokens |
|---|---|---|---|---|---|
| vllm-local | [your GPU] | [N] | [ ] | [ ] | [ ] |
| hosted-api | [your provider] | [N] | [ ] | [ ] | [ ] |

*Run it and fill this in with your own numbers. Don't trust anyone's benchmark that you can't reproduce, including mine.*

## Method notes and limits

- Token counts come from the server's `usage` field (`stream_options.include_usage`). If a server doesn't send usage, streamed chunks are counted instead (approximate).
- Self-hosted cost attributes the whole GPU-hour to output tokens at the measured load. It excludes engineering time, idle capacity and redundancy, so add those for a full total-cost-of-ownership view.
- Use prompts that look like your production traffic; length strongly affects both TTFT and cost. The sample prompts mix short Q&A, extraction, Arabic, and long-form reasoning.
- Temperature is 0 and requests are not retried, so failures show up as errors instead of being hidden.

## License

MIT © 2026 Muhammad Moin
