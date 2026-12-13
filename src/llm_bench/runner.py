"""Async load generator for OpenAI-compatible streaming endpoints."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from statistics import median

from openai import AsyncOpenAI

from .config import BenchConfig, Target
from .stats import api_cost_per_1k_output, percentile, self_hosted_cost_per_1k_output


@dataclass
class RequestResult:
    ok: bool
    ttft_s: float | None = None
    latency_s: float | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    error: str = ""

    @property
    def decode_tokens_per_s(self) -> float | None:
        if not self.ok or self.output_tokens <= 1 or self.ttft_s is None or self.latency_s is None:
            return None
        decode_time = self.latency_s - self.ttft_s
        return (self.output_tokens - 1) / decode_time if decode_time > 0 else None


@dataclass
class LevelSummary:
    target: str
    concurrency: int
    requests: int
    errors: int
    ttft_p50_ms: float | None
    ttft_p95_ms: float | None
    latency_p50_s: float | None
    latency_p95_s: float | None
    decode_tok_s_median: float | None
    aggregate_tok_s: float
    cost_per_1k_output_usd: float | None
    wall_s: float


async def one_request(client: AsyncOpenAI, model: str, prompt: str, max_tokens: int) -> RequestResult:
    start = time.perf_counter()
    first_token: float | None = None
    content_chunks = 0
    usage = None
    try:
        stream = await client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=0,
            stream=True,
            stream_options={"include_usage": True},
        )
        async for chunk in stream:
            if getattr(chunk, "usage", None):
                usage = chunk.usage
            if chunk.choices and chunk.choices[0].delta.content:
                if first_token is None:
                    first_token = time.perf_counter()
                content_chunks += 1
    except Exception as exc:  # noqa: BLE001 - every failure is a data point
        return RequestResult(ok=False, error=f"{type(exc).__name__}: {exc}"[:200])
    end = time.perf_counter()
    return RequestResult(
        ok=True,
        ttft_s=(first_token - start) if first_token else None,
        latency_s=end - start,
        input_tokens=usage.prompt_tokens if usage else 0,
        # Without usage data, fall back to counting streamed chunks (approximate).
        output_tokens=usage.completion_tokens if usage else content_chunks,
    )


async def run_level(target: Target, config: BenchConfig, concurrency: int) -> tuple[LevelSummary, list[RequestResult]]:
    client = AsyncOpenAI(base_url=target.base_url, api_key=target.api_key, timeout=config.timeout_s, max_retries=0)
    semaphore = asyncio.Semaphore(concurrency)

    async def bounded(i: int) -> RequestResult:
        async with semaphore:
            prompt = config.prompts[i % len(config.prompts)]
            return await one_request(client, target.model, prompt, config.max_tokens)

    start = time.perf_counter()
    results = await asyncio.gather(*(bounded(i) for i in range(config.requests_per_level)))
    wall = time.perf_counter() - start
    await client.close()
    return summarize(target, concurrency, results, wall), results


def summarize(target: Target, concurrency: int, results: list[RequestResult], wall_s: float) -> LevelSummary:
    ok = [r for r in results if r.ok]
    ttfts = [r.ttft_s * 1000 for r in ok if r.ttft_s is not None]
    latencies = [r.latency_s for r in ok if r.latency_s is not None]
    decode = [r.decode_tokens_per_s for r in ok if r.decode_tokens_per_s]
    out_tokens = sum(r.output_tokens for r in ok)
    in_tokens = sum(r.input_tokens for r in ok)
    aggregate = out_tokens / wall_s if wall_s > 0 else 0.0

    cost = None
    if target.gpu_hourly_usd is not None:
        cost = self_hosted_cost_per_1k_output(target.gpu_hourly_usd, aggregate)
    elif target.price_per_1m_input_usd is not None and target.price_per_1m_output_usd is not None:
        cost = api_cost_per_1k_output(in_tokens, out_tokens, target.price_per_1m_input_usd, target.price_per_1m_output_usd)

    return LevelSummary(
        target=target.name,
        concurrency=concurrency,
        requests=len(results),
        errors=len(results) - len(ok),
        ttft_p50_ms=percentile(ttfts, 50),
        ttft_p95_ms=percentile(ttfts, 95),
        latency_p50_s=percentile(latencies, 50),
        latency_p95_s=percentile(latencies, 95),
        decode_tok_s_median=median(decode) if decode else None,
        aggregate_tok_s=aggregate,
        cost_per_1k_output_usd=cost,
        wall_s=wall_s,
    )
