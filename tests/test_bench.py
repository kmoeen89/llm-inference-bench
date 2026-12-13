import asyncio

import pytest

from llm_bench.config import BenchConfig, Target
from llm_bench.mock_server import MockSettings, start_mock_server
from llm_bench.runner import run_level
from llm_bench.stats import api_cost_per_1k_output, percentile, self_hosted_cost_per_1k_output


def test_percentile_interpolates():
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([10], 95) == 10
    assert percentile([], 50) is None
    assert percentile(list(range(101)), 95) == pytest.approx(95)


def test_self_hosted_cost():
    # $3.60/hour at 1,000 tokens/s -> 3.6M tokens/hour -> $0.001 per 1K tokens
    assert self_hosted_cost_per_1k_output(3.6, 1000) == pytest.approx(0.001)
    assert self_hosted_cost_per_1k_output(3.6, 0) is None


def test_api_cost_is_blended():
    # 1M in at $1/M + 1M out at $2/M = $3 over 1M output tokens -> $0.003 per 1K
    assert api_cost_per_1k_output(1_000_000, 1_000_000, 1.0, 2.0) == pytest.approx(0.003)


def test_harness_against_mock_server():
    """End to end through real HTTP streaming: the harness must recover the known timings."""
    server = start_mock_server(port=0)
    port = server.server_address[1]
    try:
        target = Target(name="mock", base_url=f"http://127.0.0.1:{port}/v1", model="mock", gpu_hourly_usd=1.0)
        config = BenchConfig(targets=[target], requests_per_level=8, max_tokens=32, prompts=["hello there"])
        summary, results = asyncio.run(run_level(target, config, concurrency=4))
    finally:
        server.shutdown()

    assert summary.errors == 0, [r.error for r in results]
    assert all(r.output_tokens == 32 and r.input_tokens == 2 for r in results)
    # TTFT should be close to the mock's configured delay (generous bound for slow CI).
    assert MockSettings.ttft_s * 1000 * 0.8 <= summary.ttft_p50_ms <= MockSettings.ttft_s * 1000 * 4
    assert summary.aggregate_tok_s > 0
    assert summary.cost_per_1k_output_usd is not None
