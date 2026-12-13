"""llm-bench run --config configs/example.yaml [--targets vllm-local,hosted-api]
llm-bench mock-server --port 8901
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

from .config import load_config
from .mock_server import start_mock_server
from .runner import LevelSummary, run_level


def fmt(value, digits=1):
    return "-" if value is None else f"{value:.{digits}f}"


def to_markdown(rows: list[LevelSummary]) -> str:
    header = (
        "| Target | Concurrency | Requests | Errors | TTFT p50 (ms) | TTFT p95 (ms) | Latency p50 (s) | "
        "Latency p95 (s) | Decode tok/s per request | Aggregate tok/s | Cost per 1K output tokens (USD) |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|"
    )
    lines = [
        f"| {r.target} | {r.concurrency} | {r.requests} | {r.errors} | {fmt(r.ttft_p50_ms)} | {fmt(r.ttft_p95_ms)} | "
        f"{fmt(r.latency_p50_s, 2)} | {fmt(r.latency_p95_s, 2)} | {fmt(r.decode_tok_s_median)} | "
        f"{fmt(r.aggregate_tok_s)} | {fmt(r.cost_per_1k_output_usd, 5)} |"
        for r in rows
    ]
    return "\n".join([header, *lines])


async def run_all(config, target_names: set[str] | None) -> list[LevelSummary]:
    rows = []
    for target in config.targets:
        if target_names and target.name not in target_names:
            continue
        for level in config.concurrency:
            print(f"  {target.name}: concurrency {level} ...", flush=True)
            summary, _ = await run_level(target, config, level)
            rows.append(summary)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(prog="llm-bench")
    sub = parser.add_subparsers(dest="command", required=True)
    run_p = sub.add_parser("run")
    run_p.add_argument("--config", type=Path, default=Path("configs/example.yaml"))
    run_p.add_argument("--targets", help="Comma-separated target names (default: all)")
    run_p.add_argument("--requests", type=int, help="Override requests per concurrency level")
    run_p.add_argument("--out", type=Path, default=Path("results"))
    mock_p = sub.add_parser("mock-server")
    mock_p.add_argument("--port", type=int, default=8901)
    args = parser.parse_args()

    if args.command == "mock-server":
        start_mock_server(args.port)
        print(f"Mock OpenAI-compatible server on http://127.0.0.1:{args.port}/v1 (Ctrl+C to stop)")
        try:
            while True:
                time.sleep(3600)
        except KeyboardInterrupt:
            return

    config = load_config(args.config)
    if args.requests:
        config = replace(config, requests_per_level=args.requests)
    names = set(args.targets.split(",")) if args.targets else None
    print("Running benchmark...")
    rows = asyncio.run(run_all(config, names))

    table = to_markdown(rows)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{stamp}.json").write_text(json.dumps([asdict(r) for r in rows], indent=2), "utf-8")
    (args.out / f"{stamp}.md").write_text(table + "\n", "utf-8")
    print("\n" + table + f"\n\nSaved to {args.out / stamp}.{{json,md}}")


if __name__ == "__main__":
    main()
