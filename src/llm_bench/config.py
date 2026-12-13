"""Benchmark configuration (YAML)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Target:
    name: str
    base_url: str
    model: str
    api_key_env: str | None = None
    # Self-hosted: what the GPU costs you per hour (cloud rate, or amortised hardware + power).
    gpu_hourly_usd: float | None = None
    # Hosted API: list prices per 1M tokens.
    price_per_1m_input_usd: float | None = None
    price_per_1m_output_usd: float | None = None

    @property
    def api_key(self) -> str:
        return os.getenv(self.api_key_env, "") if self.api_key_env else "not-needed"


@dataclass(frozen=True)
class BenchConfig:
    targets: list[Target]
    concurrency: list[int] = field(default_factory=lambda: [1, 4, 16])
    requests_per_level: int = 32
    max_tokens: int = 256
    prompts: list[str] = field(default_factory=list)
    timeout_s: float = 120.0


def load_config(path: Path) -> BenchConfig:
    raw = yaml.safe_load(path.read_text("utf-8"))
    prompts_file = (path.parent / raw.get("prompts_file", "../prompts/prompts.jsonl")).resolve()
    prompts = [json.loads(line)["prompt"] for line in prompts_file.read_text("utf-8").splitlines() if line.strip()]
    return BenchConfig(
        targets=[Target(**t) for t in raw["targets"]],
        concurrency=raw.get("concurrency", [1, 4, 16]),
        requests_per_level=raw.get("requests_per_level", 32),
        max_tokens=raw.get("max_tokens", 256),
        prompts=prompts,
        timeout_s=raw.get("timeout_s", 120.0),
    )
