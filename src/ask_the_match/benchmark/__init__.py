"""Benchmark run directory management and multi-detector orchestration."""

from ask_the_match.benchmark.pipeline import (
    evaluate_run,
    prepare_benchmark_manifest,
    run_benchmark,
)
from ask_the_match.benchmark.run_dir import create_run_dir, resolve_run_dir

__all__ = [
    "create_run_dir",
    "evaluate_run",
    "prepare_benchmark_manifest",
    "resolve_run_dir",
    "run_benchmark",
]
