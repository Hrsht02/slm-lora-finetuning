"""End-to-end test of the generation benchmark on the tiny test model."""

import json
import subprocess
import sys

from test_train import ROOT, run, workspace  # noqa: F401  (fixture)


def test_generation_benchmark(workspace):  # noqa: F811
    assert run(workspace, "bench").returncode == 0

    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "benchmark_generation.py"),
         "--model-config", "model.yaml",
         "--adapter", "r8=outputs/runs/bench/adapter",
         "--precisions", "fp32", "--batch-sizes", "1", "2",
         "--prompt-lengths", "16", "--new-tokens", "5", "--repeats", "2",
         "--output-dir", "bench_out"],
        cwd=workspace, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr

    rows = json.loads(
        (workspace / "bench_out" / "generation.json").read_text()
    )["rows"]
    assert {r["model"] for r in rows} == {"base", "r8", "r8_merged"}
    assert len(rows) == 6
    assert all(r["throughput_tokens_per_second"] > 0 for r in rows)
