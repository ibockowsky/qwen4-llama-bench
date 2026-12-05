#!/usr/bin/env python3
"""Compare Thinking ON vs Thinking OFF on the 32-test isolated coding suite."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import bench_coding as bc

DEFAULT_BASE_URL = "http://127.0.0.1:9931"
DEFAULT_SEED = 42
DEFAULT_MAX_TOKENS = 20480
REQUEST_TIMEOUT_SECONDS = 360

TASKS = [
    ("intervals", bc.TASK_1_PROMPT, bc.test_task_1),
    ("expr_eval", bc.TASK_2_PROMPT, bc.test_task_2),
    ("async_pool", bc.TASK_3_PROMPT, bc.test_task_3),
]


def run_mode(
    base_url: str,
    model_id: str,
    enable_thinking: bool,
    *,
    seed: int,
    max_tokens: int,
) -> dict[str, Any]:
    label = "thinking_on" if enable_thinking else "thinking_off"
    print(f"\n=== {model_id} [{label}] ===", flush=True)
    bc.unload_all(base_url)
    t_load = time.monotonic()
    bc.load_model(base_url, model_id)
    load_s = time.monotonic() - t_load
    print(f"Loaded in {load_s:.1f}s", flush=True)

    tasks_out: dict[str, Any] = {}
    for task_name, prompt, tester in TASKS:
        t0 = time.monotonic()
        resp = bc.http_json(
            base_url,
            "/v1/chat/completions",
            method="POST",
            body={
                "model": model_id,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "seed": seed,
                "cache_prompt": False,
                "chat_template_kwargs": {"enable_thinking": enable_thinking},
            },
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        wall_s = time.monotonic() - t0
        choice = resp["choices"][0]
        msg = choice["message"]
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or ""
        finish = choice.get("finish_reason")
        timings = resp.get("timings", {})
        code = bc.extract_python_code(content)
        passed, total, failures = tester(code)

        decode_n = int(timings.get("predicted_n") or 0)
        decode_tps = round(float(timings.get("predicted_per_second") or 0.0), 1)
        tasks_out[task_name] = {
            "passed": passed,
            "total": total,
            "failures": failures,
            "finish_reason": finish,
            "decode_n": decode_n,
            "decode_tps": decode_tps,
            "wall_s": round(wall_s, 1),
            "reasoning_chars": len(reasoning),
            "code_lines": len(code.splitlines()),
        }
        print(
            f"  [{task_name:10s}] {passed:2d}/{total:2d} | {decode_n:5d} tok @ {decode_tps:5.1f} t/s "
            f"({wall_s:5.1f}s) | lines={len(code.splitlines()):3d} | finish={finish}"
            + (f" | fails={failures[:2]}" if failures else ""),
            flush=True,
        )

    total_passed = sum(v["passed"] for v in tasks_out.values())
    total_tests = sum(v["total"] for v in tasks_out.values())
    total_tokens = sum(v["decode_n"] for v in tasks_out.values())
    total_wall = round(sum(v["wall_s"] for v in tasks_out.values()), 1)
    avg_tps = round(
        sum(v["decode_tps"] for v in tasks_out.values()) / max(1, len(tasks_out)), 1
    )
    return {
        "model": model_id,
        "enable_thinking": enable_thinking,
        "total_passed": total_passed,
        "total_tests": total_tests,
        "total_tokens": total_tokens,
        "total_wall_s": total_wall,
        "avg_decode_tps": avg_tps,
        "tasks": tasks_out,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark Thinking ON vs OFF on 32 coding unit tests.")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="llama.cpp router base URL")
    parser.add_argument("--models", nargs="+", required=True, help="Model IDs configured on the router")
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["off", "on"],
        default=["off", "on"],
        help="Thinking modes to run (default: off on)",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="RNG seed")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS, help="Max output tokens")
    parser.add_argument("--out", default="results/thinking_results.json", help="Output JSON path")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    base_url = bc.normalize_url(args.base_url)
    results: list[dict[str, Any]] = []
    try:
        for model_id in args.models:
            for mode in args.modes:
                results.append(
                    run_mode(
                        base_url,
                        model_id,
                        mode == "on",
                        seed=args.seed,
                        max_tokens=args.max_tokens,
                    )
                )
    except bc.BenchmarkError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "hardware": "RTX 5090 32 GB · Ryzen 9 9950X3D · 64 GB DDR5-6000 · llama.cpp b12970",
        "results": results,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved thinking comparison results to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
