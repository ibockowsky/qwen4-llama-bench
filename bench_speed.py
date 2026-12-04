#!/usr/bin/env python3
"""Benchmark prefill, decode speed, MTP acceptance, and GPU VRAM across llama.cpp router models."""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_BASE_URL = "http://127.0.0.1:9931"
DEFAULT_SEED = 42
DEFAULT_TIMEOUT_SECONDS = 240
LOAD_TIMEOUT_SECONDS = 180
POLL_INTERVAL_SECONDS = 0.5

PREFILL_CODE_BLOCK = "\n".join(
    [
        f"export function computeMetric_{i}(xs: number[], factor = {i % 7 + 1}): "
        f"{{ sum: number; avg: number; max: number }} {{"
        f" let sum = 0, max = -Infinity;"
        f" for (const x of xs) {{ const v = x * factor; sum += v; if (v > max) max = v; }}"
        f" return {{ sum, avg: xs.length ? sum / xs.length : 0, max }}; }}"
        for i in range(60)
    ]
)

PREFILL_PROMPT = (
    "Read the TypeScript functions below and reply ONLY with the highest function index number.\n\n"
    f"```ts\n{PREFILL_CODE_BLOCK}\n```"
)

DECODE_PROMPT = (
    "Write a TypeScript AsyncSemaphore class with acquire(), release(), and "
    "withPermit<T>(fn: () => Promise<T>): Promise<T>, handling FIFO fairness and "
    "exceptions safely. Keep explanation brief."
)


class BenchmarkError(Exception):
    """Expected benchmark runtime error."""


def normalize_url(url: str) -> str:
    cleaned = url.rstrip("/")
    return cleaned[:-3] if cleaned.endswith("/v1") else cleaned


def http_json(
    base_url: str,
    path: str,
    *,
    method: str = "GET",
    body: dict[str, Any] | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(f"{base_url}{path}", data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw) if raw.strip() else {}
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as err:
        raise BenchmarkError(f"{method} {base_url}{path} failed: {err}") from err


def unload_all(base_url: str) -> None:
    models = http_json(base_url, "/models").get("data", [])
    loaded = [m["id"] for m in models if m.get("status", {}).get("value") in ("loaded", "sleeping")]
    for model_id in loaded:
        http_json(base_url, "/models/unload", method="POST", body={"model": model_id})
    deadline = time.monotonic() + 30
    while loaded and time.monotonic() < deadline:
        current = http_json(base_url, "/models").get("data", [])
        if all(m.get("status", {}).get("value") == "unloaded" for m in current if m["id"] in loaded):
            return
        time.sleep(POLL_INTERVAL_SECONDS)


def load_model(base_url: str, model_id: str) -> float:
    t0 = time.monotonic()
    http_json(base_url, "/models/load", method="POST", body={"model": model_id})
    deadline = time.monotonic() + LOAD_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        current = http_json(base_url, "/models").get("data", [])
        state = next((m.get("status", {}).get("value") for m in current if m["id"] == model_id), None)
        if state == "loaded":
            return time.monotonic() - t0
        if state == "unloaded":
            raise BenchmarkError(f"Model failed to load: {model_id}")
        time.sleep(POLL_INTERVAL_SECONDS)
    raise BenchmarkError(f"Timed out loading model: {model_id}")


def run_completion(
    base_url: str,
    model_id: str,
    prompt: str,
    *,
    max_tokens: int,
    seed: int,
    cache_prompt: bool,
) -> dict[str, Any]:
    resp = http_json(
        base_url,
        "/v1/chat/completions",
        method="POST",
        body={
            "model": model_id,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "seed": seed,
            "cache_prompt": cache_prompt,
        },
    )
    timings = resp.get("timings", {})
    draft_n = timings.get("draft_n") or 0
    draft_accepted = timings.get("draft_n_accepted") or 0
    return {
        "prompt_tokens": timings.get("prompt_n", 0),
        "prompt_tps": round(float(timings.get("prompt_per_second", 0.0)), 1),
        "decode_tokens": timings.get("predicted_n", 0),
        "decode_tps": round(float(timings.get("predicted_per_second", 0.0)), 1),
        "mtp_acceptance_pct": round((draft_accepted / draft_n * 100.0) if draft_n else 0.0, 1),
    }


def benchmark_model(base_url: str, model_id: str, seed: int) -> dict[str, Any]:
    print(f"\n=== {model_id} ===", flush=True)
    unload_all(base_url)
    load_s = load_model(base_url, model_id)
    print(f"Loaded in {load_s:.1f}s", flush=True)

    cold = run_completion(base_url, model_id, DECODE_PROMPT, max_tokens=512, seed=seed, cache_prompt=False)
    print(f"  [decode cold] {cold['decode_tps']} t/s (MTP {cold['mtp_acceptance_pct']}%)", flush=True)

    warm = run_completion(base_url, model_id, DECODE_PROMPT, max_tokens=512, seed=seed, cache_prompt=True)
    print(f"  [decode warm] {warm['decode_tps']} t/s (MTP {warm['mtp_acceptance_pct']}%)", flush=True)

    prefill = run_completion(base_url, model_id, PREFILL_PROMPT, max_tokens=128, seed=seed, cache_prompt=False)
    print(
        f"  [prefill {prefill['prompt_tokens']} tok] {prefill['prompt_tps']} t/s",
        flush=True,
    )

    return {
        "model": model_id,
        "load_seconds": round(load_s, 1),
        "decode_cold_tps": cold["decode_tps"],
        "decode_warm_tps": warm["decode_tps"],
        "mtp_acceptance_pct": warm["mtp_acceptance_pct"],
        "prefill_tokens": prefill["prompt_tokens"],
        "prefill_tps": prefill["prompt_tps"],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark llama.cpp router models for prefill and decode speed.")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="llama.cpp router base URL")
    parser.add_argument("--models", nargs="+", required=True, help="Model IDs configured on the router")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="RNG seed for reproducibility")
    parser.add_argument("--out", default="results/speed_results.json", help="Output JSON file path")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    base_url = normalize_url(args.base_url)
    results: list[dict[str, Any]] = []
    try:
        for model_id in args.models:
            results.append(benchmark_model(base_url, model_id, args.seed))
    except BenchmarkError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"results": results}, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved results to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
