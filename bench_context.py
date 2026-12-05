#!/usr/bin/env python3
"""Long-context scaling (8K -> 110K tokens) and multi-needle codebase retrieval benchmark."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_BASE_URL = "http://127.0.0.1:9931"
DEFAULT_SEED = 42
DEFAULT_TARGETS_K = [8, 32, 64, 110]
DEFAULT_MAX_TOKENS = 4096
REQUEST_TIMEOUT_SECONDS = 600
LOAD_TIMEOUT_SECONDS = 180
POLL_INTERVAL_SECONDS = 0.5

# Deterministic needles placed at ~18%, ~52%, and ~86% depth in the synthetic codebase.
NEEDLE_EARLY_CODE = "CB-7492-NORTH"
NEEDLE_EARLY_LIMIT = 17
NEEDLE_MID_PREFIX = "OVRD-K9X4"
NEEDLE_MID_BUG_TOKEN = "latencyMs < MAX_LATENCY_MS"
NEEDLE_LATE_SHARD = "SHARD-EU-8841"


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
    timeout: float = REQUEST_TIMEOUT_SECONDS,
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


def make_filler_module(idx: int) -> str:
    region = ("us-east", "eu-west", "ap-south", "us-west")[idx % 4]
    port = 7000 + (idx % 900)
    timeout_ms = 250 + (idx * 37) % 1500
    retries = 1 + (idx % 4)
    return (
        f"// File: services/svc_{idx:04d}/handler.ts\n"
        f"export interface ServiceConfig_{idx:04d} {{\n"
        f"  readonly serviceId: string;\n"
        f"  readonly region: string;\n"
        f"  readonly port: number;\n"
        f"  readonly timeoutMs: number;\n"
        f"  readonly maxRetries: number;\n"
        f"}}\n"
        f"export const CONFIG_{idx:04d}: ServiceConfig_{idx:04d} = {{\n"
        f"  serviceId: 'svc-{idx:04d}',\n"
        f"  region: '{region}',\n"
        f"  port: {port},\n"
        f"  timeoutMs: {timeout_ms},\n"
        f"  maxRetries: {retries},\n"
        f"}};\n"
        f"export function evaluateBatch_{idx:04d}(samples: number[], scale = {(idx % 9) + 1}): number {{\n"
        f"  let acc = 0;\n"
        f"  for (let i = 0; i < samples.length; i++) {{\n"
        f"    const delta = (samples[i] - {idx % 13}) * scale;\n"
        f"    acc += delta > {timeout_ms} ? {timeout_ms} : delta;\n"
        f"  }}\n"
        f"  return samples.length > 0 ? acc / samples.length : 0;\n"
        f"}}\n"
    )


def make_early_needle() -> str:
    return (
        "// File: services/billing_settlement_v4/circuit_breaker.ts\n"
        f"export const FALLBACK_REGION_CODE = '{NEEDLE_EARLY_CODE}';\n"
        f"export const CIRCUIT_BREAKER_THRESHOLD = {NEEDLE_EARLY_LIMIT};\n"
        "export function shouldTripSettlementBreaker(consecutiveFailures: number): boolean {\n"
        "  return consecutiveFailures >= CIRCUIT_BREAKER_THRESHOLD;\n"
        "}\n"
    )


def make_mid_needle() -> str:
    return (
        "// File: services/gateway_health_probe/probe.ts\n"
        f"export const OVERRIDE_TOKEN_PREFIX = '{NEEDLE_MID_PREFIX}';\n"
        "export const MAX_LATENCY_MS = 450;\n"
        "// NOTE: Health check should trip the breaker ONLY when latency exceeds MAX_LATENCY_MS.\n"
        "export function isProbeUnhealthy(latencyMs: number): boolean {\n"
        f"  if ({NEEDLE_MID_BUG_TOKEN}) {{\n"
        "    return true;\n"
        "  }\n"
        "  return false;\n"
        "}\n"
    )


def make_late_needle() -> str:
    return (
        "// File: services/ledger_reconcile/routing.ts\n"
        f"export const SHARD_ROUTING_KEY = '{NEEDLE_LATE_SHARD}';\n"
        "export function resolveReconcileShard(tenantId: string): string {\n"
        "  return `${SHARD_ROUTING_KEY}:${tenantId}`;\n"
        "}\n"
    )


def build_codebase_prompt(target_tokens: int) -> str:
    # Each filler module (~648 chars of TypeScript) is ~235 tokens with Qwen4 BPE.
    approx_tokens_per_module = 235
    num_modules = max(18, int((target_tokens - 550) / approx_tokens_per_module))
    pos_early = max(2, int(num_modules * 0.18))
    pos_mid = max(pos_early + 2, int(num_modules * 0.52))
    pos_late = max(pos_mid + 2, int(num_modules * 0.86))

    chunks: list[str] = []
    for i in range(num_modules):
        if i == pos_early:
            chunks.append(make_early_needle())
        elif i == pos_mid:
            chunks.append(make_mid_needle())
        elif i == pos_late:
            chunks.append(make_late_needle())
        chunks.append(make_filler_module(i))

    repo_dump = "\n".join(chunks)
    return (
        "You are auditing a TypeScript monorepo dump. Read all files carefully and extract the exact facts below.\n\n"
        "```ts\n"
        f"{repo_dump}\n"
        "```\n\n"
        "Answer ONLY with a single JSON object (no markdown prose outside the JSON) matching this exact schema:\n"
        "{\n"
        '  "fallback_region_code": "<exact string from billing_settlement_v4>",\n'
        '  "circuit_breaker_threshold": <integer from billing_settlement_v4>,\n'
        '  "override_token_prefix": "<exact string from gateway_health_probe>",\n'
        '  "probe_bug_inverted_operator": <true if isProbeUnhealthy uses < instead of >, else false>,\n'
        '  "shard_routing_key": "<exact string from ledger_reconcile>"\n'
        "}\n"
    )


def extract_json_object(text: str) -> dict[str, Any] | None:
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*\n(.*?)```", cleaned, re.DOTALL | re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        parsed = json.loads(cleaned[start : end + 1])
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def score_response(content: str) -> dict[str, Any]:
    parsed = extract_json_object(content)
    if parsed is None:
        return {
            "json_valid": False,
            "early_ok": False,
            "mid_ok": False,
            "late_ok": False,
            "needles_passed": 0,
            "needles_total": 3,
        }

    early_ok = (
        parsed.get("fallback_region_code") == NEEDLE_EARLY_CODE
        and parsed.get("circuit_breaker_threshold") == NEEDLE_EARLY_LIMIT
    )
    mid_ok = (
        parsed.get("override_token_prefix") == NEEDLE_MID_PREFIX
        and parsed.get("probe_bug_inverted_operator") is True
    )
    late_ok = parsed.get("shard_routing_key") == NEEDLE_LATE_SHARD
    passed = int(early_ok) + int(mid_ok) + int(late_ok)
    return {
        "json_valid": True,
        "early_ok": early_ok,
        "mid_ok": mid_ok,
        "late_ok": late_ok,
        "needles_passed": passed,
        "needles_total": 3,
    }


def benchmark_model(
    base_url: str,
    model_id: str,
    targets_k: list[int],
    *,
    seed: int,
    max_tokens: int,
) -> dict[str, Any]:
    print(f"\n==================== {model_id} ====================", flush=True)
    unload_all(base_url)
    load_s = load_model(base_url, model_id)
    print(f"Loaded in {load_s:.1f}s", flush=True)

    tiers: list[dict[str, Any]] = []
    for target_k in targets_k:
        prompt = build_codebase_prompt(target_k * 1024)
        t0 = time.monotonic()
        resp = http_json(
            base_url,
            "/v1/chat/completions",
            method="POST",
            body={
                "model": model_id,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "seed": seed,
                "cache_prompt": False,
            },
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        wall_s = time.monotonic() - t0
        choice = resp["choices"][0]
        content = choice["message"].get("content") or ""
        finish = choice.get("finish_reason")
        timings = resp.get("timings", {})
        draft_n = timings.get("draft_n") or 0
        draft_acc = timings.get("draft_n_accepted") or 0
        mtp_pct = round((draft_acc / draft_n * 100.0) if draft_n else 0.0, 1)

        score = score_response(content)
        prompt_n = int(timings.get("prompt_n") or 0)
        prompt_ms = float(timings.get("prompt_ms") or 0.0)
        prompt_tps = round(float(timings.get("prompt_per_second") or 0.0), 1)
        decode_n = int(timings.get("predicted_n") or 0)
        decode_tps = round(float(timings.get("predicted_per_second") or 0.0), 1)

        entry = {
            "target_k": target_k,
            "prompt_tokens": prompt_n,
            "prefill_s": round(prompt_ms / 1000.0, 2),
            "prefill_tps": prompt_tps,
            "decode_tokens": decode_n,
            "decode_tps": decode_tps,
            "mtp_acceptance_pct": mtp_pct,
            "wall_s": round(wall_s, 1),
            "finish_reason": finish,
            **score,
        }
        tiers.append(entry)
        print(
            f"  [{target_k:3d}K | {prompt_n:6d} tok] prefill {prompt_tps:7.1f} t/s ({entry['prefill_s']:5.1f}s) | "
            f"decode {decode_tps:5.1f} t/s (MTP {mtp_pct:4.1f}%) | "
            f"needles {score['needles_passed']}/3 "
            f"(E={'Y' if score['early_ok'] else 'N'} M={'Y' if score['mid_ok'] else 'N'} L={'Y' if score['late_ok'] else 'N'}) | "
            f"out={decode_n} tok",
            flush=True,
        )

    total_passed = sum(t["needles_passed"] for t in tiers)
    total_needles = sum(t["needles_total"] for t in tiers)
    return {
        "model": model_id,
        "load_seconds": round(load_s, 1),
        "total_needles_passed": total_passed,
        "total_needles": total_needles,
        "tiers": tiers,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Long-context scaling and multi-needle codebase retrieval benchmark.")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="llama.cpp router base URL")
    parser.add_argument("--models", nargs="+", required=True, help="Model IDs configured on the router")
    parser.add_argument(
        "--targets-k",
        nargs="+",
        type=int,
        default=DEFAULT_TARGETS_K,
        help="Target context sizes in Ki-tokens (default: 8 32 64 110)",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="RNG seed")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS, help="Max output tokens")
    parser.add_argument("--out", default="results/context_results.json", help="Output JSON path")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    base_url = normalize_url(args.base_url)
    results: list[dict[str, Any]] = []
    try:
        for model_id in args.models:
            results.append(
                benchmark_model(
                    base_url,
                    model_id,
                    args.targets_k,
                    seed=args.seed,
                    max_tokens=args.max_tokens,
                )
            )
    except BenchmarkError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "hardware": "RTX 5090 32 GB · Ryzen 9 9950X3D · 64 GB DDR5-6000 · llama.cpp b12970",
        "kv_cache": "q8_0",
        "results": results,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved long-context results to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
