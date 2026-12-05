#!/usr/bin/env python3
"""Developer multimodal/vision benchmark (mmproj-BF16) across 4 screenshots (16 checks)."""

from __future__ import annotations

import argparse
import base64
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
DEFAULT_MAX_TOKENS = 4096
REQUEST_TIMEOUT_SECONDS = 240
LOAD_TIMEOUT_SECONDS = 180
POLL_INTERVAL_SECONDS = 0.5
FIXTURES_DIR = Path(__file__).parent / "fixtures" / "vision"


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


def image_to_data_url(image_path: Path) -> str:
    raw = image_path.read_bytes()
    encoded = base64.b64encode(raw).decode("ascii")
    return f"data:image/png;base64,{encoded}"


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


def score_terminal(parsed: dict[str, Any] | None) -> dict[str, bool]:
    if not parsed:
        return {"file_and_line": False, "function_name": False, "ledger_id": False, "test_counts": False}
    src_file = str(parsed.get("source_file", "")).strip()
    return {
        "file_and_line": "src/payments/settlement.py" in src_file and parsed.get("line_number") == 248,
        "function_name": str(parsed.get("function_name", "")).strip() == "reconcile_batch",
        "ledger_id": str(parsed.get("ledger_id", "")).strip() == "TX-90418-EUR",
        "test_counts": parsed.get("failed_count") == 3 and parsed.get("passed_count") == 19,
    }


def score_dashboard(parsed: dict[str, Any] | None) -> dict[str, bool]:
    if not parsed:
        return {"error_budget_pct": False, "spike_day": False, "spike_value_ms": False, "delta_thu_minus_mon": False}
    budget = parsed.get("error_budget_remaining_pct")
    budget_ok = isinstance(budget, (int, float)) and abs(float(budget) - 62.4) < 0.05
    day = str(parsed.get("spike_day", "")).strip().lower()
    return {
        "error_budget_pct": budget_ok,
        "spike_day": day in ("thu", "thursday"),
        "spike_value_ms": parsed.get("spike_value_ms") == 486,
        "delta_thu_minus_mon": parsed.get("delta_thu_minus_mon_ms") == 374,
    }


def score_ui_defects(parsed: dict[str, Any] | None) -> dict[str, bool]:
    if not parsed:
        return {"overlapping_badge": False, "clipped_button": False, "misaligned_button": False, "enterprise_price": False}
    badge = str(parsed.get("overlapping_badge_text", "")).strip().upper()
    misaligned = str(parsed.get("misaligned_button_label", "")).strip().lower()
    price = parsed.get("enterprise_price_usd")
    price_ok = price == 149 or str(price).strip().lstrip("$") == "149"
    return {
        "overlapping_badge": "SAVE 20%" in badge,
        "clipped_button": parsed.get("clipped_button_present") is True,
        "misaligned_button": misaligned == "cancel",
        "enterprise_price": price_ok,
    }


def score_architecture(parsed: dict[str, Any] | None) -> dict[str, bool]:
    if not parsed:
        return {"edge_to_order_port": False, "order_retries": False, "timeout_target": False, "client_to_replica_hops": False}
    timeout_target = str(parsed.get("payment_timeout_target", "")).upper()
    return {
        "edge_to_order_port": parsed.get("edge_to_order_port") == 8443,
        "order_retries": parsed.get("order_to_payment_retries") == 3,
        "timeout_target": "DLQ-07" in timeout_target or "DEAD-LETTER" in timeout_target,
        "client_to_replica_hops": parsed.get("client_to_replica_hops") == 5,
    }


VISION_TASKS: list[tuple[str, str, str, Any]] = [
    (
        "terminal_ocr",
        "01_terminal_stacktrace.png",
        (
            "Inspect this terminal screenshot carefully and return ONLY a single JSON object matching:\n"
            "{\n"
            '  "source_file": "<exact failing production source file path from the deepest traceback frame>",\n'
            '  "line_number": <integer line number in that source file>,\n'
            '  "function_name": "<exact function name in that deepest frame>",\n'
            '  "ledger_id": "<exact ledger_id value from the exception message>",\n'
            '  "failed_count": <integer total failed tests>,\n'
            '  "passed_count": <integer total passed tests>\n'
            "}"
        ),
        score_terminal,
    ),
    (
        "dashboard_chart",
        "02_metrics_dashboard.png",
        (
            "Inspect this observability dashboard screenshot and return ONLY a single JSON object matching:\n"
            "{\n"
            '  "error_budget_remaining_pct": <number without percent sign>,\n'
            '  "spike_day": "<weekday abbreviation of the highest latency bar, e.g. Mon/Tue/Wed/Thu/Fri/Sat>",\n'
            '  "spike_value_ms": <integer ms value of that highest bar>,\n'
            '  "delta_thu_minus_mon_ms": <integer difference: Thursday latency minus Monday latency>\n'
            "}"
        ),
        score_dashboard,
    ),
    (
        "ui_defects",
        "03_ui_layout_defects.png",
        (
            "Inspect this UI modal screenshot for visual layout defects and return ONLY a single JSON object matching:\n"
            "{\n"
            '  "overlapping_badge_text": "<exact text inside the pill badge that visually overlaps a card heading>",\n'
            '  "clipped_button_present": <true if any button text/box is clipped by the modal border, else false>,\n'
            '  "misaligned_button_label": "<exact label of the footer button that is vertically misaligned/dropped down>",\n'
            '  "enterprise_price_usd": <integer monthly USD price shown for the Enterprise plan>\n'
            "}"
        ),
        score_ui_defects,
    ),
    (
        "arch_topology",
        "04_architecture_diagram.png",
        (
            "Trace the directed arrows in this microservice topology diagram carefully and return ONLY a single JSON object matching:\n"
            "{\n"
            '  "edge_to_order_port": <integer port number on the arrow from Edge Proxy to Order API>,\n'
            '  "order_to_payment_retries": <integer retry count on the arrow from Order API to Payment Engine>,\n'
            '  "payment_timeout_target": "<exact destination box name and code that Payment Engine routes to on timeout>",\n'
            '  "client_to_replica_hops": <integer number of directed arrows (edges) along the path from Client to Read Replica>\n'
            "}"
        ),
        score_architecture,
    ),
]


def benchmark_model(
    base_url: str,
    model_id: str,
    *,
    seed: int,
    max_tokens: int,
) -> dict[str, Any]:
    print(f"\n==================== {model_id} ====================", flush=True)
    unload_all(base_url)
    load_s = load_model(base_url, model_id)
    print(f"Loaded in {load_s:.1f}s", flush=True)

    tasks_out: dict[str, Any] = {}
    for task_name, filename, prompt, scorer in VISION_TASKS:
        img_path = FIXTURES_DIR / filename
        if not img_path.is_file():
            raise BenchmarkError(f"Missing vision fixture: {img_path}")
        data_url = image_to_data_url(img_path)

        t0 = time.monotonic()
        resp = http_json(
            base_url,
            "/v1/chat/completions",
            method="POST",
            body={
                "model": model_id,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": data_url}},
                            {"type": "text", "text": prompt},
                        ],
                    }
                ],
                "max_tokens": max_tokens,
                "seed": seed,
                "cache_prompt": False,
            },
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        wall_s = time.monotonic() - t0
        choice = resp["choices"][0]
        content = choice["message"].get("content") or ""
        timings = resp.get("timings", {})
        draft_n = timings.get("draft_n") or 0
        draft_acc = timings.get("draft_n_accepted") or 0
        mtp_pct = round((draft_acc / draft_n * 100.0) if draft_n else 0.0, 1)

        parsed = extract_json_object(content)
        checks = scorer(parsed)
        passed = sum(int(v) for v in checks.values())
        total = len(checks)

        prompt_n = int(timings.get("prompt_n") or 0)
        prompt_ms = float(timings.get("prompt_ms") or 0.0)
        prompt_tps = round(float(timings.get("prompt_per_second") or 0.0), 1)
        decode_n = int(timings.get("predicted_n") or 0)
        decode_tps = round(float(timings.get("predicted_per_second") or 0.0), 1)

        tasks_out[task_name] = {
            "fixture": filename,
            "passed": passed,
            "total": total,
            "checks": checks,
            "json_valid": parsed is not None,
            "prompt_tokens": prompt_n,
            "prefill_s": round(prompt_ms / 1000.0, 2),
            "prefill_tps": prompt_tps,
            "decode_tokens": decode_n,
            "decode_tps": decode_tps,
            "mtp_acceptance_pct": mtp_pct,
            "wall_s": round(wall_s, 1),
        }
        failed_keys = [k for k, v in checks.items() if not v]
        print(
            f"  [{task_name:15s}] {passed}/{total} | {prompt_n:4d} ptok ({prompt_ms/1000.0:4.2f}s) | "
            f"{decode_n:4d} tok @ {decode_tps:5.1f} t/s (MTP {mtp_pct:4.1f}%) | wall {wall_s:4.1f}s"
            + (f" | miss={failed_keys}" if failed_keys else ""),
            flush=True,
        )

    total_passed = sum(t["passed"] for t in tasks_out.values())
    total_checks = sum(t["total"] for t in tasks_out.values())
    total_tokens = sum(t["decode_tokens"] for t in tasks_out.values())
    total_wall = round(sum(t["wall_s"] for t in tasks_out.values()), 1)
    avg_decode_tps = round(
        sum(t["decode_tps"] for t in tasks_out.values()) / max(1, len(tasks_out)), 1
    )
    avg_prefill_s = round(
        sum(t["prefill_s"] for t in tasks_out.values()) / max(1, len(tasks_out)), 2
    )

    return {
        "model": model_id,
        "load_seconds": round(load_s, 1),
        "total_passed": total_passed,
        "total_checks": total_checks,
        "total_decode_tokens": total_tokens,
        "total_wall_s": total_wall,
        "avg_prefill_s": avg_prefill_s,
        "avg_decode_tps": avg_decode_tps,
        "tasks": tasks_out,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Developer multimodal/vision benchmark for llama.cpp router models.")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="llama.cpp router base URL")
    parser.add_argument("--models", nargs="+", required=True, help="Model IDs configured on the router")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="RNG seed")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS, help="Max output tokens")
    parser.add_argument("--out", default="results/vision_results.json", help="Output JSON path")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    base_url = normalize_url(args.base_url)
    results: list[dict[str, Any]] = []
    try:
        for model_id in args.models:
            results.append(benchmark_model(base_url, model_id, seed=args.seed, max_tokens=args.max_tokens))
    except BenchmarkError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "hardware": "RTX 5090 32 GB · Ryzen 9 9950X3D · 64 GB DDR5-6000 · llama.cpp b12970",
        "mmproj": "mmproj-Qwen4-35B-A3B-BF16.gguf",
        "image_resolution": "920x520",
        "results": results,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved vision benchmark results to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
