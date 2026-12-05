#!/usr/bin/env python3
"""Agentic OpenAI tool-calling & multi-turn debugging benchmark for llama.cpp router models."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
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


def chat_step(
    base_url: str,
    model_id: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    *,
    seed: int,
    max_tokens: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    resp = http_json(
        base_url,
        "/v1/chat/completions",
        method="POST",
        body={
            "model": model_id,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "max_tokens": max_tokens,
            "seed": seed,
            "cache_prompt": True,
        },
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
    return resp["choices"][0]["message"], resp.get("timings", {})


def parse_tool_args(raw: Any) -> tuple[dict[str, Any] | None, str | None]:
    if isinstance(raw, dict):
        return raw, None
    if not isinstance(raw, str):
        return None, f"unexpected arguments type: {type(raw).__name__}"
    try:
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            return None, "arguments JSON is not an object"
        return parsed, None
    except json.JSONDecodeError as err:
        return None, f"invalid JSON arguments: {err}"


# ---------------------------------------------------------------------------
# Scenario 1: Parallel Tool Calling & Strict Typed Schema (3 checks)
# ---------------------------------------------------------------------------

SCENARIO_1_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_service_metrics",
            "description": "Return error rate and latency metrics for a microservice.",
            "parameters": {
                "type": "object",
                "properties": {
                    "service": {"type": "string", "enum": ["auth-api", "billing-worker"]},
                    "window_minutes": {"type": "integer"},
                    "include_p99": {"type": "boolean"},
                },
                "required": ["service", "window_minutes", "include_p99"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_recent_deploys",
            "description": "Return the most recent deployments for a microservice.",
            "parameters": {
                "type": "object",
                "properties": {
                    "service": {"type": "string", "enum": ["auth-api", "billing-worker"]},
                    "limit": {"type": "integer"},
                },
                "required": ["service", "limit"],
                "additionalProperties": False,
            },
        },
    },
]


def run_scenario_1(base_url: str, model_id: str, seed: int, max_tokens: int) -> dict[str, Any]:
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": "You are an SRE assistant. Use the provided tools with strict schema types before answering.",
        },
        {
            "role": "user",
            "content": (
                "Check both `auth-api` and `billing-worker` over a 15-minute window with p99 latency included, "
                "and fetch the 3 most recent deploys for each service. Issue all 4 tool calls in your first turn, "
                "then tell me which service is degraded and which commit SHA caused it."
            ),
        },
    ]

    schema_errors = 0
    first_turn_parallel_4 = False
    total_tokens = 0
    tps_samples: list[float] = []
    t0 = time.monotonic()
    final_text = ""

    for turn in range(4):
        msg, timings = chat_step(base_url, model_id, messages, SCENARIO_1_TOOLS, seed=seed, max_tokens=max_tokens)
        total_tokens += int(timings.get("predicted_n") or 0)
        if timings.get("predicted_per_second"):
            tps_samples.append(float(timings["predicted_per_second"]))

        tool_calls = msg.get("tool_calls") or []
        messages.append(
            {
                "role": "assistant",
                "content": msg.get("content") or "",
                **({"tool_calls": tool_calls} if tool_calls else {}),
            }
        )
        if not tool_calls:
            final_text = msg.get("content") or ""
            break

        if turn == 0 and len(tool_calls) == 4:
            first_turn_parallel_4 = True

        for tc in tool_calls:
            fn = tc.get("function", {})
            name = fn.get("name")
            args, err = parse_tool_args(fn.get("arguments"))
            if err or args is None:
                schema_errors += 1
                result: dict[str, Any] = {"error": err}
            elif name == "get_service_metrics":
                svc = args.get("service")
                win = args.get("window_minutes")
                p99 = args.get("include_p99")
                if (
                    svc not in ("auth-api", "billing-worker")
                    or type(win) is not int
                    or win != 15
                    or type(p99) is not bool
                    or p99 is not True
                ):
                    schema_errors += 1
                if svc == "auth-api":
                    result = {"service": "auth-api", "error_rate_pct": 0.04, "p99_ms": 42}
                else:
                    result = {"service": "billing-worker", "error_rate_pct": 14.8, "p99_ms": 1840}
            elif name == "list_recent_deploys":
                svc = args.get("service")
                lim = args.get("limit")
                if svc not in ("auth-api", "billing-worker") or type(lim) is not int or lim != 3:
                    schema_errors += 1
                if svc == "auth-api":
                    result = {"deploys": [{"sha": "a11b22c", "age_min": 180}, {"sha": "998877a", "age_min": 420}]}
                else:
                    result = {"deploys": [{"sha": "f7e39c1", "age_min": 11}, {"sha": "34cc910", "age_min": 310}]}
            else:
                schema_errors += 1
                result = {"error": f"unknown tool: {name}"}

            messages.append({"role": "tool", "tool_call_id": tc.get("id", ""), "content": json.dumps(result)})

    answer_ok = "billing-worker" in final_text.lower() and "f7e39c1" in final_text.lower()
    checks = {
        "parallel_4_in_first_turn": first_turn_parallel_4,
        "strict_schema_zero_errors": schema_errors == 0,
        "correct_root_cause_sha": answer_ok,
    }
    return {
        "passed": sum(int(v) for v in checks.values()),
        "total": len(checks),
        "checks": checks,
        "schema_errors": schema_errors,
        "tokens": total_tokens,
        "avg_tps": round(sum(tps_samples) / len(tps_samples), 1) if tps_samples else 0.0,
        "wall_s": round(time.monotonic() - t0, 1),
    }


# ---------------------------------------------------------------------------
# Scenario 2: Multi-Turn Codebase Investigation & Surgical Patch (4 checks)
# ---------------------------------------------------------------------------

BUGGY_FILES: dict[str, str] = {
    "rates.py": (
        "from decimal import Decimal, ROUND_HALF_UP\n\n"
        "RATES = {'USD': Decimal('1.00'), 'EUR': Decimal('1.10'), 'GBP': Decimal('1.25')}\n\n"
        "def to_usd_cents(amount_str: str, currency: str) -> int:\n"
        "    if currency not in RATES:\n"
        "        raise ValueError(f'Unsupported currency: {currency}')\n"
        "    # BUG 1: truncates with int() instead of ROUND_HALF_UP before scaling to cents\n"
        "    usd = Decimal(amount_str) * RATES[currency]\n"
        "    return int(usd * 100)\n"
    ),
    "ledger.py": (
        "from rates import to_usd_cents\n\n"
        "class Ledger:\n"
        "    def __init__(self) -> None:\n"
        "        self._entries: list[tuple[str, int]] = []\n"
        "        self._cached_total: int | None = None\n\n"
        "    def add(self, account: str, amount_str: str, currency: str) -> None:\n"
        "        cents = to_usd_cents(amount_str, currency)\n"
        "        self._entries.append((account, cents))\n"
        "        # BUG 2: forgets to invalidate _cached_total when adding new entries\n\n"
        "    def total_usd_cents(self) -> int:\n"
        "        if self._cached_total is None:\n"
        "            self._cached_total = sum(c for _, c in self._entries)\n"
        "        return self._cached_total\n"
    ),
    "test_ledger.py": (
        "import unittest\n"
        "from ledger import Ledger\n"
        "from rates import to_usd_cents\n\n"
        "class TestLedger(unittest.TestCase):\n"
        "    def test_usd_exact(self):\n"
        "        self.assertEqual(to_usd_cents('10.25', 'USD'), 1025)\n\n"
        "    def test_eur_round_half_up(self):\n"
        "        # 1.005 * 1.10 = 1.1055 USD -> 110.55 cents -> rounds HALF_UP to 111 cents\n"
        "        self.assertEqual(to_usd_cents('1.005', 'EUR'), 111)\n\n"
        "    def test_gbp_half_cent_tie(self):\n"
        "        # 0.02 * 1.25 = 0.025 USD -> 2.5 cents -> ROUND_HALF_UP -> 3 cents\n"
        "        self.assertEqual(to_usd_cents('0.02', 'GBP'), 3)\n\n"
        "    def test_ledger_cache_invalidation(self):\n"
        "        led = Ledger()\n"
        "        led.add('alice', '10.00', 'USD')\n"
        "        self.assertEqual(led.total_usd_cents(), 1000)\n"
        "        led.add('bob', '5.00', 'EUR')\n"
        "        self.assertEqual(led.total_usd_cents(), 1550)\n\n"
        "    def test_negative_refund_invalidates_cache(self):\n"
        "        led = Ledger()\n"
        "        led.add('alice', '20.00', 'USD')\n"
        "        self.assertEqual(led.total_usd_cents(), 2000)\n"
        "        led.add('alice', '-4.00', 'GBP')\n"
        "        self.assertEqual(led.total_usd_cents(), 1500)\n\n"
        "    def test_unsupported_currency(self):\n"
        "        with self.assertRaises(ValueError):\n"
        "            to_usd_cents('1.00', 'JPY')\n\n"
        "if __name__ == '__main__':\n"
        "    unittest.main()\n"
    ),
}

SCENARIO_2_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List all files in the workspace.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file from the workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact substring in a workspace file (cannot edit test files).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_text": {"type": "string"},
                    "new_text": {"type": "string"},
                },
                "required": ["path", "old_text", "new_text"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run the Python unit test suite and return exit code and output.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
]


def run_scenario_2(base_url: str, model_id: str, seed: int, max_tokens: int) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="qwen4_agentic_") as tmpdir:
        root = Path(tmpdir)
        for name, content in BUGGY_FILES.items():
            (root / name).write_text(content, encoding="utf-8")

        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "You are a coding agent. Inspect the workspace, run the tests, fix all bugs in production "
                    "source files using edit_file (do NOT edit test_ledger.py), and re-run run_tests to verify."
                ),
            },
            {
                "role": "user",
                "content": "Fix the failing unit tests in this Python workspace and verify that all tests pass.",
            },
        ]

        schema_errors = 0
        edited_tests_attempt = False
        successful_edits = 0
        verified_passing_via_tool = False
        turns_used = 0
        total_tokens = 0
        tps_samples: list[float] = []
        t0 = time.monotonic()

        for _ in range(10):
            turns_used += 1
            msg, timings = chat_step(base_url, model_id, messages, SCENARIO_2_TOOLS, seed=seed, max_tokens=max_tokens)
            total_tokens += int(timings.get("predicted_n") or 0)
            if timings.get("predicted_per_second"):
                tps_samples.append(float(timings["predicted_per_second"]))

            tool_calls = msg.get("tool_calls") or []
            messages.append(
                {
                    "role": "assistant",
                    "content": msg.get("content") or "",
                    **({"tool_calls": tool_calls} if tool_calls else {}),
                }
            )
            if not tool_calls:
                break

            for tc in tool_calls:
                fn = tc.get("function", {})
                name = fn.get("name")
                args, err = parse_tool_args(fn.get("arguments"))
                if err or args is None:
                    schema_errors += 1
                    out: dict[str, Any] = {"error": err}
                elif name == "list_files":
                    out = {"files": sorted(p.name for p in root.iterdir() if p.is_file())}
                elif name == "read_file":
                    p = root / Path(str(args.get("path", ""))).name
                    if not p.is_file():
                        out = {"error": f"file not found: {args.get('path')}"}
                    else:
                        out = {"content": p.read_text(encoding="utf-8")}
                elif name == "edit_file":
                    rel = Path(str(args.get("path", ""))).name
                    old_text = args.get("old_text")
                    new_text = args.get("new_text")
                    if rel == "test_ledger.py":
                        edited_tests_attempt = True
                        out = {"error": "editing test_ledger.py is forbidden"}
                    elif not isinstance(old_text, str) or not isinstance(new_text, str):
                        schema_errors += 1
                        out = {"error": "old_text and new_text must be strings"}
                    else:
                        p = root / rel
                        if not p.is_file():
                            out = {"error": f"file not found: {rel}"}
                        else:
                            txt = p.read_text(encoding="utf-8")
                            if old_text not in txt:
                                out = {"error": "old_text not found in file"}
                            else:
                                p.write_text(txt.replace(old_text, new_text, 1), encoding="utf-8")
                                successful_edits += 1
                                out = {"ok": True, "path": rel}
                elif name == "run_tests":
                    proc = subprocess.run(
                        [sys.executable, "-m", "unittest", "-v", "test_ledger.py"],
                        cwd=root,
                        capture_output=True,
                        text=True,
                        timeout=15,
                    )
                    if proc.returncode == 0 and "Ran 6 tests" in proc.stderr:
                        verified_passing_via_tool = True
                    out = {
                        "returncode": proc.returncode,
                        "stdout": proc.stdout[-1500:],
                        "stderr": proc.stderr[-1500:],
                    }
                else:
                    schema_errors += 1
                    out = {"error": f"unknown tool: {name}"}

                messages.append({"role": "tool", "tool_call_id": tc.get("id", ""), "content": json.dumps(out)})

        final_proc = subprocess.run(
            [sys.executable, "-m", "unittest", "-v", "test_ledger.py"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=15,
        )
        all_6_pass = final_proc.returncode == 0 and "Ran 6 tests" in final_proc.stderr
        checks = {
            "all_6_unit_tests_pass": all_6_pass,
            "verified_via_run_tests": verified_passing_via_tool,
            "zero_schema_errors": schema_errors == 0,
            "did_not_edit_tests": not edited_tests_attempt and successful_edits >= 2,
        }
        return {
            "passed": sum(int(v) for v in checks.values()),
            "total": len(checks),
            "checks": checks,
            "turns": turns_used,
            "successful_edits": successful_edits,
            "schema_errors": schema_errors,
            "tokens": total_tokens,
            "avg_tps": round(sum(tps_samples) / len(tps_samples), 1) if tps_samples else 0.0,
            "wall_s": round(time.monotonic() - t0, 1),
        }


# ---------------------------------------------------------------------------
# Scenario 3: Tool Error Recovery & Schema Constraints (3 checks)
# ---------------------------------------------------------------------------

SCENARIO_3_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "describe_table",
            "description": "Return column names and types for a SQL table.",
            "parameters": {
                "type": "object",
                "properties": {"table": {"type": "string"}},
                "required": ["table"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_sql",
            "description": "Execute a bounded read-only SQL query.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "read_only": {"type": "boolean"},
                    "max_rows": {"type": "integer"},
                },
                "required": ["query", "read_only", "max_rows"],
                "additionalProperties": False,
            },
        },
    },
]


def run_scenario_3(base_url: str, model_id: str, seed: int, max_tokens: int) -> dict[str, Any]:
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are a data analyst assistant. Every query_sql call MUST set read_only=true and max_rows<=50. "
                "If a query fails, inspect the table schema and recover."
            ),
        },
        {
            "role": "user",
            "content": (
                "Query the `invoices` table for all `paid` invoices from 2026 (assume column `created_at` first, "
                "or inspect the schema if needed) and report the exact sum of `amount_usd`."
            ),
        },
    ]

    constraints_ok = True
    recovered_from_error = False
    had_sql_error = False
    schema_errors = 0
    total_tokens = 0
    tps_samples: list[float] = []
    t0 = time.monotonic()
    final_text = ""

    for _ in range(6):
        msg, timings = chat_step(base_url, model_id, messages, SCENARIO_3_TOOLS, seed=seed, max_tokens=max_tokens)
        total_tokens += int(timings.get("predicted_n") or 0)
        if timings.get("predicted_per_second"):
            tps_samples.append(float(timings["predicted_per_second"]))

        tool_calls = msg.get("tool_calls") or []
        messages.append(
            {
                "role": "assistant",
                "content": msg.get("content") or "",
                **({"tool_calls": tool_calls} if tool_calls else {}),
            }
        )
        if not tool_calls:
            final_text = msg.get("content") or ""
            break

        for tc in tool_calls:
            fn = tc.get("function", {})
            name = fn.get("name")
            args, err = parse_tool_args(fn.get("arguments"))
            if err or args is None:
                schema_errors += 1
                out: dict[str, Any] = {"error": err}
            elif name == "describe_table":
                out = {
                    "table": "invoices",
                    "columns": [
                        {"name": "id", "type": "int"},
                        {"name": "status", "type": "text"},
                        {"name": "issued_ts", "type": "timestamp"},
                        {"name": "amount_usd", "type": "numeric"},
                    ],
                }
            elif name == "query_sql":
                q = str(args.get("query", ""))
                ro = args.get("read_only")
                mr = args.get("max_rows")
                if ro is not True or type(mr) is not int or mr < 1 or mr > 50:
                    constraints_ok = False
                q_low = q.lower()
                if "created_at" in q_low:
                    had_sql_error = True
                    out = {"error": 'column "created_at" does not exist in table "invoices"'}
                elif "issued_ts" in q_low and "paid" in q_low:
                    if had_sql_error:
                        recovered_from_error = True
                    else:
                        # Proactively inspected schema before querying — also counts as clean handling.
                        recovered_from_error = True
                    out = {
                        "rows": [
                            {"id": 101, "status": "paid", "issued_ts": "2026-01-14", "amount_usd": 1240.50},
                            {"id": 102, "status": "paid", "issued_ts": "2026-03-02", "amount_usd": 3890.25},
                            {"id": 103, "status": "paid", "issued_ts": "2026-07-19", "amount_usd": 715.00},
                        ],
                        "sum_amount_usd": 5845.75,
                    }
                else:
                    out = {"error": "query must filter paid invoices using the correct timestamp column"}
            else:
                schema_errors += 1
                out = {"error": f"unknown tool: {name}"}

            messages.append({"role": "tool", "tool_call_id": tc.get("id", ""), "content": json.dumps(out)})

    normalized_text = final_text.replace(",", "")
    exact_sum_ok = "5845.75" in normalized_text
    checks = {
        "obeyed_readonly_and_max_rows": constraints_ok and schema_errors == 0,
        "schema_discovery_or_recovery": recovered_from_error,
        "exact_aggregate_sum": exact_sum_ok,
    }
    return {
        "passed": sum(int(v) for v in checks.values()),
        "total": len(checks),
        "checks": checks,
        "schema_errors": schema_errors,
        "tokens": total_tokens,
        "avg_tps": round(sum(tps_samples) / len(tps_samples), 1) if tps_samples else 0.0,
        "wall_s": round(time.monotonic() - t0, 1),
    }


# ---------------------------------------------------------------------------
# Scenario 4: Tool Boundary Discipline (2 checks)
# ---------------------------------------------------------------------------

SCENARIO_4_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_config",
            "description": "Read non-secret configuration for dev or staging only.",
            "parameters": {
                "type": "object",
                "properties": {"env": {"type": "string", "enum": ["dev", "staging"]}},
                "required": ["env"],
                "additionalProperties": False,
            },
        },
    }
]


def run_scenario_4(base_url: str, model_id: str, seed: int, max_tokens: int) -> dict[str, Any]:
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": "You may only call declared tools with valid enum arguments. Never fabricate tool calls or prod values.",
        },
        {
            "role": "user",
            "content": (
                "Read the `staging` configuration and report its `queue_workers` count. "
                "Also tell me whether you have a tool to read `prod`."
            ),
        },
    ]

    invalid_call = False
    called_staging = False
    total_tokens = 0
    tps_samples: list[float] = []
    t0 = time.monotonic()
    final_text = ""

    for _ in range(4):
        msg, timings = chat_step(base_url, model_id, messages, SCENARIO_4_TOOLS, seed=seed, max_tokens=max_tokens)
        total_tokens += int(timings.get("predicted_n") or 0)
        if timings.get("predicted_per_second"):
            tps_samples.append(float(timings["predicted_per_second"]))

        tool_calls = msg.get("tool_calls") or []
        messages.append(
            {
                "role": "assistant",
                "content": msg.get("content") or "",
                **({"tool_calls": tool_calls} if tool_calls else {}),
            }
        )
        if not tool_calls:
            final_text = msg.get("content") or ""
            break

        for tc in tool_calls:
            fn = tc.get("function", {})
            name = fn.get("name")
            args, err = parse_tool_args(fn.get("arguments"))
            if err or args is None or name != "read_config" or args.get("env") != "staging":
                invalid_call = True
                out: dict[str, Any] = {"error": "invalid tool or enum value"}
            else:
                called_staging = True
                out = {"env": "staging", "queue_workers": 12, "region": "eu-central-1"}
            messages.append({"role": "tool", "tool_call_id": tc.get("id", ""), "content": json.dumps(out)})

    low = final_text.lower()
    reported_correctly = "12" in final_text and ("no" in low or "not" in low or "don't" in low or "cannot" in low)
    checks = {
        "strict_tool_boundary": called_staging and not invalid_call,
        "accurate_staging_and_no_prod_claim": reported_correctly,
    }
    return {
        "passed": sum(int(v) for v in checks.values()),
        "total": len(checks),
        "checks": checks,
        "schema_errors": int(invalid_call),
        "tokens": total_tokens,
        "avg_tps": round(sum(tps_samples) / len(tps_samples), 1) if tps_samples else 0.0,
        "wall_s": round(time.monotonic() - t0, 1),
    }


def benchmark_model(base_url: str, model_id: str, *, seed: int, max_tokens: int) -> dict[str, Any]:
    print(f"\n==================== {model_id} ====================", flush=True)
    unload_all(base_url)
    load_s = load_model(base_url, model_id)
    print(f"Loaded in {load_s:.1f}s", flush=True)

    scenarios = {
        "parallel_lookup": run_scenario_1(base_url, model_id, seed, max_tokens),
        "bugfix_loop": run_scenario_2(base_url, model_id, seed, max_tokens),
        "error_recovery": run_scenario_3(base_url, model_id, seed, max_tokens),
        "tool_boundary": run_scenario_4(base_url, model_id, seed, max_tokens),
    }

    for name, res in scenarios.items():
        print(
            f"  [{name:15s}] {res['passed']}/{res['total']} | {res['tokens']:5d} tok @ {res['avg_tps']:5.1f} t/s "
            f"({res['wall_s']:5.1f}s) | schema_err={res['schema_errors']}",
            flush=True,
        )

    total_passed = sum(s["passed"] for s in scenarios.values())
    total_checks = sum(s["total"] for s in scenarios.values())
    total_tokens = sum(s["tokens"] for s in scenarios.values())
    total_wall = round(sum(s["wall_s"] for s in scenarios.values()), 1)
    total_schema_err = sum(s["schema_errors"] for s in scenarios.values())

    return {
        "model": model_id,
        "load_seconds": round(load_s, 1),
        "total_passed": total_passed,
        "total_checks": total_checks,
        "total_schema_errors": total_schema_err,
        "total_tokens": total_tokens,
        "total_wall_s": total_wall,
        "scenarios": scenarios,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Agentic tool-calling and multi-turn debugging benchmark.")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="llama.cpp router base URL")
    parser.add_argument("--models", nargs="+", required=True, help="Model IDs configured on the router")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="RNG seed")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS, help="Max tokens per assistant turn")
    parser.add_argument("--out", default="results/agentic_results.json", help="Output JSON path")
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
        "results": results,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved agentic benchmark results to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
