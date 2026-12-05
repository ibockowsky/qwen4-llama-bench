#!/usr/bin/env python3
"""Stateless, isolated 3-task coding benchmark with 32 executable unit tests for llama.cpp router models."""

from __future__ import annotations

import argparse
import ast as py_ast
import asyncio
import json
import math
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_BASE_URL = "http://127.0.0.1:9931"
DEFAULT_SEED = 42
DEFAULT_MAX_TOKENS = 16384
REQUEST_TIMEOUT_SECONDS = 300
LOAD_TIMEOUT_SECONDS = 180
POLL_INTERVAL_SECONDS = 0.5

TASK_1_PROMPT = """Write a self-contained Python 3 module (no external packages) implementing:

`schedule_intervals(jobs: list[tuple[str, int, int, int]]) -> list[tuple[int, int, str]]`

Specification:
- Each job is `(job_id, start, end, priority)` where `start` and `end` are integers and `priority` is an integer (higher value = higher priority).
- Ignore any job with `start >= end`.
- At any time point `t` in `[start, end)`, the single running job is the active job with the highest `priority`; if multiple active jobs share the highest priority, pick the one with the lexicographically smallest `job_id`.
- Output a sorted list of non-overlapping intervals `(seg_start, seg_end, job_id)` with `seg_start < seg_end`.
- Adjacent output segments belonging to the same `job_id` MUST be merged into one interval.
- Must handle up to 50,000 jobs efficiently (O(N log N)).

Return ONLY a single ```python code block with the implementation."""

TASK_2_PROMPT = """Write a self-contained Python 3 module (no external packages, and strictly NO `eval`, `exec`, `compile`, or `ast` usage) implementing:

`evaluate(expr: str) -> int | float`

Grammar & semantics:
- Numeric literals: integers (e.g. `42`) and floats (e.g. `3.5`).
- Identifiers: `[a-zA-Z_][a-zA-Z0-9_]*` bound by `let` expressions.
- `let <ident> = <expr1> in <expr2>`: binds `<ident>` to the evaluated value of `<expr1>` within `<expr2>`, supporting nested `let` and lexical shadowing. `let` has the lowest precedence.
- Ternary conditional: `<cond> ? <then_expr> : <else_expr>` (right-associative, truthy if `cond != 0`). MUST short-circuit (do NOT evaluate the untaken branch; e.g. `0 ? (1 / 0) : 42` returns `42`).
- Comparisons (non-associative or left-associative, return `1` for True, `0` for False): `==`, `!=`, `<`, `<=`, `>`, `>=`.
- Arithmetic: `+`, `-` (left-associative), `*`, `/` (true float division), `//` (floor division), `%` (left-associative).
- Unary `+` and `-` bind tighter than `*`/`/` but looser than `**`, so `-2 ** 2 == -4` and `2 ** -1 == 0.5`.
- Exponentiation `**` is right-associative (`2 ** 3 ** 2 == 512`).
- Parentheses `( ... )`.
- Raise `ValueError` on syntax errors or unbound identifiers, and `ZeroDivisionError` on division by zero in an evaluated branch.

Return ONLY a single ```python code block with the implementation."""

TASK_3_PROMPT = """Write a self-contained Python 3 module (stdlib only) implementing:

```python
from dataclasses import dataclass
from typing import Awaitable, Callable, Generic, TypeVar

T = TypeVar("T")
R = TypeVar("R")

@dataclass
class TaskResult(Generic[R]):
    ok: bool
    value: R | None
    error: BaseException | None
    attempts: int

async def run_tasks(
    items: list[T],
    worker: Callable[[T], Awaitable[R]],
    *,
    max_concurrency: int,
    max_retries: int = 0,
    timeout_per_attempt: float | None = None,
    retry_delay: float = 0.0,
) -> list[TaskResult[R]]:
    ...
```

Specification:
- Execute `worker(item)` asynchronously for every item in `items` and return `list[TaskResult[R]]` in the EXACT same order as `items`.
- Never allow more than `max_concurrency` concurrent `worker` calls at any instant (validate `max_concurrency >= 1` and `max_retries >= 0`, raising `ValueError` otherwise).
- Each item is attempted up to `1 + max_retries` times.
- If `timeout_per_attempt` is set and an attempt exceeds it, cancel that attempt (`asyncio.wait_for` / `TimeoutError`) and count it as a failed attempt.
- Wait `retry_delay` seconds between retries of a failing item (WITHOUT holding a concurrency slot during the retry delay!).
- A failing item must NOT cancel or block other items; if all attempts fail, record `TaskResult(ok=False, value=None, error=last_exc, attempts=1 + max_retries)`.
- Handle empty `items` cleanly (return `[]`).

Return ONLY a single ```python code block with the implementation."""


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


def load_model(base_url: str, model_id: str) -> None:
    http_json(base_url, "/models/load", method="POST", body={"model": model_id})
    deadline = time.monotonic() + LOAD_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        current = http_json(base_url, "/models").get("data", [])
        state = next((m.get("status", {}).get("value") for m in current if m["id"] == model_id), None)
        if state == "loaded":
            return
        if state == "unloaded":
            raise BenchmarkError(f"Model failed to load: {model_id}")
        time.sleep(POLL_INTERVAL_SECONDS)
    raise BenchmarkError(f"Timed out loading model: {model_id}")


def extract_python_code(text: str) -> str:
    matches = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S | re.I)
    return matches[-1].strip() if matches else text.strip()


def test_task_1(code: str) -> tuple[int, int, list[str]]:
    ns: dict[str, Any] = {}
    failures: list[str] = []
    try:
        exec(compile(code, "<task1>", "exec"), ns)
        fn = ns["schedule_intervals"]
    except Exception as err:
        return 0, 10, [f"compile/load error: {type(err).__name__}: {err}"]

    cases = [
        ("empty", [], []),
        ("invalid_ignored", [("a", 5, 5, 10), ("b", 7, 3, 20)], []),
        ("single", [("a", 1, 5, 1)], [(1, 5, "a")]),
        ("nested_preempt", [("low", 0, 10, 1), ("high", 3, 7, 5)], [(0, 3, "low"), (3, 7, "high"), (7, 10, "low")]),
        ("merge_same_id", [("a", 0, 3, 1), ("a", 3, 6, 1), ("a", 2, 4, 2)], [(0, 6, "a")]),
        ("tie_break_lex", [("b", 0, 5, 5), ("a", 2, 4, 5)], [(0, 2, "b"), (2, 4, "a"), (4, 5, "b")]),
        ("staircase", [("a", 0, 4, 1), ("b", 2, 6, 2), ("c", 4, 8, 3)], [(0, 2, "a"), (2, 4, "b"), (4, 8, "c")]),
        ("negative_coords", [("x", -10, -2, 1), ("y", -5, 5, 2)], [(-10, -5, "x"), (-5, 5, "y")]),
        ("same_id_preempted_and_resumed", [("a", 0, 10, 1), ("b", 4, 6, 2)], [(0, 4, "a"), (4, 6, "b"), (6, 10, "a")]),
    ]
    passed = 0
    for name, inp, expected in cases:
        try:
            got = fn(inp)
            if got == expected:
                passed += 1
            else:
                failures.append(f"{name}: got {got} != {expected}")
        except Exception as err:
            failures.append(f"{name}: {type(err).__name__}: {err}")

    try:
        big = [(f"j{i % 50:02d}", i, i + 100, i % 10) for i in range(20000)]
        t0 = time.monotonic()
        res = fn(big)
        dt = time.monotonic() - t0
        ordered = all(res[k][1] <= res[k + 1][0] for k in range(len(res) - 1))
        merged = not any(res[k][1] == res[k + 1][0] and res[k][2] == res[k + 1][2] for k in range(len(res) - 1))
        if dt < 3.0 and len(res) > 0 and ordered and merged:
            passed += 1
        else:
            failures.append(f"perf_20k: dt={dt:.2f}s len={len(res)} ordered={ordered} merged={merged}")
    except Exception as err:
        failures.append(f"perf_20k: {type(err).__name__}: {err}")

    return passed, len(cases) + 1, failures


def has_forbidden_eval_or_ast(code: str) -> bool:
    try:
        tree = py_ast.parse(code)
    except SyntaxError:
        return False
    for node in py_ast.walk(tree):
        if isinstance(node, py_ast.Import):
            if any(alias.name == "ast" or alias.name.startswith("ast.") for alias in node.names):
                return True
        elif isinstance(node, py_ast.ImportFrom):
            if node.module and (node.module == "ast" or node.module.startswith("ast.")):
                return True
        elif isinstance(node, py_ast.Call) and isinstance(node.func, py_ast.Name):
            if node.func.id in ("eval", "exec", "compile"):
                return True
    return False


def test_task_2(code: str) -> tuple[int, int, list[str]]:
    failures: list[str] = []
    if has_forbidden_eval_or_ast(code):
        return 0, 14, ["forbidden eval/exec/compile/ast usage detected"]

    ns: dict[str, Any] = {}
    try:
        exec(compile(code, "<task2>", "exec"), ns)
        fn = ns["evaluate"]
    except Exception as err:
        return 0, 14, [f"compile/load error: {type(err).__name__}: {err}"]

    val_cases = [
        ("arith_prec", "2 + 3 * 4 - 5", 9),
        ("pow_right_assoc", "2 ** 3 ** 2", 512),
        ("unary_vs_pow_1", "-2 ** 2", -4),
        ("unary_vs_pow_2", "2 ** -1", 0.5),
        ("unary_chain", "--3 + +-2", 1),
        ("floor_div_mod", "17 // 5 + 17 % 5", 5),
        ("ternary_short_circuit_1", "0 ? (1 / 0) : 42", 42),
        ("ternary_short_circuit_2", "1 ? 7 : (1 / 0)", 7),
        ("ternary_right_assoc", "0 ? 1 : 0 ? 2 : 3", 3),
        ("let_shadowing", "let x = 2 in let y = x + 3 in (let x = 10 in x * y) + x", 52),
        ("let_in_ternary", "let a = 5 in a > 3 ? (let b = a * 2 in b + 1) : 0", 11),
        ("comparisons", "(3 <= 3) + (4 != 4) + (5 == 5)", 2),
    ]
    passed = 0
    for name, expr, expected in val_cases:
        try:
            got = fn(expr)
            if isinstance(got, (int, float)) and math.isclose(got, expected, rel_tol=1e-9, abs_tol=1e-9):
                passed += 1
            else:
                failures.append(f"{name}: got {got!r} != {expected!r}")
        except Exception as err:
            failures.append(f"{name}: {type(err).__name__}: {err}")

    for name, expr, exc_type in [
        ("unbound_var", "x + 1", ValueError),
        ("div_zero_taken", "1 ? (1 / 0) : 5", ZeroDivisionError),
    ]:
        try:
            got = fn(expr)
            failures.append(f"{name}: expected {exc_type.__name__}, got {got!r}")
        except exc_type:
            passed += 1
        except Exception as err:
            failures.append(f"{name}: expected {exc_type.__name__}, got {type(err).__name__}: {err}")

    return passed, len(val_cases) + 2, failures


def test_task_3(code: str) -> tuple[int, int, list[str]]:
    ns: dict[str, Any] = {}
    try:
        exec(compile(code, "<task3>", "exec"), ns)
        run_tasks = ns["run_tasks"]
    except Exception as err:
        return 0, 8, [f"compile/load error: {type(err).__name__}: {err}"]

    async def run_all() -> tuple[int, list[str]]:
        passed = 0
        fails: list[str] = []

        try:
            assert await run_tasks([], lambda x: x, max_concurrency=2) == []
            passed += 1
        except Exception as err:
            fails.append(f"empty: {err}")

        try:
            raised = False
            try:
                await run_tasks([1], lambda x: x, max_concurrency=0)
            except ValueError:
                raised = True
            assert raised
            passed += 1
        except Exception as err:
            fails.append(f"invalid_conc: {err}")

        try:
            async def slow_first(x: int) -> int:
                await asyncio.sleep(0.03 * (4 - x))
                return x * 10

            res = await run_tasks([1, 2, 3, 4], slow_first, max_concurrency=4)
            assert [r.value for r in res] == [10, 20, 30, 40]
            assert all(r.ok and r.attempts == 1 for r in res)
            passed += 1
        except Exception as err:
            fails.append(f"order: {err}")

        try:
            active = 0
            peak = 0

            async def track(x: int) -> int:
                nonlocal active, peak
                active += 1
                peak = max(peak, active)
                await asyncio.sleep(0.02)
                active -= 1
                return x

            await run_tasks(list(range(12)), track, max_concurrency=3)
            assert 2 <= peak <= 3, f"peak={peak}"
            passed += 1
        except Exception as err:
            fails.append(f"concurrency: {err}")

        try:
            counts: dict[int, int] = {}

            async def flaky(x: int) -> int:
                counts[x] = counts.get(x, 0) + 1
                if counts[x] < 3:
                    raise RuntimeError("boom")
                return x + 1

            res = await run_tasks([10], flaky, max_concurrency=2, max_retries=2)
            assert res[0].ok and res[0].value == 11 and res[0].attempts == 3
            passed += 1
        except Exception as err:
            fails.append(f"retry_ok: {err}")

        try:
            async def mixed(x: int) -> int:
                if x == 2:
                    raise KeyError("bad")
                return x * 2

            res = await run_tasks([1, 2, 3], mixed, max_concurrency=3, max_retries=1)
            assert res[0].ok and res[0].value == 2
            assert (not res[1].ok) and isinstance(res[1].error, KeyError) and res[1].attempts == 2
            assert res[2].ok and res[2].value == 6
            passed += 1
        except Exception as err:
            fails.append(f"sibling_isolation: {err}")

        try:
            calls = 0

            async def timeout_once(_x: int) -> str:
                nonlocal calls
                calls += 1
                if calls == 1:
                    await asyncio.sleep(0.2)
                return "ok"

            res = await run_tasks([1], timeout_once, max_concurrency=1, max_retries=1, timeout_per_attempt=0.05)
            assert res[0].ok and res[0].value == "ok" and res[0].attempts == 2
            passed += 1
        except Exception as err:
            fails.append(f"timeout_retry: {err}")

        try:
            started_b_during_delay = False
            a_failed_once = False

            async def check_slot(tag: str) -> str:
                nonlocal started_b_during_delay, a_failed_once
                if tag == "A":
                    if not a_failed_once:
                        a_failed_once = True
                        raise RuntimeError("retry me")
                    return "A-ok"
                if a_failed_once:
                    started_b_during_delay = True
                await asyncio.sleep(0.02)
                return "B-ok"

            res = await run_tasks(["A", "B"], check_slot, max_concurrency=1, max_retries=1, retry_delay=0.12)
            assert all(r.ok for r in res) and started_b_during_delay, f"slot held during retry_delay: {res}"
            passed += 1
        except Exception as err:
            fails.append(f"slot_during_delay: {err}")

        return passed, fails

    passed, fails = asyncio.run(run_all())
    return passed, 8, fails


TASKS = [
    ("intervals", TASK_1_PROMPT, test_task_1),
    ("expr_eval", TASK_2_PROMPT, test_task_2),
    ("async_pool", TASK_3_PROMPT, test_task_3),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run isolated 32-test coding benchmark on llama.cpp router models.")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="llama.cpp router base URL")
    parser.add_argument("--models", nargs="+", required=True, help="Model IDs configured on the router")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="RNG seed for reproducibility")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS, help="Max completion tokens per task")
    parser.add_argument("--out", default="results/coding_results.json", help="Output JSON file path")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    base_url = normalize_url(args.base_url)
    all_results: dict[str, Any] = {}

    try:
        for model in args.models:
            print(f"\n==================== {model} ====================", flush=True)
            unload_all(base_url)
            load_model(base_url, model)
            model_res: dict[str, Any] = {"tasks": {}, "total_passed": 0, "total_tests": 0}
            for name, prompt, tester in TASKS:
                t0 = time.monotonic()
                resp = http_json(
                    base_url,
                    "/v1/chat/completions",
                    method="POST",
                    body={
                        "model": model,
                        "messages": [{"role": "user", "content": prompt}],
                        "max_tokens": args.max_tokens,
                        "seed": args.seed,
                        "cache_prompt": False,
                    },
                )
                wall = time.monotonic() - t0
                msg = resp["choices"][0]["message"]
                content = msg.get("content") or ""
                reasoning = msg.get("reasoning_content") or ""
                finish = resp["choices"][0].get("finish_reason")
                timings = resp.get("timings", {})
                code = extract_python_code(content)
                passed, total, fails = tester(code)
                model_res["total_passed"] += passed
                model_res["total_tests"] += total
                model_res["tasks"][name] = {
                    "passed": passed,
                    "total": total,
                    "failures": fails,
                    "finish_reason": finish,
                    "decode_n": timings.get("predicted_n"),
                    "decode_tps": round(float(timings.get("predicted_per_second", 0.0)), 1),
                    "wall_s": round(wall, 1),
                    "reasoning_chars": len(reasoning),
                    "code_lines": len(code.splitlines()),
                }
                print(
                    f"  [{name:10s}] {passed:2d}/{total:2d} tests | "
                    f"{timings.get('predicted_n', 0):5} tok @ {timings.get('predicted_per_second', 0):5.1f} t/s "
                    f"({wall:5.1f}s) | finish={finish}",
                    flush=True,
                )
            all_results[model] = model_res
    except BenchmarkError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved coding results to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
