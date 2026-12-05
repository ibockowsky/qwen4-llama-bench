#!/usr/bin/env python3
"""Sweep llama.cpp router presets (moe-cache-mib, MTP spec-draft-n-max) for speed & VRAM."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import bench_speed as bs

DEFAULT_BASE_URL = "http://127.0.0.1:9931"
DEFAULT_SEED = 42


def query_vram_mib(vram_cmd: str | None) -> tuple[int | None, int | None]:
    if not vram_cmd:
        return None, None
    try:
        proc = subprocess.run(vram_cmd, shell=True, capture_output=True, text=True, timeout=15)
        if proc.returncode != 0:
            return None, None
        for line in proc.stdout.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
                return int(parts[0]), int(parts[1])
    except (subprocess.SubprocessError, OSError):
        return None, None
    return None, None


def sweep_preset(
    base_url: str,
    model_id: str,
    *,
    seed: int,
    vram_cmd: str | None,
) -> dict[str, Any]:
    print(f"\n=== {model_id} ===", flush=True)
    bs.unload_all(base_url)
    load_s = bs.load_model(base_url, model_id)
    print(f"Loaded in {load_s:.1f}s", flush=True)

    cold = bs.run_completion(base_url, model_id, bs.DECODE_PROMPT, max_tokens=512, seed=seed, cache_prompt=False)
    warm1 = bs.run_completion(base_url, model_id, bs.DECODE_PROMPT, max_tokens=512, seed=seed + 1, cache_prompt=False)
    warm2 = bs.run_completion(base_url, model_id, bs.DECODE_PROMPT, max_tokens=512, seed=seed + 2, cache_prompt=False)
    prefill = bs.run_completion(base_url, model_id, bs.PREFILL_PROMPT, max_tokens=64, seed=seed, cache_prompt=False)
    vram_used, vram_total = query_vram_mib(vram_cmd)

    warm_best = max(warm1["decode_tps"], warm2["decode_tps"])
    mtp_pct = warm2["mtp_acceptance_pct"] if warm2["decode_tps"] >= warm1["decode_tps"] else warm1["mtp_acceptance_pct"]

    vram_str = f"{vram_used}/{vram_total} MiB" if vram_used is not None else "n/a"
    print(
        f"  cold={cold['decode_tps']:5.1f} t/s | warm1={warm1['decode_tps']:5.1f} | warm2={warm2['decode_tps']:5.1f} "
        f"(best {warm_best:5.1f} t/s, MTP {mtp_pct:4.1f}%) | prefill={prefill['prompt_tps']:6.1f} t/s | VRAM={vram_str}",
        flush=True,
    )

    return {
        "preset": model_id,
        "load_seconds": round(load_s, 1),
        "decode_cold_tps": cold["decode_tps"],
        "decode_warm1_tps": warm1["decode_tps"],
        "decode_warm2_tps": warm2["decode_tps"],
        "decode_warm_tps": warm_best,
        "mtp_acceptance_pct": mtp_pct,
        "prefill_tokens": prefill["prompt_tokens"],
        "prefill_tps": prefill["prompt_tps"],
        "vram_used_mib": vram_used,
        "vram_total_mib": vram_total,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sweep llama.cpp router presets for MoE cache and MTP tuning.")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="llama.cpp router base URL")
    parser.add_argument("--models", nargs="+", required=True, help="Preset IDs configured on the router")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Base RNG seed")
    parser.add_argument(
        "--vram-cmd",
        default=None,
        help="Optional shell command outputting 'used_mib,total_mib' (e.g. nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits)",
    )
    parser.add_argument("--out", default="results/sweep_results.json", help="Output JSON path")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    base_url = bs.normalize_url(args.base_url)
    results: list[dict[str, Any]] = []
    try:
        for model_id in args.models:
            results.append(sweep_preset(base_url, model_id, seed=args.seed, vram_cmd=args.vram_cmd))
    except bs.BenchmarkError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "hardware": "RTX 5090 32 GB · Ryzen 9 9950X3D · 64 GB DDR5-6000 · llama.cpp b12970",
        "model": "ggml-org/Qwen4-35B-A3B-GGUF:Q8_0",
        "results": results,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved sweep results to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
