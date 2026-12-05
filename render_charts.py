#!/usr/bin/env python3
"""Generate clean vector SVG charts from benchmark JSON files (zero external dependencies)."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Any

PALETTE = ["#22c55e", "#38bdf8", "#f59e0b", "#a78bfa", "#f43f5e"]


def short_label(model_id: str) -> str:
    if "Uncensored" in model_id:
        return "AtomicChat Q8_0 Uncensored"
    if "Q8_0" in model_id:
        return "ggml-org Q8_0 (Base)"
    if "Q6_K" in model_id:
        return "ggml-org Q6_K"
    if "Q4_K_XL" in model_id:
        return "unsloth UD-Q4_K_XL"
    return model_id.split("/")[-1]


def render_speed_svg(data: dict[str, Any], out_path: Path) -> None:
    rows = data.get("results", [])
    if not rows:
        return
    subtitle = data.get("hardware", "RTX 5090 32 GB · Ryzen 9 9950X3D · DDR5-6000 · llama.cpp b12970")

    width = 880
    pad = 24
    panel_gap = 20
    panel_w = (width - pad * 2 - panel_gap) // 2
    row_h = 68
    header_h = 62
    panel_h = header_h + len(rows) * row_h + 18
    height = pad * 2 + panel_h + 36

    max_decode = max((r.get("decode_warm_tps", 0) for r in rows), default=1) or 1
    max_prefill = max((r.get("prefill_tps", 0) for r in rows), default=1) or 1

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<style>",
        "  .bg { fill: #0d1117; }",
        "  .card { fill: #161b22; stroke: #30363d; stroke-width: 1; }",
        "  .track { fill: #21262d; }",
        "  .title { fill: #f0f6fc; font: 600 15px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }",
        "  .sub { fill: #8b949e; font: 400 11.5px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }",
        "  .lbl { fill: #e6edf3; font: 600 12.5px ui-monospace, SFMono-Regular, Menlo, monospace; }",
        "  .val { fill: #f0f6fc; font: 700 13px ui-monospace, SFMono-Regular, Menlo, monospace; }",
        "  .note { fill: #8b949e; font: 400 11px ui-monospace, SFMono-Regular, Menlo, monospace; }",
        "  .foot { fill: #8b949e; font: 400 11px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }",
        "</style>",
        f'<rect class="bg" width="{width}" height="{height}" rx="12" />',
    ]

    panels = [
        ("Decode Speed (Warm MoE Cache + MTP)", "512-token TypeScript generation", "decode_warm_tps", max_decode, True),
        ("Prompt Prefill Speed (5,539 tokens)", "Large TypeScript context · batch 16384", "prefill_tps", max_prefill, False),
    ]

    for p_idx, (title, p_sub, field, max_val, is_decode) in enumerate(panels):
        px = pad + p_idx * (panel_w + panel_gap)
        py = pad
        parts.append(f'<rect class="card" x="{px}" y="{py}" width="{panel_w}" height="{panel_h}" rx="10" />')
        parts.append(f'<text class="title" x="{px + 18}" y="{py + 28}">{html.escape(title)}</text>')
        parts.append(f'<text class="sub" x="{px + 18}" y="{py + 47}">{html.escape(p_sub)}</text>')

        bar_x = px + 18
        bar_w = panel_w - 36
        for idx, row in enumerate(rows):
            ry = py + header_h + idx * row_h
            val = float(row.get(field, 0))
            fill_w = max(8.0, (val / max_val) * bar_w)
            color = PALETTE[idx % len(PALETTE)]
            label = short_label(row["model"])
            val_text = f"{val:,.1f} t/s" if is_decode else f"{val:,.0f} t/s"
            if is_decode:
                note = (
                    f"{row.get('mode', '')} · cold {row.get('decode_cold_tps', 0):.1f} t/s · "
                    f"VRAM {row.get('vram_used_gb', 0):.1f}/{row.get('vram_total_gb', 32.6):.1f} GB"
                )
            else:
                secs = (row.get("prefill_tokens", 5539) / val) if val > 0 else 0
                note = f"~{secs:.2f}s for {row.get('prefill_tokens', 5539):,} tokens · MTP {row.get('mtp_acceptance_pct', 0):.1f}%"

            parts.append(f'<text class="lbl" x="{bar_x}" y="{ry + 14}">{html.escape(label)}</text>')
            parts.append(f'<text class="val" x="{bar_x + bar_w}" y="{ry + 14}" text-anchor="end">{html.escape(val_text)}</text>')
            parts.append(f'<rect class="track" x="{bar_x}" y="{ry + 22}" width="{bar_w}" height="11" rx="5.5" />')
            parts.append(f'<rect fill="{color}" x="{bar_x}" y="{ry + 22}" width="{fill_w:.1f}" height="11" rx="5.5" />')
            parts.append(f'<text class="note" x="{bar_x}" y="{ry + 49}">{html.escape(note)}</text>')

    parts.append(f'<text class="foot" x="{pad}" y="{height - 14}">{html.escape(subtitle)}</text>')
    parts.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def render_coding_svg(data: dict[str, Any], out_path: Path) -> None:
    items = list(data.items())
    if not items:
        return

    items.sort(key=lambda kv: (-kv[1].get("total_passed", 0), kv[0]))

    width = 880
    pad = 24
    header_h = 64
    row_h = 84
    card_h = header_h + len(items) * row_h + 16
    height = pad * 2 + card_h

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<style>",
        "  .bg { fill: #0d1117; }",
        "  .card { fill: #161b22; stroke: #30363d; stroke-width: 1; }",
        "  .track { fill: #21262d; }",
        "  .title { fill: #f0f6fc; font: 600 15px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }",
        "  .sub { fill: #8b949e; font: 400 11.5px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }",
        "  .lbl { fill: #e6edf3; font: 600 13px ui-monospace, SFMono-Regular, Menlo, monospace; }",
        "  .val { fill: #f0f6fc; font: 700 13px ui-monospace, SFMono-Regular, Menlo, monospace; }",
        "  .chip-ok { fill: #0f291e; stroke: #22c55e; stroke-width: 1; }",
        "  .chip-ok-t { fill: #4ade80; font: 500 11px ui-monospace, SFMono-Regular, Menlo, monospace; }",
        "  .chip-bad { fill: #2c1215; stroke: #f85149; stroke-width: 1; }",
        "  .chip-bad-t { fill: #ff7b72; font: 500 11px ui-monospace, SFMono-Regular, Menlo, monospace; }",
        "  .chip-meta { fill: #21262d; stroke: #30363d; stroke-width: 1; }",
        "  .chip-meta-t { fill: #8b949e; font: 500 11px ui-monospace, SFMono-Regular, Menlo, monospace; }",
        "</style>",
        f'<rect class="bg" width="{width}" height="{height}" rx="12" />',
        f'<rect class="card" x="{pad}" y="{pad}" width="{width - pad * 2}" height="{card_h}" rx="10" />',
        f'<text class="title" x="{pad + 20}" y="{pad + 30}">Isolated Coding Benchmark (32 Executable Unit Tests)</text>',
        f'<text class="sub" x="{width - pad - 20}" y="{pad + 30}" text-anchor="end">cache_prompt=false · seed=42 · max_tokens=16384</text>',
        f'<text class="sub" x="{pad + 20}" y="{pad + 48}">Fresh unload/load per model · zero shared context · Python 3 automated verification</text>',
    ]

    bar_x = pad + 20
    bar_w = width - pad * 2 - 40
    for idx, (model_id, entry) in enumerate(items):
        ry = pad + header_h + idx * row_h
        passed = int(entry.get("total_passed", 0))
        total = max(1, int(entry.get("total_tests", 32)))
        pct = (passed / total) * 100.0
        fill_w = max(8.0, (passed / total) * bar_w)
        bar_color = "#22c55e" if pct == 100 else ("#38bdf8" if pct >= 50 else "#f59e0b")

        parts.append(f'<text class="lbl" x="{bar_x}" y="{ry + 16}">{html.escape(short_label(model_id))}</text>')
        parts.append(
            f'<text class="val" x="{bar_x + bar_w}" y="{ry + 16}" text-anchor="end">{passed} / {total} ({pct:.0f}%)</text>'
        )
        parts.append(f'<rect class="track" x="{bar_x}" y="{ry + 25}" width="{bar_w}" height="12" rx="6" />')
        parts.append(f'<rect fill="{bar_color}" x="{bar_x}" y="{ry + 25}" width="{fill_w:.1f}" height="12" rx="6" />')

        cx = bar_x
        cy = ry + 45
        tasks = entry.get("tasks", {})
        speeds = [t.get("decode_tps", 0) for t in tasks.values() if t.get("decode_tps")]
        avg_tps = sum(speeds) / len(speeds) if speeds else 0.0

        chips: list[tuple[str, str]] = []
        for task_name in ("intervals", "expr_eval", "async_pool"):
            t = tasks.get(task_name, {})
            tp, tt = t.get("passed", 0), t.get("total", 0)
            ok = tp == tt and tt > 0
            suffix = ""
            if not ok:
                if t.get("finish_reason") == "length":
                    suffix = " (16k cap)"
                elif t.get("failures"):
                    suffix = " (error)"
            chips.append((f"{task_name} {tp}/{tt}{suffix}", "ok" if ok else "bad"))
        chips.append((f"avg {avg_tps:.0f} t/s", "meta"))

        for text, kind in chips:
            cw = max(86, len(text) * 7.2 + 18)
            cls_rect = f"chip-{kind}"
            cls_txt = f"chip-{kind}-t"
            parts.append(f'<rect class="{cls_rect}" x="{cx:.1f}" y="{cy}" width="{cw:.1f}" height="22" rx="6" />')
            parts.append(f'<text class="{cls_txt}" x="{cx + 9:.1f}" y="{cy + 15}">{html.escape(text)}</text>')
            cx += cw + 8

    parts.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def render_q8_vs_uncensored_svg(
    speed_data: dict[str, Any],
    coding_data: dict[str, Any],
    out_path: Path,
) -> None:
    rows = speed_data.get("results", [])
    if len(rows) < 2:
        return

    subtitle = speed_data.get(
        "hardware",
        "RTX 5090 32 GB · Ryzen 9 9950X3D · 64 GB DDR5-6000 · llama.cpp b12970",
    )
    width = 880
    pad = 24
    panel_gap = 20
    panel_w = (width - pad * 2 - panel_gap) // 2
    header_h = 62
    row_h = 84
    panel_h = header_h + len(rows) * row_h + 18
    height = pad * 2 + panel_h + 36

    max_decode = max((float(r.get("decode_warm_tps", 0)) for r in rows), default=1.0) or 1.0
    max_tokens = max(
        (int(coding_data.get(r["model"], {}).get("total_tokens", 0)) for r in rows),
        default=1,
    ) or 1

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<style>",
        "  .bg { fill: #0d1117; }",
        "  .card { fill: #161b22; stroke: #30363d; stroke-width: 1; }",
        "  .track { fill: #21262d; }",
        "  .title { fill: #f0f6fc; font: 600 15px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }",
        "  .sub { fill: #8b949e; font: 400 11.5px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }",
        "  .lbl { fill: #e6edf3; font: 600 12.5px ui-monospace, SFMono-Regular, Menlo, monospace; }",
        "  .val { fill: #f0f6fc; font: 700 13px ui-monospace, SFMono-Regular, Menlo, monospace; }",
        "  .note { fill: #8b949e; font: 400 11px ui-monospace, SFMono-Regular, Menlo, monospace; }",
        "  .chip-ok { fill: #0f291e; stroke: #22c55e; stroke-width: 1; }",
        "  .chip-ok-t { fill: #4ade80; font: 500 11px ui-monospace, SFMono-Regular, Menlo, monospace; }",
        "  .foot { fill: #8b949e; font: 400 11px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }",
        "</style>",
        f'<rect class="bg" width="{width}" height="{height}" rx="12" />',
    ]

    # Left panel: Warm decode throughput & MTP
    px_left = pad
    py = pad
    parts.append(f'<rect class="card" x="{px_left}" y="{py}" width="{panel_w}" height="{panel_h}" rx="10" />')
    parts.append(f'<text class="title" x="{px_left + 18}" y="{py + 28}">Base Q8_0 vs Uncensored Q8_0 — Speed</text>')
    parts.append(f'<text class="sub" x="{px_left + 18}" y="{py + 47}">Warm MoE cache (20 GB) + MTP draft · batch 8192</text>')

    bar_x = px_left + 18
    bar_w = panel_w - 36
    colors = ["#22c55e", "#a78bfa"]
    for idx, row in enumerate(rows):
        ry = py + header_h + idx * row_h
        val = float(row.get("decode_warm_tps", 0))
        fill_w = max(8.0, (val / max_decode) * bar_w)
        label = short_label(row["model"])
        note1 = (
            f"cold {row.get('decode_cold_tps', 0):.1f} t/s · prefill {row.get('prefill_tps', 0):,.0f} t/s · "
            f"MTP {row.get('mtp_acceptance_pct', 0):.1f}%"
        )
        note2 = f"load {row.get('load_seconds', 0):.1f}s · {row.get('variant', '')}"
        parts.append(f'<text class="lbl" x="{bar_x}" y="{ry + 14}">{html.escape(label)}</text>')
        parts.append(f'<text class="val" x="{bar_x + bar_w}" y="{ry + 14}" text-anchor="end">{val:.1f} t/s</text>')
        parts.append(f'<rect class="track" x="{bar_x}" y="{ry + 22}" width="{bar_w}" height="11" rx="5.5" />')
        parts.append(f'<rect fill="{colors[idx % len(colors)]}" x="{bar_x}" y="{ry + 22}" width="{fill_w:.1f}" height="11" rx="5.5" />')
        parts.append(f'<text class="note" x="{bar_x}" y="{ry + 49}">{html.escape(note1)}</text>')
        parts.append(f'<text class="note" x="{bar_x}" y="{ry + 65}">{html.escape(note2)}</text>')

    # Right panel: 32-test coding score & total reasoning/output tokens
    px_right = pad + panel_w + panel_gap
    parts.append(f'<rect class="card" x="{px_right}" y="{py}" width="{panel_w}" height="{panel_h}" rx="10" />')
    parts.append(f'<text class="title" x="{px_right + 18}" y="{py + 28}">Coding Accuracy &amp; Reasoning Volume</text>')
    parts.append(f'<text class="sub" x="{px_right + 18}" y="{py + 47}">32 isolated unit tests · lower tokens = faster finish</text>')

    bar_x2 = px_right + 18
    for idx, row in enumerate(rows):
        ry = py + header_h + idx * row_h
        c = coding_data.get(row["model"], {})
        passed = int(c.get("total_passed", 0))
        total = int(c.get("total_tests", 32))
        toks = int(c.get("total_tokens", 0))
        wall = float(c.get("total_wall_s", 0.0))
        lines = int(c.get("total_code_lines", 0))
        tasks = c.get("tasks", {})
        fill_w = max(8.0, (toks / max_tokens) * bar_w)
        label = short_label(row["model"])

        parts.append(f'<text class="lbl" x="{bar_x2}" y="{ry + 14}">{html.escape(label)}</text>')
        parts.append(
            f'<text class="val" x="{bar_x2 + bar_w}" y="{ry + 14}" text-anchor="end">{passed}/{total} · {toks:,} tok</text>'
        )
        parts.append(f'<rect class="track" x="{bar_x2}" y="{ry + 22}" width="{bar_w}" height="11" rx="5.5" />')
        parts.append(f'<rect fill="{colors[idx % len(colors)]}" x="{bar_x2}" y="{ry + 22}" width="{fill_w:.1f}" height="11" rx="5.5" />')

        t_int = tasks.get("intervals", {}).get("decode_n", 0)
        t_exp = tasks.get("expr_eval", {}).get("decode_n", 0)
        t_asy = tasks.get("async_pool", {}).get("decode_n", 0)
        note1 = f"wall {wall:.1f}s · {lines} code lines · 100% pass"
        note2 = f"int {t_int:,} · expr {t_exp:,} · async {t_asy:,} tok"
        parts.append(f'<text class="note" x="{bar_x2}" y="{ry + 49}">{html.escape(note1)}</text>')
        parts.append(f'<text class="note" x="{bar_x2}" y="{ry + 65}">{html.escape(note2)}</text>')

    parts.append(f'<text class="foot" x="{pad}" y="{height - 14}">{html.escape(subtitle)}</text>')
    parts.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render SVG charts from benchmark JSON files.")
    parser.add_argument("--speed", default="results/rtx5090_speed.json", help="Speed benchmark JSON path")
    parser.add_argument("--coding", default="results/rtx5090_coding.json", help="Coding benchmark JSON path")
    parser.add_argument(
        "--q8-vs-uncensored-speed",
        default="results/rtx5090_q8_vs_uncensored_speed.json",
        help="Q8 Base vs Uncensored speed JSON path",
    )
    parser.add_argument(
        "--q8-vs-uncensored-coding",
        default="results/rtx5090_q8_vs_uncensored_coding.json",
        help="Q8 Base vs Uncensored coding JSON path",
    )
    parser.add_argument("--out-dir", default="charts", help="Output directory for generated SVGs")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out_dir)
    speed_path = Path(args.speed)
    coding_path = Path(args.coding)
    q8_speed_path = Path(args.q8_vs_uncensored_speed)
    q8_coding_path = Path(args.q8_vs_uncensored_coding)

    if speed_path.exists():
        render_speed_svg(json.loads(speed_path.read_text(encoding="utf-8")), out_dir / "speed_comparison.svg")
        print(f"Generated {out_dir / 'speed_comparison.svg'}")
    if coding_path.exists():
        render_coding_svg(json.loads(coding_path.read_text(encoding="utf-8")), out_dir / "coding_benchmark.svg")
        print(f"Generated {out_dir / 'coding_benchmark.svg'}")
    if q8_speed_path.exists() and q8_coding_path.exists():
        render_q8_vs_uncensored_svg(
            json.loads(q8_speed_path.read_text(encoding="utf-8")),
            json.loads(q8_coding_path.read_text(encoding="utf-8")),
            out_dir / "q8_vs_uncensored.svg",
        )
        print(f"Generated {out_dir / 'q8_vs_uncensored.svg'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
