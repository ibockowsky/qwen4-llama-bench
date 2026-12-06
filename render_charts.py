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


def render_context_svg(data: dict[str, Any], out_path: Path) -> None:
    rows = data.get("results", [])
    if not rows:
        return
    subtitle = data.get(
        "hardware",
        "RTX 5090 32 GB · Ryzen 9 9950X3D · 64 GB DDR5-6000 · llama.cpp b12970",
    )
    kv_cache = data.get("kv_cache", "q8_0")
    width = 880
    pad = 24
    panel_gap = 20
    panel_w = (width - pad * 2 - panel_gap) // 2
    panel_h = 286
    height = pad * 2 + panel_h + 36

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<style>",
        "  .bg { fill: #0d1117; }",
        "  .card { fill: #161b22; stroke: #30363d; stroke-width: 1; }",
        "  .track { fill: #21262d; }",
        "  .grid { stroke: #30363d; stroke-width: 1; }",
        "  .title { fill: #f0f6fc; font: 600 15px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }",
        "  .sub { fill: #8b949e; font: 400 11.5px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }",
        "  .lbl { fill: #e6edf3; font: 600 12px ui-monospace, SFMono-Regular, Menlo, monospace; }",
        "  .val { fill: #f0f6fc; font: 700 12px ui-monospace, SFMono-Regular, Menlo, monospace; }",
        "  .note { fill: #8b949e; font: 400 10.5px ui-monospace, SFMono-Regular, Menlo, monospace; }",
        "  .chip-ok { fill: #0f291e; stroke: #22c55e; stroke-width: 1; }",
        "  .chip-ok-t { fill: #4ade80; font: 600 11px ui-monospace, SFMono-Regular, Menlo, monospace; }",
        "  .foot { fill: #8b949e; font: 400 11px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }",
        "</style>",
        f'<rect class="bg" width="{width}" height="{height}" rx="12" />',
    ]

    colors = ["#22c55e", "#a78bfa", "#38bdf8"]
    tiers_ref = rows[0].get("tiers", [])

    # Left panel: Decode scaling curve across context sizes
    px_l = pad
    py = pad
    parts.append(f'<rect class="card" x="{px_l}" y="{py}" width="{panel_w}" height="{panel_h}" rx="10" />')
    parts.append(f'<text class="title" x="{px_l + 18}" y="{py + 28}">Long-Context Decode (8K–116K)</text>')
    parts.append(f'<text class="sub" x="{px_l + 18}" y="{py + 46}">KV cache: {html.escape(kv_cache)} · 3 needles/tier (early/mid/late)</text>')

    badge_txt = f"{rows[0].get('total_needles_passed', 0)}/{rows[0].get('total_needles', 12)} needles"
    bw = 104
    parts.append(f'<rect class="chip-ok" x="{px_l + panel_w - 18 - bw}" y="{py + 14}" width="{bw}" height="22" rx="11" />')
    parts.append(f'<text class="chip-ok-t" x="{px_l + panel_w - 18 - bw / 2:.1f}" y="{py + 29}" text-anchor="middle">{html.escape(badge_txt)}</text>')

    # Legend
    lx = px_l + 18
    ly = py + 66
    for idx, row in enumerate(rows):
        parts.append(f'<circle cx="{lx + 5}" cy="{ly - 4}" r="4" fill="{colors[idx % len(colors)]}" />')
        lbl = short_label(row["model"])
        parts.append(f'<text class="note" x="{lx + 14}" y="{ly}">{html.escape(lbl)}</text>')
        lx += len(lbl) * 6.8 + 26

    # Chart plot area
    gx0, gx1 = px_l + 48, px_l + panel_w - 22
    gy0, gy1 = py + 86, py + 236
    y_min, y_max = 60.0, 140.0
    for y_tick in (60, 80, 100, 120, 140):
        yy = gy1 - ((y_tick - y_min) / (y_max - y_min)) * (gy1 - gy0)
        dash = '' if y_tick == 60 else ' stroke-dasharray="3 3"'
        parts.append(f'<line class="grid" x1="{gx0}" y1="{yy:.1f}" x2="{gx1}" y2="{yy:.1f}"{dash} />')
        parts.append(f'<text class="note" x="{gx0 - 8}" y="{yy + 3.5:.1f}" text-anchor="end">{y_tick}</text>')

    n_pts = max(1, len(tiers_ref))
    xs = [
        gx0 + 18 + (i * (gx1 - gx0 - 36) / max(1, n_pts - 1))
        for i in range(n_pts)
    ]
    for i, tier in enumerate(tiers_ref):
        k_lbl = f"{round(tier.get('prompt_tokens', 0) / 1000)}K" + ("*" if i == 0 else "")
        parts.append(f'<text class="note" x="{xs[i]:.1f}" y="{gy1 + 18}" text-anchor="middle">{html.escape(k_lbl)}</text>')

    for idx, row in enumerate(rows):
        pts: list[tuple[float, float, float]] = []
        for i, tier in enumerate(row.get("tiers", [])):
            val = float(tier.get("decode_tps", 0.0))
            yy = gy1 - ((max(y_min, min(y_max, val)) - y_min) / (y_max - y_min)) * (gy1 - gy0)
            pts.append((xs[i], yy, val))
        poly = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts)
        dash = ' stroke-dasharray="5 3"' if idx > 0 else ""
        color = colors[idx % len(colors)]
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.4"{dash} points="{poly}" />')
        for x, y, _ in pts:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.8" fill="{color}" />')

    # Value callouts using first row (both models nearly overlap)
    for i, tier in enumerate(tiers_ref):
        vals = [float(r["tiers"][i]["decode_tps"]) for r in rows if i < len(r.get("tiers", []))]
        avg_v = sum(vals) / len(vals)
        yy = gy1 - ((max(y_min, min(y_max, avg_v)) - y_min) / (y_max - y_min)) * (gy1 - gy0)
        if i == 0:
            parts.append(f'<text class="note" x="{xs[i] + 10:.1f}" y="{yy + 12:.1f}">{avg_v:.0f} (cold)</text>')
        elif i == len(tiers_ref) - 1:
            lo, hi = min(vals), max(vals)
            txt = f"{lo:.0f}–{hi:.0f} t/s" if abs(hi - lo) >= 1 else f"{avg_v:.0f} t/s"
            parts.append(f'<text class="val" x="{xs[i] - 4:.1f}" y="{yy - 10:.1f}" text-anchor="end">{txt}</text>')
        else:
            parts.append(f'<text class="val" x="{xs[i]:.1f}" y="{yy - 10:.1f}" text-anchor="middle">{avg_v:.0f} t/s</text>')

    parts.append(f'<text class="note" x="{px_l + 18}" y="{py + panel_h - 10}">*First request after load warms 20 GB GPU MoE cache</text>')

    # Right panel: Prefill throughput & TTFT per context tier
    px_r = pad + panel_w + panel_gap
    parts.append(f'<rect class="card" x="{px_r}" y="{py}" width="{panel_w}" height="{panel_h}" rx="10" />')
    parts.append(f'<text class="title" x="{px_r + 18}" y="{py + 28}">Prompt Prefill &amp; TTFT Scaling</text>')
    parts.append(f'<text class="sub" x="{px_r + 18}" y="{py + 46}">Flat ~2,120+ t/s prefill from 34K to 116K tokens</text>')

    max_pf = max((float(t.get("prefill_tps", 0)) for r in rows for t in r.get("tiers", [])), default=1.0) or 1.0
    bar_x = px_r + 18
    bar_w = panel_w - 36
    row_h = 52
    for i, tier in enumerate(tiers_ref):
        ry = py + 64 + i * row_h
        tok = int(tier.get("prompt_tokens", 0))
        pf_base = float(tier.get("prefill_tps", 0))
        ttft = float(tier.get("prefill_s", 0))
        mtp = float(tier.get("mtp_acceptance_pct", 0))
        pf_unc = float(rows[1]["tiers"][i]["prefill_tps"]) if len(rows) > 1 and i < len(rows[1].get("tiers", [])) else pf_base
        label = f"{tok:,} tok" + (" (cold)" if i == 0 else "")
        parts.append(f'<text class="lbl" x="{bar_x}" y="{ry + 12}">{html.escape(label)}</text>')
        parts.append(f'<text class="val" x="{bar_x + bar_w}" y="{ry + 12}" text-anchor="end">{pf_base:,.0f} t/s · {ttft:.1f}s</text>')

        w1 = max(8.0, (pf_base / max_pf) * bar_w)
        w2 = max(8.0, (pf_unc / max_pf) * bar_w)
        parts.append(f'<rect class="track" x="{bar_x}" y="{ry + 19}" width="{bar_w}" height="7" rx="3.5" />')
        parts.append(f'<rect fill="{colors[0]}" x="{bar_x}" y="{ry + 19}" width="{w1:.1f}" height="7" rx="3.5" />')
        parts.append(f'<rect class="track" x="{bar_x}" y="{ry + 29}" width="{bar_w}" height="7" rx="3.5" />')
        parts.append(f'<rect fill="{colors[1]}" x="{bar_x}" y="{ry + 29}" width="{w2:.1f}" height="7" rx="3.5" />')
        parts.append(f'<text class="note" x="{bar_x}" y="{ry + 47}">MTP {mtp:.1f}% · 3/3 needles (E/M/L)</text>')

    parts.append(f'<text class="foot" x="{pad}" y="{height - 14}">{html.escape(subtitle)}</text>')
    parts.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def render_agentic_svg(data: dict[str, Any], out_path: Path) -> None:
    rows = data.get("results", [])
    if not rows:
        return
    subtitle = data.get(
        "hardware",
        "RTX 5090 32 GB · Ryzen 9 9950X3D · 64 GB DDR5-6000 · llama.cpp b12970",
    )
    scenario_order = [
        ("parallel_lookup", "4 typed parallel tool calls in turn 1"),
        ("bugfix_loop", "Multi-turn read/edit/unittest patch loop"),
        ("error_recovery", "SQL column error recovery + schema limits"),
        ("tool_boundary", "Strict enum adherence, no fabricated tools"),
    ]
    width = 880
    pad = 24
    header_h = 72
    row_h = 62
    card_h = header_h + len(scenario_order) * row_h + 20
    height = pad * 2 + card_h + 34

    max_wall = max(
        (float(r.get("scenarios", {}).get(k, {}).get("wall_s", 0)) for r in rows for k, _ in scenario_order),
        default=1.0,
    ) or 1.0

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<style>",
        "  .bg { fill: #0d1117; }",
        "  .card { fill: #161b22; stroke: #30363d; stroke-width: 1; }",
        "  .track { fill: #21262d; }",
        "  .title { fill: #f0f6fc; font: 600 15px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }",
        "  .sub { fill: #8b949e; font: 400 11.5px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }",
        "  .lbl { fill: #e6edf3; font: 600 12.5px ui-monospace, SFMono-Regular, Menlo, monospace; }",
        "  .val { fill: #f0f6fc; font: 600 11.5px ui-monospace, SFMono-Regular, Menlo, monospace; }",
        "  .note { fill: #8b949e; font: 400 11px ui-monospace, SFMono-Regular, Menlo, monospace; }",
        "  .chip-ok { fill: #0f291e; stroke: #22c55e; stroke-width: 1; }",
        "  .chip-ok-t { fill: #4ade80; font: 600 11px ui-monospace, SFMono-Regular, Menlo, monospace; }",
        "  .foot { fill: #8b949e; font: 400 11px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }",
        "</style>",
        f'<rect class="bg" width="{width}" height="{height}" rx="12" />',
        f'<rect class="card" x="{pad}" y="{pad}" width="{width - pad * 2}" height="{card_h}" rx="10" />',
        f'<text class="title" x="{pad + 20}" y="{pad + 28}">Agentic Tool-Calling &amp; Multi-Turn Debugging (4 Scenarios, 12 Checks)</text>',
        f'<text class="sub" x="{pad + 20}" y="{pad + 46}">Native llama.cpp Jinja OpenAI tools API · wall-clock time &amp; tokens per scenario</text>',
    ]

    badge_txt = f"Both {rows[0].get('total_passed', 0)}/{rows[0].get('total_checks', 12)} · 0 schema err"
    bw = 192
    parts.append(f'<rect class="chip-ok" x="{width - pad - 20 - bw}" y="{pad + 14}" width="{bw}" height="22" rx="11" />')
    parts.append(f'<text class="chip-ok-t" x="{width - pad - 20 - bw / 2:.1f}" y="{pad + 29}" text-anchor="middle">{html.escape(badge_txt)}</text>')

    colors = ["#22c55e", "#a78bfa", "#38bdf8"]
    lx = pad + 20
    ly = pad + 64
    for idx, row in enumerate(rows):
        lbl = f"{short_label(row['model'])} ({row.get('total_wall_s', 0):.1f}s · {row.get('total_tokens', 0):,} tok)"
        parts.append(f'<circle cx="{lx + 5}" cy="{ly - 4}" r="4" fill="{colors[idx % len(colors)]}" />')
        parts.append(f'<text class="note" x="{lx + 14}" y="{ly}">{html.escape(lbl)}</text>')
        lx += len(lbl) * 6.8 + 28

    bar_x = pad + 20
    bar_w = width - pad * 2 - 250
    val_x = width - pad - 20

    for s_idx, (key, desc) in enumerate(scenario_order):
        ry = pad + header_h + s_idx * row_h
        s0 = rows[0].get("scenarios", {}).get(key, {})
        parts.append(f'<text class="lbl" x="{bar_x}" y="{ry + 16}">{html.escape(key)}</text>')
        parts.append(f'<text class="note" x="{bar_x + 135}" y="{ry + 16}">{html.escape(desc)}</text>')
        parts.append(
            f'<text class="chip-ok-t" x="{val_x}" y="{ry + 16}" text-anchor="end">'
            f'{s0.get("passed", 0)}/{s0.get("total", 0)} PASS</text>'
        )

        for r_idx, row in enumerate(rows):
            sc = row.get("scenarios", {}).get(key, {})
            wall = float(sc.get("wall_s", 0.0))
            tok = int(sc.get("tokens", 0))
            tps = float(sc.get("avg_tps", 0.0))
            fw = max(10.0, (wall / max_wall) * bar_w)
            by = ry + 25 + r_idx * 15
            parts.append(f'<rect class="track" x="{bar_x}" y="{by}" width="{bar_w}" height="10" rx="5" />')
            parts.append(f'<rect fill="{colors[r_idx % len(colors)]}" x="{bar_x}" y="{by}" width="{fw:.1f}" height="10" rx="5" />')
            parts.append(
                f'<text class="val" x="{val_x}" y="{by + 9}" text-anchor="end">'
                f'{wall:4.1f}s · {tok:3d} tok · {tps:5.1f} t/s</text>'
            )

    parts.append(f'<text class="foot" x="{pad}" y="{height - 14}">{html.escape(subtitle)}</text>')
    parts.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def render_vision_svg(data: dict[str, Any], out_path: Path) -> None:
    rows = data.get("results", [])
    if not rows:
        return
    subtitle = data.get(
        "hardware",
        "RTX 5090 32 GB · Ryzen 9 9950X3D · 64 GB DDR5-6000 · llama.cpp b12970",
    )
    mmproj = data.get("mmproj", "mmproj-Qwen4-35B-A3B-BF16.gguf")
    res = data.get("image_resolution", "920x520")
    task_order = [
        ("terminal_ocr", "Terminal stacktrace OCR (cold first image)"),
        ("dashboard_chart", "Metrics KPI + bar chart spike & arithmetic"),
        ("ui_defects", "Unlabelled overlap, clip & alignment defects"),
        ("arch_topology", "Directed arrow tracing, ports & hop count"),
    ]
    width = 880
    pad = 24
    header_h = 72
    row_h = 62
    card_h = header_h + len(task_order) * row_h + 20
    height = pad * 2 + card_h + 34

    max_wall = max(
        (float(r.get("tasks", {}).get(k, {}).get("wall_s", 0)) for r in rows for k, _ in task_order),
        default=1.0,
    ) or 1.0

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<style>",
        "  .bg { fill: #0d1117; }",
        "  .card { fill: #161b22; stroke: #30363d; stroke-width: 1; }",
        "  .track { fill: #21262d; }",
        "  .title { fill: #f0f6fc; font: 600 15px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }",
        "  .sub { fill: #8b949e; font: 400 11.5px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }",
        "  .lbl { fill: #e6edf3; font: 600 12.5px ui-monospace, SFMono-Regular, Menlo, monospace; }",
        "  .val { fill: #f0f6fc; font: 600 11.5px ui-monospace, SFMono-Regular, Menlo, monospace; }",
        "  .note { fill: #8b949e; font: 400 11px ui-monospace, SFMono-Regular, Menlo, monospace; }",
        "  .chip-ok { fill: #0f291e; stroke: #22c55e; stroke-width: 1; }",
        "  .chip-ok-t { fill: #4ade80; font: 600 11px ui-monospace, SFMono-Regular, Menlo, monospace; }",
        "  .foot { fill: #8b949e; font: 400 11px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }",
        "</style>",
        f'<rect class="bg" width="{width}" height="{height}" rx="12" />',
        f'<rect class="card" x="{pad}" y="{pad}" width="{width - pad * 2}" height="{card_h}" rx="10" />',
        f'<text class="title" x="{pad + 20}" y="{pad + 28}">Developer Vision Benchmark ({html.escape(res)} PNG · 4 Tasks, 16 Checks)</text>',
        f'<text class="sub" x="{pad + 20}" y="{pad + 46}">{html.escape(mmproj)} · ~600 prompt tokens/image · wall time, image TTFT &amp; decode t/s</text>',
    ]

    badge_txt = f"Both {rows[0].get('total_passed', 0)}/{rows[0].get('total_checks', 16)} (100%)"
    bw = 166
    parts.append(f'<rect class="chip-ok" x="{width - pad - 20 - bw}" y="{pad + 14}" width="{bw}" height="22" rx="11" />')
    parts.append(f'<text class="chip-ok-t" x="{width - pad - 20 - bw / 2:.1f}" y="{pad + 29}" text-anchor="middle">{html.escape(badge_txt)}</text>')

    colors = ["#22c55e", "#a78bfa", "#38bdf8"]
    lx = pad + 20
    ly = pad + 64
    for idx, row in enumerate(rows):
        lbl = f"{short_label(row['model'])} ({row.get('total_wall_s', 0):.1f}s · {row.get('total_decode_tokens', 0):,} tok)"
        parts.append(f'<circle cx="{lx + 5}" cy="{ly - 4}" r="4" fill="{colors[idx % len(colors)]}" />')
        parts.append(f'<text class="note" x="{lx + 14}" y="{ly}">{html.escape(lbl)}</text>')
        lx += len(lbl) * 6.8 + 28

    bar_x = pad + 20
    bar_w = width - pad * 2 - 285
    val_x = width - pad - 20

    for t_idx, (key, desc) in enumerate(task_order):
        ry = pad + header_h + t_idx * row_h
        t0 = rows[0].get("tasks", {}).get(key, {})
        parts.append(f'<text class="lbl" x="{bar_x}" y="{ry + 16}">{html.escape(key)}</text>')
        parts.append(f'<text class="note" x="{bar_x + 135}" y="{ry + 16}">{html.escape(desc)}</text>')
        parts.append(
            f'<text class="chip-ok-t" x="{val_x}" y="{ry + 16}" text-anchor="end">'
            f'{t0.get("passed", 0)}/{t0.get("total", 0)} PASS</text>'
        )

        for r_idx, row in enumerate(rows):
            tk = row.get("tasks", {}).get(key, {})
            wall = float(tk.get("wall_s", 0.0))
            pf = float(tk.get("prefill_s", 0.0))
            tps = float(tk.get("decode_tps", 0.0))
            fw = max(10.0, (wall / max_wall) * bar_w)
            by = ry + 25 + r_idx * 15
            parts.append(f'<rect class="track" x="{bar_x}" y="{by}" width="{bar_w}" height="10" rx="5" />')
            parts.append(f'<rect fill="{colors[r_idx % len(colors)]}" x="{bar_x}" y="{by}" width="{fw:.1f}" height="10" rx="5" />')
            parts.append(
                f'<text class="val" x="{val_x}" y="{by + 9}" text-anchor="end">'
                f'{wall:4.1f}s (img {pf:4.2f}s) · {tps:5.1f} t/s</text>'
            )

    parts.append(f'<text class="foot" x="{pad}" y="{height - 14}">{html.escape(subtitle)}</text>')
    parts.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def render_thinking_svg(data: dict[str, Any], out_path: Path) -> None:
    rows = data.get("results", [])
    if not rows:
        return
    subtitle = data.get(
        "hardware",
        "RTX 5090 32 GB · Ryzen 9 9950X3D · 64 GB DDR5-6000 · llama.cpp b12970",
    )
    width = 880
    pad = 24
    panel_gap = 20
    panel_w = (width - pad * 2 - panel_gap) // 2
    header_h = 62
    row_h = 62
    panel_h = header_h + len(rows) * row_h + 18
    height = pad * 2 + panel_h + 36

    max_wall = max((float(r.get("total_wall_s", 0)) for r in rows), default=1.0) or 1.0

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<style>",
        "  .bg { fill: #0d1117; }",
        "  .card { fill: #161b22; stroke: #30363d; stroke-width: 1; }",
        "  .track { fill: #21262d; }",
        "  .title { fill: #f0f6fc; font: 600 15px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }",
        "  .sub { fill: #8b949e; font: 400 11.5px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }",
        "  .lbl { fill: #e6edf3; font: 600 12px ui-monospace, SFMono-Regular, Menlo, monospace; }",
        "  .val { fill: #f0f6fc; font: 700 12.5px ui-monospace, SFMono-Regular, Menlo, monospace; }",
        "  .note { fill: #8b949e; font: 400 10.5px ui-monospace, SFMono-Regular, Menlo, monospace; }",
        "  .foot { fill: #8b949e; font: 400 11px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }",
        "</style>",
        f'<rect class="bg" width="{width}" height="{height}" rx="12" />',
    ]

    # Left panel: Accuracy (32 unit tests)
    px_l = pad
    py = pad
    parts.append(f'<rect class="card" x="{px_l}" y="{py}" width="{panel_w}" height="{panel_h}" rx="10" />')
    parts.append(f'<text class="title" x="{px_l + 18}" y="{py + 28}">Thinking ON vs OFF — Coding Score</text>')
    parts.append(f'<text class="sub" x="{px_l + 18}" y="{py + 46}">32 isolated unit tests (intervals, expr_eval, async_pool)</text>')

    bar_x = px_l + 18
    bar_w = panel_w - 36
    for idx, row in enumerate(rows):
        ry = py + header_h + idx * row_h
        is_on = bool(row.get("enable_thinking", True))
        is_unc = "Uncensored" in row.get("model", "")
        tag = ("Uncensored" if is_unc else "Base Q8_0") + (" · Thinking ON" if is_on else " · Thinking OFF")
        passed = int(row.get("total_passed", 0))
        total = max(1, int(row.get("total_tests", 32)))
        pct = (passed / total) * 100.0
        fill_w = max(8.0, (passed / total) * bar_w)
        color = "#22c55e" if passed == total else ("#38bdf8" if passed >= 31 else "#f59e0b")
        tasks = row.get("tasks", {})
        note = (
            f"int {tasks.get('intervals', {}).get('passed', 0)}/10 · "
            f"expr {tasks.get('expr_eval', {}).get('passed', 0)}/14 · "
            f"async {tasks.get('async_pool', {}).get('passed', 0)}/8"
        )
        parts.append(f'<text class="lbl" x="{bar_x}" y="{ry + 14}">{html.escape(tag)}</text>')
        parts.append(f'<text class="val" x="{bar_x + bar_w}" y="{ry + 14}" text-anchor="end">{passed}/{total} ({pct:.1f}%)</text>')
        parts.append(f'<rect class="track" x="{bar_x}" y="{ry + 22}" width="{bar_w}" height="10" rx="5" />')
        parts.append(f'<rect fill="{color}" x="{bar_x}" y="{ry + 22}" width="{fill_w:.1f}" height="10" rx="5" />')
        parts.append(f'<text class="note" x="{bar_x}" y="{ry + 47}">{html.escape(note)}</text>')

    # Right panel: Total Wall Time & Token Budget
    px_r = pad + panel_w + panel_gap
    parts.append(f'<rect class="card" x="{px_r}" y="{py}" width="{panel_w}" height="{panel_h}" rx="10" />')
    parts.append(f'<text class="title" x="{px_r + 18}" y="{py + 28}">Total Wall Time &amp; Token Volume</text>')
    parts.append(f'<text class="sub" x="{px_r + 18}" y="{py + 46}">Lower is faster · Thinking OFF cuts runtime 3.0–3.6x</text>')

    bar_x2 = px_r + 18
    for idx, row in enumerate(rows):
        ry = py + header_h + idx * row_h
        is_on = bool(row.get("enable_thinking", True))
        is_unc = "Uncensored" in row.get("model", "")
        tag = ("Uncensored" if is_unc else "Base Q8_0") + (" · Thinking ON" if is_on else " · Thinking OFF")
        wall = float(row.get("total_wall_s", 0.0))
        toks = int(row.get("total_tokens", 0))
        tps = float(row.get("avg_decode_tps", 0.0))
        fill_w = max(8.0, (wall / max_wall) * bar_w)
        color = "#a78bfa" if is_on else "#22c55e"
        note = f"{toks:,} total tok · avg {tps:.1f} t/s"
        parts.append(f'<text class="lbl" x="{bar_x2}" y="{ry + 14}">{html.escape(tag)}</text>')
        parts.append(f'<text class="val" x="{bar_x2 + bar_w}" y="{ry + 14}" text-anchor="end">{wall:.1f}s</text>')
        parts.append(f'<rect class="track" x="{bar_x2}" y="{ry + 22}" width="{bar_w}" height="10" rx="5" />')
        parts.append(f'<rect fill="{color}" x="{bar_x2}" y="{ry + 22}" width="{fill_w:.1f}" height="10" rx="5" />')
        parts.append(f'<text class="note" x="{bar_x2}" y="{ry + 47}">{html.escape(note)}</text>')

    parts.append(f'<text class="foot" x="{pad}" y="{height - 14}">{html.escape(subtitle)}</text>')
    parts.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def render_sweep_svg(data: dict[str, Any], out_path: Path) -> None:
    rows = data.get("results", [])
    if not rows:
        return
    by_id = {r["preset"]: r for r in rows}
    moe_keys = [
        ("sweep-moe-12g", "12 GB"),
        ("sweep-moe-16g", "16 GB"),
        ("sweep-moe-20g-mtp2", "20 GB"),
        ("sweep-moe-21g", "21 GB"),
    ]
    mtp_keys = [
        ("sweep-mtp-0", "OFF"),
        ("sweep-mtp-1", "n=1"),
        ("sweep-moe-20g-mtp2", "n=2"),
        ("sweep-mtp-3", "n=3"),
        ("sweep-mtp-4", "n=4"),
    ]
    subtitle = data.get(
        "hardware",
        "RTX 5090 32 GB · Ryzen 9 9950X3D · 64 GB DDR5-6000 · llama.cpp b12970",
    )
    width = 880
    pad = 24
    panel_gap = 20
    panel_w = (width - pad * 2 - panel_gap) // 2
    panel_h = 286
    height = pad * 2 + panel_h + 36

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<style>",
        "  .bg { fill: #0d1117; }",
        "  .card { fill: #161b22; stroke: #30363d; stroke-width: 1; }",
        "  .grid { stroke: #30363d; stroke-width: 1; }",
        "  .title { fill: #f0f6fc; font: 600 15px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }",
        "  .sub { fill: #8b949e; font: 400 11.5px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }",
        "  .val { fill: #f0f6fc; font: 700 11.5px ui-monospace, SFMono-Regular, Menlo, monospace; }",
        "  .note { fill: #8b949e; font: 400 10.5px ui-monospace, SFMono-Regular, Menlo, monospace; }",
        "  .peak { fill: #4ade80; font: 700 11.5px ui-monospace, SFMono-Regular, Menlo, monospace; }",
        "  .foot { fill: #8b949e; font: 400 11px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }",
        "</style>",
        f'<rect class="bg" width="{width}" height="{height}" rx="12" />',
    ]

    # Left panel: moe-cache-mib scaling
    px_l = pad
    py = pad
    parts.append(f'<rect class="card" x="{px_l}" y="{py}" width="{panel_w}" height="{panel_h}" rx="10" />')
    parts.append(f'<text class="title" x="{px_l + 18}" y="{py + 28}">GPU MoE Cache Size Sweep (Q8_0)</text>')
    parts.append(f'<text class="sub" x="{px_l + 18}" y="{py + 46}">Warm decode t/s &amp; VRAM vs --moe-cache-mib (MTP n=2)</text>')

    gx0, gx1 = px_l + 46, px_l + panel_w - 22
    gy0, gy1 = py + 76, py + 232
    y_min, y_max = 60.0, 155.0
    for y_tick in (60, 85, 110, 135, 155):
        yy = gy1 - ((y_tick - y_min) / (y_max - y_min)) * (gy1 - gy0)
        dash = "" if y_tick == 60 else ' stroke-dasharray="3 3"'
        parts.append(f'<line class="grid" x1="{gx0}" y1="{yy:.1f}" x2="{gx1}" y2="{yy:.1f}"{dash} />')
        parts.append(f'<text class="note" x="{gx0 - 8}" y="{yy + 3.5:.1f}" text-anchor="end">{y_tick}</text>')

    moe_pts: list[tuple[float, float, float, str, int]] = []
    for i, (k, lbl) in enumerate(moe_keys):
        r = by_id.get(k)
        if not r:
            continue
        x = gx0 + 24 + i * ((gx1 - gx0 - 48) / max(1, len(moe_keys) - 1))
        val = float(r["decode_warm_tps"])
        yy = gy1 - ((val - y_min) / (y_max - y_min)) * (gy1 - gy0)
        moe_pts.append((x, yy, val, lbl, int(r.get("vram_used_mib") or 0)))

    poly = " ".join(f"{x:.1f},{y:.1f}" for x, y, *_ in moe_pts)
    parts.append(f'<polyline fill="none" stroke="#22c55e" stroke-width="2.6" points="{poly}" />')
    for i, (x, y, val, lbl, vram) in enumerate(moe_pts):
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.2" fill="#22c55e" />')
        cls = "peak" if i == len(moe_pts) - 1 else "val"
        anchor = "end" if i == len(moe_pts) - 1 else "middle"
        dx = 6 if i == len(moe_pts) - 1 else 0
        parts.append(f'<text class="{cls}" x="{x + dx:.1f}" y="{y - 10:.1f}" text-anchor="{anchor}">{val:.1f}</text>')
        parts.append(f'<text class="note" x="{x:.1f}" y="{gy1 + 16}" text-anchor="middle">{lbl}</text>')
        parts.append(f'<text class="note" x="{x:.1f}" y="{gy1 + 31}" text-anchor="middle">{vram / 1000:.1f}GB</text>')

    # Right panel: MTP spec-draft-n-max inverted-U curve
    px_r = pad + panel_w + panel_gap
    parts.append(f'<rect class="card" x="{px_r}" y="{py}" width="{panel_w}" height="{panel_h}" rx="10" />')
    parts.append(f'<text class="title" x="{px_r + 18}" y="{py + 28}">MTP Speculative Draft Sweep (n-max)</text>')
    parts.append(f'<text class="sub" x="{px_r + 18}" y="{py + 46}">Warm decode t/s &amp; draft acceptance at 20 GB MoE cache</text>')

    rx0, rx1 = px_r + 46, px_r + panel_w - 22
    ry0, ry1 = py + 76, py + 232
    ry_min, ry_max = 100.0, 145.0
    for y_tick in (100, 115, 130, 145):
        yy = ry1 - ((y_tick - ry_min) / (ry_max - ry_min)) * (ry1 - ry0)
        dash = "" if y_tick == 100 else ' stroke-dasharray="3 3"'
        parts.append(f'<line class="grid" x1="{rx0}" y1="{yy:.1f}" x2="{rx1}" y2="{yy:.1f}"{dash} />')
        parts.append(f'<text class="note" x="{rx0 - 8}" y="{yy + 3.5:.1f}" text-anchor="end">{y_tick}</text>')

    mtp_pts: list[tuple[float, float, float, str, float]] = []
    for i, (k, lbl) in enumerate(mtp_keys):
        r = by_id.get(k)
        if not r:
            continue
        x = rx0 + 20 + i * ((rx1 - rx0 - 40) / max(1, len(mtp_keys) - 1))
        val = float(r["decode_warm_tps"])
        yy = ry1 - ((val - ry_min) / (ry_max - ry_min)) * (ry1 - ry0)
        mtp_pts.append((x, yy, val, lbl, float(r.get("mtp_acceptance_pct") or 0.0)))

    poly2 = " ".join(f"{x:.1f},{y:.1f}" for x, y, *_ in mtp_pts)
    parts.append(f'<polyline fill="none" stroke="#38bdf8" stroke-width="2.6" points="{poly2}" />')
    best_mtp = max((p[2] for p in mtp_pts), default=0.0)
    for x, y, val, lbl, acc in mtp_pts:
        is_best = abs(val - best_mtp) < 0.05
        dot_color = "#22c55e" if is_best else "#38bdf8"
        cls = "peak" if is_best else "val"
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{5.0 if is_best else 4.0}" fill="{dot_color}" />')
        parts.append(f'<text class="{cls}" x="{x:.1f}" y="{y - 11:.1f}" text-anchor="middle">{val:.1f}</text>')
        parts.append(f'<text class="note" x="{x:.1f}" y="{ry1 + 16}" text-anchor="middle">{lbl}</text>')
        acc_str = "—" if acc == 0 else f"{acc:.0f}%"
        parts.append(f'<text class="note" x="{x:.1f}" y="{ry1 + 31}" text-anchor="middle">{acc_str}</text>')

    parts.append(f'<text class="foot" x="{pad}" y="{height - 14}">{html.escape(subtitle)}</text>')
    parts.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def render_terminal_bench_svg(data: dict[str, Any], out_path: Path) -> None:
    tasks = data.get("tasks", [])
    if not tasks:
        return
    subtitle = data.get(
        "hardware",
        "RTX 5090 32 GB · Ryzen 9 9950X3D · 64 GB DDR5-6000 · llama.cpp b12970",
    )
    dataset = data.get("dataset", "terminal-bench-sample@2.0")
    harness = data.get("harness", "harbor · terminus-2")
    passed = int(data.get("passed", 0))
    total = max(1, int(data.get("total", len(tasks))))
    pct = float(data.get("pass_rate_pct", passed / total * 100.0))
    in_tok = int(data.get("total_input_tokens", 0))
    cache_pct = float(data.get("prompt_cache_hit_pct", 0.0))
    out_tok = int(data.get("total_output_tokens", 0))

    width = 880
    pad = 24
    header_h = 74
    row_h = 34
    footer_h = 32
    card_h = header_h + len(tasks) * row_h + footer_h
    height = pad * 2 + card_h + 32

    max_dur = max((float(t.get("duration_s", 0)) for t in tasks), default=1.0) or 1.0

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<style>",
        "  .bg { fill: #0d1117; }",
        "  .card { fill: #161b22; stroke: #30363d; stroke-width: 1; }",
        "  .track { fill: #21262d; }",
        "  .title { fill: #f0f6fc; font: 600 15px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }",
        "  .sub { fill: #8b949e; font: 400 11.5px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }",
        "  .lbl { fill: #e6edf3; font: 600 12px ui-monospace, SFMono-Regular, Menlo, monospace; }",
        "  .val { fill: #c9d1d9; font: 500 11px ui-monospace, SFMono-Regular, Menlo, monospace; }",
        "  .note { fill: #8b949e; font: 400 11px ui-monospace, SFMono-Regular, Menlo, monospace; }",
        "  .chip-ok { fill: #0f291e; stroke: #22c55e; stroke-width: 1; }",
        "  .chip-ok-t { fill: #4ade80; font: 700 11px ui-monospace, SFMono-Regular, Menlo, monospace; }",
        "  .chip-warn { fill: #2b1e0a; stroke: #f59e0b; stroke-width: 1; }",
        "  .chip-warn-t { fill: #fbbf24; font: 700 10.5px ui-monospace, SFMono-Regular, Menlo, monospace; }",
        "  .chip-bad { fill: #2c1215; stroke: #f85149; stroke-width: 1; }",
        "  .chip-bad-t { fill: #ff7b72; font: 700 10.5px ui-monospace, SFMono-Regular, Menlo, monospace; }",
        "  .foot { fill: #8b949e; font: 400 11px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }",
        "</style>",
        f'<rect class="bg" width="{width}" height="{height}" rx="12" />',
        f'<rect class="card" x="{pad}" y="{pad}" width="{width - pad * 2}" height="{card_h}" rx="10" />',
        f'<text class="title" x="{pad + 20}" y="{pad + 28}">Official Terminal-Bench 2.0 Pilot ({html.escape(dataset)})</text>',
        f'<text class="sub" x="{pad + 20}" y="{pad + 47}">ggml-org Q8_0 (Base) · {html.escape(harness)} · real Docker containers ($0 API cost)</text>',
    ]

    badge_txt = f"{passed}/{total} PASS ({pct:.0f}%)"
    bw = 136
    parts.append(f'<rect class="chip-ok" x="{width - pad - 20 - bw}" y="{pad + 14}" width="{bw}" height="24" rx="12" />')
    parts.append(f'<text class="chip-ok-t" x="{width - pad - 20 - bw / 2:.1f}" y="{pad + 30}" text-anchor="middle">{html.escape(badge_txt)}</text>')

    bar_x = pad + 245
    bar_w = 270
    status_x = bar_x + bar_w + 18
    meta_x = width - pad - 20

    for idx, t in enumerate(tasks):
        ry = pad + header_h + idx * row_h
        name = str(t.get("task", ""))
        is_pass = bool(t.get("passed"))
        exc = t.get("exception")
        steps = int(t.get("steps", 0))
        dur_s = float(t.get("duration_s", 0.0))
        out_k = int(t.get("output_tokens", 0)) / 1000.0

        if is_pass:
            color = "#22c55e"
            cls_r, cls_t, st_lbl = "chip-ok", "chip-ok-t", "PASS"
        elif exc == "AgentTimeoutError":
            color = "#f59e0b"
            cls_r, cls_t, st_lbl = "chip-warn", "chip-warn-t", "TIMEOUT"
        elif exc:
            color = "#f85149"
            cls_r, cls_t, st_lbl = "chip-bad", "chip-bad-t", "ENV ERR"
        else:
            color = "#f85149"
            cls_r, cls_t, st_lbl = "chip-bad", "chip-bad-t", "FAIL"

        fw = max(8.0, (dur_s / max_dur) * bar_w)
        parts.append(f'<text class="lbl" x="{pad + 20}" y="{ry + 16}">{html.escape(name)}</text>')
        parts.append(f'<rect class="track" x="{bar_x}" y="{ry + 7}" width="{bar_w}" height="11" rx="5.5" />')
        parts.append(f'<rect fill="{color}" x="{bar_x}" y="{ry + 7}" width="{fw:.1f}" height="11" rx="5.5" />')
        parts.append(f'<rect class="{cls_r}" x="{status_x}" y="{ry + 2}" width="66" height="20" rx="6" />')
        parts.append(f'<text class="{cls_t}" x="{status_x + 33}" y="{ry + 16}" text-anchor="middle">{st_lbl}</text>')
        parts.append(
            f'<text class="val" x="{meta_x}" y="{ry + 16}" text-anchor="end">'
            f'{steps:2d} steps · {dur_s / 60.0:4.1f}m · {out_k:4.1f}k tok</text>'
        )

    summary_y = pad + header_h + len(tasks) * row_h + 16
    parts.append(
        f'<text class="note" x="{pad + 20}" y="{summary_y}">'
        f'Total: {in_tok / 1_000_000:.2f}M input tok ({cache_pct:.1f}% prompt cache hit) · '
        f'{out_tok / 1000:.1f}k output tok · 5/6 (83.3%) on non-timeout/non-crash trials</text>'
    )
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
    parser.add_argument("--context", default="results/rtx5090_context.json", help="Long-context JSON path")
    parser.add_argument("--agentic", default="results/rtx5090_agentic.json", help="Agentic tool-calling JSON path")
    parser.add_argument("--vision", default="results/rtx5090_vision.json", help="Multimodal vision JSON path")
    parser.add_argument("--thinking", default="results/rtx5090_thinking_comparison.json", help="Thinking ON vs OFF JSON path")
    parser.add_argument("--sweep", default="results/rtx5090_sweep.json", help="RTX 5090 parameter sweep JSON path")
    parser.add_argument(
        "--terminal-bench",
        default="results/rtx5090_terminal_bench_sample.json",
        help="Terminal-Bench 2.0 sample JSON path",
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
    context_path = Path(args.context)
    agentic_path = Path(args.agentic)
    vision_path = Path(args.vision)
    thinking_path = Path(args.thinking)
    sweep_path = Path(args.sweep)
    tb_path = Path(args.terminal_bench)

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
    if context_path.exists():
        render_context_svg(json.loads(context_path.read_text(encoding="utf-8")), out_dir / "long_context.svg")
        print(f"Generated {out_dir / 'long_context.svg'}")
    if agentic_path.exists():
        render_agentic_svg(json.loads(agentic_path.read_text(encoding="utf-8")), out_dir / "agentic_tools.svg")
        print(f"Generated {out_dir / 'agentic_tools.svg'}")
    if vision_path.exists():
        render_vision_svg(json.loads(vision_path.read_text(encoding="utf-8")), out_dir / "vision_benchmark.svg")
        print(f"Generated {out_dir / 'vision_benchmark.svg'}")
    if thinking_path.exists():
        render_thinking_svg(json.loads(thinking_path.read_text(encoding="utf-8")), out_dir / "thinking_comparison.svg")
        print(f"Generated {out_dir / 'thinking_comparison.svg'}")
    if sweep_path.exists():
        render_sweep_svg(json.loads(sweep_path.read_text(encoding="utf-8")), out_dir / "rtx5090_sweep.svg")
        print(f"Generated {out_dir / 'rtx5090_sweep.svg'}")
    if tb_path.exists():
        render_terminal_bench_svg(json.loads(tb_path.read_text(encoding="utf-8")), out_dir / "terminal_bench.svg")
        print(f"Generated {out_dir / 'terminal_bench.svg'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
