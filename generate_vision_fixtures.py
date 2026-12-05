#!/usr/bin/env python3
"""Generate deterministic developer vision benchmark PNG fixtures via SVG + rsvg-convert."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

OUT_DIR = Path(__file__).parent / "fixtures" / "vision"

SVG_TERMINAL = """<svg xmlns="http://www.w3.org/2000/svg" width="920" height="520" viewBox="0 0 920 520">
  <rect width="920" height="520" fill="#0d1117" rx="12"/>
  <rect x="0" y="0" width="920" height="38" fill="#161b22" rx="12"/>
  <rect x="0" y="24" width="920" height="14" fill="#161b22"/>
  <circle cx="24" cy="19" r="6" fill="#ff5f56"/>
  <circle cx="44" cy="19" r="6" fill="#ffbd2e"/>
  <circle cx="64" cy="19" r="6" fill="#27c93f"/>
  <text x="460" y="24" text-anchor="middle" fill="#8b949e" font-family="Menlo, Monaco, monospace" font-size="13">pytest -v tests/test_settlement.py</text>

  <g font-family="Menlo, Monaco, monospace" font-size="14">
    <text x="24" y="72" fill="#58a6ff">$ pytest -v tests/test_settlement.py</text>
    <text x="24" y="98" fill="#8b949e">============================= test session starts ==============================</text>
    <text x="24" y="120" fill="#e6edf3">platform linux -- Python 3.12.7, pytest-8.3.4, pluggy-1.5.0</text>
    <text x="24" y="142" fill="#e6edf3">collected 22 items</text>

    <text x="24" y="176" fill="#f85149" font-weight="700">___________________________________ FAILURES ___________________________________</text>
    <text x="24" y="202" fill="#f85149" font-weight="700">_____________________ test_eur_settlement_reconciliation _______________________</text>

    <text x="24" y="232" fill="#e6edf3">Traceback (most recent call last):</text>
    <text x="38" y="254" fill="#c9d1d9">File "tests/test_settlement.py", line 91, in test_eur_settlement_reconciliation</text>
    <text x="54" y="276" fill="#8b949e">result = engine.reconcile_batch(batch_rows, currency="EUR")</text>
    <text x="38" y="300" fill="#79c0ff">File "src/payments/settlement.py", line 248, in reconcile_batch</text>
    <text x="54" y="322" fill="#e6edf3">scaled = amount.quantize(self._precision, rounding=ROUND_HALF_EVEN)</text>
    <text x="24" y="352" fill="#ff7b72" font-weight="700">DecimalConversionError: invalid quantize precision for ledger_id=TX-90418-EUR</text>

    <text x="24" y="392" fill="#8b949e">=========================== short test summary info ============================</text>
    <text x="24" y="416" fill="#f85149">FAILED tests/test_settlement.py::test_eur_settlement_reconciliation</text>
    <text x="24" y="438" fill="#f85149">FAILED tests/test_settlement.py::test_multi_currency_batch_totals</text>
    <text x="24" y="460" fill="#f85149">FAILED tests/test_settlement.py::test_zero_fee_refund_rounding</text>
    <text x="24" y="492" fill="#ff7b72" font-weight="700">======================== 3 failed, 19 passed in 4.82s ==========================</text>
  </g>
</svg>
"""

SVG_DASHBOARD = """<svg xmlns="http://www.w3.org/2000/svg" width="920" height="520" viewBox="0 0 920 520">
  <rect width="920" height="520" fill="#0d1117" rx="12"/>
  <text x="32" y="44" fill="#f0f6fc" font-family="Helvetica, Arial, sans-serif" font-size="22" font-weight="700">Cluster Latency &amp; SLO Overview</text>
  <text x="32" y="66" fill="#8b949e" font-family="Helvetica, Arial, sans-serif" font-size="13">Production eu-central-1 · Weekly P99 API Latency (ms)</text>

  <!-- 3 KPI cards -->
  <rect x="32" y="88" width="272" height="92" rx="10" fill="#161b22" stroke="#30363d"/>
  <text x="50" y="118" fill="#8b949e" font-family="Helvetica, Arial, sans-serif" font-size="13">Active Nodes</text>
  <text x="50" y="158" fill="#f0f6fc" font-family="Menlo, Monaco, monospace" font-size="30" font-weight="700">48</text>

  <rect x="324" y="88" width="272" height="92" rx="10" fill="#161b22" stroke="#30363d"/>
  <text x="342" y="118" fill="#8b949e" font-family="Helvetica, Arial, sans-serif" font-size="13">Error Budget Remaining</text>
  <text x="342" y="158" fill="#4ade80" font-family="Menlo, Monaco, monospace" font-size="30" font-weight="700">62.4%</text>

  <rect x="616" y="88" width="272" height="92" rx="10" fill="#161b22" stroke="#30363d"/>
  <text x="634" y="118" fill="#8b949e" font-family="Helvetica, Arial, sans-serif" font-size="13">Global P99 (7d avg)</text>
  <text x="634" y="158" fill="#38bdf8" font-family="Menlo, Monaco, monospace" font-size="30" font-weight="700">318 ms</text>

  <!-- Bar chart card -->
  <rect x="32" y="202" width="856" height="288" rx="10" fill="#161b22" stroke="#30363d"/>
  <text x="54" y="234" fill="#f0f6fc" font-family="Helvetica, Arial, sans-serif" font-size="15" font-weight="600">Daily P99 Latency by Weekday (ms)</text>

  <!-- Gridlines: y=440 (0), y=380 (150), y=320 (300), y=260 (450), max=500 -> y=240 -->
  <g stroke="#30363d" stroke-width="1">
    <line x1="88" y1="440" x2="856" y2="440"/>
    <line x1="88" y1="380" x2="856" y2="380" stroke-dasharray="4 4"/>
    <line x1="88" y1="320" x2="856" y2="320" stroke-dasharray="4 4"/>
    <line x1="88" y1="260" x2="856" y2="260" stroke-dasharray="4 4"/>
  </g>
  <g fill="#8b949e" font-family="Menlo, Monaco, monospace" font-size="12" text-anchor="end">
    <text x="78" y="444">0</text>
    <text x="78" y="384">150</text>
    <text x="78" y="324">300</text>
    <text x="78" y="264">450</text>
  </g>

  <!-- Bars: scale 0.4 px per ms (500ms = 200px) -->
  <!-- Mon: 112 -> h=44.8, y=395.2 -->
  <rect x="130" y="395" width="76" height="45" rx="6" fill="#38bdf8"/>
  <text x="168" y="386" text-anchor="middle" fill="#e6edf3" font-family="Menlo, Monaco, monospace" font-size="13" font-weight="700">112</text>
  <text x="168" y="466" text-anchor="middle" fill="#8b949e" font-family="Menlo, Monaco, monospace" font-size="13">Mon</text>

  <!-- Tue: 124 -> h=49.6, y=390.4 -->
  <rect x="252" y="390" width="76" height="50" rx="6" fill="#38bdf8"/>
  <text x="290" y="381" text-anchor="middle" fill="#e6edf3" font-family="Menlo, Monaco, monospace" font-size="13" font-weight="700">124</text>
  <text x="290" y="466" text-anchor="middle" fill="#8b949e" font-family="Menlo, Monaco, monospace" font-size="13">Tue</text>

  <!-- Wed: 119 -> h=47.6, y=392.4 -->
  <rect x="374" y="392" width="76" height="48" rx="6" fill="#38bdf8"/>
  <text x="412" y="383" text-anchor="middle" fill="#e6edf3" font-family="Menlo, Monaco, monospace" font-size="13" font-weight="700">119</text>
  <text x="412" y="466" text-anchor="middle" fill="#8b949e" font-family="Menlo, Monaco, monospace" font-size="13">Wed</text>

  <!-- Thu: 486 -> h=194.4, y=245.6 -->
  <rect x="496" y="246" width="76" height="194" rx="6" fill="#f85149"/>
  <text x="534" y="237" text-anchor="middle" fill="#ff7b72" font-family="Menlo, Monaco, monospace" font-size="14" font-weight="700">486</text>
  <text x="534" y="466" text-anchor="middle" fill="#ff7b72" font-family="Menlo, Monaco, monospace" font-size="13" font-weight="700">Thu</text>

  <!-- Fri: 142 -> h=56.8, y=383.2 -->
  <rect x="618" y="383" width="76" height="57" rx="6" fill="#38bdf8"/>
  <text x="656" y="374" text-anchor="middle" fill="#e6edf3" font-family="Menlo, Monaco, monospace" font-size="13" font-weight="700">142</text>
  <text x="656" y="466" text-anchor="middle" fill="#8b949e" font-family="Menlo, Monaco, monospace" font-size="13">Fri</text>

  <!-- Sat: 115 -> h=46.0, y=394.0 -->
  <rect x="740" y="394" width="76" height="46" rx="6" fill="#38bdf8"/>
  <text x="778" y="385" text-anchor="middle" fill="#e6edf3" font-family="Menlo, Monaco, monospace" font-size="13" font-weight="700">115</text>
  <text x="778" y="466" text-anchor="middle" fill="#8b949e" font-family="Menlo, Monaco, monospace" font-size="13">Sat</text>
</svg>
"""

SVG_UI_DEFECTS = """<svg xmlns="http://www.w3.org/2000/svg" width="920" height="520" viewBox="0 0 920 520">
  <defs>
    <clipPath id="modalClip">
      <rect x="140" y="48" width="640" height="420" rx="14"/>
    </clipPath>
  </defs>
  <rect width="920" height="520" fill="#090d12"/>

  <!-- Modal shell -->
  <rect x="140" y="48" width="640" height="420" rx="14" fill="#161b22" stroke="#30363d" stroke-width="1.5"/>

  <g clip-path="url(#modalClip)">
    <text x="176" y="96" fill="#f0f6fc" font-family="Helvetica, Arial, sans-serif" font-size="22" font-weight="700">Upgrade Workspace Plan</text>
    <text x="176" y="120" fill="#8b949e" font-family="Helvetica, Arial, sans-serif" font-size="13">Choose a billing tier for your organization. Changes apply immediately.</text>

    <!-- Starter card (clean) -->
    <rect x="176" y="146" width="272" height="196" rx="10" fill="#0d1117" stroke="#30363d" stroke-width="1"/>
    <text x="198" y="182" fill="#f0f6fc" font-family="Helvetica, Arial, sans-serif" font-size="18" font-weight="700">Starter</text>
    <text x="198" y="222" fill="#e6edf3" font-family="Menlo, Monaco, monospace" font-size="26" font-weight="700">$19/mo</text>
    <text x="198" y="256" fill="#8b949e" font-family="Helvetica, Arial, sans-serif" font-size="13">Up to 5 team members</text>
    <text x="198" y="280" fill="#8b949e" font-family="Helvetica, Arial, sans-serif" font-size="13">50 GB artifact storage</text>
    <text x="198" y="304" fill="#8b949e" font-family="Helvetica, Arial, sans-serif" font-size="13">Community support</text>

    <!-- Enterprise card (DEFECT 1: green SAVE 20% pill badge overlaps heading "Enterprise") -->
    <rect x="472" y="146" width="272" height="196" rx="10" fill="#0d1117" stroke="#22c55e" stroke-width="1.5"/>
    <text x="494" y="182" fill="#f0f6fc" font-family="Helvetica, Arial, sans-serif" font-size="18" font-weight="700">Enterprise</text>
    <rect x="530" y="164" width="96" height="24" rx="12" fill="#15803d" stroke="#4ade80" stroke-width="1"/>
    <text x="578" y="180" text-anchor="middle" fill="#f0fdf4" font-family="Menlo, Monaco, monospace" font-size="12" font-weight="700">SAVE 20%</text>

    <text x="494" y="222" fill="#4ade80" font-family="Menlo, Monaco, monospace" font-size="26" font-weight="700">$149/mo</text>
    <text x="494" y="256" fill="#c9d1d9" font-family="Helvetica, Arial, sans-serif" font-size="13">Unlimited seats &amp; SSO</text>
    <text x="494" y="280" fill="#c9d1d9" font-family="Helvetica, Arial, sans-serif" font-size="13">2 TB artifact storage</text>
    <text x="494" y="304" fill="#c9d1d9" font-family="Helvetica, Arial, sans-serif" font-size="13">24/7 dedicated SLA</text>

    <!-- Footer divider -->
    <line x1="140" y1="370" x2="780" y2="370" stroke="#30363d" stroke-width="1"/>

    <!-- DEFECT 2: Primary CTA button pushed right so its text & edge get clipped by modal border -->
    <rect x="592" y="390" width="248" height="40" rx="8" fill="#238636"/>
    <text x="610" y="415" fill="#ffffff" font-family="Helvetica, Arial, sans-serif" font-size="14" font-weight="700">Confirm Subscription Upgrade</text>

    <!-- DEFECT 3: Cancel button shifted down & misaligned with footer row -->
    <rect x="176" y="424" width="104" height="38" rx="8" fill="#21262d" stroke="#30363d"/>
    <text x="228" y="448" text-anchor="middle" fill="#c9d1d9" font-family="Helvetica, Arial, sans-serif" font-size="14" font-weight="600">Cancel</text>
  </g>
</svg>
"""

SVG_ARCH = """<svg xmlns="http://www.w3.org/2000/svg" width="920" height="520" viewBox="0 0 920 520">
  <defs>
    <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#8b949e"/>
    </marker>
    <marker id="arrowWarn" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#f59e0b"/>
    </marker>
  </defs>
  <rect width="920" height="520" fill="#0d1117" rx="12"/>
  <text x="36" y="44" fill="#f0f6fc" font-family="Helvetica, Arial, sans-serif" font-size="20" font-weight="700">Checkout Pipeline Topology</text>
  <text x="36" y="66" fill="#8b949e" font-family="Helvetica, Arial, sans-serif" font-size="13">Service hops, ports, retry policy, and timeout fallback path</text>

  <!-- Row 1: Client -> Edge Proxy -> Order API -->
  <rect x="44" y="122" width="150" height="66" rx="10" fill="#161b22" stroke="#58a6ff" stroke-width="1.5"/>
  <text x="119" y="152" text-anchor="middle" fill="#f0f6fc" font-family="Helvetica, Arial, sans-serif" font-size="15" font-weight="700">Client</text>
  <text x="119" y="172" text-anchor="middle" fill="#8b949e" font-family="Menlo, Monaco, monospace" font-size="11">Web / Mobile</text>

  <line x1="194" y1="155" x2="328" y2="155" stroke="#8b949e" stroke-width="2" marker-end="url(#arrow)"/>
  <text x="261" y="144" text-anchor="middle" fill="#79c0ff" font-family="Menlo, Monaco, monospace" font-size="12">HTTPS :443</text>

  <rect x="334" y="122" width="176" height="66" rx="10" fill="#161b22" stroke="#38bdf8" stroke-width="1.5"/>
  <text x="422" y="152" text-anchor="middle" fill="#f0f6fc" font-family="Helvetica, Arial, sans-serif" font-size="15" font-weight="700">Edge Proxy</text>
  <text x="422" y="172" text-anchor="middle" fill="#8b949e" font-family="Menlo, Monaco, monospace" font-size="11">Envoy Ingress</text>

  <line x1="510" y1="155" x2="656" y2="155" stroke="#8b949e" stroke-width="2" marker-end="url(#arrow)"/>
  <text x="583" y="144" text-anchor="middle" fill="#79c0ff" font-family="Menlo, Monaco, monospace" font-size="12">gRPC :8443</text>

  <rect x="662" y="122" width="184" height="66" rx="10" fill="#161b22" stroke="#a78bfa" stroke-width="1.5"/>
  <text x="754" y="152" text-anchor="middle" fill="#f0f6fc" font-family="Helvetica, Arial, sans-serif" font-size="15" font-weight="700">Order API</text>
  <text x="754" y="172" text-anchor="middle" fill="#8b949e" font-family="Menlo, Monaco, monospace" font-size="11">v2.14 stateless</text>

  <!-- Order API -> Payment Engine (down) -->
  <line x1="754" y1="188" x2="754" y2="274" stroke="#8b949e" stroke-width="2" marker-end="url(#arrow)"/>
  <text x="768" y="236" text-anchor="start" fill="#c9d1d9" font-family="Menlo, Monaco, monospace" font-size="12">3 retries</text>

  <rect x="650" y="280" width="208" height="68" rx="10" fill="#161b22" stroke="#22c55e" stroke-width="1.5"/>
  <text x="754" y="310" text-anchor="middle" fill="#f0f6fc" font-family="Helvetica, Arial, sans-serif" font-size="15" font-weight="700">Payment Engine</text>
  <text x="754" y="330" text-anchor="middle" fill="#8b949e" font-family="Menlo, Monaco, monospace" font-size="11">idempotent ledger</text>

  <!-- Payment Engine -> Dead-Letter Queue (down-right / down) -->
  <line x1="754" y1="348" x2="754" y2="414" stroke="#f59e0b" stroke-width="2" stroke-dasharray="5 3" marker-end="url(#arrowWarn)"/>
  <text x="768" y="388" text-anchor="start" fill="#f59e0b" font-family="Menlo, Monaco, monospace" font-size="12">on timeout</text>

  <rect x="640" y="420" width="228" height="64" rx="10" fill="#2b1e0a" stroke="#f59e0b" stroke-width="1.5"/>
  <text x="754" y="448" text-anchor="middle" fill="#fcd34d" font-family="Helvetica, Arial, sans-serif" font-size="14" font-weight="700">Dead-Letter Queue</text>
  <text x="754" y="468" text-anchor="middle" fill="#fde68a" font-family="Menlo, Monaco, monospace" font-size="12">DLQ-07</text>

  <!-- Payment Engine -> Postgres Primary (left) -->
  <line x1="650" y1="314" x2="518" y2="314" stroke="#8b949e" stroke-width="2" marker-end="url(#arrow)"/>
  <text x="584" y="303" text-anchor="middle" fill="#4ade80" font-family="Menlo, Monaco, monospace" font-size="12">commit</text>

  <rect x="330" y="280" width="182" height="68" rx="10" fill="#161b22" stroke="#4ade80" stroke-width="1.5"/>
  <text x="421" y="310" text-anchor="middle" fill="#f0f6fc" font-family="Helvetica, Arial, sans-serif" font-size="15" font-weight="700">Postgres Primary</text>
  <text x="421" y="330" text-anchor="middle" fill="#8b949e" font-family="Menlo, Monaco, monospace" font-size="12">:5432</text>

  <!-- Postgres Primary -> Read Replica (left) -->
  <line x1="330" y1="314" x2="212" y2="314" stroke="#8b949e" stroke-width="2" marker-end="url(#arrow)"/>
  <text x="271" y="303" text-anchor="middle" fill="#c9d1d9" font-family="Menlo, Monaco, monospace" font-size="12">async WAL</text>

  <rect x="44" y="280" width="162" height="68" rx="10" fill="#161b22" stroke="#30363d" stroke-width="1.5"/>
  <text x="125" y="310" text-anchor="middle" fill="#f0f6fc" font-family="Helvetica, Arial, sans-serif" font-size="15" font-weight="700">Read Replica</text>
  <text x="125" y="330" text-anchor="middle" fill="#8b949e" font-family="Menlo, Monaco, monospace" font-size="12">:5433</text>
</svg>
"""


def render_svg_to_png(svg_source: str, out_png: Path) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".svg", encoding="utf-8", delete=False) as tmp:
        tmp.write(svg_source)
        tmp_path = Path(tmp.name)
    try:
        subprocess.run(
            ["rsvg-convert", "-w", "920", "-h", "520", str(tmp_path), "-o", str(out_png)],
            check=True,
        )
    finally:
        tmp_path.unlink(missing_ok=True)


def main() -> int:
    fixtures = [
        ("01_terminal_stacktrace.png", SVG_TERMINAL),
        ("02_metrics_dashboard.png", SVG_DASHBOARD),
        ("03_ui_layout_defects.png", SVG_UI_DEFECTS),
        ("04_architecture_diagram.png", SVG_ARCH),
    ]
    for name, svg in fixtures:
        out_path = OUT_DIR / name
        render_svg_to_png(svg, out_path)
        print(f"Generated {out_path} ({out_path.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
