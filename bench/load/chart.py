"""Draw the README charts from a results file (no plotting library needed).

    python bench/load/chart.py bench/results/cloud-vm.json

Writes <results>-throughput.svg and <results>-latency.svg next to it.
Static images: every bar carries its value, so colour is never the only key.
"""

from __future__ import annotations

import json
import sys
from html import escape
from pathlib import Path

SERIES = (("rust", "Rust (axum)", "#257de0"), ("fastapi", "Python (FastAPI)", "#f47230"))
TEXT, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
FONT = "font-family='system-ui, -apple-system, Segoe UI, Roboto, sans-serif'"
BAR, PAIR_GAP, GROUP_GAP = 18, 2, 22
LEFT, RIGHT, TOP = 150, 210, 64
WIDTH = 760


def _bar(x0: float, y: float, w: float, color: str) -> str:
    """Bar anchored at x0 with a 4px rounded data end."""
    r = min(4.0, w / 2, BAR / 2)
    return (f"<path d='M{x0},{y} H{x0 + w - r} Q{x0 + w},{y} {x0 + w},{y + r} V{y + BAR - r} "
            f"Q{x0 + w},{y + BAR} {x0 + w - r},{y + BAR} H{x0} Z' fill='{color}'/>")


def _nice_max(v: float) -> tuple[float, float]:
    for step in (0.25, 0.5, 1, 2, 2.5, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 2500, 5000):
        if v / step <= 6:
            return step * (int(v / step) + 1), step
    return v, v


def _fmt(v: float, unit: str) -> str:
    return f"{v:,.0f}{unit}" if v >= 100 else f"{v:.2f}{unit}"


def chart(title: str, subtitle: str, groups: list[tuple[str, list[tuple[str, float | None, str]]]],
          unit: str, axis_label: str, footnote: str) -> str:
    values = [v for _, bars in groups for _, v, _ in bars if v is not None]
    vmax, step = _nice_max(max(values))
    plot_w = WIDTH - LEFT - RIGHT
    scale = plot_w / vmax
    group_h = len(SERIES) * BAR + (len(SERIES) - 1) * PAIR_GAP
    plot_h = len(groups) * group_h + (len(groups) - 1) * GROUP_GAP
    height = TOP + plot_h + 78
    out = [f"<svg xmlns='http://www.w3.org/2000/svg' width='{WIDTH}' height='{height}' "
           f"viewBox='0 0 {WIDTH} {height}' role='img' aria-label='{escape(title)}' {FONT}>",
           f"<rect width='100%' height='100%' fill='{SURFACE}'/>",
           f"<text x='16' y='26' font-size='16' font-weight='600' fill='{TEXT}'>{escape(title)}</text>",
           f"<text x='16' y='46' font-size='12' fill='{MUTED}'>{escape(subtitle)}</text>"]
    # legend, one row top-right
    lx = WIDTH - 16
    for _, name, color in reversed(SERIES):
        tw = len(name) * 6.6
        lx -= tw
        out.append(f"<text x='{lx}' y='26' font-size='12' fill='{TEXT}'>{escape(name)}</text>")
        lx -= 16
        out.append(f"<rect x='{lx}' y='16' width='11' height='11' rx='2' fill='{color}'/>")
        lx -= 14
    # grid and axis
    t = 0.0
    while t <= vmax + 1e-9:
        x = LEFT + t * scale
        out.append(f"<line x1='{x}' y1='{TOP - 6}' x2='{x}' y2='{TOP + plot_h + 4}' stroke='{GRID}' stroke-width='1'/>")
        out.append(f"<text x='{x}' y='{TOP + plot_h + 20}' font-size='11' fill='{MUTED}' "
                   f"text-anchor='middle'>{_fmt(t, '') if t else '0'}</text>")
        t += step
    out.append(f"<text x='{LEFT + plot_w / 2}' y='{TOP + plot_h + 40}' font-size='11' fill='{MUTED}' "
               f"text-anchor='middle'>{escape(axis_label)}</text>")
    y = TOP
    for label, bars in groups:
        out.append(f"<text x='{LEFT - 12}' y='{y + group_h / 2 + 4}' font-size='12' fill='{TEXT}' "
                   f"text-anchor='end'>{escape(label)}</text>")
        for (_, _, color), (_, v, note) in zip(SERIES, bars):
            if v is None:
                out.append(f"<text x='{LEFT + 8}' y='{y + BAR - 5}' font-size='12' fill='{TEXT}'>{escape(note)}</text>")
            else:
                w = max(v * scale, 2)
                out.append(_bar(LEFT, y, w, color))
                text = _fmt(v, unit) + (f"  {note}" if note else "")
                out.append(f"<text x='{LEFT + w + 6}' y='{y + BAR - 5}' font-size='12' fill='{TEXT}'>{escape(text)}</text>")
            y += BAR + PAIR_GAP
        y += GROUP_GAP - PAIR_GAP
    out.append(f"<line x1='{LEFT}' y1='{TOP - 6}' x2='{LEFT}' y2='{TOP + plot_h + 4}' stroke='{MUTED}' stroke-width='1'/>")
    out.append(f"<text x='16' y='{height - 12}' font-size='11' fill='{MUTED}'>{escape(footnote)}</text>")
    out.append("</svg>")
    return "\n".join(out) + "\n"


def _service(results: dict, name: str, cpus: int) -> dict:
    return next(s for s in results["services"] if s["name"] == name and s["cpus"] == cpus)


def main(path: Path) -> None:
    results = json.loads(path.read_text())
    m = results["machine"]
    hw = m.get("label") or f"{m['cpu']}, {m['logical_cpus']} logical CPUs, {m['memory_gib']} GiB"
    cpu_sets = sorted({s["cpus"] for s in results["services"]})

    groups = []
    for n in cpu_sets:
        bars = []
        for key, _, _ in SERIES:
            run = next(r for r in _service(results, key, n)["runs"] if r["target_rps"] is None)
            limited = run.get("server_cpus_busy", n) < 0.9 * n
            bars.append((key, run["requests_per_second"], "(server CPUs not saturated)" if limited else ""))
        groups.append((f"{n} CPU" + ("s" if n > 1 else ""), bars))
    (path.parent / f"{path.stem}-throughput.svg").write_text(chart(
        "Maximum throughput, same model and same work per request",
        "Requests per second, 32 connections, 20 s, server pinned to the CPUs shown. Higher is better.",
        groups, "/s", "requests per second", hw))

    one = min(cpu_sets)
    rates = [r["target_rps"] for r in _service(results, "rust", one)["runs"] if r["target_rps"]]
    groups = []
    for rate in rates:
        bars = []
        for key, _, _ in SERIES:
            run = next(r for r in _service(results, key, one)["runs"] if r["target_rps"] == rate)
            if run["requests_per_second"] < 0.97 * rate:
                bars.append((key, None, ("Rust" if key == "rust" else "Python") + f" overloaded: served {run['requests_per_second']:,.0f}/s, "
                                        f"p95 {run['p95_ms']:,.0f} ms"))
            else:
                bars.append((key, run["p95_ms"], ""))
        groups.append((f"{rate:,} req/s", bars))
    (path.parent / f"{path.stem}-latency.svg").write_text(chart(
        f"p95 latency at a fixed request rate, {one} CPU",
        "Milliseconds, measured by the client with latency correction. Lower is better.",
        groups, " ms", "p95 latency (ms)", hw))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
