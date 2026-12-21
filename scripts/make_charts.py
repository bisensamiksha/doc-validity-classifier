"""Draw the README charts as SVG from the aggregate result tables in docs/results/.

Usage: python3 scripts/make_charts.py
Standard library only. The tables hold counts and rates, never per-document rows.
"""

from __future__ import annotations

import csv
import re
import sys
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS, IMAGES = ROOT / "docs" / "results", ROOT / "docs" / "images"

BLUE, ORANGE, GREY, INK = "#2f6db5", "#d9822b", "#9aa5b1", "#1f2933"
FONT = "font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif"


def read(name: str) -> list[dict]:
    with open(RESULTS / name, newline="") as f:
        return list(csv.DictReader(f))


def _svg(width: int, height: int, body: list[str], title: str, subtitle: str) -> str:
    head = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="{escape(title)}">'
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>'
        f'<text x="20" y="28" style="{FONT};font-size:17px;font-weight:600" fill="{INK}">'
        f"{escape(title)}</text>"
        f'<text x="20" y="48" style="{FONT};font-size:12px" fill="#52606d">'
        f"{escape(subtitle)}</text>"
    )
    return head + "".join(body) + "</svg>"


def bar_chart(
    title: str,
    subtitle: str,
    groups: list[tuple[str, list[tuple[str, float, str]]]],
    vmax: float,
    fmt: str = "{:.2f}",
    ref: tuple[float, str] | None = None,
) -> str:
    """Horizontal bars. Each group has a label and bars of (series name, value, colour)."""
    left, right, top, bar_h, gap, group_gap = 270, 70, 66, 16, 4, 14
    width = 780
    plot = width - left - right
    y = top
    body: list[str] = []
    legend: dict[str, str] = {}
    for label, bars in groups:
        h = len(bars) * bar_h + (len(bars) - 1) * gap
        body.append(
            f'<text x="{left - 10}" y="{y + h / 2 + 4}" text-anchor="end" '
            f'style="{FONT};font-size:12px" fill="{INK}">{escape(label)}</text>'
        )
        for name, value, colour in bars:
            w = max(plot * value / vmax, 1)
            legend.setdefault(name, colour)
            body.append(
                f'<rect x="{left}" y="{y}" width="{w:.1f}" height="{bar_h}" fill="{colour}"/>'
            )
            body.append(
                f'<text x="{left + w + 6:.1f}" y="{y + bar_h - 4}" style="{FONT};font-size:11px" '
                f'fill="{INK}">{fmt.format(value)}</text>'
            )
            y += bar_h + gap
        y += group_gap - gap
    if ref:
        x = left + plot * ref[0] / vmax
        body.append(
            f'<line x1="{x:.1f}" y1="{top - 6}" x2="{x:.1f}" y2="{y - group_gap + 4}" '
            f'stroke="{INK}" stroke-dasharray="4 3"/>'
            f'<text x="{x + 4:.1f}" y="{top - 10}" style="{FONT};font-size:11px" fill="{INK}">'
            f"{escape(ref[1])}</text>"
        )
    body.append(
        f'<line x1="{left}" y1="{top - 6}" x2="{left}" y2="{y - group_gap + 4}" stroke="{GREY}"/>'
    )
    lx = left
    ly = y + 14
    if len(legend) > 1:
        for name, colour in legend.items():
            body.append(f'<rect x="{lx}" y="{ly - 10}" width="12" height="12" fill="{colour}"/>')
            body.append(
                f'<text x="{lx + 18}" y="{ly}" style="{FONT};font-size:12px" fill="{INK}">'
                f"{escape(name)}</text>"
            )
            lx += 28 + 7 * len(name)
        y = ly + 14
    return _svg(width, int(y + 10), body, title, subtitle)


def interval_chart(title: str, subtitle: str, rows: list[tuple[str, float, float, float]]) -> str:
    """Dot with a 95% range for each row, on an axis from 0.4 to 0.8. A line marks chance."""
    left, right, top, step = 270, 40, 70, 26
    width, lo_ax, hi_ax = 780, 0.4, 0.8
    plot = width - left - right

    def x(v: float) -> float:
        return left + plot * (v - lo_ax) / (hi_ax - lo_ax)

    body: list[str] = []
    bottom = top + step * len(rows)
    for tick in (0.4, 0.5, 0.6, 0.7, 0.8):
        body.append(
            f'<line x1="{x(tick):.1f}" y1="{top - 8}" x2="{x(tick):.1f}" y2="{bottom - 6}" '
            f'stroke="#e4e7eb"/><text x="{x(tick):.1f}" y="{bottom + 10}" text-anchor="middle" '
            f'style="{FONT};font-size:11px" fill="#52606d">{tick:.1f}</text>'
        )
    body.append(
        f'<line x1="{x(0.5):.1f}" y1="{top - 8}" x2="{x(0.5):.1f}" y2="{bottom - 6}" '
        f'stroke="{INK}" stroke-dasharray="4 3"/>'
        f'<text x="{x(0.5) + 4:.1f}" y="{top - 12}" style="{FONT};font-size:11px" fill="{INK}">'
        "chance (0.5)</text>"
    )
    for i, (label, v, lo, hi) in enumerate(rows):
        cy = top + i * step + 6
        body.append(
            f'<text x="{left - 10}" y="{cy + 4}" text-anchor="end" style="{FONT};font-size:12px" '
            f'fill="{INK}">{escape(label)}</text>'
            f'<line x1="{x(lo):.1f}" y1="{cy}" x2="{x(hi):.1f}" y2="{cy}" stroke="{BLUE}" '
            f'stroke-width="2"/><circle cx="{x(v):.1f}" cy="{cy}" r="4.5" fill="{BLUE}"/>'
            f'<text x="{x(hi) + 8:.1f}" y="{cy + 4}" style="{FONT};font-size:11px" fill="{INK}">'
            f"{v:.2f}</text>"
        )
    return _svg(width, bottom + 30, body, title, subtitle)


def count(text: str) -> tuple[int, int]:
    a, b = text.split("/")
    return int(a), int(b)


def chart_frozen_features() -> str:
    rows = [r for r in read("results.csv") if r["train"] == "all"]
    wanted = {
        "meta/hgb": "File metadata (boosted trees)",
        "forensic/hgb": "Forensic statistics (boosted trees)",
        "dit/logreg C=0.1": "Frozen DiT (logistic regression)",
        "forensic+dit/logreg C=0.1": "Forensic + frozen DiT (logistic regression)",
    }
    groups = []
    for key, label in wanted.items():
        r = next(r for r in rows if r["model"] == key)
        groups.append(
            (
                label,
                [
                    ("Cross-validation on training documents", float(r["cv_auc"]), BLUE),
                    ("Held-out test documents", float(r["test_auc"]), ORANGE),
                ],
            )
        )
    return bar_chart(
        "Frozen features: ROC-AUC",
        "Higher is better. 0.5 is chance. Folds are grouped by customer.",
        groups,
        vmax=1.0,
        ref=(0.5, "chance"),
    )


def chart_vs_incumbent() -> str:
    rows = read("compare_incumbent.csv")
    keep = [
        ("Incumbent check", "Incumbent check"),
        ("ft DiT (best balanced acc.)", "Fine-tuned DiT, balanced threshold"),
        ("ft DiT (same false alarms as incumbent)", "Fine-tuned DiT, 21% target (came out 30%)"),
        ("frozen DiT + logreg (best bal.)", "Frozen DiT + logistic regression"),
    ]
    by_name = {r["system"]: r for r in rows}
    groups = []
    for key, label in keep:
        r = by_name[key]
        found, n_inv = count(r["found"])
        flagged, n_val = count(r["false_alarms"])
        groups.append(
            (
                label,
                [
                    (f"Invalid documents found (of {n_inv})", found / n_inv, BLUE),
                    (f"Valid documents wrongly flagged (of {n_val})", flagged / n_val, ORANGE),
                ],
            )
        )
    return bar_chart(
        "Test set: invalid documents found and false alarms",
        "Higher is better for the first bar, lower for the second. Same documents for all systems.",
        groups,
        vmax=1.0,
        fmt="{:.0%}",
    )


def chart_forgery() -> str:
    rows = []
    for r in read("forgery_results.csv"):
        m = re.match(r"([\d.]+) \(([\d.]+)-([\d.]+)\)", r["ROC-AUC"])
        rows.append((r["run"], float(m[1]), float(m[2]), float(m[3])))
    return interval_chart(
        "Forgery study: ROC-AUC with 95% range",
        "Only 76 forged documents. Every run stays close to chance, so this is a negative finding.",
        rows,
    )


def main() -> int:
    IMAGES.mkdir(parents=True, exist_ok=True)
    charts = {
        "frozen_features.svg": chart_frozen_features,
        "vs_incumbent.svg": chart_vs_incumbent,
        "forgery_study.svg": chart_forgery,
    }
    for name, fn in charts.items():
        (IMAGES / name).write_text(fn())
        print("wrote", (IMAGES / name).relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
