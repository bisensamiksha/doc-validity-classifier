import csv
import importlib.util
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("make_charts", ROOT / "scripts" / "make_charts.py")
charts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(charts)

# Columns that would identify a document, a customer or a file. They must never appear.
FORBIDDEN_HEADERS = {
    "file", "files", "path", "folder", "customer_id", "document_id", "sha1",
    "reason", "stem", "image", "label",
}  # fmt: skip
ID_LIKE = re.compile(r"\d{6,}|.*\.(jpe?g|png|tiff?|heic|pdf)", re.IGNORECASE)  # whole cell


def test_every_chart_is_valid_svg_with_its_title():
    for fn, title in (
        (charts.chart_frozen_features, "Frozen features"),
        (charts.chart_vs_incumbent, "invalid documents found"),
        (charts.chart_forgery, "Forgery study"),
    ):
        svg = fn()
        assert svg.startswith("<svg") and svg.endswith("</svg>")
        assert title in svg


def test_result_tables_hold_only_aggregates():
    tables = sorted((ROOT / "docs" / "results").glob("*.csv"))
    assert len(tables) >= 4
    for table in tables:
        with open(table, newline="") as f:
            rows = list(csv.reader(f))
        header = {h.strip().lower().replace("_", "") for h in rows[0]}
        assert not header & {x.replace("_", "") for x in FORBIDDEN_HEADERS}, (
            f"{table.name}: identifying column"
        )
        assert len(rows) < 40, f"{table.name}: too many rows for an aggregate table"
        for row in rows[1:]:
            for cell in row:
                assert not ID_LIKE.fullmatch(cell), f"{table.name}: id-like cell {cell!r}"
