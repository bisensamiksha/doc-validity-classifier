"""Fail if any spec in docs/specs/ lacks a "## Deviations" heading.

Used as a Claude Code Stop hook: exit code 2 blocks finishing and the message on
stderr is shown to Claude. "template.md" is skipped. The section may say "None".
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

HEADING = re.compile(r"^## Deviations\s*$", re.MULTILINE)
SKIP = {"template.md"}


def missing_deviations(specs_dir: Path) -> list[Path]:
    if not specs_dir.is_dir():
        return []
    return sorted(
        p
        for p in specs_dir.glob("*.md")
        if p.name not in SKIP and not HEADING.search(p.read_text(encoding="utf-8"))
    )


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    root = Path(argv[0]) if argv else Path(__file__).resolve().parent.parent
    missing = missing_deviations(root / "docs" / "specs")
    if missing:
        names = ", ".join(str(p.relative_to(root)) for p in missing)
        print(
            f'Spec(s) missing a "## Deviations" heading: {names}. '
            'Add the section (write "None" if there are no deviations) before finishing.',
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
