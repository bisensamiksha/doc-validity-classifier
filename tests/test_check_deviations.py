import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "check_deviations.py"


def run(root: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPT), str(root)], capture_output=True, text=True)


def make_spec(root: Path, name: str, body: str) -> None:
    specs = root / "docs" / "specs"
    specs.mkdir(parents=True, exist_ok=True)
    (specs / name).write_text(body, encoding="utf-8")


def test_passes_when_all_specs_have_heading(tmp_path):
    make_spec(tmp_path, "001-a.md", "# A\n\n## Deviations\n\nNone\n")
    make_spec(tmp_path, "002-b.md", "# B\n\n## Deviations\n\n- 2026-12-11: changed X\n")
    assert run(tmp_path).returncode == 0


def test_blocks_when_a_spec_lacks_heading(tmp_path):
    make_spec(tmp_path, "001-a.md", "# A\n\n## Deviations\n\nNone\n")
    make_spec(tmp_path, "002-b.md", "# B\n\nNo section here.\n")
    result = run(tmp_path)
    assert result.returncode == 2
    assert "002-b.md" in result.stderr
    assert "001-a.md" not in result.stderr


def test_heading_must_be_exact_level_two(tmp_path):
    make_spec(tmp_path, "001-a.md", "# A\n\n### Deviations\n\nNone\n")
    assert run(tmp_path).returncode == 2


def test_template_is_ignored(tmp_path):
    make_spec(tmp_path, "template.md", "# Template without the heading\n")
    assert run(tmp_path).returncode == 0


def test_no_specs_dir_passes(tmp_path):
    assert run(tmp_path).returncode == 0


def test_repo_specs_pass():
    assert run(SCRIPT.parent.parent).returncode == 0
