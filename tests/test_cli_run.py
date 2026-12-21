"""Run commands through `cli.main`, the same entry point as the installed command."""

from __future__ import annotations

import pandas as pd
import pytest
from conftest import fake_embeddings

from ai_doc_classifier import cli
from ai_doc_classifier.common import extract
from ai_doc_classifier.forgery import tiles
from ai_doc_classifier.pipeline import finetune, predict


@pytest.fixture(scope="module")
def cfg_path(valid_project):
    mp = pytest.MonkeyPatch()
    mp.setattr(extract, "dit_embeddings", fake_embeddings)
    mp.setattr(predict, "dit_embeddings", fake_embeddings)
    path = str(valid_project.path)
    for step in ("manifest", "features", "evaluate", "train"):
        assert cli.main(["-q", step, "--config", path]) == 0
    yield path
    mp.undo()


def test_help_exits_cleanly(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["--help"])
    assert exc.value.code == 0 and "predict" in capsys.readouterr().out


def test_commands_write_their_files(cfg_path, valid_project):
    out = valid_project.file("output", "dir")
    for name in ("manifest.csv", "tabular.csv", "dit.npy", "results.csv", "test_bundle.pkl"):
        assert (out / name).exists()
    assert valid_project.file("model", "file").exists()


def test_predict_prints_one_line_per_image(cfg_path, valid_project, capsys):
    m = pd.read_csv(valid_project.file("output", "dir") / "manifest.csv")
    images = [str(valid_project.root / p) for p in m[m.split == "test"].path[:2]]
    assert cli.main(["-q", "predict", "--config", cfg_path, *images]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 2 and all(" score=" in x and "threshold=" in x for x in lines)


def test_unknown_command_is_rejected():
    with pytest.raises(SystemExit):
        cli.main(["nonsense"])


def test_finetune_and_compare_run_through_the_cli(cfg_path, valid_project, monkeypatch):
    from test_smoke_pipeline import _fake_processor, _tiny_beit

    monkeypatch.setattr(finetune, "build_classifier", _tiny_beit)
    monkeypatch.setattr(finetune, "load_processor", lambda: _fake_processor)
    monkeypatch.setattr(finetune, "pick_device", lambda: "cpu")
    assert cli.main(["-q", "finetune", "--config", cfg_path, "--epochs", "1"]) == 0
    assert cli.main(["-q", "compare", "--config", cfg_path]) == 0
    out = valid_project.file("output", "dir")
    assert (out / "ft_scores.npz").exists() and (out / "compare_incumbent.csv").exists()


def test_forgery_steps_run_through_the_cli(forgery_project, monkeypatch):
    monkeypatch.setattr(extract, "dit_embeddings", fake_embeddings)
    monkeypatch.setattr(tiles, "tile_dit_embeddings", lambda paths: fake_embeddings(paths)[:, :12])
    path = str(forgery_project.path)
    for step in (["manifest"], ["features"], ["tiles", "--stage", "forensic"],
                 ["tiles", "--stage", "dit"], ["evaluate"]):  # fmt: skip
        assert cli.main(["-q", "forgery", *step, "--config", path]) == 0
    out = forgery_project.file("output", "manifest").parent
    assert (out / "results_step1.csv").exists() and (out / "tile_dit.npy").exists()
