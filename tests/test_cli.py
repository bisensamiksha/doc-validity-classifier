import pytest

from ai_doc_classifier.cli import build_parser

COMMANDS = ["manifest", "features", "evaluate", "finetune", "compare", "train", "predict"]


def test_every_command_is_listed_in_help(capsys):
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(["--help"])
    assert exc.value.code == 0
    text = capsys.readouterr().out
    for name in [*COMMANDS, "forgery"]:
        assert name in text


def test_predict_takes_several_images_and_a_threshold():
    args = build_parser().parse_args(["predict", "a.jpg", "b.jpg", "--threshold", "0.4"])
    assert args.images == ["a.jpg", "b.jpg"] and args.threshold == "0.4"


def test_forgery_steps_and_default_config():
    args = build_parser().parse_args(["forgery", "tiles", "--stage", "dit"])
    assert args.stage == "dit" and args.config == "configs/forgery.toml"
    with pytest.raises(SystemExit):
        build_parser().parse_args(["forgery", "unknown-step"])
