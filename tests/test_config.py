from ai_doc_classifier.config import load_config


def test_local_file_overrides_single_values(tmp_path):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "x.toml").write_text('seed = 1\n[data]\na = "pub"\nb = "keep"\n')
    (tmp_path / "configs" / "x.local.toml").write_text('[data]\na = "private"\n')
    cfg = load_config(tmp_path / "configs" / "x.toml")
    assert cfg["seed"] == 1
    assert cfg["data"] == {"a": "private", "b": "keep"}
    assert cfg.root == tmp_path.resolve()
    assert cfg.file("data", "a") == tmp_path.resolve() / "private"


def test_config_without_local_file(tmp_path):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "x.toml").write_text("seed = 7\n")
    assert load_config(tmp_path / "configs" / "x.toml").get("seed") == 7
