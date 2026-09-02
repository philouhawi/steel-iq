from pathlib import Path

import pytest

from steelo.data.scrap_config import ScrapConfig, load_scrap_config

REPO_SCRAP_YAML = Path(__file__).parents[2] / "scrap.yaml"


def test_load_scrap_config_returns_default_when_file_missing(tmp_path):
    path = tmp_path / "does_not_exist.yaml"

    assert load_scrap_config(path) == ScrapConfig()
    assert load_scrap_config(path).hot_metal_peg_ratio == 0.90


def test_load_scrap_config_parses_valid_file(tmp_path):
    path = tmp_path / "scrap.yaml"
    path.write_text("hot_metal_peg_ratio: 0.85\n")

    assert load_scrap_config(path) == ScrapConfig(hot_metal_peg_ratio=0.85)


def test_load_scrap_config_defaults_ratio_when_key_absent(tmp_path):
    path = tmp_path / "scrap.yaml"
    path.write_text("some_unrelated_key: 1\n")

    assert load_scrap_config(path).hot_metal_peg_ratio == 0.90


def test_load_scrap_config_rejects_non_positive_ratio(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("hot_metal_peg_ratio: -0.1\n")

    with pytest.raises(ValueError, match="positive number"):
        load_scrap_config(path)


def test_load_scrap_config_rejects_non_mapping_document(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("- just\n- a\n- list\n")

    with pytest.raises(ValueError, match="YAML mapping"):
        load_scrap_config(path)


def test_repo_scrap_yaml_defines_090_ratio():
    scrap_config = load_scrap_config(REPO_SCRAP_YAML)

    assert scrap_config.hot_metal_peg_ratio == pytest.approx(0.90)
