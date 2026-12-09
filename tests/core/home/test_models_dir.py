"""The weights folder: ``--models-dir`` > ``OMNIA_INFER_MODELS_DIR`` > ``[paths] models`` >
``<home>/models``; engine envs and state stay under the home whatever it is."""

from __future__ import annotations

import pytest

from omnia_infer.core.home import MODELS_DIR_ENV, HomeLayout, ModelsDirResolver


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.delenv(MODELS_DIR_ENV, raising=False)
    root = tmp_path / "home"
    root.mkdir()
    return root


def _configure(home, models: str) -> None:
    (home / "config.toml").write_text(f'[paths]\nmodels = "{models}"\n', encoding="utf-8")


def test_the_default_is_the_homes_own_models_folder(home):
    assert ModelsDirResolver(home).resolve() == (home / "models").resolve()


def test_config_names_it_relative_to_the_home(home):
    _configure(home, "../weights")
    assert ModelsDirResolver(home).resolve() == (home.parent / "weights").resolve()


def test_the_environment_wins_over_config(home, tmp_path, monkeypatch):
    _configure(home, "from-config")
    monkeypatch.setenv(MODELS_DIR_ENV, str(tmp_path / "from-env"))
    assert ModelsDirResolver(home).resolve() == (tmp_path / "from-env").resolve()


def test_the_flag_wins_over_the_environment(home, tmp_path, monkeypatch):
    _configure(home, "from-config")
    monkeypatch.setenv(MODELS_DIR_ENV, str(tmp_path / "from-env"))
    assert ModelsDirResolver(home).resolve(tmp_path / "from-flag") == (
        tmp_path / "from-flag").resolve()


def test_only_the_weights_move(home, tmp_path):
    layout = HomeLayout(home, tmp_path / "weights")
    assert (layout.model_dir("stt", "whisper-small")
            == tmp_path / "weights" / "stt" / "whisper-small")
    assert layout.engines_dir == home / "engines" and layout.state_dir == home / "state"
