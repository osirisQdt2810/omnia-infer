"""The home: where a deployment's relative paths, state and downloads live."""

from omnia_infer import config
from omnia_infer.config import ROOT, HomeResolver, resolve_home


class TestTheHome:
    def test_a_checkout_is_its_own_home(self, monkeypatch):
        """Hand-run checkouts behave as they always did."""
        monkeypatch.delenv(config.HOME_ENV, raising=False)
        monkeypatch.delenv(config.LEGACY_HOME_ENV, raising=False)
        assert resolve_home() == ROOT

    def test_the_flag_wins_over_the_environment(self, tmp_path, monkeypatch):
        monkeypatch.setenv(config.HOME_ENV, str(tmp_path / "env"))
        assert resolve_home(tmp_path / "flag") == (tmp_path / "flag").resolve()
        assert resolve_home() == (tmp_path / "env").resolve()

    def test_an_installed_package_never_writes_into_site_packages(self, tmp_path, monkeypatch):
        """Its own folder is inside site-packages, where state and downloads do not belong."""
        monkeypatch.delenv(config.HOME_ENV, raising=False)
        monkeypatch.delenv(config.LEGACY_HOME_ENV, raising=False)
        resolver = HomeResolver(checkout=tmp_path / "lib")
        assert resolver.resolve() == config.INSTALLED_HOME.expanduser()

    def test_the_0_3_home_variable_is_still_read(self, tmp_path, monkeypatch):
        """A unit file written for omnia-llm 0.3 names OMNIA_LLM_HOME; it keeps its home."""
        monkeypatch.delenv(config.HOME_ENV, raising=False)
        monkeypatch.setenv(config.LEGACY_HOME_ENV, str(tmp_path))
        assert config.resolve_home() == tmp_path.resolve()
        monkeypatch.setenv(config.HOME_ENV, str(tmp_path / "new"))
        assert config.resolve_home() == (tmp_path / "new").resolve()

    def test_an_installed_package_keeps_the_0_3_home_while_only_it_exists(self, tmp_path,
                                                                          monkeypatch, capsys):
        for name in (config.HOME_ENV, config.LEGACY_HOME_ENV):
            monkeypatch.delenv(name, raising=False)
        resolver = HomeResolver(checkout=tmp_path / "site-packages",
                                installed=tmp_path / ".omnia-infer",
                                legacy_installed=tmp_path / ".omnia-llm")
        assert resolver.resolve() == tmp_path / ".omnia-infer"
        (tmp_path / ".omnia-llm").mkdir()
        assert resolver.resolve() == tmp_path / ".omnia-llm"
        assert "0.3 home" in capsys.readouterr().err
        (tmp_path / ".omnia-infer").mkdir()
        assert resolver.resolve() == tmp_path / ".omnia-infer"
