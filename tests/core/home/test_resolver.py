"""The home: where a deployment's relative paths, state and downloads live."""

from omnia_infer.core.home import ROOT, HomeResolver, resolve_home
from omnia_infer.core.home import resolver as config


class TestTheHome:
    def test_a_checkout_is_its_own_home(self, monkeypatch):
        """Hand-run checkouts behave as they always did."""
        monkeypatch.delenv(config.HOME_ENV, raising=False)
        assert resolve_home() == ROOT

    def test_the_flag_wins_over_the_environment(self, tmp_path, monkeypatch):
        monkeypatch.setenv(config.HOME_ENV, str(tmp_path / "env"))
        assert resolve_home(tmp_path / "flag") == (tmp_path / "flag").resolve()
        assert resolve_home() == (tmp_path / "env").resolve()

    def test_an_installed_package_never_writes_into_site_packages(self, tmp_path, monkeypatch):
        """Its own folder is inside site-packages, where state and downloads do not belong."""
        monkeypatch.delenv(config.HOME_ENV, raising=False)
        resolver = HomeResolver(checkout=tmp_path / "lib")
        assert resolver.resolve() == config.INSTALLED_HOME.expanduser()
