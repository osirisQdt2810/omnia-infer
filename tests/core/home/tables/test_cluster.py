from __future__ import annotations

import pytest

from omnia_infer.core.errors import ConfigError


class TestNodesStore:
    """``[nodes]``: absent or empty is no nodes; a listener off loopback needs its certificate;
    IPv6 is read; a bad lease or listen is a config error."""

    @staticmethod
    def _settings(tmp_path, text):
        from omnia_infer.core.home import NodesStore

        (tmp_path / "config.toml").write_text(text)
        return NodesStore(tmp_path / "config.toml").settings()

    def test_absent_or_empty_is_no_nodes(self, tmp_path):
        assert self._settings(tmp_path, "") is None
        assert self._settings(tmp_path, '[nodes]\nlisten = ""\n') is None

    def test_the_defaults_and_a_loopback_listener_without_tls(self, tmp_path):
        from omnia_infer.core.home import NodeSettings

        settings = self._settings(tmp_path, '[nodes]\nlisten = "127.0.0.1:8723"\n')
        assert settings == NodeSettings("127.0.0.1", 8723)
        assert settings.loopback and settings.lease_seconds == 5.0 and settings.slices == ()

    def test_everything_set(self, tmp_path):
        settings = self._settings(tmp_path, '[nodes]\nlisten = "[::]:8723"\ntls_cert = "c.pem"\n'
                                            'tls_key = "k.pem"\nca = "ca.pem"\n'
                                            'slices = ["nvidia"]\nlease_seconds = 3\n')
        assert (settings.host, settings.port, settings.tls_cert, settings.ca) == (
            "::", 8723, "c.pem", "ca.pem")
        assert settings.slices == ("nvidia",) and settings.lease_seconds == 3.0
        assert not settings.loopback

    @pytest.mark.parametrize("text, why", [
        ('[nodes]\nlisten = "0.0.0.0:8723"\n', "tls_cert and tls_key are required"),
        ('[nodes]\nlisten = "0.0.0.0:8723"\ntls_cert = "c.pem"\n', "tls_key are required"),
        ('[nodes]\nlisten = "127.0.0.1:8723"\nlease_seconds = 1\n', "lease_seconds"),
        ('[nodes]\nlisten = "127.0.0.1:8723"\nlease_seconds = true\n', "lease_seconds"),
        ('[nodes]\nlisten = "127.0.0.1:8723"\nlease_seconds = inf\n', "lease_seconds"),
        ('[nodes]\nlisten = "127.0.0.1:8723"\nlease_seconds = nan\n', "lease_seconds"),
        ('[nodes]\nlisten = "8723"\n', "host:port"),
        ('[nodes]\nlisten = "h:99999"\n', "host:port"),
        ('[nodes]\nlisten = 8723\n', "a string"),
        ('[nodes]\nlisten = "127.0.0.1:8723"\nslices = "nvidia"\n', "slice names"),
        ('[nodes]\nlisten = "127.0.0.1:8723"\nca = 1\n', "a path"),
    ])
    def test_what_cannot_be_run_is_a_config_error(self, tmp_path, text, why):
        with pytest.raises(ConfigError, match=why):
            self._settings(tmp_path, text)


class TestGatewayStore:
    """``[gateway] workers``: 1 unless set, a whole number from 1 to 32."""

    def _settings(self, tmp_path, text: str):
        from omnia_infer.core.home import GatewayStore

        (tmp_path / "config.toml").write_text(text, encoding="utf-8")
        return GatewayStore(tmp_path / "config.toml").settings()

    def test_absent_is_one_worker(self, tmp_path):
        assert self._settings(tmp_path, "").workers == 1

    def test_a_whole_number_up_to_32_is_taken(self, tmp_path):
        assert self._settings(tmp_path, "[gateway]\nworkers = 32\n").workers == 32

    @pytest.mark.parametrize("raw", ["0", "33", "1.5", "true", '"4"'])
    def test_anything_else_is_refused(self, tmp_path, raw):
        from omnia_infer.core.errors import ConfigError

        with pytest.raises(ConfigError, match=r"\[gateway\] workers must be a whole number"):
            self._settings(tmp_path, f"[gateway]\nworkers = {raw}\n")

    def test_the_worker_is_python_unless_go_is_named(self, tmp_path):
        assert self._settings(tmp_path, "").worker == "python"
        assert self._settings(tmp_path, '[gateway]\nworker = "go"\n').worker == "go"
        assert self._settings(tmp_path, '[gateway]\nworker = "python"\n').worker == "python"

    @pytest.mark.parametrize("raw", ['"rust"', '"Go"', "1", "true", '["go"]'])
    def test_any_other_worker_is_refused(self, tmp_path, raw):
        from omnia_infer.core.errors import ConfigError

        with pytest.raises(ConfigError, match=r'\[gateway\] worker must be "python" or "go"'):
            self._settings(tmp_path, f"[gateway]\nworker = {raw}\n")
