"""``omnia-infer serve``: the port-in-use / home-in-use exit codes are reported as a ``Failure``;
the real uvicorn loop (:class:`~omnia_infer.server.bootstrap.runner.ServerRunner`) is exercised
directly in ``tests/bootstrap/test_server_runner.py``, not run here."""

from __future__ import annotations

from unittest.mock import patch

from omnia_infer import cli
from omnia_infer.server.bootstrap.runner import HOME_IN_USE, PORT_IN_USE


def test_a_port_already_in_use_is_refused_without_starting_anything(tmp_path, capsys):
    with patch("omnia_infer.server.bootstrap.runner.ServerRunner.run", return_value=PORT_IN_USE):
        code = cli.main(["serve", "--home", str(tmp_path), "--port", "1"])
    assert code == PORT_IN_USE
    assert "port_in_use" in capsys.readouterr().out


def test_a_home_already_served_is_refused(tmp_path, capsys):
    with patch("omnia_infer.server.bootstrap.runner.ServerRunner.run", return_value=HOME_IN_USE):
        code = cli.main(["serve", "--home", str(tmp_path)])
    assert code == HOME_IN_USE
    assert "home_in_use" in capsys.readouterr().out


def test_a_clean_stop_exits_zero(tmp_path):
    with patch("omnia_infer.server.bootstrap.runner.ServerRunner.run", return_value=0):
        assert cli.main(["serve", "--home", str(tmp_path)]) == 0


def test_models_dir_moves_the_weights_and_nothing_else(tmp_path):
    seen = {}

    def run(runner):
        seen["home"] = runner.container.home
        return 0

    with patch("omnia_infer.server.bootstrap.runner.ServerRunner.run", run):
        assert cli.main(["serve", "--home", str(tmp_path / "home"),
                         "--models-dir", str(tmp_path / "weights")]) == 0
    home = seen["home"]
    assert home.model_cache == (tmp_path / "weights").resolve()
    assert home.engines_dir == (tmp_path / "home").resolve() / "engines"


def test_workers_come_from_the_flag_else_the_config_else_one(tmp_path, caplog):
    import os

    from omnia_infer.core.errors import ConfigError
    from omnia_infer.server.bootstrap.commands.node.serve import ServeCommand

    seen = []

    def run(runner):
        seen.append(runner.container.gateway_workers)
        return 0

    home = tmp_path / "home"
    with patch("omnia_infer.server.bootstrap.runner.ServerRunner.run", run):
        assert cli.main(["serve", "--home", str(home)]) == 0
        (home / "config.toml").write_text("[gateway]\nworkers = 2\n", encoding="utf-8")
        assert cli.main(["serve", "--home", str(home)]) == 0
        assert cli.main(["serve", "--home", str(home), "--workers", "3"]) == 0
    assert seen == [1, 2, 3]
    for bad in (0, 33):
        try:
            ServeCommand.workers(bad, home / "config.toml")
        except ConfigError as exc:
            assert "--workers must be a whole number from 1 to 32" in str(exc)
        else:
            raise AssertionError(f"{bad} was taken")
    cpus = os.cpu_count() or 1
    caplog.clear()
    assert ServeCommand.workers(min(32, cpus + 1), home / "config.toml") == min(32, cpus + 1)
    assert any("leave one for the supervisor" in r.getMessage() for r in caplog.records) \
        or cpus + 1 > 32


def test_a_native_worker_with_one_gateway_process_is_warned_of_once(tmp_path, caplog,
                                                                    monkeypatch):
    import logging

    from omnia_infer.server.bootstrap.commands.node.serve import ServeCommand

    monkeypatch.delenv("OMNIA_INFER_GATEWAY_WORKER", raising=False)
    config = tmp_path / "config.toml"
    config.write_text('[gateway]\nworker = "go"\n', encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        assert ServeCommand.workers(None, config) == 1
    said = [r.getMessage() for r in caplog.records if 'gateway worker "go"' in r.getMessage()]
    assert len(said) == 1 and "set [gateway] workers above 1" in said[0]
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert ServeCommand.workers(2, config) == 2
    assert not any('gateway worker "go"' in r.getMessage() for r in caplog.records)
    caplog.clear()
    config.write_text("", encoding="utf-8")
    monkeypatch.setenv("OMNIA_INFER_GATEWAY_WORKER", "go")   # the knob alone, too
    with caplog.at_level(logging.WARNING):
        assert ServeCommand.workers(None, config) == 1
    assert any('gateway worker "go"' in r.getMessage() for r in caplog.records)
