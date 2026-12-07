"""``omnia-infer serve``: the port-in-use / home-in-use exit codes are reported as a ``Failure``;
the real uvicorn loop (:class:`~omnia_infer.server.bootstrap.runner.ServerRunner`) is exercised directly in
``tests/bootstrap/test_server_runner.py``, not run here."""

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
