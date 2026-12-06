"""``token`` and ``devices``, the commands that still stand through the 0.6 cutover.

``serve`` is rebuilt on the new ``api``/``services``/``install``/``home`` layers; see
``tests/cli/test_serve_command.py``. ``models``, ``capabilities``, ``init`` and ``engines``
are not part of this PR (their 0.5 tests moved with them: ``tests/cli/test_command_line_
managed.py`` was removed in the same commit that removed ``server/``/``managed/``).
"""

from __future__ import annotations

import subprocess
import sys

from omnia_infer import cli, config


def test_an_admin_token_is_issued_and_listed_with_its_scope(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("OMNIA_INFER_CONFIG", raising=False)
    assert cli.main(["token", "issue", "owner", "--admin", "--home", str(tmp_path)]) == 0
    assert "admin token" in capsys.readouterr().err
    assert cli.main(["token", "issue", "friend", "--home", str(tmp_path)]) == 0
    capsys.readouterr()
    assert cli.main(["token", "list", "--home", str(tmp_path)]) == 0
    listed = capsys.readouterr().out
    assert "[admin]" in listed and "[use only]" in listed


def test_tokens_need_no_config_while_state_is_where_it_always_is(tmp_path, monkeypatch, capsys):
    """Every shipped config leaves state/ at its default, so asking for one is only friction."""
    monkeypatch.delenv("OMNIA_INFER_CONFIG", raising=False)

    assert cli.main(["token", "issue", "laptop", "--home", str(tmp_path)]) == 0
    token = capsys.readouterr().out.strip()
    assert cli.main(["token", "list", "--home", str(tmp_path)]) == 0
    assert "laptop" in capsys.readouterr().out
    assert token and (tmp_path / "state" / "tokens.json").is_file()


def test_devices_names_no_home():
    from omnia_infer.cli.commands import DevicesCommand

    assert DevicesCommand.homed is False


class TestTheHome:
    def test_the_home_can_come_from_the_environment(self, tmp_path, monkeypatch, capsys):
        """How a service names it: no flag to forget in every command it runs."""
        monkeypatch.delenv("OMNIA_INFER_CONFIG", raising=False)
        monkeypatch.setenv(config.HOME_ENV, str(tmp_path))
        assert cli.main(["token", "issue", "laptop"]) == 0
        assert (tmp_path / "state" / "tokens.json").is_file()


def test_python_m_omnia_llm_still_runs_the_cli():
    """0.3's module name, kept for one release so a deployed unit file keeps working."""
    done = subprocess.run([sys.executable, "-m", "omnia_llm", "--help"], capture_output=True,
                          text=True, timeout=60)
    assert done.returncode == 0 and "omnia-infer" in done.stdout
