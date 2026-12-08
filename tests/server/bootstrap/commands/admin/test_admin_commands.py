"""``omnia-infer init|models|engines``: the operator's server-side CLI (D7), over the SAME
services the admin API uses — no server needs to be running."""

from __future__ import annotations

import json

from omnia_infer import cli


def _init(tmp_path, capsys, **extra_args):
    argv = ["init", "--home", str(tmp_path)]
    for flag, value in extra_args.items():
        argv += [f"--{flag.replace('_', '-')}", value]
    assert cli.main(argv) == 0
    capsys.readouterr()


def _prepare_llamacpp_cpu(tmp_path):
    """What ``models prepare`` leaves: the ENGINE installed for the mode (any lock still
    serves)."""
    from omnia_infer.inference.install.state.engines import InstallRecord

    InstallRecord(tmp_path / "state" / "installed.json").mark_installed(
        "llamacpp", "cpu", "lock", "0.7.5")


class TestInit:
    def test_a_fresh_home_is_ready(self, tmp_path, capsys):
        assert cli.main(["init", "--home", str(tmp_path)]) == 0
        assert "home ready" in capsys.readouterr().out
        assert (tmp_path / "config.toml").exists() or (tmp_path / "state").is_dir()

    def test_an_llamacpp_binary_is_recorded_as_an_operator_binary(self, tmp_path, capsys):
        binary = tmp_path / "my-llama-server"
        binary.write_text("#!/bin/sh\n", encoding="utf-8")

        assert cli.main(["init", "--home", str(tmp_path),
                         "--llamacpp-binary", str(binary)]) == 0

        from omnia_infer.core.home import DevicesStore, HomeLayout

        store = DevicesStore(HomeLayout(tmp_path).config_file)
        assert store.operator_binaries() == {"llamacpp": str(binary)}

    def test_re_running_init_on_an_existing_home_is_harmless(self, tmp_path, capsys):
        _init(tmp_path, capsys)
        assert cli.main(["init", "--home", str(tmp_path)]) == 0
        assert "home ready" in capsys.readouterr().out


class TestModels:
    def test_list_shows_the_catalog(self, tmp_path, capsys):
        _init(tmp_path, capsys)

        assert cli.main(["models", "list", "--home", str(tmp_path), "--kind", "text"]) == 0
        out = capsys.readouterr().out
        assert "qwen3-1.7b-q4_k_m" in out and "disk:" in out

    def test_home_is_also_accepted_before_the_action(self, tmp_path, capsys):
        _init(tmp_path, capsys)

        assert cli.main(["models", "--home", str(tmp_path), "list"]) == 0
        assert capsys.readouterr().out

    def test_models_dir_is_the_same_folder_the_gateway_reads(self, tmp_path, capsys,
                                                            monkeypatch):
        """``models`` takes ``--models-dir`` as ``serve`` does: a CLI fetch lands where the
        gateway looks."""
        _init(tmp_path, capsys)
        seen = {}
        from omnia_infer.server.bootstrap import container as container_module

        real = container_module.Container

        def spy(home_root, **kwargs):
            built = real(home_root, **kwargs)
            seen["weights"] = built.home.model_cache
            return built

        monkeypatch.setattr(container_module, "Container", spy)

        assert cli.main(["models", "list", "--home", str(tmp_path),
                         "--models-dir", str(tmp_path / "weights")]) == 0
        assert seen["weights"] == (tmp_path / "weights").resolve()

    def test_prepare_an_offered_model_refuses_without_touching_the_network(self, tmp_path,
                                                                           capsys, monkeypatch):
        """A model this server's own filter excludes is refused at once (model_not_offered):
        proof nothing downloads for a model that was never offered."""
        _init(tmp_path, capsys)
        monkeypatch.setenv("OMNIA_INFER_MODELS", "text:qwen3-4b-*")

        code = cli.main(["models", "prepare", "qwen3-1.7b-q4_k_m", "--mode", "cpu",
                         "--home", str(tmp_path)])

        assert code == 1
        error = json.loads(capsys.readouterr().out.splitlines()[0])
        assert error["code"] == "model_not_offered"

    def test_remove_on_a_model_never_prepared_is_a_quiet_no_op(self, tmp_path, capsys):
        _init(tmp_path, capsys)

        code = cli.main(["models", "remove", "qwen3-1.7b-q4_k_m", "--home", str(tmp_path)])

        assert code == 0
        assert "done" in capsys.readouterr().out

    def test_list_says_which_modes_are_installed(self, tmp_path, capsys, monkeypatch):
        from omnia_infer.inference.install.state.models import ModelLibrary

        _init(tmp_path, capsys)
        _prepare_llamacpp_cpu(tmp_path)
        # Its pinned GGUF is a gigabyte: say it is on disk rather than write one.
        monkeypatch.setattr(ModelLibrary, "is_present",
                            lambda self, model_id, variant, folder:
                            model_id == "qwen3-1.7b-q4_k_m")

        assert cli.main(["models", "list", "--home", str(tmp_path), "--kind", "text",
                         "--mode", "cpu"]) == 0
        out = capsys.readouterr().out
        line = out.split("qwen3-1.7b-q4_k_m", 1)[1].splitlines()[1]
        assert "installed=yes" in line
        assert "installed=no" in out  # another model, not fetched

    def test_fetch_of_an_unprepared_model_is_refused_before_any_download(self, tmp_path,
                                                                         capsys):
        _init(tmp_path, capsys)

        code = cli.main(["models", "fetch", "qwen3-1.7b-q4_k_m", "--mode", "cpu",
                         "--home", str(tmp_path)])

        assert code == 1
        error = json.loads(capsys.readouterr().out.splitlines()[0])
        assert error["code"] == "model_not_prepared"

    def test_fetch_an_unsupported_mode_is_refused(self, tmp_path, capsys):
        """sentence-onnx (all-minilm-l6-v2) has no GPU build at all (CPU only)."""
        _init(tmp_path, capsys)

        code = cli.main(["models", "fetch", "all-minilm-l6-v2", "--mode", "gpu",
                         "--home", str(tmp_path)])

        assert code == 1
        error = json.loads(capsys.readouterr().out.splitlines()[0])
        assert error["code"] == "mode_unsupported"


class TestEngines:
    def test_lists_every_engine_and_its_modes(self, tmp_path, capsys):
        _init(tmp_path, capsys)

        assert cli.main(["engines", "--home", str(tmp_path)]) == 0
        out = capsys.readouterr().out
        assert "llamacpp" in out and ("cpu" in out and "gpu" in out)


class TestNoSelection:
    def test_the_selection_command_is_gone(self, tmp_path, capsys):
        import pytest

        _init(tmp_path, capsys)

        with pytest.raises(SystemExit) as exited:
            cli.main(["selection", "show", "--home", str(tmp_path)])
        assert exited.value.code == 2
        assert "invalid choice: 'selection'" in capsys.readouterr().out


class TestWriteLock:
    """``init`` and ``models prepare|fetch|remove`` all take the SAME ``HomeLock`` ``serve``
    does: a CLI write refuses, instead of racing a live gateway's own install state, the moment
    one already holds this home."""

    @staticmethod
    def _hold(tmp_path) -> None:
        from omnia_infer.core.home import HomeLayout, HomeLock

        HomeLock(HomeLayout(tmp_path).gateway_lock_file).acquire(port=8721)

    def test_init_refuses_while_a_gateway_holds_the_home(self, tmp_path, capsys):
        _init(tmp_path, capsys)
        self._hold(tmp_path)

        code = cli.main(["init", "--home", str(tmp_path)])

        assert code == 1
        error = json.loads(capsys.readouterr().out.splitlines()[0])
        assert error["code"] == "home_in_use"

    def test_models_prepare_refuses_while_a_gateway_holds_the_home(self, tmp_path, capsys):
        _init(tmp_path, capsys)
        self._hold(tmp_path)

        code = cli.main(["models", "prepare", "qwen3-1.7b-q4_k_m", "--mode", "cpu",
                         "--home", str(tmp_path)])

        assert code == 1
        error = json.loads(capsys.readouterr().out.splitlines()[0])
        assert error["code"] == "home_in_use"
        from omnia_infer.inference.install.state.engines import InstallRecord

        assert "llamacpp" not in InstallRecord(tmp_path / "state" / "installed.json").read()

    def test_models_fetch_refuses_while_a_gateway_holds_the_home(self, tmp_path, capsys):
        _init(tmp_path, capsys)
        _prepare_llamacpp_cpu(tmp_path)
        self._hold(tmp_path)

        code = cli.main(["models", "fetch", "qwen3-1.7b-q4_k_m", "--mode", "cpu",
                         "--home", str(tmp_path)])

        assert code == 1
        error = json.loads(capsys.readouterr().out.splitlines()[0])
        assert error["code"] == "home_in_use"

    def test_a_cli_write_releases_the_lock_once_it_is_done(self, tmp_path, capsys):
        """Two writes in a row (never a live gateway between them) must never see each other
        as "in use": the lock is only ever held for the span of the one write that took it."""
        _init(tmp_path, capsys)

        assert cli.main(["models", "remove", "qwen3-1.7b-q4_k_m", "--home", str(tmp_path)]) == 0
        assert cli.main(["models", "remove", "qwen3-1.7b-q4_k_m", "--home", str(tmp_path)]) == 0
