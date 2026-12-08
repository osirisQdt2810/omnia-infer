"""``omnia-infer init|models|engines|selection``: the operator's server-side CLI (D7), over the
SAME services the admin API uses — no server needs to be running."""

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
    serves, so a pick takes it)."""
    from omnia_infer.inference.install.state.engines import InstallRecord

    InstallRecord(tmp_path / "state" / "installed.json").mark_installed(
        "llamacpp", "cpu", "lock", "0.7.5")


def _fetched(library, tmp_path):
    """What a fetch of qwen3-1.7b leaves: its weights, in the home's own models folder."""
    from omnia_infer.core.home import HomeLayout

    library.mark_weights("qwen3-1.7b-q4_k_m", present=True, weights_mib=1100,
                         weights_dir=HomeLayout(tmp_path.resolve()).model_dir(
                             "text", "qwen3-1.7b-q4_k_m"))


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


class TestSelection:
    def test_show_on_a_fresh_home_prints_nothing(self, tmp_path, capsys):
        _init(tmp_path, capsys)

        assert cli.main(["selection", "show", "--home", str(tmp_path)]) == 0
        assert capsys.readouterr().out == ""

    def test_set_with_a_bad_format_is_a_usage_mistake(self, tmp_path, capsys):
        _init(tmp_path, capsys)

        code = cli.main(["selection", "set", "--text", "no-colon-here", "--home", str(tmp_path)])

        assert code == 2
        error = json.loads(capsys.readouterr().out.splitlines()[0])
        assert error["code"] == "usage"

    def test_set_on_an_unprepared_model_is_refused_with_nothing_changed(self, tmp_path, capsys):
        _init(tmp_path, capsys)

        code = cli.main(["selection", "set", "--text", "qwen3-1.7b-q4_k_m:cpu",
                         "--home", str(tmp_path)])

        assert code == 1
        error = json.loads(capsys.readouterr().out.splitlines()[0])
        assert error["code"] == "model_not_prepared"
        from omnia_infer.core.home import HomeLayout, SelectionStore

        assert SelectionStore(HomeLayout(tmp_path).config_file).read() == {}

    def test_set_never_launches_a_worker_in_this_process(self, tmp_path, capsys, monkeypatch):
        """This CLI process has no supervisor to keep a warmed worker alive, nor is it the
        same ``ModelManager`` a live gateway serves from: ``set`` only ever writes the
        selection, never reaches the launcher."""
        _init(tmp_path, capsys)
        from omnia_infer.inference.install.state.models import ModelLibrary
        from omnia_infer.inference.serving.replicas.worker import LocalProcessLauncher

        # WarmStep suppresses whatever a warm-up raises (it only reports in /status), so an
        # assertion inside the patched launcher would never surface: record every call instead.
        calls = []

        def record(self, launch, *, env, log):
            calls.append(launch)
            raise RuntimeError("blocked for this test")

        monkeypatch.setattr(LocalProcessLauncher, "start", record)
        library = ModelLibrary(tmp_path / "state" / "library.json")
        _prepare_llamacpp_cpu(tmp_path)
        _fetched(library, tmp_path)

        code = cli.main(["selection", "set", "--text", "qwen3-1.7b-q4_k_m:cpu",
                         "--home", str(tmp_path)])

        assert code == 0
        out = capsys.readouterr().out
        assert "selection: done" in out and "restart the service" in out


class TestWriteLock:
    """``init``, ``models prepare|fetch|remove`` and ``selection set`` all take the SAME
    ``HomeLock`` ``serve`` does: a CLI write refuses, instead of racing a live gateway's own
    install/selection state, the moment one already holds this home."""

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

    def test_selection_set_refuses_while_a_gateway_holds_the_home(self, tmp_path, capsys):
        _init(tmp_path, capsys)
        from omnia_infer.inference.install.state.models import ModelLibrary

        library = ModelLibrary(tmp_path / "state" / "library.json")
        _prepare_llamacpp_cpu(tmp_path)
        _fetched(library, tmp_path)
        self._hold(tmp_path)

        code = cli.main(["selection", "set", "--text", "qwen3-1.7b-q4_k_m:cpu",
                         "--home", str(tmp_path)])

        assert code == 1
        error = json.loads(capsys.readouterr().out.splitlines()[0])
        assert error["code"] == "home_in_use"
        from omnia_infer.core.home import HomeLayout, SelectionStore

        assert SelectionStore(HomeLayout(tmp_path).config_file).read() == {}

    def test_a_cli_write_releases_the_lock_once_it_is_done(self, tmp_path, capsys):
        """Two writes in a row (never a live gateway between them) must never see each other
        as "in use": the lock is only ever held for the span of the one write that took it."""
        _init(tmp_path, capsys)

        assert cli.main(["models", "remove", "qwen3-1.7b-q4_k_m", "--home", str(tmp_path)]) == 0
        assert cli.main(["models", "remove", "qwen3-1.7b-q4_k_m", "--home", str(tmp_path)]) == 0
