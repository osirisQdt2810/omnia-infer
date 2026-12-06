"""A managed home's layout, and the mode its config serves."""

from __future__ import annotations

from omnia_infer.devices import Host
from omnia_infer.managed import LlamaCppBuilds, ManagedHome, ModelCatalog


def _config(home, probe):
    home.config_file.write_text(f"""
[devices]
probe = "{probe}"

[[models]]
id = "m"
kind = "text"
engine = "llamacpp"
port = 8742
[models.options]
model = "m.gguf"
""", encoding="utf-8")


class TestTheLayout:
    def test_everything_fetched_is_inside_the_home(self, tmp_path):
        home = ManagedHome(tmp_path)
        build = LlamaCppBuilds().find(Host("linux", "x86_64"), "vulkan")
        assert home.binary(build) == (tmp_path / "bin" / "llama.cpp" / "b12977-vulkan"
                                      / "llama-b12977" / "llama-server")
        model = ModelCatalog().get("qwen3-1.7b-q4_k_m")
        assert home.model_path(model) == (tmp_path / ".model-cache" / "gguf"
                                          / "Qwen3-1.7B-Q4_K_M.gguf")
        assert home.paths.state == tmp_path / "state"

    def test_a_speech_model_is_a_folder_of_its_files(self, tmp_path):
        home = ManagedHome(tmp_path)
        model = ModelCatalog().get("whisper-small.en")
        folder = tmp_path / ".model-cache" / "whisper" / "whisper-small.en"
        assert home.model_path(model) == folder
        assert [path for _, path in home.asset_paths(model)] == [
            folder / asset.path for asset in model.assets]

    def test_a_folder_missing_a_file_is_not_the_model(self, tmp_path):
        home = ManagedHome(tmp_path)
        model = ModelCatalog().get("whisper-tiny.en")
        for asset, path in home.asset_paths(model)[1:]:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "wb") as out:
                out.truncate(asset.size)
        assert not home.has_model(model)
        asset, path = home.asset_paths(model)[0]
        with open(path, "wb") as out:
            out.truncate(asset.size)
        assert home.has_model(model)


class TestTheMode:
    def test_a_home_without_a_config_is_not_managed_and_serves_nothing(self, tmp_path):
        home = ManagedHome(tmp_path)
        assert not home.managed and home.mode() == ""

    def test_the_cpu_probe_is_cpu_mode_and_any_other_gpu_mode(self, tmp_path):
        home = ManagedHome(tmp_path)
        _config(home, "cpu")
        assert home.managed and home.mode() == "cpu"
        _config(home, "vulkan")
        assert home.mode() == "gpu"

    def test_a_probe_left_to_auto_is_no_mode_it_could_guess(self, tmp_path):
        """Decided on the machine that serves it: guessed "gpu" here, it contradicted the
        gateway's own report on a machine with no GPU."""
        home = ManagedHome(tmp_path)
        _config(home, "auto")
        assert home.managed and home.mode() == ""

    def test_a_model_chosen_in_gpu_mode_makes_it_gpu_whatever_the_probe(self, tmp_path):
        home = ManagedHome(tmp_path)
        home.config_file.write_text(
            '[devices]\nprobe = "cpu"\n\n[managed.selection]\n'
            'text = {model = "m", mode = "cpu"}\nstt = [{model = "w", mode = "gpu"}]\n',
            encoding="utf-8")
        assert home.mode() == "gpu" and home.selection().mode == "gpu"

    def test_with_no_model_chosen_the_probe_says(self, tmp_path):
        home = ManagedHome(tmp_path)
        home.config_file.write_text('[devices]\nprobe = "vulkan"\n\n[managed]\nmode = "cpu"\n',
                                    encoding="utf-8")
        assert home.mode() == "gpu" and home.selection().mode == ""

    def test_an_unreadable_config_serves_nothing(self, tmp_path):
        home = ManagedHome(tmp_path)
        home.config_file.write_text("[devices\n", encoding="utf-8")
        assert home.mode() == ""
