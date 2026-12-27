"""The NVIDIA probe: nvidia-smi's output, and pinning a card."""

from __future__ import annotations

import types

import pytest

from omnia_infer.core.contracts.admission.refusals import DevicesInUse
from omnia_infer.core.devices import DeviceError, ProcessOwners, Reason, Support
from omnia_infer.core.devices.machine.adapters import DisplayAdapters
from omnia_infer.core.devices.machine.host import Host
from omnia_infer.core.devices.probes.nvidia.probe import NvidiaProbe


class TestNvidia:
    ROWS = ("0, NVIDIA RTX A5000, 24564, 52, 0, GPU-aaa\n"
            "7, NVIDIA RTX A5000, 24564, 13825, 0, GPU-hhh\n")
    APPS = "4016306, GPU-hhh, 13800\n"

    def test_it_reads_the_real_format(self):
        cards = NvidiaProbe.parse(self.ROWS, self.APPS)
        assert [(c.index, c.memory_used_mib, c.has_compute_apps) for c in cards] == [
            (0, 52, False), (7, 13825, True)]

    def test_a_card_is_pinned_by_the_index_nvidia_smi_reported(self):
        """CUDA numbers cards fastest first unless told otherwise, nvidia-smi by PCI bus: without
        the order, "7" can be another card than the one found free."""
        assert dict(NvidiaProbe.parse(self.ROWS, "")[1].env) == {
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "7"}

    def test_an_unreadable_tool_is_an_error_not_a_guess(self, monkeypatch):
        import omnia_infer.core.devices.probes.nvidia.probe as mod

        def boom(_args):
            raise FileNotFoundError("nvidia-smi")

        monkeypatch.setattr(mod, "_run", boom)
        with pytest.raises(DeviceError):
            NvidiaProbe().list_devices()


WINDOWS = Host("windows", "x86_64", cuda_needed=(12, 4))
BANNER = """+-----------------------------------------------------------------------------+
| NVIDIA-SMI 551.86       Driver Version: 551.86       CUDA Version: {cuda}     |
+-----------------------------------------------------------------------------+
"""


class TestWhatAManagedInstallCanRunOnIt:
    """What the probe answers for a managed llama.cpp build: no GPU, no driver, or a driver too
    old for the pinned CUDA build, read from nvidia-smi or, without it, from nvcuda.dll."""

    @pytest.fixture
    def windows(self, monkeypatch):
        """A Windows machine with ``smi`` (nvidia-smi's banner CUDA, or None for no nvidia-smi),
        ``nvcuda`` (the DLL's version, or None) and ``adapters`` (display adapter names)."""
        import omnia_infer.core.devices.probes.nvidia.probe as mod

        def setup(smi=None, nvcuda=None, adapters=()):
            monkeypatch.setattr(mod.shutil, "which", lambda name: "nvidia-smi" if smi else None)
            monkeypatch.setattr(mod, "_run", lambda args: BANNER.format(cuda=smi))
            monkeypatch.setattr(mod, "os", types.SimpleNamespace(name="nt"))
            monkeypatch.setattr(mod, "_nvcuda_version", lambda: nvcuda)
            monkeypatch.setattr(DisplayAdapters, "_names", tuple(adapters))

        return setup

    def test_a_current_driver_runs_the_cuda_build(self, windows):
        windows(smi="12.8")
        assert NvidiaProbe.support(WINDOWS) == Support.ready("cuda")

    def test_an_old_driver_is_refused_naming_both_versions(self, windows):
        windows(smi="11.8")
        answer = NvidiaProbe.support(WINDOWS)
        assert (answer.found, answer.supported, answer.reason_code) == (
            True, False, Reason.DRIVER_TOO_OLD)
        assert "CUDA 11.8; 12.4 or newer is needed" in answer.reason

    def test_without_nvidia_smi_the_driver_dll_is_asked(self, windows):
        windows(nvcuda=(12, 6))
        assert NvidiaProbe.support(WINDOWS).supported

    def test_an_nvidia_card_without_its_driver_says_so(self, windows):
        windows(adapters=["NVIDIA GeForce RTX 4060", "Intel(R) UHD Graphics"])
        answer = NvidiaProbe.support(WINDOWS)
        assert answer.found and answer.reason_code == Reason.DRIVER_MISSING

    def test_no_nvidia_card_is_no_gpu_and_not_found(self, windows):
        windows(adapters=["AMD Radeon RX 7600"])
        answer = NvidiaProbe.support(WINDOWS)
        assert not answer.found and answer.reason_code == Reason.NO_GPU

    def test_with_no_cuda_build_pinned_it_is_refused(self, windows):
        windows(smi="12.8")
        answer = NvidiaProbe.support(Host("windows", "arm64"))
        assert answer.reason_code == Reason.NO_BUILD

    def test_on_linux_a_current_driver_runs_the_cuda_build(self, windows):
        windows(smi="12.6")
        linux = Host("linux", "x86_64", cuda_needed=(12, 4))
        assert NvidiaProbe.support(linux) == Support.ready("cuda")

    def test_on_linux_an_old_driver_is_refused_so_vulkan_can_answer(self, windows):
        windows(smi="11.4")
        answer = NvidiaProbe.support(Host("linux", "x86_64", cuda_needed=(12, 4)))
        assert answer.reason_code == Reason.DRIVER_TOO_OLD

    def test_a_mac_has_none(self):
        assert not NvidiaProbe.support(Host("macos", "arm64")).found


class FakeOwners(ProcessOwners):
    """Owners by pid: ``True`` ours, ``False`` another user's; a pid not listed cannot be read."""

    def __init__(self, owners):
        self.owners = dict(owners)

    def ours(self, pid):
        return self.owners.get(pid, False)


class TestOnlyOurOwnGpus:
    """``[devices] exclusive``: a model computes only on a GPU whose every compute process is
    this server's own user's — read from ``nvidia-smi --query-compute-apps`` at every pick."""

    ROWS = ("0, NVIDIA RTX A5000, 24564, 9000, 40, GPU-aaa\n"
            "1, NVIDIA RTX A5000, 24564, 3000, 0, GPU-bbb\n"
            "2, NVIDIA RTX A5000, 24564, 52, 0, GPU-ccc\n")

    @pytest.fixture
    def smi(self, monkeypatch):
        """``nvidia-smi`` answering ``apps`` for the compute processes, and ``owners``."""
        import omnia_infer.core.devices.probes.nvidia.probe as mod

        def setup(apps, owners, rows=self.ROWS):
            def run(args):
                return apps if any("compute-apps" in a for a in args) else rows

            monkeypatch.setattr(mod, "_run", run)
            probe = NvidiaProbe()
            probe.owners = FakeOwners(owners)
            probe.exclusive = True  # placement by free memory, as the Container sets it
            return probe

        return setup

    def test_a_process_this_machine_does_not_list_is_said_apart(self, smi):
        """Another PID namespace's: another user's on its card, and named as hidden."""
        probe = smi("100, GPU-aaa, 8000\n900, GPU-bbb, 2900\n", {100: True})
        probe.owners.hidden = lambda pids: frozenset(pids) & {900}
        cards = probe.list_devices()
        assert [(c.own_apps, c.foreign_apps) for c in cards] == [(1, 0), (0, 1), (0, 0)]
        assert probe.hidden_apps == {"nvidia:0": frozenset(), "nvidia:1": {900},
                                     "nvidia:2": frozenset()}

    def test_every_card_holding_another_users_process_is_gpu_unavailable(self, smi):
        probe = smi("100, GPU-aaa, 8000\n200, GPU-bbb, 2900\n300, GPU-ccc, 40\n",
                    {100: False, 200: False, 300: False})
        with pytest.raises(DevicesInUse, match="every GPU is in use by another user"):
            probe.pick(1000)

    def test_the_card_only_we_use_is_chosen_over_a_freer_shared_one(self, smi):
        probe = smi("100, GPU-aaa, 8000\n200, GPU-bbb, 2900\n300, GPU-ccc, 40\n",
                    {100: True, 200: False, 300: False})
        assert probe.pick(1000).id == "nvidia:0"

    def test_a_card_with_no_process_is_ours_to_take(self, smi):
        probe = smi("100, GPU-aaa, 8000\n", {100: False})
        assert probe.pick(1000).id == "nvidia:2"

    def test_a_process_whose_owner_cannot_be_read_is_another_users(self, smi):
        probe = smi("100, GPU-aaa, 8000\n[N/A], GPU-bbb, 2900\n300, GPU-ccc, 40\n",
                    {100: False})  # 300 is not readable; the second pid is not even a number
        with pytest.raises(DevicesInUse):
            probe.pick(1000)

    def test_a_card_we_hold_is_not_loaded_again_once_another_user_is_on_it(self, smi):
        probe = smi("100, GPU-aaa, 8000\n200, GPU-aaa, 900\n", {100: True, 200: False})
        assert probe.pick(1000, prefer=["nvidia:0"]).id == "nvidia:2"

    def test_turned_off_the_old_free_memory_rule_applies(self, smi):
        probe = smi("100, GPU-aaa, 8000\n200, GPU-bbb, 2900\n300, GPU-ccc, 40\n",
                    {100: False, 200: False, 300: False})
        probe.user_exclusive = False
        assert probe.pick(1000).id == "nvidia:2"
        assert probe.pick(1000, prefer=["nvidia:0"]).id == "nvidia:0"

    def test_a_model_that_only_takes_a_place_is_not_refused(self, smi):
        probe = smi("100, GPU-aaa, 8000\n", {100: False}, rows=self.ROWS.splitlines()[0])
        assert probe.pick(0, computes=False).id == "nvidia:0"

    def test_each_card_says_why_with_no_name(self, smi):
        probe = smi("100, GPU-aaa, 8000\n200, GPU-bbb, 2900\n", {100: True, 200: False})
        reasons = [probe.eligibility(d) for d in probe.list_devices()]
        assert [(r.eligible, r.reason) for r in reasons] == [
            (True, "only this server's own processes"), (False, "in use by another user"),
            (True, "no processes")]
