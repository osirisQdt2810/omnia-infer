"""What counts as a free device."""

from __future__ import annotations

from omnia_infer.devices import Device
from tests.helpers import gpu


class TestWhatCountsAsFree:
    def test_an_untouched_card_is_free(self):
        assert gpu(0, used=0).is_free

    def test_the_driver_holding_a_few_mib_is_still_free(self):
        assert gpu(0, used=38).is_free

    def test_a_compute_process_makes_it_busy_whatever_the_memory(self):
        assert not gpu(0, used=0, busy=True).is_free

    def test_holding_memory_makes_it_busy(self):
        assert not gpu(0, used=13264).is_free

    def test_load_makes_it_busy(self):
        assert not gpu(0, used=0, util=40).is_free

    def test_a_personal_machine_is_always_ours(self):
        mac = Device(backend="apple", index=0, name="M4", memory_total_mib=16384,
                     memory_used_mib=9000, utilization_pct=90, exclusive=True)
        assert mac.is_free
