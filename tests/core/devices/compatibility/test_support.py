"""A probe's answer: found, supported, or why not."""

from __future__ import annotations

from omnia_infer.core.devices import Reason, Support


def test_nothing_found_is_no_gpu_with_a_reason():
    answer = Support.absent()
    assert (answer.found, answer.supported, answer.reason_code) == (False, False, Reason.NO_GPU)
    assert answer.to_dict() == {"supported": False, "backend": "",
                                "reason_code": "no_gpu", "reason": answer.reason}


def test_a_ready_backend_is_found_and_supported():
    answer = Support.ready("vulkan")
    assert (answer.found, answer.supported, answer.backend) == (True, True, "vulkan")
