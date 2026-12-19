"""``scripts/bench/stt_streaming.py``: a clip's row and the summary's medians and word error
rate; a refused stream is a row with its error."""

from __future__ import annotations

from scripts.bench.stt_streaming import StreamResult, summary


def _result(final, lags=(0.1, 0.2), **times):
    result = StreamResult("How do I?", "How do I?", 1.5, ready=0.01, first_partial=0.4,
                          final_after_finish=0.15, endpoint_after_speech=1.3, final=final,
                          partials=3, **times)
    result.lags = list(lags)
    return result


def test_a_row_rounds_its_times_and_scores_its_final():
    row = _result("How do I?").row()
    assert (row["first_partial_s"], row["partial_lag_p50_s"], row["partial_lag_max_s"]) == (
        0.4, 0.15, 0.2)
    assert row["wer"] == 0.0 and row["error"] == ""


def test_the_summary_takes_medians_and_the_word_error_rate_over_every_word():
    refused = StreamResult("x", "x", 1.0, error="language_unsupported")
    report = summary([_result("How do I?"), _result("How do you?"), refused])
    assert (report["clips"], report["errors"]) == (3, 1)
    assert (report["first_partial_s"], report["final_after_finish_s"]) == (0.4, 0.15)
    assert report["final_wer"] == round(1 / 6, 4)
    assert refused.row()["wer"] is None
