"""What the gateway tells about itself: metrics, the request id and its log lines. Stdlib only.

    instruments.py      Counter, Histogram, CallbackGauge: the metric instruments
    exposition.py       MetricRegistry, CONTENT_TYPE: every metric, as Prometheus text
    merge.py            MetricFamilies, MergedExposition, RetiredSums (+ MetricFamily,
                        MetricSample, Label): a registry as plain data, one text over several
                        processes', and what ended processes last counted
    request_context.py  RequestContext, REQUEST_ID_HEADER: the request being served, its id
    log_format.py       LogSetup, JsonLineFormatter, TextFormatter, RequestIdFilter, FORMATS:
                        how a log line looks, and the one handler ``serve`` installs
"""

from omnia_infer.core.telemetry.exposition import CONTENT_TYPE, MetricRegistry
from omnia_infer.core.telemetry.instruments import CallbackGauge, Counter, Histogram
from omnia_infer.core.telemetry.log_format import (
    FORMATS,
    JsonLineFormatter,
    LogSetup,
    RequestIdFilter,
    TextFormatter,
)
from omnia_infer.core.telemetry.merge import (
    Label,
    MergedExposition,
    MetricFamilies,
    MetricFamily,
    MetricSample,
    RetiredSums,
)
from omnia_infer.core.telemetry.request_context import REQUEST_ID_HEADER, RequestContext

__all__ = ["CONTENT_TYPE", "FORMATS", "REQUEST_ID_HEADER", "CallbackGauge", "Counter",
           "Histogram", "JsonLineFormatter", "Label", "LogSetup", "MergedExposition",
           "MetricFamilies", "MetricFamily", "MetricRegistry", "MetricSample", "RequestContext",
           "RequestIdFilter", "RetiredSums", "TextFormatter"]
