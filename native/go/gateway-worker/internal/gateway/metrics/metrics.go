// Package metrics is the families a gateway worker records, by name, help and labels the same as the Python
// worker's.
package metrics

import (
	"strconv"
	"sync"

	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/core/telemetry"
)

// admitBuckets fit an admit's round trip: sub-millisecond to a second.
var admitBuckets = []float64{0.0001, 0.00025, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.1, 1.0}

// Worker is every family a gateway worker records, made in the Python worker's order:
// GatewayProcessMetrics (a worker's), GatewayMetrics (no build info: the supervisor says the
// version once), TenantMetrics under tenancy, then ServingMetrics.
type Worker struct {
	Registry telemetry.Registry

	process        string
	workerRequests *telemetry.Counter
	admits         *telemetry.Histogram
	unread         *telemetry.Counter

	requests       *telemetry.Counter
	requestSeconds *telemetry.Histogram
	firstChunk     *telemetry.Histogram
	streamSeconds  *telemetry.Histogram
	refusals       *telemetry.Counter

	tenantRequests   *telemetry.Counter
	tenantTokens     *telemetry.Counter
	tenantSeconds    *telemetry.Histogram
	tenantFirstChunk *telemetry.Histogram

	lazyMu sync.Mutex
	lazy   map[string]*telemetry.Counter
}

// Implementation is what omnia_infer_gateway_worker_info names this worker.
const Implementation = "go"

// NewWorker makes a worker's families. cpu reads this process's CPU seconds; inFlight (tenancy
// only, nil without) each tenant's requests admitted and not ended.
func NewWorker(process, version string, cpu func() float64,
	inFlight func() map[string]int64) *Worker {
	w := &Worker{process: process, lazy: map[string]*telemetry.Counter{}}
	r := &w.Registry
	r.NewGauge("omnia_infer_gateway_cpu_seconds", "CPU seconds each gateway process has used.",
		func() []telemetry.Row { return []telemetry.Row{{Values: []string{process}, Value: cpu()}} }, "process")
	w.workerRequests = r.NewCounter("omnia_infer_gateway_worker_requests_total",
		"Requests each gateway worker took from the shared socket.", "process")
	w.admits = r.NewHistogram("omnia_infer_gateway_admit_seconds", "Seconds an admit took the "+
		"gateway worker and the supervisor, its wait for a slot or a start aside.", admitBuckets)
	r.NewGauge("omnia_infer_gateway_worker_info", "Gateway worker processes by implementation "+
		"(python or go) and version.", func() []telemetry.Row {
		return []telemetry.Row{{Values: []string{Implementation, version}, Value: 1}}
	}, "implementation", "version")
	w.unread = r.NewCounter("omnia_infer_gateway_unread_prompts_total", "Requests a gateway "+
		"worker sent with no routing digest: it could not read their prompt exactly as the "+
		"router does (the native worker only; the router then reads nothing of them).")
	w.requests = r.NewCounter("omnia_infer_requests_total", "Requests answered.",
		"route", "method", "status", "model", "mode")
	w.requestSeconds = r.NewHistogram("omnia_infer_request_seconds", "Seconds from a request's "+
		"arrival to its response's headers.", nil, "route", "model", "mode")
	w.firstChunk = r.NewHistogram("omnia_infer_first_chunk_seconds", "Seconds from a streamed "+
		"request's arrival to the first byte of its reply.", nil, "model", "mode")
	w.streamSeconds = r.NewHistogram("omnia_infer_stream_seconds", "Seconds from a streamed "+
		"request's arrival to the end of its reply, or to the client going away.", nil,
		"model", "mode", "outcome")
	w.refusals = r.NewCounter("omnia_infer_refusals_total", "Requests answered 'not now', by "+
		"code.", "model", "mode", "code")
	// Calibrations run in the supervisor's process only: a worker reports the family, empty.
	r.NewCounter("omnia_infer_calibrations_total", "Speed calibrations run, by outcome.",
		"engine", "mode", "outcome")
	if inFlight != nil {
		w.tenantRequests = r.NewCounter("omnia_infer_tenant_requests_total", "Requests by "+
			"tenant, by what the gateway decided: admitted, rate_limited (over a limit), model "+
			"(a model it may not use) or displaced (its place went to a tenant under its "+
			"share).", "tenant", "decision")
		w.tenantTokens = r.NewCounter("omnia_infer_tenant_tokens_total", "Tokens by tenant: "+
			"prompt or completion, as the engine reported them or as estimated from the "+
			"reply's size.", "tenant", "kind", "source")
		w.tenantSeconds = r.NewHistogram("omnia_infer_tenant_request_seconds", "Seconds from a "+
			"tenant's request's arrival to its response's headers.", nil, "tenant")
		w.tenantFirstChunk = r.NewHistogram("omnia_infer_tenant_first_chunk_seconds", "Seconds "+
			"from a tenant's streamed request's arrival to the first byte of its reply.", nil,
			"tenant")
		r.NewGauge("omnia_infer_tenant_requests_in_flight", "A tenant's requests admitted and "+
			"not yet ended.", func() []telemetry.Row {
			var rows []telemetry.Row
			for tenant, n := range inFlight() {
				rows = append(rows, telemetry.Row{Values: []string{tenant}, Value: float64(n)})
			}
			return rows
		}, "tenant")
	}
	w.serving()
	return w
}

// serving makes ServingMetrics' families: a worker records none of them but the cached tokens
// (made at first use), yet its registry holds them all, as the Python worker's does.
func (w *Worker) serving() {
	r := &w.Registry
	r.NewHistogram("omnia_infer_queue_wait_seconds", "Seconds a request waited before it was "+
		"sent: at a draining pool's door, for its replica to load, or for a free slot.", nil,
		"model", "mode", "stage")
	r.NewCounter("omnia_infer_loads_total", "Replica starts, by how they ended.",
		"model", "mode", "outcome")
	r.NewHistogram("omnia_infer_load_seconds", "Seconds a successful start took, launch to "+
		"healthy.", []float64{1, 5, 10, 30, 60, 120, 300, 600, 900}, "model", "mode")
	r.NewCounter("omnia_infer_placements_total", "Seats found for a starting replica, by the "+
		"step that found it.", "probe", "step")
	r.NewHistogram("omnia_infer_placement_wait_seconds", "Seconds from asking for a seat to "+
		"getting one.", nil, "probe")
	r.NewCounter("omnia_infer_router_picks_total", "Replicas the router chose, by the reason "+
		"that decided.", "model", "mode", "reason")
	r.NewCounter("omnia_infer_router_prefix_chunks_total", "Prompt chunks the router predicted "+
		"cached (matched) or not (missed) on the replica it chose.", "model", "mode", "outcome")
	r.NewCounter("omnia_infer_router_saturated_total", "Routes that found every replica "+
		"saturated: counted only (shadow), or refused with 429.", "model", "mode", "action")
}

// Took counts a request this worker took from the shared socket.
func (w *Worker) Took() { w.workerRequests.Inc(w.process) }

// UnreadPrompt counts a request sent with no digest (its prompt not read canonically).
func (w *Worker) UnreadPrompt() { w.unread.Inc() }

// Admitted observes an admit's round trip, its wait at the supervisor aside.
func (w *Worker) Admitted(seconds float64) {
	if seconds < 0 {
		seconds = 0
	}
	w.admits.Observe(seconds)
}

// Finished records one request answered (GatewayMetrics.finished); firstChunk and
// streamSeconds are negative for a reply that did not stream.
func (w *Worker) Finished(route, method string, status int, model, mode string, seconds,
	firstChunk, streamSeconds float64, outcome string) {
	w.requests.Inc(route, method, strconv.Itoa(status), model, mode)
	w.requestSeconds.Observe(seconds, route, model, mode)
	if firstChunk >= 0 {
		w.firstChunk.Observe(firstChunk, model, mode)
	}
	if streamSeconds >= 0 {
		w.streamSeconds.Observe(streamSeconds, model, mode, outcome)
	}
}

// Refused counts a request for model/mode answered "not now" with code.
func (w *Worker) Refused(model, mode, code string) { w.refusals.Inc(model, mode, code) }

// TenantDecided counts what the gate decided for a tenant's request (tenancy only).
func (w *Worker) TenantDecided(tenant, decision string) {
	if w.tenantRequests != nil {
		w.tenantRequests.Inc(tenant, decision)
	}
}

// TenantUsed counts a reply's tokens for its tenant (tenancy only).
func (w *Worker) TenantUsed(tenant string, prompt, completion int64, estimated bool) {
	if w.tenantTokens == nil {
		return
	}
	source := "reported"
	if estimated {
		source = "estimated"
	}
	if prompt != 0 {
		w.tenantTokens.Add(float64(prompt), tenant, "prompt", source)
	}
	if completion != 0 {
		w.tenantTokens.Add(float64(completion), tenant, "completion", source)
	}
}

// TenantFinished records a tenant's request's seconds (and first chunk, when >= 0).
func (w *Worker) TenantFinished(tenant string, seconds, firstChunk float64) {
	if w.tenantSeconds == nil {
		return
	}
	w.tenantSeconds.Observe(seconds, tenant)
	if firstChunk >= 0 {
		w.tenantFirstChunk.Observe(firstChunk, tenant)
	}
}

// CachedTokens records one request's cached prompt tokens, predicted by the router and
// reported by the engine, and its prompt tokens (made at first use, as serving's are).
func (w *Worker) CachedTokens(model string, predicted, reported, prompt int64) {
	cached := w.lazyCounter("omnia_infer_router_cached_tokens_total", "Cached prompt tokens "+
		"of the requests whose engine reported them: as the router predicted (predicted) and as "+
		"the engine reported (reported).", "model", "source")
	cached.Add(float64(predicted), model, "predicted")
	cached.Add(float64(reported), model, "reported")
	w.lazyCounter("omnia_infer_router_prompt_tokens_total", "Prompt tokens of the requests "+
		"counted in omnia_infer_router_cached_tokens_total.", "model").Add(float64(prompt), model)
}

func (w *Worker) lazyCounter(name, help string, labels ...string) *telemetry.Counter {
	w.lazyMu.Lock()
	defer w.lazyMu.Unlock()
	c := w.lazy[name]
	if c == nil {
		c = w.Registry.NewCounter(name, help, labels...)
		w.lazy[name] = c
	}
	return c
}
