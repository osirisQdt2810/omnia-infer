// Package pipeline is one request on its way, in the Python worker's steps: its exchange (exchange.go), the steps in
// order and the quota's door (pipeline.go), the model it runs on (resolve.go), a place asked for and the request sent
// (dispatch.go), and the reply passed on and accounted (answer.go).
package pipeline

import (
	"context"
	"errors"
	"net/http"
	"sort"
	"strings"

	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/core/failures"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/core/pyjson"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/core/telemetry"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/gateway/link"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/gateway/metrics"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/gateway/pipeline/forwarding"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/gateway/quota"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/router"
)

// Config is what a Pipeline is built from.
type Config struct {
	Channel *link.Channel
	Routes  *link.Routes
	Gate    *quota.Gate // nil without tenancy
	Metrics *metrics.Worker
	NodesCA string
	// DefaultWait is [queue] load_wait_seconds, in seconds.
	DefaultWait float64
	Log         *telemetry.Logger
}

// Pipeline is what every request that reaches a model goes through, in order.
type Pipeline struct {
	channel     *link.Channel
	routes      *link.Routes
	gate        *quota.Gate
	metrics     *metrics.Worker
	sender      *forwarding.Sender
	defaultWait float64
	log         *telemetry.Logger
}

// New builds the pipeline.
func New(c Config) *Pipeline {
	return &Pipeline{channel: c.Channel, routes: c.Routes, gate: c.Gate, metrics: c.Metrics,
		sender: forwarding.NewSender(c.NodesCA), defaultWait: c.DefaultWait, log: c.Log}
}

// Call is one request on its way, as the Python Pipeline takes it (UpstreamCall): its kind, path, body, the
// client's headers (lowercased, the first of each), and the model it names.
type Call struct {
	Kind, Path string
	Body       []byte
	Parsed     *pyjson.Value // the JSON object, when the body is one (the model rewritten in it)
	Headers    []router.Header
	Model      string
}

// HeadersOf is dict(request.headers): lowercased names, the first value of each, in order.
func HeadersOf(r *http.Request) []router.Header {
	var out []router.Header
	seen := map[string]bool{}
	// Go's parsed headers lose their order; the Host header is apart. The order an engine
	// sees them in carries no meaning, so names are sorted for a stable send.
	if r.Host != "" {
		out = append(out, router.Header{Name: "host", Value: r.Host})
		seen["host"] = true
	}
	names := make([]string, 0, len(r.Header))
	for name := range r.Header {
		names = append(names, name)
	}
	sort.Strings(names)
	for _, name := range names {
		lower := strings.ToLower(name)
		if seen[lower] || len(r.Header[name]) == 0 {
			continue
		}
		seen[lower] = true
		out = append(out, router.Header{Name: lower, Value: r.Header[name][0]})
	}
	return out
}

// Run is the Python Pipeline's steps: resolved (the route table, else the supervisor), ensured,
// admitted through the quota gate under tenancy, then forwarded. It answers the client itself.
func (p *Pipeline) Run(ctx context.Context, e *Exchange, c *Call) {
	target, failure, err := p.resolve(ctx, c)
	if err == nil && failure == nil {
		e.label(target.id, target.mode)
		failure, err = p.ensure(ctx, target)
	}
	if err != nil || failure != nil {
		p.answerError(e, failure, err)
		return
	}
	var admission *quota.Admission
	if p.gate != nil {
		admission, failure = p.admitTenant(ctx, e, target)
		if failure != nil {
			e.Fail(failure)
			return
		}
	}
	reply, failure, err := p.forward(ctx, e, c, target, admission)
	if failure != nil {
		if admission != nil {
			admission.Refund()
			if failure.Code == failures.CodeQueueFull && failure.Status == 429 && reason(failure) ==
				"fair_share" {
				p.metrics.TenantDecided(admission.Tenant, "displaced")
			}
		}
		p.metrics.Refused(target.id, target.mode, failure.Code)
		e.Fail(failure)
		return
	}
	if err != nil {
		if admission != nil {
			admission.End(nil)
		}
		p.answerError(e, nil, err)
		return
	}
	p.answer(e, c, reply, admission)
}

func reason(f *failures.Failure) string {
	for _, x := range f.Extra {
		if x.Name == "reason" {
			return x.Value
		}
	}
	return ""
}

// answerError answers a refusal, or (an error) the 500 a failure no refusal names gets.
func (p *Pipeline) answerError(e *Exchange, failure *failures.Failure, err error) {
	if failure == nil {
		errors.As(err, &failure) // a refusal carried as an error (an ensure's, in forward)
	}
	if failure != nil {
		e.Fail(failure)
		return
	}
	if errors.Is(err, context.Canceled) {
		e.Gone()
		return
	}
	p.log.Error("%s failed: %v", e.Route, err)
	e.Fail(failures.Internal(e.ID))
}

// admitTenant is the gate's door (tenancy): the request's tenant admitted, or refused 403 (a
// model it may not use) or 429 (over a limit).
func (p *Pipeline) admitTenant(ctx context.Context, e *Exchange,
	target ref) (*quota.Admission, *failures.Failure) {
	admission, err := p.gate.Admit(ctx, e.Tenant, target.id)
	var notAllowed *quota.ModelNotAllowed
	var over *quota.OverQuota
	switch {
	case errors.As(err, &notAllowed):
		p.metrics.TenantDecided(e.Tenant, "model")
		return nil, failures.New(403, failures.CodeForbidden, "this token's tenant may not use "+
			pyjson.Repr(target.id), -1, failures.Field{Name: "model", Value: target.id})
	case errors.As(err, &over):
		p.metrics.TenantDecided(e.Tenant, "rate_limited")
		return nil, failures.New(429, failures.CodeRateLimited, over.Error(), int(over.RetryAfter),
			failures.Field{Name: "tenant", Value: e.Tenant}, failures.Field{Name: "limit", Value: over.Limit.Value()})
	case err != nil:
		return nil, failures.Internal(e.ID)
	}
	p.metrics.TenantDecided(e.Tenant, "admitted")
	return admission, nil
}
