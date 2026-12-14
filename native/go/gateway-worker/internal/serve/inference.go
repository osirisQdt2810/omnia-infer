package serve

import (
	"context"
	"errors"
	"net/http"
	"strings"

	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/control"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/pyjson"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/wire"
)

// modeHeader names a request's mode; it never reaches an engine.
const modeHeader = "X-Omnia-Mode"

// ref is one model in one mode.
type ref struct{ id, mode string }

// call is one request on its way, as InferenceService.call takes it: its kind, path, body, the
// client's headers (lowercased, the first of each), and the model it names.
type call struct {
	kind, path string
	body       []byte
	parsed     *pyjson.Value // the JSON object, when the body is one (the model rewritten in it)
	headers    []header
	model      string
}

// header is one client header as the Python worker holds it: lowercased, the first value.
type header struct{ name, value string }

// headersOf is dict(request.headers): lowercased names, the first value of each, in order.
func headersOf(r *http.Request) []header {
	var out []header
	seen := map[string]bool{}
	// Go's parsed headers lose their order; the Host header is apart. The order an engine
	// sees them in carries no meaning, so names are sorted for a stable send.
	if r.Host != "" {
		out = append(out, header{"host", r.Host})
		seen["host"] = true
	}
	names := make([]string, 0, len(r.Header))
	for name := range r.Header {
		names = append(names, name)
	}
	sortStrings(names)
	for _, name := range names {
		lower := strings.ToLower(name)
		if seen[lower] || len(r.Header[name]) == 0 {
			continue
		}
		seen[lower] = true
		out = append(out, header{lower, r.Header[name][0]})
	}
	return out
}

func (c *call) header(name string) (string, bool) {
	for _, h := range c.headers {
		if h.name == name {
			return h.value, true
		}
	}
	return "", false
}

// mode is the X-Omnia-Mode header's mode ("" for none), or the 400 for anything but cpu or gpu.
func (c *call) mode() (string, *Failure) {
	raw, _ := c.header(strings.ToLower(modeHeader))
	text := strings.ToLower(pyStrip(raw))
	switch text {
	case "", "cpu", "gpu":
		return text, nil
	}
	f := newFailure(400, codeBadRequest, modeHeader+` must be "cpu" or "gpu", not `+
		pyjson.ReprStr(pyjson.FromLatin1(text)), -1)
	f.Param = modeHeader
	return "", f
}

// pyStrip is str.strip() of latin-1 header text: ASCII white space, \x1c-\x1f, \x85 and \xa0.
func pyStrip(s string) string {
	space := func(c byte) bool {
		return c == ' ' || (c >= '\t' && c <= '\r') || (c >= 0x1c && c <= 0x1f) || c == 0x85 ||
			c == 0xa0
	}
	start, end := 0, len(s)
	for start < end && space(s[start]) {
		start++
	}
	for end > start && space(s[end-1]) {
		end--
	}
	return s[start:end]
}

// infer is InferenceService.call: resolved (the route table, else the supervisor), ensured,
// admitted through the quota gate under tenancy, then forwarded. It answers the client itself.
func (s *Server) infer(ctx context.Context, e *exchange, c *call) {
	target, failure, err := s.resolve(ctx, c)
	if err == nil && failure == nil {
		e.label(target.id, target.mode)
		failure, err = s.ensure(ctx, target)
	}
	if err != nil || failure != nil {
		s.answerError(e, failure, err)
		return
	}
	var admission *control.Admission
	if s.gate != nil {
		admission, failure = s.admitTenant(ctx, e, target)
		if failure != nil {
			e.fail(failure)
			return
		}
	}
	reply, failure, err := s.forward(ctx, e, c, target, admission)
	if failure != nil {
		if admission != nil {
			admission.Refund()
			if failure.Code == codeQueueFull && failure.Status == 429 && reason(failure) ==
				"fair_share" {
				s.metrics.TenantDecided(admission.Tenant, "displaced")
			}
		}
		s.metrics.Refused(target.id, target.mode, failure.Code)
		e.fail(failure)
		return
	}
	if err != nil {
		if admission != nil {
			admission.End(nil)
		}
		s.answerError(e, nil, err)
		return
	}
	s.answer(e, c, reply, admission)
}

func reason(f *Failure) string {
	for _, x := range f.Extra {
		if x.name == "reason" {
			return x.value
		}
	}
	return ""
}

// answerError answers a refusal, or (an error) the 500 a failure no refusal names gets.
func (s *Server) answerError(e *exchange, failure *Failure, err error) {
	if failure == nil {
		errors.As(err, &failure) // a refusal carried as an error (an ensure's, in forward)
	}
	if failure != nil {
		e.fail(failure)
		return
	}
	if errors.Is(err, context.Canceled) {
		e.gone()
		return
	}
	s.log.Error("%s failed: %v", e.route, err)
	e.fail(internal(e.id))
}

// resolve is TableResolver.resolve: the model and mode the request runs on, from the route
// table when it proves the answer, else from the supervisor.
func (s *Server) resolve(ctx context.Context, c *call) (ref, *Failure, error) {
	mode, failure := c.mode()
	if failure != nil {
		return ref{}, failure, nil
	}
	if found, ok := s.fromTable(c.kind, c.model, mode); ok {
		return found, nil, nil
	}
	resolved, err := s.channel.Resolve(ctx, c.kind, c.model, mode)
	if err != nil {
		return ref{}, nil, err
	}
	if failure, err := remoteFailure(resolved.Error); failure != nil || err != nil {
		return ref{}, failure, err
	}
	if resolved.Mode != "cpu" && resolved.Mode != "gpu" {
		return ref{}, nil, errors.New("the supervisor resolved no mode")
	}
	return ref{resolved.Model, resolved.Mode}, nil, nil
}

// fromTable is the answer the table proves: the request names a model and a mode the table has
// a row of, or names no mode and a row of the model has a READY replica (the CPU's first, with
// no CPU row still starting); the row's kind must be the request's.
func (s *Server) fromTable(kind, model, mode string) (ref, bool) {
	if model == "" {
		return ref{}, false
	}
	fits := func(row *wire.ModelRoutes) bool { return row != nil && (kind == "" || row.Kind == kind) }
	if mode != "" {
		return ref{model, mode}, fits(s.routes.Row(model, mode))
	}
	for _, candidate := range []string{"cpu", "gpu"} {
		row := s.routes.Row(model, candidate)
		if row == nil {
			continue
		}
		for _, replica := range row.Replicas {
			if replica.State == wire.RouteReady {
				return ref{model, candidate}, fits(row)
			}
		}
		if len(row.Replicas) > 0 {
			return ref{}, false // a replica still starting: only the supervisor can say
		}
	}
	return ref{}, false
}

// ensure is TableResolver.ensure: nothing for a pool the table lists; any other ensured by the
// supervisor.
func (s *Server) ensure(ctx context.Context, target ref) (*Failure, error) {
	if s.routes.Row(target.id, target.mode) != nil {
		return nil, nil
	}
	return s.ensureRemote(ctx, target)
}

func (s *Server) ensureRemote(ctx context.Context, target ref) (*Failure, error) {
	ensured, err := s.channel.Ensure(ctx, target.id, target.mode)
	if err != nil {
		return nil, err
	}
	return remoteFailure(ensured.Error)
}

// admitTenant is the gate's door (tenancy): the request's tenant admitted, or refused 403 (a
// model it may not use) or 429 (over a limit).
func (s *Server) admitTenant(ctx context.Context, e *exchange,
	target ref) (*control.Admission, *Failure) {
	admission, err := s.gate.Admit(ctx, e.tenant, target.id)
	var notAllowed *control.ModelNotAllowed
	var over *control.OverQuota
	switch {
	case errors.As(err, &notAllowed):
		s.metrics.TenantDecided(e.tenant, "model")
		return nil, newFailure(403, codeForbidden, "this token's tenant may not use "+
			pyjson.Repr(target.id), -1, field{"model", target.id})
	case errors.As(err, &over):
		s.metrics.TenantDecided(e.tenant, "rate_limited")
		return nil, newFailure(429, codeRateLimited, over.Error(), int(over.RetryAfter),
			field{"tenant", e.tenant}, field{"limit", over.Limit.Value()})
	case err != nil:
		return nil, internal(e.id)
	}
	s.metrics.TenantDecided(e.tenant, "admitted")
	return admission, nil
}

// tokenKinds are the kinds whose replies say what they used.
func tokenKind(kind string) bool { return kind == "text" || kind == "embeddings" }

// answer relays the reply: a stream chunk by chunk, anything else whole, with what it used
// charged (tenancy) and paired with a precise route's prediction (D25).
func (s *Server) answer(e *exchange, c *call, reply *reply, admission *control.Admission) {
	paired := e.predicted >= 0 && tokenKind(c.kind)
	if reply.stream != nil && admission != nil && !tokenKind(c.kind) {
		admission.End(nil) // what it used is not read from a stream of this kind: ended now
	}
	if reply.stream != nil {
		var tap *control.UsageTap
		if paired || (admission != nil && tokenKind(c.kind)) {
			tap = control.NewUsageTap(len(c.body))
		}
		s.relayStream(e, reply, tap, func(u *control.Usage) {
			if admission != nil {
				if tokenKind(c.kind) {
					admission.End(u)
				} else {
					admission.End(nil)
				}
			}
			if paired && u != nil {
				s.pair(e, u)
			}
		})
		return
	}
	var usage *control.Usage
	if (admission != nil && tokenKind(c.kind)) || paired {
		u := control.UsageOfBody(reply.body, len(c.body))
		usage = &u
	}
	if admission != nil {
		if tokenKind(c.kind) {
			admission.End(usage)
		} else {
			admission.End(nil)
		}
	}
	if paired && usage != nil {
		s.pair(e, usage)
	}
	contentType := reply.contentType
	if contentType == "" {
		contentType = "application/json"
	}
	e.respond(reply.status, withCharset(contentType), reply.body)
}

// pair counts the predicted and the reported cached tokens together, when the engine reports
// them.
func (s *Server) pair(e *exchange, u *control.Usage) {
	if u.CachedTokens >= 0 && !u.Estimated {
		s.metrics.CachedTokens(e.model, e.predicted, u.CachedTokens, u.PromptTokens)
	}
}

// withCharset is Starlette's media type: a text/* one without a charset gains "; charset=utf-8".
func withCharset(contentType string) string {
	if strings.HasPrefix(contentType, "text/") &&
		!strings.Contains(strings.ToLower(contentType), "charset=") {
		return contentType + "; charset=utf-8"
	}
	return contentType
}

// relayStream passes a streamed reply on chunk by chunk; however it ends (completed, its
// client gone, its engine gone), the supervisor is told the stream ended and ended() is given
// what it used.
func (s *Server) relayStream(e *exchange, reply *reply, tap *control.UsageTap,
	ended func(*control.Usage)) {
	defer func() {
		reply.stream.Close()
		reply.finish()
		if tap != nil {
			u := tap.Usage()
			ended(&u)
		} else {
			ended(nil)
		}
	}()
	e.header(reply.status, withCharset(reply.contentType), -1)
	if flusher, ok := e.w.(http.Flusher); ok {
		flusher.Flush()
	}
	gone := e.r.Context().Done()
	buf := make([]byte, 32<<10)
	for {
		n, err := reply.stream.Read(buf)
		if n > 0 {
			if tap != nil {
				tap.Feed(buf[:n])
			}
			if !e.chunk(buf[:n]) {
				return
			}
		}
		if err != nil {
			// The end, or the engine gone mid-stream: either way the client sees the end.
			select {
			case <-gone:
				e.gone()
			default:
				e.ended()
			}
			return
		}
		select {
		case <-gone:
			e.gone()
			return
		default:
		}
	}
}
