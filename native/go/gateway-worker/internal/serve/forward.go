package serve

import (
	"bytes"
	"compress/flate"
	"compress/gzip"
	"context"
	"crypto/tls"
	"crypto/x509"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/control"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/digest"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/pyjson"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/wire"
)

// resendPause is the pause before a request that was not sent is sent again.
const resendPause = 100 * time.Millisecond

// unsentHeader is a node proxy's word that nothing reached the engine (omnia.agent.v1).
const unsentHeader = "X-Omnia-Unsent"

// dropHeaders never reach an engine (ForwardedRequest.DROP_HEADERS): hop-by-hop ones, the
// inbound framing, the caller's credentials and the mode header.
var dropHeaders = map[string]bool{"content-length": true, "host": true, "connection": true,
	"keep-alive": true, "proxy-authenticate": true, "proxy-authorization": true, "te": true,
	"trailer": true, "transfer-encoding": true, "upgrade": true, "authorization": true,
	"cookie": true, "x-api-key": true, "x-omnia-mode": true}

// reply is what a forwarded request came back with: a whole body, or a stream (its ticket's
// end told to the supervisor once, by finish).
type reply struct {
	status      int
	contentType string
	body        []byte
	stream      io.ReadCloser
	finish      func()
}

// notDelivered is a send that never reached the engine; unreachable: its node's proxy could
// not be reached at all.
type notDelivered struct {
	message     string
	unreachable bool
	cause       error
}

func (e *notDelivered) Error() string { return e.message }

// sender sends each admitted request to its replica: straight to an engine's loopback port, or
// through a node agent's proxy (its CA from Welcome) with the grant's headers.
type sender struct {
	local, nodes *http.Client
}

func newSender(nodesCA string) *sender {
	transport := func(connect time.Duration, ca *x509.CertPool) *http.Transport {
		return &http.Transport{Proxy: nil, DisableCompression: true,
			DialContext:  (&net.Dialer{Timeout: connect, KeepAlive: 30 * time.Second}).DialContext,
			MaxIdleConns: 1024, MaxIdleConnsPerHost: 256, IdleConnTimeout: 90 * time.Second,
			ResponseHeaderTimeout: 600 * time.Second, TLSClientConfig: &tls.Config{RootCAs: ca}}
	}
	var pool *x509.CertPool
	if nodesCA != "" {
		pool = x509.NewCertPool()
		pool.AppendCertsFromPEM([]byte(nodesCA))
	}
	return &sender{local: &http.Client{Transport: transport(10*time.Second, nil)},
		nodes: &http.Client{Transport: transport(5*time.Second, pool)}}
}

// send is one request to grant's replica: a streamed reply as it begins, any other read whole.
func (s *sender) send(ctx context.Context, grant *wire.Admitted, path string, body []byte,
	headers []header) (*reply, error) {
	client := s.local
	if grant.Proxied {
		client = s.nodes
	}
	request, err := http.NewRequestWithContext(ctx, http.MethodPost, grant.BaseURL+path,
		bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	for _, h := range headers {
		request.Header.Set(h.name, h.value)
	}
	if grant.Proxied {
		for name, value := range grant.Headers {
			request.Header.Set(name, value)
		}
	}
	if request.Header.Get("User-Agent") == "" {
		request.Header.Set("User-Agent", "omnia-infer-gateway-worker")
	}
	replica := grant.Key
	if i := strings.LastIndexByte(replica, '/'); i >= 0 {
		replica = replica[:i]
	}
	response, err := client.Do(request)
	if err != nil {
		if connectFailed(err) {
			return nil, &notDelivered{message: fmt.Sprintf("%s refused it: %v", replica, err),
				unreachable: grant.Proxied, cause: err}
		}
		return nil, err
	}
	if grant.Proxied && response.Header.Get(unsentHeader) == "1" {
		response.Body.Close()
		return nil, &notDelivered{message: fmt.Sprintf("%s refused it: its node did not forward "+
			"the request (%d)", replica, response.StatusCode)}
	}
	out := &reply{status: response.StatusCode, contentType: response.Header.Get("Content-Type")}
	if strings.Contains(out.contentType, "text/event-stream") {
		out.stream = response.Body
		return out, nil
	}
	defer response.Body.Close()
	data, err := io.ReadAll(decoded(response))
	if err != nil {
		return nil, err
	}
	out.body = data
	return out, nil
}

// decoded is a whole reply's body as httpx's content: gzip and deflate undone.
func decoded(response *http.Response) io.Reader {
	switch strings.ToLower(strings.TrimSpace(response.Header.Get("Content-Encoding"))) {
	case "gzip":
		if r, err := gzip.NewReader(response.Body); err == nil {
			return r
		}
	case "deflate":
		return flate.NewReader(response.Body)
	}
	return response.Body
}

// connectFailed says whether nothing of the request reached the engine: the connection (or its
// TLS handshake) failed.
func connectFailed(err error) bool {
	var op *net.OpError
	if errors.As(err, &op) && op.Op == "dial" {
		return true
	}
	var unknown x509.UnknownAuthorityError
	var invalid x509.CertificateInvalidError
	var hostname x509.HostnameError
	var verification *tls.CertificateVerificationError
	return errors.As(err, &unknown) || errors.As(err, &invalid) || errors.As(err, &hostname) ||
		errors.As(err, &verification)
}

// forwardedBody is ForwardedRequest.body: the request's model set to the replica's own, the
// body written as json.dumps writes it; anything but a JSON object sent as it came.
func forwardedBody(c *call, model string) []byte {
	if model == "" || !digest.Sniff(c.body) {
		return c.body
	}
	v := c.parsed
	if v == nil {
		parsed, err := pyjson.Loads(c.body)
		if err != nil || parsed.Kind != pyjson.Object {
			return c.body
		}
		v = &parsed
	}
	if v.Kind != pyjson.Object {
		return c.body
	}
	v.O.Set(pyjson.FromString("model"), pyjson.Text(model))
	return pyjson.Dumps(*v, pyjson.Default)
}

// engineHeaders is the client's headers without those an engine never sees, the request's own
// id in place of any the client sent.
func engineHeaders(c *call, requestID string) []header {
	out := make([]header, 0, len(c.headers)+1)
	for _, h := range c.headers {
		if dropHeaders[h.name] || h.name == "x-request-id" {
			continue
		}
		out = append(out, h)
	}
	return append(out, header{"X-Request-Id", requestID})
}

// forward is BrokeredForwarder.forward: admitted at the supervisor (the request's digest when
// its row routes on it, its body when the row's replicas stream KV events, its tenant's flow),
// sent to the grant's replica, the ticket released with the send's outcome. A pool the
// supervisor no longer has is ensured and asked once more; with resend_unsent a request that
// never reached the engine is admitted and sent again until the model's load wait.
func (s *Server) forward(ctx context.Context, e *exchange, c *call, target ref,
	admission *control.Admission) (*reply, *Failure, error) {
	row := s.routes.Row(target.id, target.mode)
	headers := engineHeaders(c, e.id)
	var admitDigest *wire.RouteDigest
	var prompt *wire.PromptInput
	if row != nil && row.Profile != nil && len(row.Replicas) > 0 {
		read := digest.Read(c.body, digestHeaders(headers))
		if read.Canonical {
			admitDigest = &wire.RouteDigest{Chunks: read.Hex(), Session: read.Session}
			if keyed(row) && (len(read.Chunks) > 0 || digest.GivenTokens(c.path, c.body)) {
				if text, ok := digest.PromptBody(c.body); ok {
					prompt = &wire.PromptInput{Path: c.path, Body: text}
				}
			}
		} else {
			s.metrics.UnreadPrompt()
		}
	}
	var flow *wire.FlowTerms
	if admission != nil {
		weight := admission.Terms.Weight
		if weight == 0 {
			weight = 1.0
		}
		flow = &wire.FlowTerms{Tenant: admission.Tenant, Weight: weight,
			Rank: admission.Terms.Priority.Rank()}
	}
	wait := s.loadWait(row)
	deadline := time.Now().Add(wait)
	body := forwardedBody(c, target.id)
	first, ensured := true, false
	for {
		admit := &wire.Admit{Model: target.id, Mode: target.mode, RequestID: e.id,
			Digest: admitDigest, Flow: flow, Prompt: prompt}
		if !first {
			admit.WaitSeconds = max(0.001, time.Until(deadline).Seconds())
		}
		first = false
		began := time.Now()
		grant, refused, err := s.channel.Admit(ctx, admit)
		if err != nil {
			return nil, nil, err
		}
		if refused != nil {
			failure, err := refusal(target.id, target.mode, refused)
			var notRegistered *errNotRegistered
			if errors.As(err, &notRegistered) && !ensured {
				ensured = true
				if failure, err := s.ensureRemote(ctx, target); failure != nil || err != nil {
					return nil, nil, joinFailure(failure, err)
				}
				continue
			}
			return nil, failure, err
		}
		s.metrics.Admitted(time.Since(began).Seconds() - grant.WaitedSeconds)
		if grant.PredictedTokens != nil && admitDigest != nil {
			e.predicted, e.prompt = int64(*grant.PredictedTokens), 0
		}
		out, err := s.sent(ctx, grant, c.path, body, headers)
		var unsent *notDelivered
		if !errors.As(err, &unsent) {
			return out, nil, err
		}
		if !grant.ResendUnsent {
			return nil, nil, unsent.cause
		}
		if time.Now().Add(resendPause).After(deadline) || time.Now().Add(resendPause).Equal(deadline) {
			return nil, loadTimeout(target.id, target.mode, fmt.Sprintf("%s could not take the "+
				"request within %.0fs: %s", pyjson.Repr(target.id), wait.Seconds(), unsent)), nil
		}
		s.log.Info("[%s] a request that was not sent is sent again: %s", target.id, unsent)
		select {
		case <-time.After(resendPause):
		case <-ctx.Done():
			return nil, nil, ctx.Err()
		}
	}
}

// joinFailure carries an ensure's refusal (or error) out of forward as an error: the
// supervisor's refusal is answered as raised.
func joinFailure(failure *Failure, err error) error {
	if failure != nil {
		return failure
	}
	return err
}

// keyed says whether the supervisor may key the request: a replica of the row streams KV
// events.
func keyed(row *wire.ModelRoutes) bool {
	for _, r := range row.Replicas {
		if r.KvBlockTokens > 0 {
			return true
		}
	}
	return false
}

func digestHeaders(headers []header) []digest.Header {
	out := make([]digest.Header, len(headers))
	for i, h := range headers {
		out[i] = digest.Header{Name: h.name, Value: h.value}
	}
	return out
}

// loadWait is how long a request may wait to be sent: its row's load wait, else [queue]
// load_wait_seconds.
func (s *Server) loadWait(row *wire.ModelRoutes) time.Duration {
	seconds := s.defaultWait
	if row != nil && row.Limits.LoadWaitSeconds > 0 {
		seconds = row.Limits.LoadWaitSeconds
	}
	return time.Duration(seconds * float64(time.Second))
}

// sent sends to grant's replica and releases its ticket with the outcome.
func (s *Server) sent(ctx context.Context, grant *wire.Admitted, path string, body []byte,
	headers []header) (*reply, error) {
	out, err := s.sender.send(ctx, grant, path, body, headers)
	var unsent *notDelivered
	switch {
	case errors.As(err, &unsent):
		outcome := wire.OutcomeUnsent
		if unsent.unreachable {
			outcome = wire.OutcomeUnreachable
		}
		s.channel.Release(grant.Ticket, outcome)
		return nil, err
	case err != nil:
		s.channel.Release(grant.Ticket, wire.OutcomeFailed)
		return nil, err
	}
	if out.stream != nil {
		s.channel.Release(grant.Ticket, wire.OutcomeStreaming)
		var once sync.Once
		ticket := grant.Ticket
		out.finish = func() { once.Do(func() { s.channel.StreamEnded(ticket) }) }
	} else {
		s.channel.Release(grant.Ticket, wire.OutcomeDone)
		out.finish = func() {}
	}
	return out, nil
}

func sortStrings(names []string) { sort.Strings(names) }
