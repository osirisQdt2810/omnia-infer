package pipeline

import (
	"crypto/rand"
	"encoding/hex"
	"fmt"
	"net"
	"net/http"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/core/failures"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/core/telemetry"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/gateway/metrics"
)

// requestIDHeader is the header a request's id travels in, both ways.
const requestIDHeader = "X-Request-Id"

// accepted is a client's own id the worker keeps: letters, digits and "._:-", 1 to 128.
var accepted = regexp.MustCompile(`^[A-Za-z0-9._:-]{1,128}$`)

// Exchange is one request served here: its context (id, model, mode, tenant, the route's
// predicted prefix) and what its answer showed (status; when its headers, its first body byte
// and its end went out, or when its client went away first), recorded once it is over as the
// Python worker's TelemetryMiddleware records it.
type Exchange struct {
	metrics *metrics.Worker
	log     *telemetry.Logger
	Writer  http.ResponseWriter
	Request *http.Request
	ID      string
	Route   string
	method  string
	started time.Time

	mu        sync.Mutex
	status    int
	streaming bool
	headersAt time.Time
	firstAt   time.Time
	endAt     time.Time
	goneAt    time.Time

	model, mode string
	// Tenant is who the request is for, under tenancy.
	Tenant string
	// predicted, prompt: a precise route's prediction (D25), predicted < 0 for none.
	predicted, prompt int64
	// Relayed: answered by the supervisor (the worker records nothing of it).
	Relayed bool
}

// Begin is r's exchange, answered on w, recorded in m and log.
func Begin(w http.ResponseWriter, r *http.Request, m *metrics.Worker, log *telemetry.Logger) *Exchange {
	id := ""
	if values := r.Header.Values(requestIDHeader); len(values) > 0 && accepted.MatchString(values[0]) {
		id = values[0]
	}
	if id == "" {
		var b [16]byte
		_, _ = rand.Read(b[:])
		b[6] = b[6]&0x0f | 0x40 // a version-4 UUID, as uuid.uuid4().hex
		b[8] = b[8]&0x3f | 0x80
		id = hex.EncodeToString(b[:])
	}
	return &Exchange{metrics: m, log: log, Writer: w, Request: r, ID: id, Route: r.URL.Path, method: r.Method,
		started: time.Now(), status: 500, predicted: -1}
}

// label is the model and mode the request resolved to.
func (e *Exchange) label(model, mode string) { e.model, e.mode = model, mode }

// header writes the response's head: its id echoed (in place of any the reply carried).
func (e *Exchange) header(status int, contentType string, length int) {
	h := e.Writer.Header()
	h.Del(requestIDHeader)
	if length >= 0 {
		h.Set("Content-Length", strconv.Itoa(length))
	}
	if contentType != "" {
		h.Set("Content-Type", contentType)
	}
	h.Set(requestIDHeader, e.ID)
	e.Writer.WriteHeader(status)
	e.mu.Lock()
	e.status = status
	e.streaming = strings.Contains(contentType, "text/event-stream")
	e.headersAt = time.Now()
	e.mu.Unlock()
}

// Respond answers a whole body.
func (e *Exchange) Respond(status int, contentType string, body []byte) {
	e.header(status, contentType, len(body))
	_, err := e.Writer.Write(body)
	now := time.Now()
	e.mu.Lock()
	defer e.mu.Unlock()
	if err != nil {
		e.goneAt = now
		return
	}
	if len(body) > 0 {
		e.firstAt = now
	}
	e.endAt = now
}

// Fail answers f (and its extra headers).
func (e *Exchange) Fail(f *failures.Failure, headers ...[2]string) {
	e.Writer.Header().Set(requestIDHeader, e.ID)
	f.Write(e.Writer, headers...)
	now := time.Now()
	e.mu.Lock()
	e.status, e.headersAt, e.firstAt, e.endAt = f.Status, now, now, now
	e.mu.Unlock()
}

// chunk writes one chunk of a stream and flushes it; false once the client is gone.
func (e *Exchange) chunk(b []byte) bool {
	if len(b) == 0 {
		return true
	}
	_, err := e.Writer.Write(b)
	if err == nil {
		if flusher, ok := e.Writer.(http.Flusher); ok {
			flusher.Flush()
		}
	}
	now := time.Now()
	e.mu.Lock()
	defer e.mu.Unlock()
	if err != nil {
		if e.goneAt.IsZero() {
			e.goneAt = now
		}
		return false
	}
	if e.firstAt.IsZero() {
		e.firstAt = now
	}
	return true
}

// Gone notes the client went away before the answer ended.
func (e *Exchange) Gone() {
	e.mu.Lock()
	if e.goneAt.IsZero() && e.endAt.IsZero() {
		e.goneAt = time.Now()
	}
	e.mu.Unlock()
}

// ended notes the stream's last byte went out.
func (e *Exchange) ended() {
	e.mu.Lock()
	if e.endAt.IsZero() && e.goneAt.IsZero() {
		e.endAt = time.Now()
	}
	e.mu.Unlock()
}

// Answered says whether the head went out.
func (e *Exchange) Answered() bool {
	e.mu.Lock()
	defer e.mu.Unlock()
	return !e.headersAt.IsZero()
}

// Finish records the request in the metrics and writes its access line.
func (e *Exchange) Finish() {
	if e.Relayed {
		return
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	now := time.Now()
	headers := now
	if !e.headersAt.IsZero() {
		headers = e.headersAt
	}
	seconds := headers.Sub(e.started).Seconds()
	outcome := "disconnected"
	if !e.endAt.IsZero() && e.goneAt.IsZero() {
		outcome = "completed"
	}
	firstChunk, streamSeconds := -1.0, -1.0
	if e.streaming {
		if !e.firstAt.IsZero() {
			firstChunk = e.firstAt.Sub(e.started).Seconds()
		}
		end := now
		if !e.goneAt.IsZero() {
			end = e.goneAt
		} else if !e.endAt.IsZero() {
			end = e.endAt
		}
		streamSeconds = end.Sub(e.started).Seconds()
	}
	m := e.metrics
	m.Finished(e.Route, e.method, e.status, e.model, e.mode, seconds, firstChunk, streamSeconds,
		outcome)
	client := ClientAddress(e.Request)
	said := fmt.Sprintf("%s %s %d %.3fs", e.method, e.Route, e.status, seconds)
	if e.model != "" {
		said += " " + e.model + "/" + e.mode
	}
	fields := []telemetry.Field{{Name: "method", Value: e.method}, {Name: "route", Value: e.Route},
		{Name: "status", Value: e.status}, {Name: "model", Value: e.model},
		{Name: "mode", Value: e.mode}, {Name: "seconds", Value: seconds},
		{Name: "outcome", Value: outcome}, {Name: "client", Value: client}}
	if e.Tenant != "" {
		said += " for " + e.Tenant
		m.TenantFinished(e.Tenant, seconds, firstChunk)
	}
	if firstChunk >= 0 {
		fields = append(fields, telemetry.Field{Name: "first_chunk_seconds", Value: firstChunk})
		said += fmt.Sprintf(" first chunk %.3fs", firstChunk)
	}
	if streamSeconds >= 0 {
		said += fmt.Sprintf(" stream %.3fs %s", streamSeconds, outcome)
	}
	said += " from " + client
	quiet := e.Route == "/health" && (e.status < 400 || e.headersAt.IsZero())
	if !quiet {
		e.log.Access(said, e.ID, fields)
	}
}

// ClientAddress is who is asking, for the lockout and the access line: the LAST
// X-Forwarded-For hop across every such header, else the socket's address.
func ClientAddress(r *http.Request) string {
	last := ""
	for _, value := range r.Header.Values("X-Forwarded-For") {
		for _, hop := range strings.Split(value, ",") {
			if hop = strings.TrimSpace(hop); hop != "" {
				last = hop
			}
		}
	}
	if last != "" {
		return last
	}
	host, _, err := net.SplitHostPort(r.RemoteAddr)
	if err != nil || host == "" {
		return "unknown"
	}
	return host
}
