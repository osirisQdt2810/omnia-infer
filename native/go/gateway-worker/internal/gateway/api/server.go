// Package api is the worker's HTTP side: the public /v1 requests it serves itself, every other request relayed to
// the supervisor, each answer byte for byte the Python worker's.
//
//	server.go  the hot routes and the split, /health
//	guard.go   who gets in: the lockout, then the token and what it allows
//	text.go    which chat and completion bodies the worker reads itself (the rest are the supervisor's to answer)
//	form.go    the model a multipart form names
package api

import (
	"context"
	"io"
	"net/http"
	"strconv"

	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/core/failures"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/core/pyjson"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/core/telemetry"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/gateway/api/policy"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/gateway/link"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/gateway/metrics"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/gateway/pipeline"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/gateway/quota"
)

// The routes the worker serves itself; every other request is relayed. Embeddings, speech and
// images are relayed too: the Python worker re-encodes their replies through its own schemas,
// which the supervisor's copy of those routes does exactly.
const (
	routeChat           = "/v1/chat/completions"
	routeCompletions    = "/v1/completions"
	routeTranscriptions = "/v1/audio/transcriptions"
	routeHealth         = "/health"
)

// maxAudioBytes is the largest body a transcription may carry.
const maxAudioBytes = 120 * 1024 * 1024

// Config is what a Server is built from.
type Config struct {
	Version  string
	Channel  *link.Channel
	Routes   *link.Routes
	Gate     *quota.Gate // nil without tenancy
	Tokens   *policy.Tokens
	Metrics  *metrics.Worker
	AdminURL string
	NodesCA  string
	// DefaultWait is [queue] load_wait_seconds, in seconds.
	DefaultWait float64
	Log         *telemetry.Logger
}

// Server is the worker's http.Handler.
type Server struct {
	version  string
	tenancy  bool
	tokens   *policy.Tokens
	lockout  *policy.Lockout
	metrics  *metrics.Worker
	pipeline *pipeline.Pipeline
	relay    *link.Relay
	log      *telemetry.Logger
}

// New builds the server.
func New(c Config) *Server {
	return &Server{version: c.Version, tenancy: c.Gate != nil, tokens: c.Tokens,
		lockout: policy.NewLockout(), metrics: c.Metrics, relay: link.NewRelay(c.AdminURL), log: c.Log,
		pipeline: pipeline.New(pipeline.Config{Channel: c.Channel, Routes: c.Routes, Gate: c.Gate,
			Metrics: c.Metrics, NodesCA: c.NodesCA, DefaultWait: c.DefaultWait, Log: c.Log})}
}

// ServeHTTP takes one request: the hot routes here, everything else to the supervisor.
func (s *Server) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	s.metrics.Took()
	path := r.URL.Path
	switch {
	case r.Method == http.MethodPost && (path == routeChat || path == routeCompletions ||
		path == routeTranscriptions):
	case r.Method == http.MethodGet && path == routeHealth:
	default:
		s.relay.Pass(w, r, nil)
		return
	}
	e := pipeline.Begin(w, r, s.metrics, s.log)
	defer e.Finish()
	defer func() {
		if recovered := recover(); recovered != nil {
			if recovered == http.ErrAbortHandler {
				panic(recovered)
			}
			s.log.Error("%s failed: %v", path, recovered)
			if e.Answered() {
				panic(http.ErrAbortHandler)
			}
			e.Fail(failures.Internal(e.ID))
		}
	}()
	if !s.admitted(e) {
		return
	}
	switch path {
	case routeHealth:
		s.health(e)
	case routeTranscriptions:
		s.transcribe(r.Context(), e)
	default:
		s.text(r.Context(), e, path == routeChat)
	}
}

func (s *Server) health(e *pipeline.Exchange) {
	obj := pyjson.NewObj()
	obj.Set(pyjson.FromString("status"), pyjson.Text("ok"))
	obj.Set(pyjson.FromString("version"), pyjson.Text(s.version))
	e.Respond(200, "application/json", pyjson.Dumps(pyjson.Value{Kind: pyjson.Object, O: obj},
		pyjson.Response))
}

// toSupervisor hands a request the worker does not read itself to the supervisor, its body
// already read; the worker records nothing of it (the supervisor does).
func (s *Server) toSupervisor(e *pipeline.Exchange, body []byte) {
	e.Relayed = true
	s.relay.Pass(e.Writer, e.Request, body)
}

// text serves /v1/chat/completions (chat) and /v1/completions.
func (s *Server) text(ctx context.Context, e *pipeline.Exchange, chat bool) {
	body, err := io.ReadAll(e.Request.Body)
	if err != nil {
		e.Gone()
		return
	}
	request, ok := readText(body, e.Request.Header.Get("Content-Type"), chat)
	if !ok {
		s.toSupervisor(e, body)
		return
	}
	s.pipeline.Run(ctx, e, &pipeline.Call{Kind: "text", Path: e.Request.URL.Path, Body: body,
		Parsed: &request.parsed, Headers: pipeline.HeadersOf(e.Request), Model: request.model})
}

// transcribe serves /v1/audio/transcriptions: a multipart form (at most 120 MB) whose model
// field names the model.
func (s *Server) transcribe(ctx context.Context, e *pipeline.Exchange) {
	if declared := e.Request.Header.Get("Content-Length"); declared != "" {
		if n, err := strconv.ParseInt(declared, 10, 64); err == nil && n > maxAudioBytes {
			e.Fail(tooLarge())
			return
		}
	}
	body, err := io.ReadAll(io.LimitReader(e.Request.Body, maxAudioBytes+1))
	if err != nil {
		e.Gone()
		return
	}
	if len(body) > maxAudioBytes {
		e.Fail(tooLarge())
		return
	}
	model, sure := requestedModel(body, e.Request.Header.Get("Content-Type"))
	if !sure {
		s.toSupervisor(e, body)
		return
	}
	var parsed *pyjson.Value
	if v, err := pyjson.Loads(body); err == nil && v.Kind == pyjson.Object {
		parsed = &v
	}
	s.pipeline.Run(ctx, e, &pipeline.Call{Kind: "stt", Path: routeTranscriptions, Body: body, Parsed: parsed,
		Headers: pipeline.HeadersOf(e.Request), Model: model})
}

func tooLarge() *failures.Failure {
	return failures.New(413, failures.CodeTooLarge, "the request is over 120 MB", -1)
}
