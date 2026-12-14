package serve

import (
	"bytes"
	"context"
	"io"
	"mime"
	"net/http"
	"strconv"
	"strings"

	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/access"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/channel"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/control"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/logline"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/metrics"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/pyjson"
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
	Channel  *channel.Channel
	Routes   *control.Routes
	Gate     *control.Gate // nil without tenancy
	Tokens   *access.Tokens
	Metrics  *metrics.Worker
	AdminURL string
	NodesCA  string
	// DefaultWait is [queue] load_wait_seconds, in seconds.
	DefaultWait float64
	Log         *logline.Logger
}

// Server is the worker's http.Handler.
type Server struct {
	version     string
	channel     *channel.Channel
	routes      *control.Routes
	gate        *control.Gate
	tokens      *access.Tokens
	lockout     *access.Lockout
	metrics     *metrics.Worker
	sender      *sender
	relay       *relay
	defaultWait float64
	log         *logline.Logger
}

// New builds the server.
func New(c Config) *Server {
	return &Server{version: c.Version, channel: c.Channel, routes: c.Routes, gate: c.Gate,
		tokens: c.Tokens, lockout: access.NewLockout(), metrics: c.Metrics,
		sender: newSender(c.NodesCA), relay: newRelay(c.AdminURL), defaultWait: c.DefaultWait,
		log: c.Log}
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
		s.relay.pass(w, r, nil)
		return
	}
	e := s.begin(w, r)
	defer e.finish()
	defer func() {
		if recovered := recover(); recovered != nil {
			if recovered == http.ErrAbortHandler {
				panic(recovered)
			}
			s.log.Error("%s failed: %v", path, recovered)
			if e.answered() {
				panic(http.ErrAbortHandler)
			}
			e.fail(internal(e.id))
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

// admitted is the access guard: the lockout, then (but for /health) a token that grants the
// route's permission; under tenancy the request is the token's tenant's.
func (s *Server) admitted(e *exchange) bool {
	client := clientAddress(e.r)
	if left := s.lockout.Blocked(client); left > 0 {
		e.fail(newFailure(429, codeLocked, "too many wrong tokens; try again later", -1),
			[2]string{"Retry-After", strconv.Itoa(int(left.Seconds()) + 1)})
		return false
	}
	if e.r.URL.Path == routeHealth {
		return true
	}
	holder, err := s.tokens.Verify(access.PresentedKey(e.r.Header.Get("Authorization"),
		e.r.Header.Get("X-Api-Key")))
	if err != nil {
		s.log.Error("the token file cannot be read: %v", err)
		e.fail(internal(e.id))
		return false
	}
	if holder == nil {
		s.lockout.Failed(client)
		e.fail(newFailure(401, codeUnauthorized, "invalid or missing API key", -1),
			[2]string{"WWW-Authenticate", "Bearer"})
		return false
	}
	s.lockout.Succeeded(client)
	needed := access.ScopeFor(e.r.Method, e.r.URL.Path)
	if !holder.Permits(needed) {
		e.fail(newFailure(403, codeForbidden, access.Refusal(holder.Name, needed), -1))
		return false
	}
	if s.gate != nil {
		e.tenant = holder.Tenant()
	}
	return true
}

func (s *Server) health(e *exchange) {
	obj := pyjson.NewObj()
	obj.Set(pyjson.FromString("status"), pyjson.Text("ok"))
	obj.Set(pyjson.FromString("version"), pyjson.Text(s.version))
	e.respond(200, "application/json", pyjson.Dumps(pyjson.Value{Kind: pyjson.Object, O: obj},
		pyjson.Response))
}

// toSupervisor hands a request the worker does not read itself to the supervisor, its body
// already read; the worker records nothing of it (the supervisor does).
func (s *Server) toSupervisor(e *exchange, body []byte) {
	e.relayed = true
	s.relay.pass(e.w, e.r, body)
}

// text serves /v1/chat/completions (chat) and /v1/completions.
func (s *Server) text(ctx context.Context, e *exchange, chat bool) {
	body, err := io.ReadAll(e.r.Body)
	if err != nil {
		e.gone()
		return
	}
	request, ok := readText(body, e.r.Header.Get("Content-Type"), chat)
	if !ok {
		s.toSupervisor(e, body)
		return
	}
	s.infer(ctx, e, &call{kind: "text", path: e.r.URL.Path, body: body,
		parsed: &request.parsed, headers: headersOf(e.r), model: request.model})
}

// transcribe serves /v1/audio/transcriptions: a multipart form (at most 120 MB) whose model
// field names the model.
func (s *Server) transcribe(ctx context.Context, e *exchange) {
	if declared := e.r.Header.Get("Content-Length"); declared != "" {
		if n, err := strconv.ParseInt(declared, 10, 64); err == nil && n > maxAudioBytes {
			e.fail(tooLarge())
			return
		}
	}
	body, err := io.ReadAll(io.LimitReader(e.r.Body, maxAudioBytes+1))
	if err != nil {
		e.gone()
		return
	}
	if len(body) > maxAudioBytes {
		e.fail(tooLarge())
		return
	}
	model, sure := requestedModel(body, e.r.Header.Get("Content-Type"))
	if !sure {
		s.toSupervisor(e, body)
		return
	}
	var parsed *pyjson.Value
	if v, err := pyjson.Loads(body); err == nil && v.Kind == pyjson.Object {
		parsed = &v
	}
	s.infer(ctx, e, &call{kind: "stt", path: routeTranscriptions, body: body, parsed: parsed,
		headers: headersOf(e.r), model: model})
}

func tooLarge() *Failure {
	return newFailure(413, codeTooLarge, "the request is over 120 MB", -1)
}

// requestedModel is ModelResolver.requested_model: a multipart form's model field, else a JSON
// body's model; "" for none. False where the worker cannot be sure Python reads it the same.
func requestedModel(body []byte, contentType string) (string, bool) {
	if strings.HasPrefix(strings.ToLower(contentType), "multipart/form-data") {
		return formModel(body, contentType)
	}
	if len(body) == 0 {
		return "", true
	}
	v, err := pyjson.Loads(body)
	if err == pyjson.ErrUncertain {
		return "", false
	}
	if err != nil || v.Kind != pyjson.Object {
		return "", true
	}
	model, ok := v.O.Get("model")
	if !ok {
		return "", true
	}
	switch {
	case model.Kind == pyjson.String && !model.S.HasSurrogate():
		return model.S.String(), true
	case model.Kind == pyjson.Null || (model.Kind == pyjson.Bool && !model.B):
		return "", true
	}
	return "", false // str() of another value: Python's own rules
}

// formModel is MultipartForm.parse(...).get("model") (fields only): the body split on its
// boundary as bytes, each part's Content-Disposition read for its name and filename.
func formModel(body []byte, contentType string) (string, bool) {
	_, params, err := mime.ParseMediaType(contentType)
	if err != nil {
		return "", false
	}
	boundary := params["boundary"]
	if boundary == "" {
		return "", true // FormError: the model is ""
	}
	delimiter := []byte("--" + boundary)
	start := 0
	if !bytes.HasPrefix(body, delimiter) {
		start = bytes.Index(body, append([]byte("\r\n"), delimiter...))
		if start < 0 {
			return "", true
		}
		start += 2
	}
	model := ""
	found := false
	for {
		start += len(delimiter)
		if bytes.HasPrefix(body[min(start, len(body)):], []byte("--")) {
			break
		}
		end := partEnd(body, delimiter, start)
		if end < 0 {
			return "", true
		}
		limit := min(end+2, len(body))
		headEnd := bytes.Index(body[start:limit], []byte("\r\n\r\n"))
		if headEnd < 0 {
			return "", true
		}
		headEnd += start
		name, filename, sure := disposition(body[start:headEnd])
		if !sure {
			return "", false
		}
		if name != "" && filename == nil && name == "model" && !found {
			model = strings.ToValidUTF8(string(body[headEnd+4:end]), "�")
			found = true
		}
		start = end + 2
	}
	return model, true
}

// partEnd is where the part beginning at start ends: the next CRLF and delimiter followed by
// CRLF, "--" or white space; -1 for none.
func partEnd(body, delimiter []byte, start int) int {
	marker := append([]byte("\r\n"), delimiter...)
	from := start
	for {
		at := bytes.Index(body[min(from, len(body)):], marker)
		if at < 0 {
			return -1
		}
		at += from
		after := body[min(at+len(marker), len(body)):min(at+len(marker)+2, len(body))]
		if bytes.Equal(after, []byte("\r\n")) || bytes.Equal(after, []byte("--")) ||
			(len(after) > 0 && (after[0] == ' ' || after[0] == '\t')) {
			return at
		}
		from = at + 1
	}
}

// disposition is a part's Content-Disposition name and filename (nil: none); false when the
// headers are beyond what the worker reads like Python's email parser.
func disposition(head []byte) (string, *string, bool) {
	text := strings.TrimLeft(strings.ToValidUTF8(string(head), "�"), "\r\n")
	value := ""
	for _, line := range strings.Split(text, "\r\n") {
		if line == "" {
			continue
		}
		if line[0] == ' ' || line[0] == '\t' {
			return "", nil, false // a folded header
		}
		key, rest, ok := strings.Cut(line, ":")
		if !ok {
			return "", nil, false
		}
		if strings.EqualFold(strings.TrimSpace(key), "content-disposition") {
			if value != "" {
				return "", nil, false
			}
			value = strings.TrimSpace(rest)
		}
	}
	if value == "" {
		return "", nil, true
	}
	_, params, err := mime.ParseMediaType(value)
	if err != nil {
		return "", nil, false
	}
	name := params["name"]
	if filename, ok := params["filename"]; ok {
		return name, &filename, true
	}
	return name, nil, true
}
