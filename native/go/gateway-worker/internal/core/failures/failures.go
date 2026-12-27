// Package failures is every refusal as the client is answered: the one error body (failures.go), and the
// supervisor's "not now" as such an answer (refusals.go).
package failures

import (
	"net/http"
	"strconv"

	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/core/pyjson"
)

// The error codes the worker answers with itself, and their statuses.
const (
	CodeUnauthorized  = "unauthorized"
	CodeForbidden     = "forbidden"
	CodeLocked        = "locked"
	CodeBadRequest    = "bad_request"
	CodeTooLarge      = "too_large"
	CodeModelNotReady = "model_not_ready"
	CodeGPU           = "gpu_unavailable"
	CodeEngineBusy    = "engine_busy"
	CodeQueueFull     = "queue_full"
	CodeRateLimited   = "rate_limited"
	CodeInternal      = "internal_error"
)

// Field is one extra field of an error body, in order.
type Field struct{ Name, Value string }

// Failure is one refusal as the client is answered: the body's message, code, param and extra
// fields (each a string), the status, and Retry-After when set (>= 0).
type Failure struct {
	Status     int
	Code       string
	Message    string
	Param      string // "" is null
	Extra      []Field
	RetryAfter int // -1: no header
}

func (f *Failure) Error() string { return f.Code + ": " + f.Message }

// New is one refusal.
func New(status int, code, message string, retryAfter int, extra ...Field) *Failure {
	return &Failure{Status: status, Code: code, Message: message, Extra: extra,
		RetryAfter: retryAfter}
}

// Body is ErrorBody(ErrorDetail(...)).to_dict() as Starlette's JSONResponse writes it.
func (f *Failure) Body() []byte { return f.BodyIn(pyjson.Response) }

// BodyIn is the body written in style st.
func (f *Failure) BodyIn(st pyjson.Style) []byte {
	detail := pyjson.NewObj()
	detail.Set(pyjson.FromString("message"), pyjson.Text(f.Message))
	detail.Set(pyjson.FromString("type"), pyjson.Text(f.Code))
	detail.Set(pyjson.FromString("code"), pyjson.Text(f.Code))
	param := pyjson.Value{Kind: pyjson.Null}
	if f.Param != "" {
		param = pyjson.Text(f.Param)
	}
	detail.Set(pyjson.FromString("param"), param)
	for _, e := range f.Extra {
		detail.Set(pyjson.FromString(e.Name), pyjson.Text(e.Value))
	}
	body := pyjson.NewObj()
	body.Set(pyjson.FromString("error"), pyjson.Value{Kind: pyjson.Object, O: detail})
	return pyjson.Dumps(pyjson.Value{Kind: pyjson.Object, O: body}, st)
}

// Write answers the failure, with headers before the body's.
func (f *Failure) Write(w http.ResponseWriter, headers ...[2]string) {
	body := f.Body()
	h := w.Header()
	for _, kv := range headers {
		h.Set(kv[0], kv[1])
	}
	if f.RetryAfter >= 0 {
		h.Set("Retry-After", strconv.Itoa(f.RetryAfter))
	}
	h.Set("Content-Length", strconv.Itoa(len(body)))
	h.Set("Content-Type", "application/json")
	w.WriteHeader(f.Status)
	_, _ = w.Write(body)
}

// Internal is the answer to a request the worker failed on: its log has the details under the
// request's id.
func Internal(requestID string) *Failure {
	return New(500, CodeInternal, "the server failed on this request; its log has the "+
		"details under request id "+requestID, -1)
}
