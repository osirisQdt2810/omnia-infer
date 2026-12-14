// Package serve is the worker's HTTP side: the public /v1 requests it serves itself, every other
// request relayed to the supervisor, each answer byte for byte the Python worker's.
//
//	server.go     the hot routes and the split, /health, the access guard
//	telemetry.go  the request id, the request metrics and the access line
//	errors.go     the one error body, and the serving layer's refusals as answers
//	validate.go   which bodies the worker reads itself (the rest are the supervisor's to answer)
//	inference.go  resolve, ensure, the quota gate, then forward (InferenceService)
//	forward.go    admit, send to the replica, release (BrokeredForwarder, ReplicaSender)
//	relay.go      every other request passed on to the supervisor (SupervisorRelay)
package serve

import (
	"fmt"
	"net/http"
	"strconv"

	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/pyjson"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/wire"
)

// The error codes the worker answers with itself, and their statuses.
const (
	codeUnauthorized  = "unauthorized"
	codeForbidden     = "forbidden"
	codeLocked        = "locked"
	codeBadRequest    = "bad_request"
	codeTooLarge      = "too_large"
	codeModelNotReady = "model_not_ready"
	codeGPU           = "gpu_unavailable"
	codeEngineBusy    = "engine_busy"
	codeQueueFull     = "queue_full"
	codeRateLimited   = "rate_limited"
	codeInternal      = "internal_error"
)

// field is one extra field of an error body, in order.
type field struct{ name, value string }

// Failure is one refusal as the client is answered: the body's message, code, param and extra
// fields (each a string), the status, and Retry-After when set (>= 0).
type Failure struct {
	Status     int
	Code       string
	Message    string
	Param      string // "" is null
	Extra      []field
	RetryAfter int // -1: no header
}

func (f *Failure) Error() string { return f.Code + ": " + f.Message }

func newFailure(status int, code, message string, retryAfter int, extra ...field) *Failure {
	return &Failure{Status: status, Code: code, Message: message, Extra: extra,
		RetryAfter: retryAfter}
}

// Body is ErrorBody(ErrorDetail(...)).to_dict() as Starlette's JSONResponse writes it.
func (f *Failure) Body() []byte { return f.bodyIn(pyjson.Response) }

// bodyIn is the body written in style st.
func (f *Failure) bodyIn(st pyjson.Style) []byte {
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
		detail.Set(pyjson.FromString(e.name), pyjson.Text(e.value))
	}
	body := pyjson.NewObj()
	body.Set(pyjson.FromString("error"), pyjson.Value{Kind: pyjson.Object, O: detail})
	return pyjson.Dumps(pyjson.Value{Kind: pyjson.Object, O: body}, st)
}

// write answers the failure, with headers before the body's.
func (f *Failure) write(w http.ResponseWriter, headers ...[2]string) {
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

// remoteFailure is a refusal the supervisor raised for a Resolve or Ensure (RemoteFailure):
// its code, status, extra fields and Retry-After as raised; nil for none. A failure no code
// names is the supervisor failing (the worker answers 500).
func remoteFailure(f *wire.Failure) (*Failure, error) {
	if f == nil {
		return nil, nil
	}
	if f.Code == "" {
		return nil, fmt.Errorf("the supervisor failed: %s", f.Message)
	}
	out := &Failure{Status: int(f.Status), Code: f.Code, Message: f.Message, RetryAfter: -1}
	for _, label := range f.Extra {
		out.Extra = append(out.Extra, field{label.Name, label.Value})
	}
	if f.RetryAfter != nil {
		out.RetryAfter = int(*f.RetryAfter)
	}
	return out, nil
}

// errNotRegistered is the supervisor's word that it has no pool of the model.
type errNotRegistered struct{ message string }

func (e *errNotRegistered) Error() string { return e.message }

// refusal is the serving layer's "not now" (a Refused), as the failure the client is
// answered with (InferenceService._refusal over AdmissionChannel.refusal); an error for a
// refusal no failure names (the worker answers 500).
func refusal(model, mode string, r *wire.Refused) (*Failure, error) {
	id := pyjson.Repr(model)
	switch r.Reason {
	case wire.RefusalQueueFull:
		return newFailure(503, codeQueueFull, r.Message, 5), nil
	case wire.RefusalDisplaced:
		return newFailure(429, codeQueueFull, r.Message, 5, field{"reason", "fair_share"}), nil
	case wire.RefusalSaturated:
		return newFailure(429, codeQueueFull, r.Message, int(r.RetryAfter),
			field{"reason", "saturated"}), nil
	case wire.RefusalLoadTimeout:
		return loadTimeout(model, mode, r.Message), nil
	case wire.RefusalEngineBusy:
		return newFailure(503, codeEngineBusy, id+" cannot start right now: "+r.Message, 15), nil
	case wire.RefusalInsufficientMemory:
		return newFailure(503, codeGPU, r.Message, 120,
			field{"reason_code", "insufficient_memory"}), nil
	case wire.RefusalInUseByAnotherUser:
		return newFailure(503, codeGPU, r.Message, 120,
			field{"reason_code", "in_use_by_another_user"}), nil
	case wire.RefusalNotRegistered:
		return nil, &errNotRegistered{r.Message}
	}
	return nil, fmt.Errorf("the supervisor could not admit the request: %s", r.Message)
}

// loadTimeout is ModelNotReady for a load that took too long: the load goes on.
func loadTimeout(model, mode, message string) *Failure {
	return newFailure(503, codeModelNotReady, pyjson.Repr(model)+" is still loading: "+message,
		15, field{"model", model}, field{"mode", mode}, field{"missing", "load"})
}

// internal is the answer to a request the worker failed on: its log has the details under the
// request's id.
func internal(requestID string) *Failure {
	return newFailure(500, codeInternal, "the server failed on this request; its log has the "+
		"details under request id "+requestID, -1)
}
