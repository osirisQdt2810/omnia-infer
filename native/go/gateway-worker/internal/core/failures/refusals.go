package failures

import (
	"fmt"

	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/core/contracts"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/core/pyjson"
)

// Remote is a refusal the supervisor raised for a Resolve or Ensure (RemoteFailure):
// its code, status, extra fields and Retry-After as raised; nil for none. A failure no code
// names is the supervisor failing (the worker answers 500).
func Remote(f *contracts.Failure) (*Failure, error) {
	if f == nil {
		return nil, nil
	}
	if f.Code == "" {
		return nil, fmt.Errorf("the supervisor failed: %s", f.Message)
	}
	out := &Failure{Status: int(f.Status), Code: f.Code, Message: f.Message, RetryAfter: -1}
	for _, label := range f.Extra {
		out.Extra = append(out.Extra, Field{label.Name, label.Value})
	}
	if f.RetryAfter != nil {
		out.RetryAfter = int(*f.RetryAfter)
	}
	return out, nil
}

// NotRegistered is the supervisor's word that it has no pool of the model.
type NotRegistered struct{ message string }

func (e *NotRegistered) Error() string { return e.message }

// Refusal is the serving layer's "not now" (a Refused), as the failure the client is
// answered with (InferenceService._refusal over AdmissionChannel.refusal); an error for a
// refusal no failure names (the worker answers 500).
func Refusal(model, mode string, r *contracts.Refused) (*Failure, error) {
	id := pyjson.Repr(model)
	switch r.Reason {
	case contracts.RefusalQueueFull:
		return New(503, CodeQueueFull, r.Message, 5), nil
	case contracts.RefusalDisplaced:
		return New(429, CodeQueueFull, r.Message, 5, Field{"reason", "fair_share"}), nil
	case contracts.RefusalSaturated:
		return New(429, CodeQueueFull, r.Message, int(r.RetryAfter),
			Field{"reason", "saturated"}), nil
	case contracts.RefusalLoadTimeout:
		return LoadTimeout(model, mode, r.Message), nil
	case contracts.RefusalEngineBusy:
		return New(503, CodeEngineBusy, id+" cannot start right now: "+r.Message, 15), nil
	case contracts.RefusalInsufficientMemory:
		return New(503, CodeGPU, r.Message, 120,
			Field{"reason_code", "insufficient_memory"}), nil
	case contracts.RefusalInUseByAnotherUser:
		return New(503, CodeGPU, r.Message, 120,
			Field{"reason_code", "in_use_by_another_user"}), nil
	case contracts.RefusalNotRegistered:
		return nil, &NotRegistered{r.Message}
	}
	return nil, fmt.Errorf("the supervisor could not admit the request: %s", r.Message)
}

// LoadTimeout is ModelNotReady for a load that took too long: the load goes on.
func LoadTimeout(model, mode, message string) *Failure {
	return New(503, CodeModelNotReady, pyjson.Repr(model)+" is still loading: "+message,
		15, Field{"model", model}, Field{"mode", mode}, Field{"missing", "load"})
}
