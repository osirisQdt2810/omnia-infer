package contracts

import (
	"fmt"
	"strings"

	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/core/pyjson"
)

// Protocol is the gateway channel's version, said in Hello.
const Protocol = 1

// RefusalReason is why the supervisor would not admit a request.
type RefusalReason int32

// The refusal reasons, by number.
const (
	RefusalUnspecified RefusalReason = iota
	RefusalQueueFull
	RefusalDisplaced
	RefusalLoadTimeout
	RefusalSaturated
	RefusalEngineBusy
	RefusalInsufficientMemory
	RefusalInUseByAnotherUser
	RefusalNotRegistered
	RefusalUnavailable
)

var refusalNames = prefixed("REFUSAL_REASON_", "UNSPECIFIED", "QUEUE_FULL", "DISPLACED",
	"LOAD_TIMEOUT", "SATURATED", "ENGINE_BUSY", "INSUFFICIENT_MEMORY", "IN_USE_BY_ANOTHER_USER",
	"NOT_REGISTERED", "UNAVAILABLE")

// EnumNames implements Enum.
func (RefusalReason) EnumNames() []string { return refusalNames }

// Outcome is how an admitted request's send ended.
type Outcome int32

// The outcomes, by number.
const (
	OutcomeUnspecified Outcome = iota
	OutcomeDone
	OutcomeStreaming
	OutcomeUnsent
	OutcomeUnreachable
	OutcomeFailed
)

var outcomeNames = prefixed("OUTCOME_", "UNSPECIFIED", "DONE", "STREAMING", "UNSENT",
	"UNREACHABLE", "FAILED")

// EnumNames implements Enum.
func (Outcome) EnumNames() []string { return outcomeNames }

func prefixed(prefix string, names ...string) []string {
	out := make([]string, len(names))
	for i, n := range names {
		out[i] = prefix + n
	}
	return out
}

// RouteDigest is what the router reads of a request (D21).
type RouteDigest struct {
	Chunks       []string `pj:"chunks"`
	Session      string   `pj:"session"`
	Blocks       []string `pj:"blocks"`
	BlockTokens  uint32   `pj:"block_tokens"`
	PromptTokens uint32   `pj:"prompt_tokens"`
}

// FlowTerms is who a request is for (tenancy).
type FlowTerms struct {
	Tenant string  `pj:"tenant"`
	Weight float64 `pj:"weight"`
	Rank   uint32  `pj:"rank"`
}

// PromptInput is the request itself, for the supervisor to key (0.19, D31).
type PromptInput struct {
	Path string `pj:"path"`
	Body string `pj:"body"`
}

// Admit asks the supervisor to admit one request.
type Admit struct {
	Call        uint32       `pj:"call"`
	Model       string       `pj:"model"`
	Mode        string       `pj:"mode"`
	RequestID   string       `pj:"request_id"`
	Digest      *RouteDigest `pj:"digest"`
	Flow        *FlowTerms   `pj:"flow"`
	WaitSeconds float64      `pj:"wait_seconds"`
	Prompt      *PromptInput `pj:"prompt"`
}

// Admitted grants a request a replica and a ticket.
type Admitted struct {
	Call            uint32            `pj:"call"`
	Ticket          uint32            `pj:"ticket"`
	Key             string            `pj:"key"`
	BaseURL         string            `pj:"base_url"`
	Proxied         bool              `pj:"proxied"`
	Headers         map[string]string `pj:"headers"`
	PredictedTokens *uint32           `pj:"predicted_tokens"`
	ResendUnsent    bool              `pj:"resend_unsent"`
	WaitedSeconds   float64           `pj:"waited_seconds"`
}

// Refused is the supervisor's "not now", in its own words.
type Refused struct {
	Call       uint32        `pj:"call"`
	Reason     RefusalReason `pj:"reason"`
	Message    string        `pj:"message"`
	RetryAfter uint32        `pj:"retry_after"`
	ReasonCode string        `pj:"reason_code"`
}

// Release says a ticket's send is over.
type Release struct {
	Ticket  uint32  `pj:"ticket"`
	Outcome Outcome `pj:"outcome"`
}

// StreamEnded says a ticket's streamed reply has ended.
type StreamEnded struct {
	Ticket uint32 `pj:"ticket"`
}

// Cancel withdraws a call whose client is gone.
type Cancel struct {
	Call uint32 `pj:"call"`
}

// Resolve asks which model and mode a request runs on.
type Resolve struct {
	Call  uint32 `pj:"call"`
	Kind  string `pj:"kind"`
	Model string `pj:"model"`
	Mode  string `pj:"mode"`
}

// Label is one name and value, in order.
type Label struct {
	Name  string `pj:"name"`
	Value string `pj:"value"`
}

// Failure is a refusal as the worker answers it.
type Failure struct {
	Code       string  `pj:"code"`
	Message    string  `pj:"message"`
	Status     uint32  `pj:"status"`
	Extra      []Label `pj:"extra"`
	RetryAfter *uint32 `pj:"retry_after"`
}

// Resolved answers Resolve.
type Resolved struct {
	Call  uint32   `pj:"call"`
	Model string   `pj:"model"`
	Mode  string   `pj:"mode"`
	Error *Failure `pj:"error"`
}

// Ensure asks the supervisor to register a model's pool.
type Ensure struct {
	Call  uint32 `pj:"call"`
	Model string `pj:"model"`
	Mode  string `pj:"mode"`
}

// Ensured answers Ensure.
type Ensured struct {
	Call  uint32   `pj:"call"`
	Error *Failure `pj:"error"`
}

// Hello is the worker's first frame.
type Hello struct {
	WorkerID string `pj:"worker_id"`
	Pid      uint32 `pj:"pid"`
	Version  string `pj:"version"`
	Protocol uint32 `pj:"protocol"`
	Secret   string `pj:"secret"`
}

// Welcome takes the worker in.
type Welcome struct {
	Epoch       uint32 `pj:"epoch"`
	Tenancy     bool   `pj:"tenancy"`
	NodesCA     string `pj:"nodes_ca"`
	ControlURL  string `pj:"control_url"`
	AdminURL    string `pj:"admin_url"`
	ListenShare string `pj:"listen_share"`
}

// Ready says the worker accepts on the shared socket.
type Ready struct{}

// MetricsPull asks for the worker's metrics.
type MetricsPull struct {
	Call uint32 `pj:"call"`
}

// MetricSample is one sample of a family.
type MetricSample struct {
	Name   string  `pj:"name"`
	Labels []Label `pj:"labels"`
	Value  float64 `pj:"value"`
}

// MetricFamily is one metric of a registry.
type MetricFamily struct {
	Name    string         `pj:"name"`
	Help    string         `pj:"help"`
	Kind    string         `pj:"kind"`
	Samples []MetricSample `pj:"samples"`
}

// MetricsSnapshot answers a pull (call 0: unasked, as the worker ends).
type MetricsSnapshot struct {
	Call     uint32         `pj:"call"`
	Families []MetricFamily `pj:"families"`
}

// Drain tells the worker to stop accepting and finish.
type Drain struct{}

// Bye is the worker's last frame.
type Bye struct {
	InFlight uint32 `pj:"in_flight"`
}

// Ping is the supervisor's liveness probe.
type Ping struct {
	Seq uint32 `pj:"seq"`
}

// Pong answers a Ping.
type Pong struct {
	Seq uint32 `pj:"seq"`
}

// frameMembers is the Frame oneof: member name -> a new message of its type.
var frameMembers = map[string]func() any{
	"hello": func() any { return &Hello{} }, "welcome": func() any { return &Welcome{} },
	"ready": func() any { return &Ready{} }, "admit": func() any { return &Admit{} },
	"admitted": func() any { return &Admitted{} }, "refused": func() any { return &Refused{} },
	"release":      func() any { return &Release{} },
	"stream_ended": func() any { return &StreamEnded{} },
	"cancel":       func() any { return &Cancel{} }, "resolve": func() any { return &Resolve{} },
	"resolved": func() any { return &Resolved{} }, "ensure": func() any { return &Ensure{} },
	"ensured":      func() any { return &Ensured{} },
	"metrics_pull": func() any { return &MetricsPull{} },
	"metrics":      func() any { return &MetricsSnapshot{} }, "drain": func() any { return &Drain{} },
	"bye": func() any { return &Bye{} }, "ping": func() any { return &Ping{} },
	"pong": func() any { return &Pong{} },
}

// memberName is msg's member name in a Frame.
func memberName(msg any) string {
	switch msg.(type) {
	case *Hello:
		return "hello"
	case *Welcome:
		return "welcome"
	case *Ready:
		return "ready"
	case *Admit:
		return "admit"
	case *Admitted:
		return "admitted"
	case *Refused:
		return "refused"
	case *Release:
		return "release"
	case *StreamEnded:
		return "stream_ended"
	case *Cancel:
		return "cancel"
	case *Resolve:
		return "resolve"
	case *Resolved:
		return "resolved"
	case *Ensure:
		return "ensure"
	case *Ensured:
		return "ensured"
	case *MetricsPull:
		return "metrics_pull"
	case *MetricsSnapshot:
		return "metrics"
	case *Drain:
		return "drain"
	case *Bye:
		return "bye"
	case *Ping:
		return "ping"
	case *Pong:
		return "pong"
	}
	panic(fmt.Sprintf("wire: %T is not a member of Frame", msg))
}

// DumpFrame is msg as one frame's payload: {"<member>": <msg>}, keys sorted, compact.
func DumpFrame(msg any) []byte {
	obj := pyjson.NewObj()
	obj.Set(pyjson.FromString(memberName(msg)), Encode(msg))
	return pyjson.Dumps(pyjson.Value{Kind: pyjson.Object, O: obj}, pyjson.Frame)
}

// LoadFrame is a payload's one member (a *message); nil for a frame of a kind this reader does
// not know (ignored).
func LoadFrame(payload []byte) (any, error) {
	v, err := pyjson.Loads(payload)
	if err != nil {
		return nil, fmt.Errorf("%w: not JSON", ErrWire)
	}
	return DecodeFrame(v)
}

// DecodeFrame is a parsed frame's one member; a member null, or of an unknown kind, is none.
func DecodeFrame(v pyjson.Value) (any, error) {
	if v.Kind != pyjson.Object {
		return nil, wireErr("Frame", "expects an object")
	}
	var found any
	for name, make := range frameMembers {
		raw, ok := v.O.Get(name)
		if !ok || raw.Kind == pyjson.Null {
			raw, ok = v.O.Get(camel(name))
		}
		if !ok || raw.Kind == pyjson.Null {
			continue
		}
		if found != nil {
			return nil, wireErr("Frame", "more than one member of body is set")
		}
		msg := make()
		if err := Decode(raw, msg); err != nil {
			return nil, err
		}
		found = msg
	}
	return found, nil
}

func camel(name string) string {
	head, rest, _ := strings.Cut(name, "_")
	for _, word := range strings.Split(rest, "_") {
		if word != "" {
			head += strings.ToUpper(word[:1]) + word[1:]
		}
	}
	return head
}
