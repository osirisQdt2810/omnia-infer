package pipeline

import (
	"testing"

	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/core/contracts"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/gateway/link"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/router"
)

func TestTheModeHeaderIsCpuOrGpu(t *testing.T) {
	for raw, want := range map[string]string{"": "", " GPU ": "gpu", "cpu\t": "cpu"} {
		c := &Call{Headers: []router.Header{{Name: "x-omnia-mode", Value: raw}}}
		if mode, f := c.mode(); f != nil || mode != want {
			t.Errorf("%q: %q %v", raw, mode, f)
		}
	}
	_, f := (&Call{Headers: []router.Header{{Name: "x-omnia-mode", Value: " TPU"}}}).mode()
	if f == nil || f.Param != "X-Omnia-Mode" || f.Message != `X-Omnia-Mode must be "cpu" or `+
		`"gpu", not 'tpu'` {
		t.Fatalf("%+v", f)
	}
}

func TestTheTableProvesAnAnswerOnlyAsOneProcessWould(t *testing.T) {
	routes := newTestRoutes(t, []contracts.ModelRoutes{
		{Model: "m", Mode: 1, Kind: "text", Replicas: []contracts.RouteReplica{{State: contracts.RouteReady}}},
		{Model: "s", Mode: 1, Kind: "text", Replicas: []contracts.RouteReplica{{State: contracts.RouteStarting}}},
		{Model: "s", Mode: 2, Kind: "text", Replicas: []contracts.RouteReplica{{State: contracts.RouteReady}}},
		{Model: "e", Mode: 2, Kind: "embeddings"},
	})
	s := &Pipeline{routes: routes}
	check := func(kind, model, mode string, want ref, ok bool) {
		t.Helper()
		got, found := s.fromTable(kind, model, mode)
		if found != ok || (ok && got != want) {
			t.Errorf("%s %s %s: %+v %v", kind, model, mode, got, found)
		}
	}
	check("text", "m", "", ref{"m", "cpu"}, true)
	check("text", "s", "", ref{}, false) // the CPU's replica still starts: the supervisor says
	check("text", "s", "gpu", ref{"s", "gpu"}, true)
	check("text", "e", "gpu", ref{}, false) // another kind
	check("text", "", "", ref{}, false)
	check("", "e", "gpu", ref{"e", "gpu"}, true)
}

type quietLog struct{}

func (quietLog) Warn(string, ...any)  {}
func (quietLog) Debug(string, ...any) {}

func newTestRoutes(t *testing.T, rows []contracts.ModelRoutes) *link.Routes {
	t.Helper()
	routes := link.NewRoutes("http://unused", "s", "gw-0", quietLog{})
	routes.Adopt(contracts.RouteTableSnapshot{Epoch: 1, Version: 1, Models: rows})
	return routes
}
