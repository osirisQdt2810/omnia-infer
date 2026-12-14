package serve

import (
	"testing"

	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/control"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/wire"
)

type quietLog struct{}

func (quietLog) Warn(string, ...any)  {}
func (quietLog) Debug(string, ...any) {}

func newTestRoutes(t *testing.T, rows []wire.ModelRoutes) *control.Routes {
	t.Helper()
	routes := control.NewRoutes("http://unused", "s", "gw-0", quietLog{})
	routes.Adopt(wire.RouteTableSnapshot{Epoch: 1, Version: 1, Models: rows})
	return routes
}
