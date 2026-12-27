package link

import (
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/core/contracts"
)

func TestTheRouteTableIsAdoptedByEpochAndVersion(t *testing.T) {
	r := NewRoutes("http://unused", "s", "gw-0", quietLog{})
	table := contracts.RouteTableSnapshot{Epoch: 5, Version: 2, Models: []contracts.ModelRoutes{
		{Model: "m", Mode: 1, Kind: "text"}}}
	if !r.Adopt(table) || r.Row("m", "cpu") == nil || r.Row("m", "gpu") != nil {
		t.Fatal("not adopted")
	}
	table.Version = 1
	if r.Adopt(table) {
		t.Fatal("an older version was taken")
	}
	table.Epoch, table.Models = 6, nil
	if !r.Adopt(table) || r.Row("m", "cpu") != nil || !r.First(0) {
		t.Fatal("another epoch was not taken")
	}
}

func TestAWatchTheSupervisorRefusesEndsTheWatch(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(404)
	}))
	defer server.Close()
	err := NewRoutes(server.URL, "s", "gw-0", quietLog{}).Run(context.Background())
	if !errors.Is(err, ErrRefused) {
		t.Fatalf("got %v", err)
	}
}

func TestAWatchReadsTheTable(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		var watch contracts.WatchRequest
		if contracts.Loads(body, &watch) != nil || watch.ReaderID != "gw-0" ||
			r.URL.Path != contracts.WatchPath {
			w.WriteHeader(400)
			return
		}
		_, _ = w.Write([]byte(`{"epoch": 9, "version": 1, "models": [{"model": "m",
			"mode": "MODE_GPU"}]}`))
	}))
	defer server.Close()
	routes := NewRoutes(server.URL+"/", "s", "gw-0", quietLog{})
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	go func() { _ = routes.Run(ctx) }()
	if !routes.First(5*time.Second) || routes.Row("m", "gpu") == nil {
		t.Fatal("no table read")
	}
}

// quietLog takes what the links say.
type quietLog struct{}

func (quietLog) Warn(string, ...any)  {}
func (quietLog) Debug(string, ...any) {}
