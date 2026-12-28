package link

import (
	"context"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/core/contracts"
)

func TestARefusedWorkerIsToldSo(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(401)
	}))
	defer server.Close()
	leases := NewLeases(server.URL, "s")
	_, _ = leases.Lease(context.Background(), &contracts.LeaseRequest{})
	select {
	case <-leases.Refused():
	default:
		t.Fatal("a 401 did not refuse the worker")
	}
}
