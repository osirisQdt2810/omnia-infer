package control

import (
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"
	"time"

	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/wire"
)

type quiet struct{}

func (quiet) Warn(string, ...any)  {}
func (quiet) Debug(string, ...any) {}

// ledger is a fake quota ledger: it answers each lease with grant(request) and keeps them.
type ledger struct {
	mu       sync.Mutex
	requests []wire.LeaseRequest
	grant    func(wire.LeaseRequest) wire.LeaseReply
	status   int
}

func (l *ledger) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	body, _ := io.ReadAll(r.Body)
	var request wire.LeaseRequest
	if err := wire.Loads(body, &request); err != nil || r.Header.Get("Authorization") !=
		"Bearer s" {
		w.WriteHeader(400)
		return
	}
	l.mu.Lock()
	l.requests = append(l.requests, request)
	l.mu.Unlock()
	if l.status != 0 {
		w.WriteHeader(l.status)
		return
	}
	_, _ = w.Write(wire.Dumps(ptr(l.grant(request))))
}

func ptr[T any](v T) *T { return &v }

func gate(t *testing.T, l *ledger) (*Gate, *httptest.Server) {
	t.Helper()
	server := httptest.NewServer(l)
	t.Cleanup(server.Close)
	return NewGate(NewLeases(server.URL, "s"), "gw-0", quiet{}), server
}

func terms(limited ...wire.Limit) *wire.TenantTerms {
	return &wire.TenantTerms{Tenant: "t", Limited: limited}
}

func TestATenantIsAdmittedOnlyAgainstWhatItLeased(t *testing.T) {
	granted := 0
	l := &ledger{grant: func(r wire.LeaseRequest) wire.LeaseReply {
		g := wire.Grant{Tenant: "t", Terms: terms(wire.LimitRequestsPerMinute)}
		if r.Tenants[0].WantRequests > 0 && granted < 2 {
			g.Requests = 1
			granted++
		} else if r.Tenants[0].WantRequests > 0 {
			g.ShortOf, g.RetryAfterSeconds = wire.LimitRequestsPerMinute, 7
		}
		return wire.LeaseReply{LedgerEpoch: 3, TTLSeconds: 10, Grants: []wire.Grant{g}}
	}}
	g, _ := gate(t, l)
	ctx := context.Background()
	for i := 0; i < 2; i++ {
		a, err := g.Admit(ctx, "t", "m")
		if err != nil {
			t.Fatalf("request %d: %v", i, err)
		}
		a.End(&Usage{PromptTokens: 3, CompletionTokens: 4, CachedTokens: -1})
	}
	_, err := g.Admit(ctx, "t", "m")
	var over *OverQuota
	if !errors.As(err, &over) || over.Limit != wire.LimitRequestsPerMinute || over.RetryAfter != 7 {
		t.Fatalf("got %v", err)
	}
	if over.Error() != "tenant 't' is over its requests per minute; try again in 7s" {
		t.Fatal(over.Error())
	}
	// What it spent was reported once, with the next call.
	l.mu.Lock()
	defer l.mu.Unlock()
	total := uint32(0)
	for _, r := range l.requests {
		total += r.Tenants[0].Spent.Requests
	}
	if total < 2 || l.requests[0].GatewayID != "gw-0" || l.requests[0].GatewayEpoch == 0 {
		t.Fatalf("spent %d in %+v", total, l.requests)
	}
}

func TestAModelTheTermsDoNotListIsRefused(t *testing.T) {
	l := &ledger{grant: func(wire.LeaseRequest) wire.LeaseReply {
		return wire.LeaseReply{LedgerEpoch: 1, TTLSeconds: 10, Grants: []wire.Grant{
			{Tenant: "t", Terms: &wire.TenantTerms{Tenant: "t", Models: []string{"chat-*"}}}}}
	}}
	g, _ := gate(t, l)
	if _, err := g.Admit(context.Background(), "t", "chat-model"); err != nil {
		t.Fatal(err)
	}
	_, err := g.Admit(context.Background(), "t", "embed/model")
	var refused *ModelNotAllowed
	if !errors.As(err, &refused) || refused.Error() != "tenant 't' may not use 'embed/model'" {
		t.Fatalf("got %v", err)
	}
}

func TestAnUnreachableLedgerRefusesWhatItCannotCover(t *testing.T) {
	g, server := gate(t, &ledger{})
	server.Close()
	_, err := g.Admit(context.Background(), "t", "m")
	var over *OverQuota
	if !errors.As(err, &over) || over.RetryAfter != 1 || over.Limit != wire.LimitUnspecified {
		t.Fatalf("got %v", err)
	}
	if over.Error() != "tenant 't' is over its its allowance; try again in 1s" {
		t.Fatal(over.Error()) // Python's own words, its doubled "its" included
	}
}

func TestARefusedWorkerIsToldSo(t *testing.T) {
	l := &ledger{status: 401}
	g, _ := gate(t, l)
	_, _ = g.Admit(context.Background(), "t", "m")
	select {
	case <-g.source.Refused():
	default:
		t.Fatal("a 401 did not refuse the worker")
	}
}

func TestAFlushReportsAndGivesBackWhatAnIdleTenantHolds(t *testing.T) {
	var mu sync.Mutex
	l := &ledger{grant: func(r wire.LeaseRequest) wire.LeaseReply {
		mu.Lock()
		defer mu.Unlock()
		return wire.LeaseReply{LedgerEpoch: 1, TTLSeconds: 10, Grants: []wire.Grant{
			{Tenant: "t", Terms: terms(wire.LimitTokensPerMinute), Tokens: 100}}}
	}}
	g, _ := gate(t, l)
	a, err := g.Admit(context.Background(), "t", "m")
	if err != nil {
		t.Fatal(err)
	}
	a.End(&Usage{PromptTokens: 10, CompletionTokens: 5, CachedTokens: -1})
	if err := g.Flush(context.Background()); err != nil { // busy since the last flush
		t.Fatal(err)
	}
	if err := g.Flush(context.Background()); err != nil { // idle now: given back
		t.Fatal(err)
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	last := l.requests[len(l.requests)-1].Tenants[0]
	first := l.requests[len(l.requests)-2].Tenants[0]
	if first.Spent.PromptTokens != 10 || first.Spent.CompletionTokens != 5 || first.ReturnTokens != 0 {
		t.Fatalf("first flush %+v", first)
	}
	if last.ReturnTokens == 0 {
		t.Fatalf("an idle tenant's tokens were not given back: %+v", last)
	}
}

func TestAnotherLedgerEpochDropsWhatWasHeld(t *testing.T) {
	epoch := uint32(1)
	l := &ledger{grant: func(wire.LeaseRequest) wire.LeaseReply {
		return wire.LeaseReply{LedgerEpoch: epoch, TTLSeconds: 10,
			Grants: []wire.Grant{{Tenant: "t", Terms: terms(wire.LimitRequestsPerMinute)}}}
	}}
	g, _ := gate(t, l)
	g.apply(&wire.LeaseReply{LedgerEpoch: 1, TTLSeconds: 10, Grants: []wire.Grant{
		{Tenant: "t", Terms: terms(wire.LimitRequestsPerMinute), Requests: 5}}}, time.Now())
	g.apply(&wire.LeaseReply{LedgerEpoch: 2, TTLSeconds: 10}, time.Now())
	if g.held["t"].requests != 0 {
		t.Fatal("another epoch kept what the old ledger leased")
	}
}

func TestALapsedLeaseHoldsNothing(t *testing.T) {
	g := NewGate(nil, "gw", quiet{})
	g.apply(&wire.LeaseReply{LedgerEpoch: 1, TTLSeconds: 0.001, Grants: []wire.Grant{
		{Tenant: "t", Requests: 3}}}, time.Now().Add(-time.Second))
	g.lapse(g.held["t"])
	if g.held["t"].requests != 0 {
		t.Fatal("a lapsed lease still holds")
	}
}

func TestFnmatchIsPythonsFnmatchcase(t *testing.T) {
	cases := []struct {
		glob, name string
		ok         bool
	}{{"chat-*", "chat-model", true}, {"chat-*", "Chat-model", false}, {"*", "a/b", true},
		{"q?en", "qwen", true}, {"[ab]x", "bx", true}, {"[!ab]x", "bx", false},
		{"[!ab]x", "cx", true}, {"a.b", "aXb", false}, {"[", "[", true}, {"x[", "x[", true}}
	for _, c := range cases {
		if got := fnmatch(c.glob, c.name); got != c.ok {
			t.Errorf("fnmatch(%q, %q) = %v", c.name, c.glob, got)
		}
	}
}

func TestAStreamsUsageIsItsLastUsageEventElseAnEstimate(t *testing.T) {
	tap := NewUsageTap(40)
	tap.Feed([]byte("data: {\"choices\":[]}\n\nda"))
	tap.Feed([]byte("ta: {\"choices\":[]}\n\ndata: [DONE]\n\n"))
	if u := tap.Usage(); !u.Estimated || u.PromptTokens != 10 || u.CompletionTokens != 2 {
		t.Fatalf("estimate %+v", u)
	}
	tap = NewUsageTap(40)
	tap.Feed([]byte("data: {\"usage\": {\"prompt_tokens\": 7, \"completion_tokens\": 2, " +
		"\"prompt_tokens_details\": {\"cached_tokens\": 4}}}\n\ndata: {\"usage\": null}\n\n"))
	if u := tap.Usage(); u.Estimated || u.PromptTokens != 7 || u.CachedTokens != 4 {
		t.Fatalf("reported %+v", u)
	}
	if u := UsageOfBody([]byte(`{"usage": {"prompt_tokens": 1, "completion_tokens": true}}`),
		8); !u.Estimated || u.PromptTokens != 2 {
		t.Fatalf("a bool is no count: %+v", u)
	}
}

func TestTheRouteTableIsAdoptedByEpochAndVersion(t *testing.T) {
	r := NewRoutes("http://unused", "s", "gw-0", quiet{})
	table := wire.RouteTableSnapshot{Epoch: 5, Version: 2, Models: []wire.ModelRoutes{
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
	err := NewRoutes(server.URL, "s", "gw-0", quiet{}).Run(context.Background())
	if !errors.Is(err, ErrRefused) {
		t.Fatalf("got %v", err)
	}
}

func TestAWatchReadsTheTable(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		var watch wire.WatchRequest
		if wire.Loads(body, &watch) != nil || watch.ReaderID != "gw-0" ||
			r.URL.Path != wire.WatchPath {
			w.WriteHeader(400)
			return
		}
		_, _ = w.Write([]byte(`{"epoch": 9, "version": 1, "models": [{"model": "m",
			"mode": "MODE_GPU"}]}`))
	}))
	defer server.Close()
	routes := NewRoutes(server.URL+"/", "s", "gw-0", quiet{})
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	go func() { _ = routes.Run(ctx) }()
	if !routes.First(5*time.Second) || routes.Row("m", "gpu") == nil {
		t.Fatal("no table read")
	}
}
