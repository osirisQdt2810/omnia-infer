package quota

import (
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"
	"time"

	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/core/contracts"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/gateway/link"
)

type quiet struct{}

func (quiet) Warn(string, ...any)  {}
func (quiet) Debug(string, ...any) {}

// ledger is a fake quota ledger: it answers each lease with grant(request) and keeps them.
type ledger struct {
	mu       sync.Mutex
	requests []contracts.LeaseRequest
	grant    func(contracts.LeaseRequest) contracts.LeaseReply
	status   int
}

func (l *ledger) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	body, _ := io.ReadAll(r.Body)
	var request contracts.LeaseRequest
	if err := contracts.Loads(body, &request); err != nil || r.Header.Get("Authorization") !=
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
	_, _ = w.Write(contracts.Dumps(ptr(l.grant(request))))
}

func ptr[T any](v T) *T { return &v }

func gate(t *testing.T, l *ledger) (*Gate, *httptest.Server) {
	t.Helper()
	server := httptest.NewServer(l)
	t.Cleanup(server.Close)
	return NewGate(link.NewLeases(server.URL, "s"), "gw-0", quiet{}), server
}

func terms(limited ...contracts.Limit) *contracts.TenantTerms {
	return &contracts.TenantTerms{Tenant: "t", Limited: limited}
}

func TestATenantIsAdmittedOnlyAgainstWhatItLeased(t *testing.T) {
	granted := 0
	l := &ledger{grant: func(r contracts.LeaseRequest) contracts.LeaseReply {
		g := contracts.Grant{Tenant: "t", Terms: terms(contracts.LimitRequestsPerMinute)}
		if r.Tenants[0].WantRequests > 0 && granted < 2 {
			g.Requests = 1
			granted++
		} else if r.Tenants[0].WantRequests > 0 {
			g.ShortOf, g.RetryAfterSeconds = contracts.LimitRequestsPerMinute, 7
		}
		return contracts.LeaseReply{LedgerEpoch: 3, TTLSeconds: 10, Grants: []contracts.Grant{g}}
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
	if !errors.As(err, &over) || over.Limit != contracts.LimitRequestsPerMinute || over.RetryAfter != 7 {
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
	l := &ledger{grant: func(contracts.LeaseRequest) contracts.LeaseReply {
		return contracts.LeaseReply{LedgerEpoch: 1, TTLSeconds: 10, Grants: []contracts.Grant{
			{Tenant: "t", Terms: &contracts.TenantTerms{Tenant: "t", Models: []string{"chat-*"}}}}}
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
	if !errors.As(err, &over) || over.RetryAfter != 1 || over.Limit != contracts.LimitUnspecified {
		t.Fatalf("got %v", err)
	}
	if over.Error() != "tenant 't' is over its its allowance; try again in 1s" {
		t.Fatal(over.Error()) // Python's own words, its doubled "its" included
	}
}

func TestAFlushReportsAndGivesBackWhatAnIdleTenantHolds(t *testing.T) {
	var mu sync.Mutex
	l := &ledger{grant: func(r contracts.LeaseRequest) contracts.LeaseReply {
		mu.Lock()
		defer mu.Unlock()
		return contracts.LeaseReply{LedgerEpoch: 1, TTLSeconds: 10, Grants: []contracts.Grant{
			{Tenant: "t", Terms: terms(contracts.LimitTokensPerMinute), Tokens: 100}}}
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
	l := &ledger{grant: func(contracts.LeaseRequest) contracts.LeaseReply {
		return contracts.LeaseReply{LedgerEpoch: epoch, TTLSeconds: 10,
			Grants: []contracts.Grant{{Tenant: "t", Terms: terms(contracts.LimitRequestsPerMinute)}}}
	}}
	g, _ := gate(t, l)
	g.apply(&contracts.LeaseReply{LedgerEpoch: 1, TTLSeconds: 10, Grants: []contracts.Grant{
		{Tenant: "t", Terms: terms(contracts.LimitRequestsPerMinute), Requests: 5}}}, time.Now())
	g.apply(&contracts.LeaseReply{LedgerEpoch: 2, TTLSeconds: 10}, time.Now())
	if g.held["t"].requests != 0 {
		t.Fatal("another epoch kept what the old ledger leased")
	}
}

func TestALapsedLeaseHoldsNothing(t *testing.T) {
	g := NewGate(nil, "gw", quiet{})
	g.apply(&contracts.LeaseReply{LedgerEpoch: 1, TTLSeconds: 0.001, Grants: []contracts.Grant{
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
