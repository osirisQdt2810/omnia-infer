package control

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"regexp"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/pyjson"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/wire"
)

// OverQuota is a tenant out of a limit's allowance; RetryAfter seconds until it may be back.
type OverQuota struct {
	Tenant     string
	Limit      wire.Limit
	RetryAfter int64
}

func (e *OverQuota) Error() string {
	what := strings.ReplaceAll(e.Limit.Value(), "_", " ")
	if what == "" {
		what = "its allowance"
	}
	return fmt.Sprintf("tenant %s is over its %s; try again in %ds", pyjson.Repr(e.Tenant), what,
		e.RetryAfter)
}

// ModelNotAllowed is a tenant whose terms do not list the model a request names.
type ModelNotAllowed struct{ Tenant, Model string }

func (e *ModelNotAllowed) Error() string {
	return fmt.Sprintf("tenant %s may not use %s", pyjson.Repr(e.Tenant), pyjson.Repr(e.Model))
}

// Leases is the supervisor's quota ledger over HTTP: POST <control>/omnia.quota.v1.Quota/Lease
// with the run's secret. Refused is set by a 401 or a 404: this worker may not lease.
type Leases struct {
	url, auth string
	client    *http.Client
	refused   chan struct{}
	once      sync.Once
}

// NewLeases leases from controlURL's ledger with secret.
func NewLeases(controlURL, secret string) *Leases {
	return &Leases{url: trimSlash(controlURL) + wire.LeasePath, auth: "Bearer " + secret,
		refused: make(chan struct{}),
		client: &http.Client{Timeout: 5 * time.Second,
			Transport: &http.Transport{Proxy: nil, MaxIdleConnsPerHost: 4}}}
}

// Refused is closed once the supervisor refused this worker's leases.
func (l *Leases) Refused() <-chan struct{} { return l.refused }

// Lease is the ledger's answer to request.
func (l *Leases) Lease(ctx context.Context, request *wire.LeaseRequest) (*wire.LeaseReply,
	error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, l.url,
		bytes.NewReader(wire.Dumps(request)))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Authorization", l.auth)
	req.Header.Set("Content-Type", "application/json")
	response, err := l.client.Do(req)
	if err != nil {
		return nil, err
	}
	defer response.Body.Close()
	data, err := io.ReadAll(response.Body)
	if err != nil {
		return nil, err
	}
	if response.StatusCode == 401 || response.StatusCode == 404 {
		l.once.Do(func() { close(l.refused) })
		return nil, fmt.Errorf("%w: leases (%d)", ErrRefused, response.StatusCode)
	}
	if response.StatusCode >= 400 {
		return nil, fmt.Errorf("the quota ledger answered %d", response.StatusCode)
	}
	var reply wire.LeaseReply
	if err := wire.Loads(data, &reply); err != nil {
		return nil, err
	}
	return &reply, nil
}

// held is what the gate holds of one tenant.
type held struct {
	terms                                *wire.TenantTerms
	requests, tokens, slots, inFlight    int64
	requestsSpent, refunded              int64
	promptTokens, completionTokens, estd int64
	expires                              time.Time // zero: never (no lease yet)
	busy                                 bool
}

func (h *held) spent() wire.Spent {
	return wire.Spent{Requests: u32(h.requestsSpent), Refunded: u32(h.refunded),
		PromptTokens: u32(h.promptTokens), CompletionTokens: u32(h.completionTokens),
		EstimatedTokens: u32(h.estd)}
}

func (h *held) heard(s wire.Spent, sign int64) {
	h.requestsSpent -= sign * int64(s.Requests)
	h.refunded -= sign * int64(s.Refunded)
	h.promptTokens -= sign * int64(s.PromptTokens)
	h.completionTokens -= sign * int64(s.CompletionTokens)
	h.estd -= sign * int64(s.EstimatedTokens)
}

func u32(n int64) uint32 {
	if n < 0 {
		return 0
	}
	if n > math.MaxUint32 {
		return math.MaxUint32
	}
	return uint32(n)
}

// Admission is one request a tenant's allowances let in: End (or Refund) once when it is over.
type Admission struct {
	gate   *Gate
	Tenant string
	Terms  wire.TenantTerms
	slot   bool
	ended  atomic.Bool
}

// End charges what the request used (nil: nothing) and frees its slot.
func (a *Admission) End(usage *Usage) {
	if a.ended.Swap(true) {
		return
	}
	a.gate.end(a.Tenant, usage)
}

// Refund gives the request back (serving refused it), then ends it.
func (a *Admission) Refund() {
	if a.ended.Load() {
		return
	}
	a.gate.mu.Lock()
	a.gate.held[a.Tenant].refunded++
	a.gate.mu.Unlock()
	a.End(nil)
}

// Gate admits a tenant's request against the allowances it holds, leasing more from the
// supervisor's ledger when out (D24): it leases one unit a dimension when it holds none, reports
// what it spent and gives back what it holds idle every second (Run), and drops what it holds
// once a lease's ttl lapses or the ledger's epoch changes. What a request reports spent leaves
// the pending counts before the call goes out, and comes back if the call fails (D24's fix).
type Gate struct {
	source    *Leases
	gatewayID string
	epoch     uint32
	log       Logger
	// OnUsage is told every reply's usage (the tenants' token counter).
	OnUsage func(tenant string, u Usage)

	mu          sync.Mutex // the counts
	held        map[string]*held
	ledgerEpoch uint32
	calls       sync.Mutex // one ledger call at a time
}

// NewGate is a gate on source, as gatewayID.
func NewGate(source *Leases, gatewayID string, log Logger) *Gate {
	var b [4]byte
	_, _ = rand.Read(b[:])
	epoch := binary.BigEndian.Uint32(b[:])%(1<<30-1) + 1
	return &Gate{source: source, gatewayID: gatewayID, epoch: epoch, log: log,
		held: map[string]*held{}}
}

// InFlight is each tenant's requests admitted and not yet ended.
func (g *Gate) InFlight() map[string]int64 {
	g.mu.Lock()
	defer g.mu.Unlock()
	out := make(map[string]int64, len(g.held))
	for tenant, h := range g.held {
		out[tenant] = h.inFlight
	}
	return out
}

func (g *Gate) heldOf(tenant string) *held {
	h := g.held[tenant]
	if h == nil {
		h = &held{}
		g.held[tenant] = h
	}
	return h
}

// Admit lets one of tenant's requests for model in, or refuses it with *ModelNotAllowed or
// *OverQuota.
func (g *Gate) Admit(ctx context.Context, tenant, model string) (*Admission, error) {
	g.mu.Lock()
	h := g.heldOf(tenant)
	g.lapse(h)
	if h.terms != nil && len(wanted(h, h.terms)) == 0 {
		terms, err := allowed(tenant, model, h)
		if err != nil {
			g.mu.Unlock()
			return nil, err
		}
		a := g.charged(tenant, h, terms)
		g.mu.Unlock()
		return a, nil
	}
	g.mu.Unlock()
	g.calls.Lock()
	defer g.calls.Unlock()
	g.mu.Lock()
	g.lapse(h)
	noTerms := h.terms == nil
	slots, spent := h.slots, h.spent()
	g.mu.Unlock()
	if noTerms {
		g.lease(ctx, wire.TenantLease{Tenant: tenant, SlotsHeld: u32(slots), Spent: spent})
	}
	g.mu.Lock()
	terms, err := allowed(tenant, model, h)
	if err != nil {
		g.mu.Unlock()
		return nil, err
	}
	want := wanted(h, &terms)
	var asking wire.TenantLease
	if len(want) > 0 {
		asking = g.asking(tenant, h, want)
	}
	g.mu.Unlock()
	var grant *wire.Grant
	if len(want) > 0 {
		grant = g.lease(ctx, asking)
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	if len(want) > 0 {
		if terms, err = allowed(tenant, model, h); err != nil { // the lease may bring new terms
			return nil, err
		}
		if short := wanted(h, &terms); len(short) > 0 {
			return nil, refuse(tenant, grant, short)
		}
	}
	return g.charged(tenant, h, terms), nil
}

// allowed is tenant's terms, which must let it use model.
func allowed(tenant, model string, h *held) (wire.TenantTerms, error) {
	if h.terms == nil {
		return wire.TenantTerms{}, &OverQuota{Tenant: tenant, Limit: wire.LimitUnspecified,
			RetryAfter: 1}
	}
	if !allows(h.terms, model) {
		return wire.TenantTerms{}, &ModelNotAllowed{Tenant: tenant, Model: model}
	}
	return *h.terms, nil
}

// allows is fnmatch.fnmatchcase of model over the terms' globs (none: every model).
func allows(terms *wire.TenantTerms, model string) bool {
	if len(terms.Models) == 0 {
		return true
	}
	for _, glob := range terms.Models {
		if fnmatch(glob, model) {
			return true
		}
	}
	return false
}

// fnmatch is fnmatch.fnmatchcase(name, glob): "*" any run, "?" one character, "[seq]" and
// "[!seq]" a set, case-sensitive over the whole name ("/" an ordinary character).
func fnmatch(glob, name string) bool {
	re, ok := globCache.Load(glob)
	if !ok {
		compiled, err := regexp.Compile(translate(glob))
		if err != nil {
			return false
		}
		globCache.Store(glob, compiled)
		re = compiled
	}
	return re.(*regexp.Regexp).MatchString(name)
}

var globCache sync.Map

// translate is fnmatch.translate: the glob as an anchored regular expression.
func translate(glob string) string {
	var b strings.Builder
	b.WriteString(`(?s)^`)
	runes := []rune(glob)
	for i := 0; i < len(runes); i++ {
		switch c := runes[i]; c {
		case '*':
			b.WriteString(`.*`)
		case '?':
			b.WriteString(`.`)
		case '[':
			j := i + 1
			if j < len(runes) && runes[j] == '!' {
				j++
			}
			if j < len(runes) && runes[j] == ']' {
				j++
			}
			for j < len(runes) && runes[j] != ']' {
				j++
			}
			if j >= len(runes) {
				b.WriteString(`\[`)
				continue
			}
			set := runes[i+1 : j]
			b.WriteByte('[')
			if len(set) > 0 && set[0] == '!' {
				b.WriteByte('^')
				set = set[1:]
			}
			for _, r := range set {
				if r == '\\' || r == '[' || r == ']' || r == '^' {
					b.WriteByte('\\')
				}
				b.WriteRune(r)
			}
			b.WriteByte(']')
			i = j
		default:
			b.WriteString(regexp.QuoteMeta(string(c)))
		}
	}
	b.WriteString(`$`)
	return b.String()
}

func limited(terms wire.TenantTerms, limit wire.Limit) bool {
	for _, l := range terms.Limited {
		if l == limit {
			return true
		}
	}
	return false
}

// wanted is what it lacks to admit one request, in Python's order: a unit per limited
// dimension it holds none of (the token dimensions together, as TOKENS_PER_MINUTE).
func wanted(h *held, terms *wire.TenantTerms) []wire.Limit {
	var out []wire.Limit
	if limited(*terms, wire.LimitRequestsPerMinute) && h.requests < 1 {
		out = append(out, wire.LimitRequestsPerMinute)
	}
	if (limited(*terms, wire.LimitTokensPerMinute) || limited(*terms, wire.LimitTokensPerDay)) &&
		h.tokens < 1 {
		out = append(out, wire.LimitTokensPerMinute)
	}
	if limited(*terms, wire.LimitConcurrent) && h.slots <= h.inFlight {
		out = append(out, wire.LimitConcurrent)
	}
	return out
}

func (g *Gate) asking(tenant string, h *held, want []wire.Limit) wire.TenantLease {
	lease := wire.TenantLease{Tenant: tenant, SlotsHeld: u32(h.slots), Spent: h.spent()}
	for _, limit := range want {
		switch limit {
		case wire.LimitRequestsPerMinute:
			lease.WantRequests = 1
		case wire.LimitTokensPerMinute:
			lease.WantTokens = 1
		case wire.LimitConcurrent:
			lease.WantSlots = 1
		}
	}
	return lease
}

func refuse(tenant string, grant *wire.Grant, short []wire.Limit) error {
	limit := short[0]
	retry := int64(0)
	if grant != nil {
		if grant.ShortOf != wire.LimitUnspecified {
			limit = grant.ShortOf
		}
		retry = int64(grant.RetryAfterSeconds)
	}
	return &OverQuota{Tenant: tenant, Limit: limit, RetryAfter: max(1, retry)}
}

func (g *Gate) charged(tenant string, h *held, terms wire.TenantTerms) *Admission {
	if limited(terms, wire.LimitRequestsPerMinute) {
		h.requests--
	}
	h.requestsSpent++
	h.inFlight++
	h.busy = true
	return &Admission{gate: g, Tenant: tenant, Terms: terms,
		slot: limited(terms, wire.LimitConcurrent)}
}

func (g *Gate) end(tenant string, usage *Usage) {
	g.mu.Lock()
	h := g.heldOf(tenant)
	h.inFlight--
	if usage != nil {
		h.tokens -= min(h.tokens, usage.Total())
		if usage.Estimated {
			h.estd += usage.Total()
		} else {
			h.promptTokens += usage.PromptTokens
			h.completionTokens += usage.CompletionTokens
		}
	}
	onUsage := g.OnUsage
	g.mu.Unlock()
	if usage != nil && onUsage != nil {
		onUsage(tenant, *usage)
	}
}

// lease is one tenant's lease call (g.calls held); its grant, nil when the ledger could not be
// reached.
func (g *Gate) lease(ctx context.Context, lease wire.TenantLease) *wire.Grant {
	sentAt := time.Now()
	g.mu.Lock()
	g.heldOf(lease.Tenant).heard(lease.Spent, 1)
	g.mu.Unlock()
	reply, err := g.source.Lease(ctx, g.request(lease))
	if err != nil {
		g.mu.Lock()
		g.heldOf(lease.Tenant).heard(lease.Spent, -1)
		g.mu.Unlock()
		g.log.Warn("quota ledger unreachable: %v", err)
		return nil
	}
	return g.apply(reply, sentAt)[lease.Tenant]
}

func (g *Gate) request(leases ...wire.TenantLease) *wire.LeaseRequest {
	return &wire.LeaseRequest{GatewayID: g.gatewayID, GatewayEpoch: g.epoch, Tenants: leases}
}

// apply takes in a reply: another ledger epoch drops everything held first.
func (g *Gate) apply(reply *wire.LeaseReply, sentAt time.Time) map[string]*wire.Grant {
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.ledgerEpoch != 0 && reply.LedgerEpoch != g.ledgerEpoch {
		for _, h := range g.held {
			h.requests, h.tokens, h.slots = 0, 0, 0
		}
	}
	g.ledgerEpoch = reply.LedgerEpoch
	grants := map[string]*wire.Grant{}
	for i := range reply.Grants {
		grant := &reply.Grants[i]
		h := g.heldOf(grant.Tenant)
		if grant.Terms != nil {
			h.terms = grant.Terms
		}
		h.requests += int64(grant.Requests)
		h.tokens += int64(grant.Tokens)
		h.slots += int64(grant.Slots)
		h.expires = sentAt.Add(time.Duration(reply.TTLSeconds * float64(time.Second)))
		grants[grant.Tenant] = grant
	}
	return grants
}

// lapse drops what a lease not renewed in time held (g.mu held).
func (g *Gate) lapse(h *held) {
	if !h.expires.IsZero() && !time.Now().Before(h.expires) {
		h.requests, h.tokens, h.slots = 0, 0, 0
		h.expires = time.Time{}
	}
}

// Flush reports what was spent, gives back slots not in use and the allowances of a tenant
// idle since the last flush; it renews every lease it lists.
func (g *Gate) Flush(ctx context.Context) error {
	g.calls.Lock()
	defer g.calls.Unlock()
	g.mu.Lock()
	var leases []wire.TenantLease
	for tenant, h := range g.held {
		g.lapse(h)
		idle := !h.busy && h.inFlight == 0
		if h.requests == 0 && h.tokens == 0 && h.slots == 0 && h.inFlight == 0 &&
			h.spent() == (wire.Spent{}) {
			continue
		}
		lease := wire.TenantLease{Tenant: tenant, SlotsHeld: u32(h.inFlight), Spent: h.spent()}
		if idle {
			lease.ReturnRequests, lease.ReturnTokens = u32(h.requests), u32(h.tokens)
			h.requests, h.tokens = 0, 0
		}
		h.slots = min(h.slots, h.inFlight)
		h.busy = false
		leases = append(leases, lease)
	}
	if len(leases) == 0 {
		g.mu.Unlock()
		return nil
	}
	for _, lease := range leases {
		g.heldOf(lease.Tenant).heard(lease.Spent, 1)
	}
	g.mu.Unlock()
	sentAt := time.Now()
	reply, err := g.source.Lease(ctx, g.request(leases...))
	if err != nil {
		g.mu.Lock()
		for _, lease := range leases {
			g.heldOf(lease.Tenant).heard(lease.Spent, -1)
		}
		g.mu.Unlock()
		return err
	}
	g.apply(reply, sentAt)
	return nil
}

// Run flushes every second until ctx is done.
func (g *Gate) Run(ctx context.Context) {
	ticker := time.NewTicker(time.Second)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			if err := g.Flush(ctx); err != nil && !errors.Is(err, context.Canceled) {
				g.log.Warn("quota ledger unreachable: %v", err)
			}
		}
	}
}
