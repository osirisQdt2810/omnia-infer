package contracts

// LeasePath is where the control listener serves the quota ledger (omnia.quota.v1's Lease).
const LeasePath = "/omnia.quota.v1.Quota/Lease"

// Priority is a tenant's priority class.
type Priority int32

var priorityNames = prefixed("PRIORITY_", "UNSPECIFIED", "HIGH", "NORMAL", "LOW")

// EnumNames implements Enum.
func (Priority) EnumNames() []string { return priorityNames }

// Rank is 0 for high, 1 for normal (and unspecified), 2 for low.
func (p Priority) Rank() uint32 {
	switch p {
	case 1:
		return 0
	case 3:
		return 2
	}
	return 1
}

// Limit is one dimension a tenant may be limited in.
type Limit int32

// The limits.
const (
	LimitUnspecified Limit = iota
	LimitRequestsPerMinute
	LimitTokensPerMinute
	LimitTokensPerDay
	LimitConcurrent
)

var limitNames = prefixed("LIMIT_", "UNSPECIFIED", "REQUESTS_PER_MINUTE", "TOKENS_PER_MINUTE",
	"TOKENS_PER_DAY", "CONCURRENT")
var limitValues = []string{"", "requests_per_minute", "tokens_per_minute", "tokens_per_day",
	"concurrent"}

// EnumNames implements Enum.
func (Limit) EnumNames() []string { return limitNames }

// Value is the limit's name as a config writes it ("" unspecified).
func (l Limit) Value() string {
	if l < 0 || int(l) >= len(limitValues) {
		return ""
	}
	return limitValues[l]
}

// TenantTerms is what a gateway knows of a tenant: never the numbers.
type TenantTerms struct {
	Tenant   string   `pj:"tenant"`
	Weight   float64  `pj:"weight"`
	Priority Priority `pj:"priority"`
	Models   []string `pj:"models"`
	Limited  []Limit  `pj:"limited"`
}

// Spent is what a gateway spent of a tenant's allowances since its last call.
type Spent struct {
	Requests         uint32 `pj:"requests"`
	Refunded         uint32 `pj:"refunded"`
	PromptTokens     uint32 `pj:"prompt_tokens"`
	CompletionTokens uint32 `pj:"completion_tokens"`
	EstimatedTokens  uint32 `pj:"estimated_tokens"`
}

// TenantLease is one tenant's part of a lease call.
type TenantLease struct {
	Tenant         string `pj:"tenant"`
	WantRequests   uint32 `pj:"want_requests"`
	WantTokens     uint32 `pj:"want_tokens"`
	WantSlots      uint32 `pj:"want_slots"`
	SlotsHeld      uint32 `pj:"slots_held"`
	Spent          Spent  `pj:"spent"`
	ReturnRequests uint32 `pj:"return_requests"`
	ReturnTokens   uint32 `pj:"return_tokens"`
}

// LeaseRequest is one lease call.
type LeaseRequest struct {
	GatewayID    string        `pj:"gateway_id"`
	GatewayEpoch uint32        `pj:"gateway_epoch"`
	Tenants      []TenantLease `pj:"tenants"`
}

// Grant is what the ledger grants one tenant.
type Grant struct {
	Tenant            string       `pj:"tenant"`
	Terms             *TenantTerms `pj:"terms"`
	Requests          uint32       `pj:"requests"`
	Tokens            uint32       `pj:"tokens"`
	Slots             uint32       `pj:"slots"`
	ShortOf           Limit        `pj:"short_of"`
	RetryAfterSeconds uint32       `pj:"retry_after_seconds"`
}

// LeaseReply is the ledger's answer.
type LeaseReply struct {
	LedgerEpoch uint32  `pj:"ledger_epoch"`
	TTLSeconds  float64 `pj:"ttl_seconds"`
	Grants      []Grant `pj:"grants"`
}
