package wire

// The control listener's two unary contracts the worker calls: omnia.routing.v1's Watch (the
// route table, long-polled) and omnia.quota.v1's Lease.

// WatchPath and LeasePath are where the control listener serves them.
const (
	WatchPath = "/omnia.routing.v1.RouteTable/Watch"
	LeasePath = "/omnia.quota.v1.Quota/Lease"
)

// RouteState is a replica's state in the route table.
type RouteState int32

// The route states.
const (
	RouteUnspecified RouteState = iota
	RouteStarting
	RouteReady
	RouteDraining
)

var routeStateNames = prefixed("ROUTE_STATE_", "UNSPECIFIED", "STARTING", "READY", "DRAINING")

// EnumNames implements Enum.
func (RouteState) EnumNames() []string { return routeStateNames }

// WireMode is a row's mode: "" (unknown), "cpu" or "gpu".
type WireMode int32

var wireModeNames = prefixed("MODE_", "UNSPECIFIED", "CPU", "GPU")
var wireModeValues = []string{"", "cpu", "gpu"}

// EnumNames implements Enum.
func (WireMode) EnumNames() []string { return wireModeNames }

// String is the mode as a request names it.
func (m WireMode) String() string {
	if m < 0 || int(m) >= len(wireModeValues) {
		return ""
	}
	return wireModeValues[m]
}

// RouteProfile is a pool's routing profile: the worker reads only whether there is one.
type RouteProfile struct {
	Filters []string `pj:"filters"`
	Picker  string   `pj:"picker"`
}

// AdmissionLimits is how a pool admits requests.
type AdmissionLimits struct {
	SequenceLimit       uint32  `pj:"sequence_limit"`
	QueueDepth          uint32  `pj:"queue_depth"`
	QueueTimeoutSeconds float64 `pj:"queue_timeout_seconds"`
	LoadWaitSeconds     float64 `pj:"load_wait_seconds"`
	FairQueuing         bool    `pj:"fair_queuing"`
}

// RouteReplica is one run of one replica.
type RouteReplica struct {
	Key           string     `pj:"key"`
	State         RouteState `pj:"state"`
	BaseURL       string     `pj:"base_url"`
	Proxied       bool       `pj:"proxied"`
	KvBlockTokens uint32     `pj:"kv_block_tokens"`
}

// ModelRoutes is one model in one mode.
type ModelRoutes struct {
	Model    string          `pj:"model"`
	Mode     WireMode        `pj:"mode"`
	Kind     string          `pj:"kind"`
	Engine   string          `pj:"engine"`
	Profile  *RouteProfile   `pj:"profile"`
	Limits   AdmissionLimits `pj:"limits"`
	Draining bool            `pj:"draining"`
	Replicas []RouteReplica  `pj:"replicas"`
}

// RouteTableSnapshot is the whole table at one version of one epoch.
type RouteTableSnapshot struct {
	Epoch   uint32        `pj:"epoch"`
	Version uint32        `pj:"version"`
	Models  []ModelRoutes `pj:"models"`
}

// WatchRequest is a reader's long-poll.
type WatchRequest struct {
	KnownEpoch   uint32  `pj:"known_epoch"`
	KnownVersion uint32  `pj:"known_version"`
	WaitSeconds  float64 `pj:"wait_seconds"`
	ReaderID     string  `pj:"reader_id"`
}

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
