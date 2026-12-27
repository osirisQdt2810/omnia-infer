package contracts

// WatchPath is where the control listener serves the route table (omnia.routing.v1's Watch, long-polled).
const WatchPath = "/omnia.routing.v1.RouteTable/Watch"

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
