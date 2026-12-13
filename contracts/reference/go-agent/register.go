package main

import (
	"bytes"
	"context"
	"crypto/tls"
	"crypto/x509"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"sync"
	"time"
)

// The messages of omnia.agent.v1 this agent reads and writes, as proto3 JSON: proto field
// names, zero values left out (omitempty), unknown fields ignored, enums by name.

type Device struct {
	Backend        string            `json:"backend,omitempty"`
	Index          U32               `json:"index,omitempty"`
	Name           string            `json:"name,omitempty"`
	MemoryTotalMiB U32               `json:"memory_total_mib,omitempty"`
	MemoryUsedMiB  U32               `json:"memory_used_mib,omitempty"`
	UtilizationPct U32               `json:"utilization_pct,omitempty"`
	HasComputeApps bool              `json:"has_compute_apps,omitempty"`
	Env            map[string]string `json:"env,omitempty"`
	Exclusive      bool              `json:"exclusive,omitempty"`
	OwnersKnown    bool              `json:"owners_known,omitempty"`
	OwnApps        U32               `json:"own_apps,omitempty"`
	ForeignApps    U32               `json:"foreign_apps,omitempty"`
	Node           string            `json:"node,omitempty"`
}

// ID is the device's id as the coordinator names it: <backend>:<index> (a node's, with its
// node in front, which an agent never sets).
func (d Device) ID() string { return fmt.Sprintf("%s:%d", d.Backend, uint32(d.Index)) }

type Eligibility struct {
	Eligible bool   `json:"eligible,omitempty"`
	Code     string `json:"code,omitempty"`
	Detail   string `json:"detail,omitempty"`
}

type DeviceReport struct {
	Device      *Device      `json:"device,omitempty"`
	Eligibility *Eligibility `json:"eligibility,omitempty"`
}

type SliceReport struct {
	Name    string         `json:"name,omitempty"`
	Devices []DeviceReport `json:"devices,omitempty"`
}

type ReplicaReport struct {
	ReplicaID       string  `json:"replica_id,omitempty"`
	Model           string  `json:"model,omitempty"`
	State           string  `json:"state,omitempty"`
	Device          *Device `json:"device,omitempty"`
	OffloadFraction F64     `json:"offload_fraction,omitempty"`
	Port            U32     `json:"port,omitempty"`
	IdleSeconds     F64     `json:"idle_seconds,omitempty"`
	Generation      U32     `json:"generation,omitempty"`
	PID             U32     `json:"pid,omitempty"`
}

type Snapshot struct {
	Slices   []SliceReport   `json:"slices,omitempty"`
	Replicas []ReplicaReport `json:"replicas,omitempty"`
	Draining bool            `json:"draining,omitempty"`
}

type Registration struct {
	AgentID      string    `json:"agent_id,omitempty"`
	AgentVersion string    `json:"agent_version,omitempty"`
	PID          U32       `json:"pid,omitempty"`
	Snapshot     *Snapshot `json:"snapshot,omitempty"`
	DataURL      string    `json:"data_url,omitempty"`
	Platform     string    `json:"platform,omitempty"`
}

type Lease struct {
	Epoch            U32    `json:"epoch,omitempty"`
	LeaseSeconds     F64    `json:"lease_seconds,omitempty"`
	HeartbeatSeconds F64    `json:"heartbeat_seconds,omitempty"`
	PollSeconds      F64    `json:"poll_seconds,omitempty"`
	DataToken        string `json:"data_token,omitempty"`
}

type AgentEvent struct {
	Kind       string `json:"kind,omitempty"`
	ReplicaID  string `json:"replica_id,omitempty"`
	Generation U32    `json:"generation,omitempty"`
	PID        U32    `json:"pid,omitempty"`
	ReasonCode string `json:"reason_code,omitempty"`
	Detail     string `json:"detail,omitempty"`
}

type Report struct {
	AgentID  string       `json:"agent_id,omitempty"`
	Epoch    U32          `json:"epoch,omitempty"`
	Events   []AgentEvent `json:"events,omitempty"`
	Snapshot *Snapshot    `json:"snapshot,omitempty"`
}

type Beat struct {
	Reregister bool `json:"reregister,omitempty"`
}

type WorkerLaunch struct {
	Argv                []string          `json:"argv,omitempty"`
	Env                 map[string]string `json:"env,omitempty"`
	HealthPath          string            `json:"health_path,omitempty"`
	ReadyTimeoutSeconds F64               `json:"ready_timeout_seconds,omitempty"`
	LibraryDirs         []string          `json:"library_dirs,omitempty"`
	DeviceMiB           U32               `json:"device_mib,omitempty"`
	HostMiB             U32               `json:"host_mib,omitempty"`
}

type LoadOrder struct {
	ReplicaID       string  `json:"replica_id,omitempty"`
	Device          *Device `json:"device,omitempty"`
	OffloadFraction F64     `json:"offload_fraction,omitempty"`
	Model           string  `json:"model,omitempty"`
	Generation      U32     `json:"generation,omitempty"`
	Port            U32     `json:"port,omitempty"`
}

type PlaceCommand struct {
	Order  *LoadOrder    `json:"order,omitempty"`
	Launch *WorkerLaunch `json:"launch,omitempty"`
}

type UnloadCommand struct {
	ReplicaID  string `json:"replica_id,omitempty"`
	Generation U32    `json:"generation,omitempty"`
	Reason     string `json:"reason,omitempty"`
}

type Command struct {
	CommandID U32            `json:"command_id,omitempty"`
	Place     *PlaceCommand  `json:"place,omitempty"`
	Unload    *UnloadCommand `json:"unload,omitempty"`
}

type CommandPoll struct {
	AgentID string `json:"agent_id,omitempty"`
	Epoch   U32    `json:"epoch,omitempty"`
	Acked   U32    `json:"acked,omitempty"`
}

type CommandBatch struct {
	Commands   []Command `json:"commands,omitempty"`
	Reregister bool      `json:"reregister,omitempty"`
}

// errRefused: the coordinator will never take this agent (401, 403, 404); errDown: no answer.
var (
	errRefused = errors.New("refused")
	errDown    = errors.New("the coordinator is out of reach")
)

// Link reaches the coordinator's control listener on the Connect paths, the secret as a
// bearer token.
type Link struct {
	base   string
	client *http.Client
	mu     sync.Mutex
	secret string
}

func NewLink(base, secret, caFile string) (*Link, error) {
	transport := &http.Transport{Proxy: nil, MaxIdleConnsPerHost: 4}
	if caFile != "" {
		pem, err := os.ReadFile(caFile)
		if err != nil {
			return nil, err
		}
		pool := x509.NewCertPool()
		if !pool.AppendCertsFromPEM(pem) {
			return nil, fmt.Errorf("%s holds no certificate", caFile)
		}
		transport.TLSClientConfig = &tls.Config{RootCAs: pool, MinVersion: tls.VersionTLS12}
	}
	// Never follow a redirect: the bearer token would go with it, perhaps over plain HTTP.
	client := &http.Client{Transport: transport, CheckRedirect: func(*http.Request, []*http.Request) error {
		return http.ErrUseLastResponse
	}}
	return &Link{base: strings.TrimRight(base, "/"), client: client, secret: secret}, nil
}

// Secret is the token calls are sent with now.
func (l *Link) Secret() string {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.secret
}

func (l *Link) Authorise(secret string) {
	l.mu.Lock()
	l.secret = secret
	l.mu.Unlock()
}

// Call posts body to the method's path and reads the answer into out, within timeout (and
// while ctx lasts).
func (l *Link) Call(ctx context.Context, method string, body, out any, timeout time.Duration) error {
	data, err := json.Marshal(body)
	if err != nil {
		return err
	}
	ctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	request, err := http.NewRequestWithContext(ctx, http.MethodPost,
		l.base+"/omnia.agent.v1.AgentControl/"+method, bytes.NewReader(data))
	if err != nil {
		return err
	}
	l.mu.Lock()
	request.Header.Set("Authorization", "Bearer "+l.secret)
	l.mu.Unlock()
	request.Header.Set("Content-Type", "application/json")
	response, err := l.client.Do(request)
	if err != nil {
		return fmt.Errorf("%w: %v", errDown, err)
	}
	defer response.Body.Close()
	answer, err := io.ReadAll(io.LimitReader(response.Body, 16<<20))
	if err != nil {
		return fmt.Errorf("%w: %v", errDown, err)
	}
	switch {
	case response.StatusCode == 401 || response.StatusCode == 403 || response.StatusCode == 404:
		return fmt.Errorf("%w: %d", errRefused, response.StatusCode)
	case response.StatusCode != 200:
		return fmt.Errorf("%w: %d", errDown, response.StatusCode)
	}
	if err := decodeWire(answer, out); err != nil {
		return fmt.Errorf("%w: a malformed answer: %v", errDown, err)
	}
	return nil
}
