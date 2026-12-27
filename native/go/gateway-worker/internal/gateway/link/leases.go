package link

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"net/http"
	"sync"
	"time"

	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/core/contracts"
)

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
	return &Leases{url: trimSlash(controlURL) + contracts.LeasePath, auth: "Bearer " + secret,
		refused: make(chan struct{}),
		client: &http.Client{Timeout: 5 * time.Second,
			Transport: &http.Transport{Proxy: nil, MaxIdleConnsPerHost: 4}}}
}

// Refused is closed once the supervisor refused this worker's leases.
func (l *Leases) Refused() <-chan struct{} { return l.refused }

// Lease is the ledger's answer to request.
func (l *Leases) Lease(ctx context.Context, request *contracts.LeaseRequest) (*contracts.LeaseReply,
	error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, l.url,
		bytes.NewReader(contracts.Dumps(request)))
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
	var reply contracts.LeaseReply
	if err := contracts.Loads(data, &reply); err != nil {
		return nil, err
	}
	return &reply, nil
}
