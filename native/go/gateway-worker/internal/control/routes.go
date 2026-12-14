// Package control is the worker's two links to the supervisor's control listener, each over the
// run's secret: the route table, long-polled (omnia.routing.v1's Watch, routes.go), and the
// quota leases (omnia.quota.v1's Lease) with the gate that admits tenants against them
// (quota.go); and what a reply used (usage.go).
package control

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"sync"
	"time"

	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/wire"
)

// ErrRefused is the supervisor refusing this reader (a 401 or 404 from Watch or Lease).
var ErrRefused = errors.New("the supervisor refuses this worker")

// Logger is where the links say what went wrong.
type Logger interface {
	Warn(format string, args ...any)
	Debug(format string, args ...any)
}

// Routes is the supervisor's route table as the worker holds it: the last table read,
// replaced by one of another epoch or a higher version, read again as soon as it changes (a
// long-poll). A watch that fails is tried again with a backoff, routing on the last table
// meanwhile.
type Routes struct {
	url, auth, readerID string
	client              *http.Client
	log                 Logger

	mu    sync.RWMutex
	table wire.RouteTableSnapshot
	rows  map[[2]string]*wire.ModelRoutes

	first     chan struct{}
	firstOnce sync.Once
}

// The watch's timings, as the Python worker's.
const (
	WatchWait   = 25 * time.Second
	maxBackoff  = time.Second
	idlePause   = 500 * time.Millisecond
	firstBackof = 50 * time.Millisecond
)

// NewRoutes watches controlURL's route table with secret, as readerID.
func NewRoutes(controlURL, secret, readerID string, log Logger) *Routes {
	return &Routes{url: trimSlash(controlURL) + wire.WatchPath, auth: "Bearer " + secret,
		readerID: readerID, log: log, rows: map[[2]string]*wire.ModelRoutes{},
		first: make(chan struct{}),
		client: &http.Client{Timeout: WatchWait + 10*time.Second,
			Transport: &http.Transport{Proxy: nil, MaxIdleConnsPerHost: 2}}}
}

func trimSlash(s string) string {
	for len(s) > 0 && s[len(s)-1] == '/' {
		s = s[:len(s)-1]
	}
	return s
}

// Row is model's row in mode ("cpu" or "gpu"); nil when the table has none.
func (r *Routes) Row(model, mode string) *wire.ModelRoutes {
	r.mu.RLock()
	defer r.mu.RUnlock()
	return r.rows[[2]string{model, mode}]
}

// Adopt holds snapshot if it is of another epoch, or newer; whether it was taken.
func (r *Routes) Adopt(snapshot wire.RouteTableSnapshot) bool {
	r.mu.Lock()
	held := r.table
	if snapshot.Epoch == held.Epoch && snapshot.Version <= held.Version {
		r.mu.Unlock()
		return false
	}
	rows := make(map[[2]string]*wire.ModelRoutes, len(snapshot.Models))
	for i := range snapshot.Models {
		row := &snapshot.Models[i]
		rows[[2]string{row.Model, row.Mode.String()}] = row
	}
	r.table, r.rows = snapshot, rows
	r.mu.Unlock()
	r.firstOnce.Do(func() { close(r.first) })
	return true
}

// First says whether a table was read within d.
func (r *Routes) First(d time.Duration) bool {
	select {
	case <-r.first:
		return true
	default:
	}
	timer := time.NewTimer(d)
	defer timer.Stop()
	select {
	case <-r.first:
		return true
	case <-timer.C:
		return false
	}
}

// Run watches until ctx is done; ErrRefused when the supervisor refuses this reader.
func (r *Routes) Run(ctx context.Context) error {
	backoff := firstBackof
	for {
		r.mu.RLock()
		known := r.table
		r.mu.RUnlock()
		request := wire.Dumps(&wire.WatchRequest{KnownEpoch: known.Epoch,
			KnownVersion: known.Version, WaitSeconds: WatchWait.Seconds(), ReaderID: r.readerID})
		began := time.Now()
		snapshot, err := r.watch(ctx, request)
		if errors.Is(err, ErrRefused) {
			return err
		}
		if err != nil {
			if ctx.Err() != nil {
				return nil
			}
			r.log.Debug("route table watch failed (%v); trying again in %v", err, backoff)
			if !sleep(ctx, backoff) {
				return nil
			}
			backoff = min(backoff*2, maxBackoff)
			continue
		}
		backoff = firstBackof
		if !r.Adopt(snapshot) && time.Since(began) < WatchWait/2 {
			if !sleep(ctx, idlePause) {
				return nil
			}
		}
	}
}

func (r *Routes) watch(ctx context.Context, body []byte) (wire.RouteTableSnapshot, error) {
	var snapshot wire.RouteTableSnapshot
	request, err := http.NewRequestWithContext(ctx, http.MethodPost, r.url,
		bytes.NewReader(body))
	if err != nil {
		return snapshot, err
	}
	request.Header.Set("Authorization", r.auth)
	request.Header.Set("Content-Type", "application/json")
	response, err := r.client.Do(request)
	if err != nil {
		return snapshot, err
	}
	defer response.Body.Close()
	data, err := io.ReadAll(response.Body)
	if err != nil {
		return snapshot, err
	}
	if response.StatusCode == 401 || response.StatusCode == 404 {
		return snapshot, fmt.Errorf("%w: route table reader (%d)", ErrRefused,
			response.StatusCode)
	}
	if response.StatusCode >= 400 {
		return snapshot, fmt.Errorf("the route table answered %d", response.StatusCode)
	}
	err = wire.Loads(data, &snapshot)
	return snapshot, err
}

// sleep waits d, false when ctx ended first.
func sleep(ctx context.Context, d time.Duration) bool {
	timer := time.NewTimer(d)
	defer timer.Stop()
	select {
	case <-timer.C:
		return true
	case <-ctx.Done():
		return false
	}
}
