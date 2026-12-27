package main

import (
	"context"
	"errors"
	"io"
	"log"
	"net"
	"net/http"
	"sync"
	"time"

	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/core/contracts"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/core/home"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/core/telemetry"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/gateway/api"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/gateway/api/policy"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/gateway/handoff"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/gateway/link"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/gateway/metrics"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/gateway/quota"
)

// discardLog swallows net/http's own error lines (a client's bad request, say): the access
// line and the worker's own lines say what matters.
func discardLog() *log.Logger { return log.New(io.Discard, "", 0) }

// The worker's timings, as the Python worker's.
const (
	firstTable = 5 * time.Second // its first route table must come within this
	lastReport = 5 * time.Second // its last usage report may take this
)

// worker is one gateway worker, put together: its channel to the supervisor, the route table it
// watches, its quota gate under tenancy, its HTTP server on the shared socket.
type worker struct {
	id, channel, control, admin, home string
	listenFD                          int
	secret                            string
	stdout, stderr                    io.Writer
	log                               *telemetry.Logger
}

// run is the worker until drained, or its supervisor gone: its exit code.
func (w *worker) run() int {
	ch, welcome, err := link.Dial(w.channel, w.id, w.secret, Version, w.log)
	if errors.Is(err, link.ErrNotWelcome) {
		return w.failure("gateway "+w.id+": "+err.Error(), "gateway_refused", exitRefused)
	}
	if err != nil {
		return w.failure("gateway "+w.id+": the supervisor cannot be reached: "+err.Error(),
			"gateway_unreachable", exitFailed)
	}
	defer ch.Close()
	// The shared socket is taken first, before this process opens any other: on Windows the
	// supervisor has already put its handle in this process (WSADuplicateSocket), and other
	// sockets opened and closed meanwhile (the route table's watch) were seen to leave that
	// handle unusable; a worker that adopted it late accepted nothing.
	listener, err := handoff.Adopt(w.listenFD, welcome.ListenShare)
	if err != nil {
		return w.failure("gateway "+w.id+": the shared socket cannot be adopted: "+err.Error(),
			"gateway_failed", exitFailed)
	}
	defer listener.Close()
	controlURL := welcome.ControlURL
	if controlURL == "" {
		controlURL = w.control
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	routes := link.NewRoutes(controlURL, w.secret, w.id, w.log)
	watched := make(chan error, 1)
	go func() { watched <- routes.Run(ctx) }()
	select {
	case <-waitFirst(routes):
	case err := <-watched:
		watched <- err
		if errors.Is(err, link.ErrRefused) {
			return w.failure("gateway "+w.id+": no route table within 5s", "gateway_refused",
				exitRefused)
		}
		return w.failure("gateway "+w.id+": no route table within 5s", "gateway_no_table",
			exitFailed)
	case <-time.After(firstTable):
		return w.failure("gateway "+w.id+": no route table within 5s", "gateway_no_table",
			exitFailed)
	}
	return w.serve(ctx, ch, welcome, listener, routes, watched, controlURL)
}

func waitFirst(routes *link.Routes) <-chan struct{} {
	done := make(chan struct{})
	go func() {
		if routes.First(firstTable + time.Second) {
			close(done)
		}
	}()
	return done
}

func (w *worker) serve(ctx context.Context, ch *link.Channel, welcome *contracts.Welcome,
	listener net.Listener, routes *link.Routes, watched chan error, controlURL string) int {
	var gate *quota.Gate
	var leases *link.Leases
	var inFlight func() map[string]int64
	if welcome.Tenancy {
		leases = link.NewLeases(controlURL, w.secret)
		gate = quota.NewGate(leases, w.id, w.log)
		inFlight = gate.InFlight
	}
	m := metrics.NewWorker(w.id, Version, telemetry.CPUSeconds, inFlight)
	if gate != nil {
		gate.OnUsage = func(tenant string, u quota.Usage) {
			m.TenantUsed(tenant, u.PromptTokens, u.CompletionTokens, u.Estimated)
		}
	}
	wait, err := home.LoadWait(w.home)
	if err != nil {
		return w.failure("gateway "+w.id+": "+err.Error(), "config", exitFailed)
	}
	handler := api.New(api.Config{Version: Version, Channel: ch, Routes: routes, Gate: gate,
		Tokens: policy.NewTokens(home.TokensFile(w.home)), Metrics: m, AdminURL: adminURL(welcome,
			w.admin), NodesCA: welcome.NodesCA, DefaultWait: wait, Log: w.log})
	ch.OnMetrics(m.Registry.Families)
	server := &http.Server{Handler: handler, ErrorLog: discardLog(),
		IdleTimeout: 5 * time.Second} // uvicorn's keep-alive timeout
	var flushing sync.WaitGroup
	gateCtx, stopGate := context.WithCancel(ctx)
	if gate != nil {
		flushing.Add(1)
		go func() { defer flushing.Done(); gate.Run(gateCtx) }()
	}
	served := make(chan error, 1)
	go func() { served <- server.Serve(listener) }()
	ch.Ready()

	var shutdown sync.Once
	shut := make(chan struct{})
	stop := func() {
		shutdown.Do(func() {
			go func() {
				// Accept nothing more; connections accepted but silent get 5 s to send their
				// request (net/http's own grace for a new connection); every request begun is
				// answered, streams to their end, with no time limit.
				_ = server.Shutdown(context.Background())
				close(shut)
			}()
		})
	}
	draining := make(chan struct{})
	var drainOnce sync.Once
	ch.OnDrain(func() { drainOnce.Do(func() { close(draining) }) })
	var refused <-chan struct{}
	if leases != nil {
		refused = leases.Refused()
	}
	listenerLost := false
	var watchErr error
	select {
	case <-draining:
	case <-ch.Closed():
	case watchErr = <-watched:
	case <-refused:
	case err := <-served:
		if !errors.Is(err, http.ErrServerClosed) {
			listenerLost = true
			w.log.Error("gateway %s: an accept failed on the shared socket (%v); finishing, "+
				"then exiting %d", w.id, err, exitListenerLost)
		}
	}
	stop()
	<-shut
	ch.Bye(0)
	stopGate()
	flushing.Wait()
	if gate != nil {
		report, cancel := context.WithTimeout(context.Background(), lastReport)
		if err := gate.Flush(report); err != nil {
			w.log.Warn("gateway %s: its last usage report failed; what it spent since the last "+
				"one is not booked: %v", w.id, err)
		}
		cancel()
	}
	switch {
	case listenerLost:
		return w.failure("gateway "+w.id+": an accept failed on the shared socket; it is bound "+
			"again by the supervisor", "gateway_listener_lost", exitListenerLost)
	case errors.Is(watchErr, link.ErrRefused) || isClosed(refused):
		return w.failure("gateway "+w.id+": the supervisor refuses its route table or leases",
			"gateway_refused", exitRefused)
	case watchErr != nil:
		return w.failure("gateway "+w.id+": its route table failed: "+watchErr.Error(),
			"gateway_failed", exitFailed)
	}
	return exitDrained
}

func isClosed(c <-chan struct{}) bool {
	if c == nil {
		return false
	}
	select {
	case <-c:
		return true
	default:
		return false
	}
}

func adminURL(welcome *contracts.Welcome, fallback string) string {
	if welcome.AdminURL != "" {
		return welcome.AdminURL
	}
	return fallback
}
