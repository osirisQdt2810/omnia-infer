package main

import (
	"errors"
	"fmt"
	"log"
	"net/http"
	"os"
	"os/exec"
	"runtime"
	"strings"
	"sync"
	"time"
)

// One run of one replica: its order, its launch, and its process (in a group of its own, so
// stopping it stops every process it started).

const stopGraceSeconds = 10

type Run struct {
	Order      LoadOrder
	Launch     WorkerLaunch
	Generation U32

	mu        sync.Mutex
	cmd       *exec.Cmd
	exited    chan struct{}
	ready     bool
	starting  bool
	cancelled chan struct{}
	cancel    sync.Once
	stopOnce  sync.Once
	stopped   chan struct{}
	stopping  bool // Stop began: a Spawn not yet made starts nothing
}

func NewRun(order LoadOrder, launch WorkerLaunch) *Run {
	return &Run{Order: order, Launch: launch, Generation: order.Generation, starting: true,
		cancelled: make(chan struct{}), stopped: make(chan struct{})}
}

// Cancel: its start, if under way, starts nothing more.
func (r *Run) Cancel() { r.cancel.Do(func() { close(r.cancelled) }) }

func (r *Run) Cancelled() bool {
	select {
	case <-r.cancelled:
		return true
	default:
		return false
	}
}

// Spawn starts its process; its pid. Under the run's lock, so a Stop either finds the process
// or makes this start nothing.
func (r *Run) Spawn() (int, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.stopping || r.Cancelled() {
		return 0, fmt.Errorf("%s was stopped while starting", r.Order.ReplicaID)
	}
	cmd := exec.Command(r.Launch.Argv[0], r.Launch.Argv[1:]...)
	cmd.Env = r.environment()
	cmd.Stdout, cmd.Stderr = os.Stderr, os.Stderr
	ownGroup(cmd)
	if err := cmd.Start(); err != nil {
		return 0, fmt.Errorf("%s could not start: %v", r.Order.ReplicaID, err)
	}
	exited := make(chan struct{})
	go func() { cmd.Wait(); close(exited) }()
	r.cmd, r.exited = cmd, exited
	return cmd.Process.Pid, nil
}

// Fail: its start ended before its process did anything: it is not starting any more.
func (r *Run) Fail() {
	r.mu.Lock()
	r.starting = false
	r.mu.Unlock()
}

// environment: this agent's (its secret already removed), the launch's on top, its library
// folders first on the loader's path.
func (r *Run) environment() []string {
	env := map[string]string{}
	for _, kv := range os.Environ() {
		if k, v, ok := strings.Cut(kv, "="); ok {
			env[k] = v
		}
	}
	for k, v := range r.Launch.Env {
		env[k] = v
	}
	if len(r.Launch.LibraryDirs) > 0 {
		name := map[string]string{"darwin": "DYLD_LIBRARY_PATH", "windows": "PATH"}[runtime.GOOS]
		if name == "" {
			name = "LD_LIBRARY_PATH"
		}
		parts := append([]string{}, r.Launch.LibraryDirs...)
		if old := env[name]; old != "" {
			parts = append(parts, old)
		}
		env[name] = strings.Join(parts, string(os.PathListSeparator))
	}
	out := make([]string, 0, len(env))
	for k, v := range env {
		out = append(out, k+"="+v)
	}
	return out
}

// AwaitReady waits until its health path answers 200 within ready_timeout_seconds; an error
// when it exits first, is cancelled, or the time runs out.
func (r *Run) AwaitReady() error {
	defer func() { r.mu.Lock(); r.starting = false; r.mu.Unlock() }()
	url := fmt.Sprintf("http://127.0.0.1:%d%s", uint32(r.Order.Port), r.Launch.HealthPath)
	client := &http.Client{Timeout: time.Second, Transport: &http.Transport{Proxy: nil}}
	deadline := time.Now().Add(seconds(float64(r.Launch.ReadyTimeoutSeconds)))
	for time.Now().Before(deadline) {
		select {
		case <-r.exited:
			return fmt.Errorf("%s exited while starting (code %d)", r.Order.ReplicaID, r.cmd.ProcessState.ExitCode())
		case <-r.cancelled:
			return fmt.Errorf("%s was stopped while starting", r.Order.ReplicaID)
		default:
		}
		if response, err := client.Get(url); err == nil {
			response.Body.Close()
			if response.StatusCode == 200 {
				r.mu.Lock()
				r.ready = true
				r.mu.Unlock()
				return nil
			}
		}
		time.Sleep(100 * time.Millisecond)
	}
	return errors.New(r.Order.ReplicaID + " was not healthy in time")
}

// Stop ends its process tree and returns once nothing of it is left.
func (r *Run) Stop(reason string) {
	r.stopOnce.Do(func() {
		defer close(r.stopped)
		r.mu.Lock()
		r.stopping = true
		cmd, exited := r.cmd, r.exited
		r.ready, r.starting = false, false
		r.mu.Unlock()
		if cmd == nil {
			return
		}
		log.Printf("agent: stopping %s (%s)", r.Order.ReplicaID, reason)
		terminateGroup(cmd)
		select {
		case <-exited:
		case <-time.After(stopGraceSeconds * time.Second):
			killGroup(cmd)
			<-exited
		}
		killGroup(cmd) // what it left behind in its group
	})
	<-r.stopped
}

// Alive: its process runs, or it is still starting.
func (r *Run) Alive() bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.starting && !r.Cancelled() {
		return true
	}
	if r.exited == nil {
		return false
	}
	select {
	case <-r.exited:
		return false
	default:
		return true
	}
}

func (r *Run) Starting() bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.starting
}

// Report: the run as a snapshot shows it; false once nothing of it runs.
func (r *Run) Report() (ReplicaReport, bool) {
	r.mu.Lock()
	starting, ready, cmd, exited := r.starting, r.ready, r.cmd, r.exited
	r.mu.Unlock()
	if exited != nil {
		select {
		case <-exited:
			return ReplicaReport{}, false
		default:
		}
	}
	state := "REPLICA_STATE_STARTING"
	switch {
	case ready:
		state = "REPLICA_STATE_READY"
	case !starting:
		return ReplicaReport{}, false
	}
	report := ReplicaReport{ReplicaID: r.Order.ReplicaID, Model: r.Order.Model, State: state,
		Device: r.Order.Device, OffloadFraction: r.Order.OffloadFraction, Port: r.Order.Port,
		Generation: r.Generation}
	if cmd != nil && cmd.Process != nil {
		report.PID = U32(cmd.Process.Pid)
	}
	return report, true
}
