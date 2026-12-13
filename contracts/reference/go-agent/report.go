package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"net"
	"os"
	"os/exec"
	"os/signal"
	"runtime"
	"strings"
	"sync"
	"syscall"
	"time"
)

// The agent's life on the protocol (PROCESS.md, Liveness): register with a snapshot, report on
// one ordered stream (queued events, then a snapshot taken after them) every heartbeat and at
// once when an event is queued, long-poll for commands; register again when told to; when the
// coordinator has not answered for 3 leases, unload everything and exit 0 (a node agent keeps
// registering instead). Stopped, it drains first (with --drain-seconds), then unloads.

const orphanLeases = 3

type Agent struct {
	o       *Options
	link    *Link
	secret  string
	devices []Device // its own, as --fake-devices lists them (read again at each look)

	mu          sync.Mutex
	lease       Lease
	acked       uint32
	events      []AgentEvent
	book        map[string]*Run // replica id -> its current run
	current     map[string]bool // replica ids placed in this epoch
	lastContact time.Time
	draining    bool
	dataURL     string

	sendNow  chan struct{}
	stopping chan struct{}
	stopOnce sync.Once
}

func NewAgent(o *Options, secret string) (*Agent, error) {
	link, err := NewLink(o.Coordinator, secret, o.CA)
	if err != nil {
		return nil, err
	}
	return &Agent{o: o, link: link, secret: secret, book: map[string]*Run{},
		current: map[string]bool{}, lease: Lease{LeaseSeconds: 5, HeartbeatSeconds: 1, PollSeconds: 2},
		sendNow: make(chan struct{}, 1), stopping: make(chan struct{})}, nil
}

func seconds(s float64) time.Duration { return time.Duration(s * float64(time.Second)) }

func (a *Agent) stop() { a.stopOnce.Do(func() { close(a.stopping) }) }

func (a *Agent) stopped() bool {
	select {
	case <-a.stopping:
		return true
	default:
		return false
	}
}

// Run is the agent until it stops; its exit code.
func (a *Agent) Run() int {
	signals := make(chan os.Signal, 2)
	signal.Notify(signals, stopSignals()...)
	go a.onSignals(signals)
	if a.o.Remote() {
		proxy, err := StartProxy(a)
		if err != nil {
			log.Printf("agent: %s cannot be listened on: %v", a.o.DataListen, err)
			return exitFailed
		}
		defer proxy.Close()
		a.dataURL = proxy.Advertised()
	}
	a.contact()
	code := exitStopped
	pause := 500 * time.Millisecond
	for !a.stopped() {
		lease, err := a.register()
		if errors.Is(err, errRefused) {
			log.Printf("agent: the coordinator refused this agent: %v", err)
			code = exitRefused
			break
		}
		if err != nil { // cut off for 3 leases
			if !a.o.Remote() {
				break
			}
			a.unloadAll("the coordinator is out of reach")
			a.wait(pause)
			pause = min(pause*2, 10*time.Second)
			a.contact() // a node agent keeps trying, each pause twice the last
			continue
		}
		pause = 500 * time.Millisecond
		if a.serve(lease) == exitRefused {
			code = exitRefused
			break
		}
	}
	a.unloadAll("the agent is stopping")
	return code
}

func (a *Agent) onSignals(signals chan os.Signal) {
	<-signals
	a.mu.Lock()
	drain := a.o.DrainSeconds > 0
	a.draining = drain
	a.mu.Unlock()
	if !drain {
		a.stop()
		return
	}
	log.Printf("agent: draining; stopping once no replica runs, or in %.0fs", a.o.DrainSeconds)
	a.wake()
	go a.drain(time.Now().Add(seconds(a.o.DrainSeconds)))
	<-signals // a second signal: at once
	a.stop()
}

// drain stops the agent once it runs nothing, its deadline passes, or the coordinator has not
// answered for a lease.
func (a *Agent) drain(deadline time.Time) {
	for !a.stopped() {
		a.mu.Lock()
		busy := false
		for _, run := range a.book {
			busy = busy || run.Alive()
		}
		cutOff := time.Since(a.lastContact) > seconds(a.lease.LeaseSeconds)
		a.mu.Unlock()
		if !busy || time.Now().After(deadline) || cutOff {
			break
		}
		time.Sleep(250 * time.Millisecond)
	}
	a.stop()
}

func (a *Agent) wait(d time.Duration) {
	select {
	case <-a.stopping:
	case <-time.After(d):
	}
}

func (a *Agent) wake() {
	select {
	case a.sendNow <- struct{}{}:
	default:
	}
}

func (a *Agent) contact() {
	a.mu.Lock()
	a.lastContact = time.Now()
	a.mu.Unlock()
}

func (a *Agent) cutOff() bool {
	a.mu.Lock()
	defer a.mu.Unlock()
	return time.Since(a.lastContact) > seconds(orphanLeases*a.lease.LeaseSeconds)
}

// call makes one call; refused, once more with the token read again if it changed.
func (a *Agent) call(method string, body, out any, timeout time.Duration) error {
	err := a.link.Call(method, body, out, timeout)
	if errors.Is(err, errRefused) && a.o.TokenFile != "" {
		if fresh := readToken(a.o.TokenFile); fresh != "" && fresh != a.secret {
			a.secret = fresh
			a.link.Authorise(fresh)
			return a.link.Call(method, body, out, timeout)
		}
	}
	return err
}

// register registers with a fresh snapshot, retrying while out of reach; errRefused, or an
// error once cut off (or stopped).
func (a *Agent) register() (Lease, error) {
	for !a.stopped() {
		if a.cutOff() {
			return Lease{}, errDown
		}
		if a.o.TokenFile != "" {
			if fresh := readToken(a.o.TokenFile); fresh != "" && fresh != a.secret {
				a.secret = fresh
				a.link.Authorise(fresh)
			}
		}
		registration := Registration{AgentID: a.o.AgentID, AgentVersion: Version,
			PID: uint32(os.Getpid()), Snapshot: a.snapshot()}
		if a.o.Remote() {
			registration.DataURL, registration.Platform = a.dataURL, platform()
		}
		var lease Lease
		err := a.call("Register", registration, &lease, seconds(a.lease.LeaseSeconds))
		if errors.Is(err, errRefused) {
			return Lease{}, err
		}
		if err != nil {
			a.wait(500 * time.Millisecond)
			continue
		}
		a.mu.Lock()
		a.lastContact = time.Now()
		a.lease, a.acked, a.events = lease, 0, nil
		a.current = map[string]bool{} // a new epoch: older entries never make an order a duplicate
		for id, run := range a.book {
			if !run.Alive() && !run.Starting() {
				delete(a.book, id)
			}
		}
		a.mu.Unlock()
		log.Printf("agent: registered as %s (epoch %d)", a.o.AgentID, lease.Epoch)
		return lease, nil
	}
	return Lease{}, errDown
}

// serve reports and polls until told to register again, stopped, cut off or refused.
func (a *Agent) serve(lease Lease) int {
	done := make(chan struct{})
	ended := make(chan error, 2)
	go func() { ended <- a.sending(lease, done) }()
	go func() { ended <- a.polling(lease, done) }()
	var err error
	select {
	case <-a.stopping:
	case err = <-ended:
	}
	close(done)
	if errors.Is(err, errRefused) {
		log.Printf("agent: refused: %v", err)
		return exitRefused
	}
	return exitStopped
}

var errReregister = errors.New("told to register again")

func (a *Agent) sending(lease Lease, done chan struct{}) error {
	beat := seconds(lease.HeartbeatSeconds)
	for {
		select {
		case <-done:
			return nil
		case <-a.sendNow:
		case <-time.After(beat):
		}
		a.mu.Lock()
		events := a.events
		a.events = nil
		a.mu.Unlock()
		var answer Beat
		err := a.call("Report", Report{AgentID: a.o.AgentID, Epoch: lease.Epoch, Events: events,
			Snapshot: a.snapshot()}, &answer, seconds(lease.LeaseSeconds))
		if err != nil {
			a.mu.Lock()
			a.events = append(events, a.events...) // sent again first, in order
			a.mu.Unlock()
			if errors.Is(err, errRefused) {
				return err
			}
			if a.cutOff() {
				return errDown
			}
			continue
		}
		a.contact()
		if answer.Reregister {
			return errReregister
		}
	}
}

func (a *Agent) polling(lease Lease, done chan struct{}) error {
	for {
		select {
		case <-done:
			return nil
		default:
		}
		a.mu.Lock()
		poll := CommandPoll{AgentID: a.o.AgentID, Epoch: lease.Epoch, Acked: a.acked}
		a.mu.Unlock()
		var batch CommandBatch
		err := a.call("PollCommands", poll, &batch, seconds(lease.PollSeconds+lease.LeaseSeconds))
		if err != nil {
			if errors.Is(err, errRefused) {
				return err
			}
			if a.cutOff() {
				return errDown
			}
			a.wait(500 * time.Millisecond)
			continue
		}
		a.contact()
		if batch.Reregister {
			return errReregister
		}
		for _, command := range batch.Commands {
			a.mu.Lock()
			if command.CommandID <= a.acked {
				a.mu.Unlock()
				continue // at least once: already carried out
			}
			a.acked = command.CommandID
			a.mu.Unlock()
			switch {
			case command.Place != nil:
				a.place(command.Place)
			case command.Unload != nil:
				go a.unload(*command.Unload)
			}
		}
	}
}

func (a *Agent) emit(event AgentEvent) {
	a.mu.Lock()
	a.events = append(a.events, event)
	a.mu.Unlock()
	a.wake()
}

// --- what it has ----------------------------------------------------------------------------

// readDevices: its devices of slice, as --fake-devices lists them (of that slice's backend
// when it owns several), limited to --device when given.
func (a *Agent) readDevices(slice string) []Device {
	if a.o.FakeDevices == "" {
		return nil
	}
	data, err := os.ReadFile(a.o.FakeDevices)
	if err != nil {
		return nil
	}
	var listed []Device
	if json.Unmarshal(data, &listed) != nil {
		return nil
	}
	var mine []Device
	for _, d := range listed {
		if len(a.o.Slices) > 1 && d.Backend != slice {
			continue
		}
		if len(a.o.Devices) > 0 && slice != "cpu" && !contains(a.o.Devices, int(d.Index)) {
			continue
		}
		mine = append(mine, d)
	}
	return mine
}

func contains(xs []int, x int) bool {
	for _, y := range xs {
		if x == y {
			return true
		}
	}
	return false
}

// eligibility: whether a new model may start on d, as PROCESS.md's [devices] exclusive says.
func eligibility(d Device) Eligibility {
	switch {
	case !d.OwnersKnown:
		return Eligibility{true, "ELIGIBILITY_CODE_UNSEEN", "this backend does not show who uses the device"}
	case d.ForeignApps > 0:
		return Eligibility{false, "ELIGIBILITY_CODE_FOREIGN", "another user computes on it"}
	case d.OwnApps > 0:
		return Eligibility{true, "ELIGIBILITY_CODE_OURS", "only this user's processes compute on it"}
	}
	return Eligibility{true, "ELIGIBILITY_CODE_IDLE", "nothing computes on it"}
}

func (a *Agent) snapshot() *Snapshot {
	s := &Snapshot{}
	for _, name := range a.o.Slices {
		report := SliceReport{Name: name}
		for _, d := range a.readDevices(name) {
			device, e := d, eligibility(d)
			report.Devices = append(report.Devices, DeviceReport{&device, &e})
		}
		s.Slices = append(s.Slices, report)
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	for _, run := range a.book {
		if report, ok := run.Report(); ok {
			s.Replicas = append(s.Replicas, report)
		}
	}
	s.Draining = a.draining
	return s
}

// platform: <os>/<accelerator>, as a coordinator compares a node's with its own.
func platform() string {
	name := map[string]string{"darwin": "macos"}[runtime.GOOS]
	if name == "" {
		name = runtime.GOOS
	}
	accelerator := "cpu"
	if out, err := exec.Command("nvidia-smi", "-L").Output(); err == nil &&
		strings.Contains(string(out), "GPU ") {
		accelerator = "cuda"
	} else if runtime.GOOS == "darwin" && runtime.GOARCH == "arm64" {
		accelerator = "metal"
	}
	return name + "/" + accelerator
}

// portFree: whether 127.0.0.1:port can be listened on now.
func portFree(port uint32) bool {
	listener, err := net.Listen("tcp", fmt.Sprintf("127.0.0.1:%d", port))
	if err != nil {
		return false
	}
	listener.Close()
	return true
}

var _ = syscall.SIGTERM
