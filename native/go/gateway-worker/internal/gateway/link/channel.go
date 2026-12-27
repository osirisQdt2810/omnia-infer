// Package link is the worker's lines to its supervisor: the channel (this file), the route table it watches
// (routes.go), the quota leases (leases.go) and the relay of every request it does not serve (relay.go).
//
// The channel is the worker's end of the gateway channel (omnia.gateway.v1, D30): one
// loopback stream to the supervisor, opened with Hello and Welcome, carrying every call of the
// worker's requests at once, each answered by its call id in any order.
//
// A call whose client went away is cancelled at the supervisor too (Cancel); a grant that
// arrives for a call already gone is released at once (UNSENT). Pings are answered, metrics
// pulls answered from the worker's registry, Drain passed on. Once the stream ends every call
// waiting fails with ErrLost, and what is said after that is dropped (the supervisor has
// released everything of this worker already).
package link

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"os"
	"sync"
	"time"

	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/core/contracts"
)

// ErrLost is the supervisor's stream ending before a call was answered.
var ErrLost = errors.New("the supervisor is gone")

// ErrNotWelcome is the supervisor closing the stream instead of welcoming this worker (a wrong
// secret, protocol or version).
var ErrNotWelcome = errors.New("the supervisor did not welcome this gateway worker (a wrong " +
	"secret, protocol or version)")

// WelcomeTimeout is how long the supervisor may take to welcome the worker.
const WelcomeTimeout = 10 * time.Second

// Channel is the worker's stream to its supervisor.
type Channel struct {
	conn net.Conn
	log  Logger

	// Writes are queued and written by one goroutine, many frames at a time.
	wmu     sync.Mutex
	queued  []byte
	writing bool
	wake    chan struct{}

	mu      sync.Mutex
	call    uint32
	pending map[uint32]chan any
	onDrain []func()
	drained bool
	metrics func() []contracts.MetricFamily

	closed    chan struct{}
	closeOnce sync.Once
}

// Dial opens the stream to addr (host:port) and says hello.
//
// It returns ErrNotWelcome when the supervisor closes the stream instead of welcoming it, and the
// dial's own error when it cannot be reached.
func Dial(addr, workerID, secret, version string, log Logger) (*Channel, *contracts.Welcome, error) {
	conn, err := net.Dial("tcp", addr)
	if err != nil {
		return nil, nil, err
	}
	if tcp, ok := conn.(*net.TCPConn); ok {
		_ = tcp.SetNoDelay(true)
	}
	hello := &contracts.Hello{WorkerID: workerID, Pid: uint32(os.Getpid()), Version: version,
		Protocol: contracts.Protocol, Secret: secret}
	framed, _ := contracts.Frame(contracts.DumpFrame(hello))
	if _, err := conn.Write(framed); err != nil {
		conn.Close()
		return nil, nil, ErrNotWelcome
	}
	reader := bufio.NewReaderSize(conn, 64<<10)
	_ = conn.SetReadDeadline(time.Now().Add(WelcomeTimeout))
	payload, err := contracts.ReadFrame(reader)
	var welcome *contracts.Welcome
	if err == nil {
		if msg, err := contracts.LoadFrame(payload); err == nil {
			welcome, _ = msg.(*contracts.Welcome)
		}
	}
	if welcome == nil {
		conn.Close()
		return nil, nil, ErrNotWelcome
	}
	_ = conn.SetReadDeadline(time.Time{})
	c := &Channel{conn: conn, log: log, wake: make(chan struct{}, 1),
		pending: map[uint32]chan any{},
		closed:  make(chan struct{}), metrics: func() []contracts.MetricFamily { return nil }}
	go c.writeLoop()
	go c.readLoop(reader)
	return c, welcome, nil
}

// --- calls -------------------------------------------------------------------------------------

// Admit asks the supervisor to admit a; it returns the grant or the refusal. Cancelled (ctx
// done), the call is cancelled at the supervisor too, or, granted meanwhile, released unsent.
func (c *Channel) Admit(ctx context.Context, a *contracts.Admit) (*contracts.Admitted, *contracts.Refused,
	error) {
	call, reply, err := c.ask(func(call uint32) any {
		admit := *a
		admit.Call = call
		return &admit
	})
	if err != nil {
		return nil, nil, err
	}
	select {
	case msg := <-reply:
		c.forget(call)
		return c.admitted(msg)
	case <-ctx.Done():
		c.mu.Lock()
		delete(c.pending, call)
		c.mu.Unlock()
		select {
		case msg := <-reply:
			if granted, ok := msg.(*contracts.Admitted); ok {
				c.Release(granted.Ticket, contracts.OutcomeUnsent)
				return nil, nil, ctx.Err()
			}
		default:
		}
		c.send(&contracts.Cancel{Call: call})
		return nil, nil, ctx.Err()
	}
}

func (c *Channel) admitted(msg any) (*contracts.Admitted, *contracts.Refused, error) {
	switch m := msg.(type) {
	case *contracts.Admitted:
		return m, nil, nil
	case *contracts.Refused:
		return nil, m, nil
	}
	return nil, nil, ErrLost
}

// Resolve asks which model and mode a request runs on.
func (c *Channel) Resolve(ctx context.Context, kind, model, mode string) (*contracts.Resolved, error) {
	msg, err := c.answer(ctx, func(call uint32) any {
		return &contracts.Resolve{Call: call, Kind: kind, Model: model, Mode: mode}
	})
	if err != nil {
		return nil, err
	}
	if resolved, ok := msg.(*contracts.Resolved); ok {
		return resolved, nil
	}
	return nil, ErrLost
}

// Ensure asks the supervisor to register a model's pool.
func (c *Channel) Ensure(ctx context.Context, model, mode string) (*contracts.Ensured, error) {
	msg, err := c.answer(ctx, func(call uint32) any {
		return &contracts.Ensure{Call: call, Model: model, Mode: mode}
	})
	if err != nil {
		return nil, err
	}
	if ensured, ok := msg.(*contracts.Ensured); ok {
		return ensured, nil
	}
	return nil, ErrLost
}

func (c *Channel) answer(ctx context.Context, make func(uint32) any) (any, error) {
	call, reply, err := c.ask(make)
	if err != nil {
		return nil, err
	}
	defer c.forget(call)
	select {
	case msg := <-reply:
		if msg == nil {
			return nil, ErrLost
		}
		return msg, nil
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

// ask registers a new call, sends make(call) and gives the channel its answer arrives on (nil
// once the stream is lost).
func (c *Channel) ask(make func(uint32) any) (uint32, chan any, error) {
	reply := make1()
	c.mu.Lock()
	select {
	case <-c.closed:
		c.mu.Unlock()
		return 0, nil, ErrLost
	default:
	}
	for {
		c.call = c.call%wireUint32Max + 1
		if _, taken := c.pending[c.call]; !taken {
			break
		}
	}
	call := c.call
	c.pending[call] = reply
	c.mu.Unlock()
	payload := contracts.DumpFrame(make(call))
	if len(payload) > contracts.MaxFrame {
		c.forget(call)
		return 0, nil, contracts.ErrTooLarge
	}
	c.sendPayload(payload)
	return call, reply, nil
}

const wireUint32Max = 1<<32 - 1

func make1() chan any { return make(chan any, 1) }

func (c *Channel) forget(call uint32) {
	c.mu.Lock()
	delete(c.pending, call)
	c.mu.Unlock()
}

// --- one-way ------------------------------------------------------------------------------------

// Release says ticket's send is over, with outcome.
func (c *Channel) Release(ticket uint32, outcome contracts.Outcome) {
	c.send(&contracts.Release{Ticket: ticket, Outcome: outcome})
}

// StreamEnded says ticket's streamed reply has ended.
func (c *Channel) StreamEnded(ticket uint32) { c.send(&contracts.StreamEnded{Ticket: ticket}) }

// Ready says the worker accepts on the shared socket.
func (c *Channel) Ready() { c.send(&contracts.Ready{}) }

// Bye is the worker's last words: its metrics as they end (an unasked MetricsSnapshot, call 0),
// then Bye; written before it returns.
func (c *Channel) Bye(inFlight uint32) {
	c.mu.Lock()
	families := c.metrics
	c.mu.Unlock()
	snapshot := contracts.DumpFrame(&contracts.MetricsSnapshot{Call: 0, Families: families()})
	if len(snapshot) <= contracts.MaxFrame {
		c.sendPayload(snapshot)
	} else {
		c.log.Warn("this worker's last metrics are too large for one frame")
	}
	c.send(&contracts.Bye{InFlight: inFlight})
	c.flush()
}

// OnDrain calls callback when the supervisor says Drain: at once if it said so already.
func (c *Channel) OnDrain(callback func()) {
	c.mu.Lock()
	c.onDrain = append(c.onDrain, callback)
	drained := c.drained
	c.mu.Unlock()
	if drained {
		callback()
	}
}

// OnMetrics answers the supervisor's metrics pulls with families().
func (c *Channel) OnMetrics(families func() []contracts.MetricFamily) {
	c.mu.Lock()
	c.metrics = families
	c.mu.Unlock()
}

// Closed is closed once the stream has ended.
func (c *Channel) Closed() <-chan struct{} { return c.closed }

// Close closes the stream (after Bye).
func (c *Channel) Close() {
	c.lost()
	_ = c.conn.Close()
}

// --- the stream ---------------------------------------------------------------------------------

func (c *Channel) send(msg any) { c.sendPayload(contracts.DumpFrame(msg)) }

func (c *Channel) sendPayload(payload []byte) {
	framed, err := contracts.Frame(payload)
	if err != nil {
		c.log.Warn("a frame over 4 MiB was not sent")
		return
	}
	select {
	case <-c.closed:
		return
	default:
	}
	c.wmu.Lock()
	c.queued = append(c.queued, framed...)
	c.wmu.Unlock()
	select {
	case c.wake <- struct{}{}:
	default:
	}
}

// flush waits (at most 2 s) until everything queued is written.
func (c *Channel) flush() {
	for deadline := time.Now().Add(2 * time.Second); time.Now().Before(deadline); {
		c.wmu.Lock()
		idle := len(c.queued) == 0 && !c.writing
		c.wmu.Unlock()
		if idle {
			return
		}
		select {
		case <-c.closed:
			return
		case <-time.After(time.Millisecond):
		}
	}
}

func (c *Channel) writeLoop() {
	var buf []byte
	for {
		select {
		case <-c.wake:
		case <-c.closed:
			return
		}
		c.wmu.Lock()
		buf, c.queued = c.queued, buf[:0]
		c.writing = len(buf) > 0
		c.wmu.Unlock()
		if len(buf) == 0 {
			continue
		}
		_, err := c.conn.Write(buf)
		c.wmu.Lock()
		c.writing = false
		c.wmu.Unlock()
		if err != nil {
			c.log.Warn("the gateway channel is broken: %v", err)
			c.lost()
			return
		}
	}
}

func (c *Channel) readLoop(r io.Reader) {
	defer c.lost()
	for {
		payload, err := contracts.ReadFrame(r)
		if err != nil {
			if err != io.EOF {
				c.log.Warn("the gateway channel broke: %v", err)
			}
			return
		}
		msg, err := contracts.LoadFrame(payload)
		if err != nil {
			c.log.Warn("the gateway channel broke: %v", err)
			return
		}
		c.dispatch(msg)
	}
}

func (c *Channel) lost() {
	c.closeOnce.Do(func() {
		c.mu.Lock()
		close(c.closed)
		for call, reply := range c.pending {
			reply <- nil
			delete(c.pending, call)
		}
		c.mu.Unlock()
	})
}

func (c *Channel) dispatch(msg any) {
	switch m := msg.(type) {
	case *contracts.Admitted:
		if !c.deliver(m.Call, m) {
			c.Release(m.Ticket, contracts.OutcomeUnsent) // its request is gone already
		}
	case *contracts.Refused:
		c.deliver(m.Call, m)
	case *contracts.Resolved:
		c.deliver(m.Call, m)
	case *contracts.Ensured:
		c.deliver(m.Call, m)
	case *contracts.Ping:
		c.send(&contracts.Pong{Seq: m.Seq})
	case *contracts.MetricsPull:
		c.mu.Lock()
		families := c.metrics
		c.mu.Unlock()
		payload := contracts.DumpFrame(&contracts.MetricsSnapshot{Call: m.Call, Families: families()})
		if len(payload) > contracts.MaxFrame {
			// Not answered: that scrape counts it a miss.
			c.log.Warn("this worker's metrics are too large for one frame")
			return
		}
		c.sendPayload(payload)
	case *contracts.Drain:
		c.mu.Lock()
		c.drained = true
		callbacks := append([]func(){}, c.onDrain...)
		c.mu.Unlock()
		for _, callback := range callbacks {
			callback()
		}
	}
}

// deliver hands msg to call's waiter; false when no call waits for it.
func (c *Channel) deliver(call uint32, msg any) bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	reply, ok := c.pending[call]
	if !ok {
		return false
	}
	delete(c.pending, call)
	reply <- msg
	return true
}

// String names the channel for logs.
func (c *Channel) String() string { return fmt.Sprintf("channel to %s", c.conn.RemoteAddr()) }
