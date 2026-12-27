package link

import (
	"bufio"
	"context"
	"errors"
	"net"
	"testing"
	"time"

	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/core/contracts"
)

type quiet struct{}

func (quiet) Warn(string, ...any)  {}
func (quiet) Debug(string, ...any) {}

// supervisor is a fake supervisor's end of one worker's stream.
type supervisor struct {
	t      *testing.T
	conn   net.Conn
	reader *bufio.Reader
}

func (s *supervisor) read() any {
	s.t.Helper()
	_ = s.conn.SetReadDeadline(time.Now().Add(5 * time.Second))
	payload, err := contracts.ReadFrame(s.reader)
	if err != nil {
		s.t.Fatalf("supervisor read: %v", err)
	}
	msg, err := contracts.LoadFrame(payload)
	if err != nil {
		s.t.Fatal(err)
	}
	return msg
}

func (s *supervisor) send(msg any) {
	framed, _ := contracts.Frame(contracts.DumpFrame(msg))
	_, _ = s.conn.Write(framed)
}

// dial opens a channel to a fake supervisor that welcomes it (or not).
func dial(t *testing.T, welcome bool) (*Channel, *supervisor, error) {
	t.Helper()
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { listener.Close() })
	accepted := make(chan *supervisor, 1)
	go func() {
		conn, err := listener.Accept()
		if err != nil {
			return
		}
		s := &supervisor{t: t, conn: conn, reader: bufio.NewReader(conn)}
		payload, _ := contracts.ReadFrame(s.reader)
		msg, _ := contracts.LoadFrame(payload)
		hello, ok := msg.(*contracts.Hello)
		if !welcome || !ok || hello.Secret != "s" || hello.Protocol != 1 {
			conn.Close()
			accepted <- nil
			return
		}
		s.send(&contracts.Welcome{Epoch: 1, ControlURL: "http://c"})
		accepted <- s
	}()
	c, w, err := Dial(listener.Addr().String(), "gw-0", "s", "1.1.0", quiet{})
	s := <-accepted
	if err == nil && (w.ControlURL != "http://c" || s == nil) {
		t.Fatal("no welcome")
	}
	if c != nil {
		t.Cleanup(c.Close)
	}
	return c, s, err
}

func TestAWorkerNotWelcomedIsRefused(t *testing.T) {
	if _, _, err := dial(t, false); !errors.Is(err, ErrNotWelcome) {
		t.Fatalf("got %v", err)
	}
}

func TestAnAdmitIsAnsweredByItsCall(t *testing.T) {
	c, s, err := dial(t, true)
	if err != nil {
		t.Fatal(err)
	}
	done := make(chan *contracts.Admitted, 1)
	go func() {
		grant, _, _ := c.Admit(context.Background(), &contracts.Admit{Model: "m", Mode: "cpu"})
		done <- grant
	}()
	admit := s.read().(*contracts.Admit)
	if admit.Call == 0 || admit.Model != "m" {
		t.Fatalf("admit %+v", admit)
	}
	s.send(&contracts.Admitted{Call: admit.Call, Ticket: 4, BaseURL: "http://e"})
	if grant := <-done; grant == nil || grant.Ticket != 4 {
		t.Fatalf("grant %+v", grant)
	}
	go func() { _, refused, _ := c.Admit(context.Background(), &contracts.Admit{Model: "m"}); _ = refused }()
	second := s.read().(*contracts.Admit)
	if second.Call == admit.Call {
		t.Fatal("a call id was reused while pending")
	}
}

func TestACancelledAdmitIsCancelledAtTheSupervisorAndALateGrantReleased(t *testing.T) {
	c, s, err := dial(t, true)
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() {
		_, _, err := c.Admit(ctx, &contracts.Admit{Model: "m"})
		done <- err
	}()
	admit := s.read().(*contracts.Admit)
	cancel()
	if err := <-done; !errors.Is(err, context.Canceled) {
		t.Fatalf("got %v", err)
	}
	if got := s.read().(*contracts.Cancel); got.Call != admit.Call {
		t.Fatalf("cancel %+v", got)
	}
	s.send(&contracts.Admitted{Call: admit.Call, Ticket: 9}) // granted meanwhile
	release := s.read().(*contracts.Release)
	if release.Ticket != 9 || release.Outcome != contracts.OutcomeUnsent {
		t.Fatalf("release %+v", release)
	}
}

func TestPingsDrainsAndPullsAreAnswered(t *testing.T) {
	c, s, err := dial(t, true)
	if err != nil {
		t.Fatal(err)
	}
	c.OnMetrics(func() []contracts.MetricFamily {
		return []contracts.MetricFamily{{Name: "x", Kind: "counter"}}
	})
	drained := make(chan struct{})
	c.OnDrain(func() { close(drained) })
	s.send(&contracts.Ping{Seq: 7})
	if pong := s.read().(*contracts.Pong); pong.Seq != 7 {
		t.Fatalf("pong %+v", pong)
	}
	s.send(&contracts.MetricsPull{Call: 3})
	if snap := s.read().(*contracts.MetricsSnapshot); snap.Call != 3 || snap.Families[0].Name != "x" {
		t.Fatalf("snapshot %+v", snap)
	}
	s.send(&contracts.Drain{})
	select {
	case <-drained:
	case <-time.After(5 * time.Second):
		t.Fatal("no drain")
	}
	called := false
	c.OnDrain(func() { called = true }) // after the drain: at once
	if !called {
		t.Fatal("a late drain callback was not called")
	}
	c.Bye(0)
	if snap := s.read().(*contracts.MetricsSnapshot); snap.Call != 0 {
		t.Fatalf("last snapshot %+v", snap)
	}
	if _, ok := s.read().(*contracts.Bye); !ok {
		t.Fatal("no bye")
	}
}

func TestTheSupervisorGoneFailsEveryCall(t *testing.T) {
	c, s, err := dial(t, true)
	if err != nil {
		t.Fatal(err)
	}
	done := make(chan error, 1)
	go func() {
		_, err := c.Resolve(context.Background(), "text", "m", "")
		done <- err
	}()
	s.read()
	s.conn.Close()
	if err := <-done; !errors.Is(err, ErrLost) {
		t.Fatalf("got %v", err)
	}
	select {
	case <-c.Closed():
	case <-time.After(5 * time.Second):
		t.Fatal("not closed")
	}
	if _, err := c.Ensure(context.Background(), "m", "cpu"); !errors.Is(err, ErrLost) {
		t.Fatalf("a call after the end: %v", err)
	}
}

func TestResolveAndEnsureCarryTheSupervisorsAnswer(t *testing.T) {
	c, s, err := dial(t, true)
	if err != nil {
		t.Fatal(err)
	}
	go func() {
		r := s.read().(*contracts.Resolve)
		s.send(&contracts.Resolved{Call: r.Call, Model: "m", Mode: "gpu"})
		e := s.read().(*contracts.Ensure)
		s.send(&contracts.Ensured{Call: e.Call, Error: &contracts.Failure{Code: "x", Status: 400}})
	}()
	resolved, err := c.Resolve(context.Background(), "text", "", "")
	if err != nil || resolved.Mode != "gpu" {
		t.Fatalf("%+v %v", resolved, err)
	}
	ensured, err := c.Ensure(context.Background(), "m", "gpu")
	if err != nil || ensured.Error == nil || ensured.Error.Status != 400 {
		t.Fatalf("%+v %v", ensured, err)
	}
}
