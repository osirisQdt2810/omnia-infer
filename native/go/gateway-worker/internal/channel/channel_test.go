package channel

import (
	"bufio"
	"context"
	"errors"
	"net"
	"testing"
	"time"

	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/wire"
)

type quiet struct{}

func (quiet) Warn(string, ...any) {}

// supervisor is a fake supervisor's end of one worker's stream.
type supervisor struct {
	t      *testing.T
	conn   net.Conn
	reader *bufio.Reader
}

func (s *supervisor) read() any {
	s.t.Helper()
	_ = s.conn.SetReadDeadline(time.Now().Add(5 * time.Second))
	payload, err := wire.ReadFrame(s.reader)
	if err != nil {
		s.t.Fatalf("supervisor read: %v", err)
	}
	msg, err := wire.LoadFrame(payload)
	if err != nil {
		s.t.Fatal(err)
	}
	return msg
}

func (s *supervisor) send(msg any) {
	framed, _ := wire.Frame(wire.DumpFrame(msg))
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
		payload, _ := wire.ReadFrame(s.reader)
		msg, _ := wire.LoadFrame(payload)
		hello, ok := msg.(*wire.Hello)
		if !welcome || !ok || hello.Secret != "s" || hello.Protocol != 1 {
			conn.Close()
			accepted <- nil
			return
		}
		s.send(&wire.Welcome{Epoch: 1, ControlURL: "http://c"})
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
	if _, _, err := dial(t, false); !errors.Is(err, ErrRefused) {
		t.Fatalf("got %v", err)
	}
}

func TestAnAdmitIsAnsweredByItsCall(t *testing.T) {
	c, s, err := dial(t, true)
	if err != nil {
		t.Fatal(err)
	}
	done := make(chan *wire.Admitted, 1)
	go func() {
		grant, _, _ := c.Admit(context.Background(), &wire.Admit{Model: "m", Mode: "cpu"})
		done <- grant
	}()
	admit := s.read().(*wire.Admit)
	if admit.Call == 0 || admit.Model != "m" {
		t.Fatalf("admit %+v", admit)
	}
	s.send(&wire.Admitted{Call: admit.Call, Ticket: 4, BaseURL: "http://e"})
	if grant := <-done; grant == nil || grant.Ticket != 4 {
		t.Fatalf("grant %+v", grant)
	}
	go func() { _, refused, _ := c.Admit(context.Background(), &wire.Admit{Model: "m"}); _ = refused }()
	second := s.read().(*wire.Admit)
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
		_, _, err := c.Admit(ctx, &wire.Admit{Model: "m"})
		done <- err
	}()
	admit := s.read().(*wire.Admit)
	cancel()
	if err := <-done; !errors.Is(err, context.Canceled) {
		t.Fatalf("got %v", err)
	}
	if got := s.read().(*wire.Cancel); got.Call != admit.Call {
		t.Fatalf("cancel %+v", got)
	}
	s.send(&wire.Admitted{Call: admit.Call, Ticket: 9}) // granted meanwhile
	release := s.read().(*wire.Release)
	if release.Ticket != 9 || release.Outcome != wire.OutcomeUnsent {
		t.Fatalf("release %+v", release)
	}
}

func TestPingsDrainsAndPullsAreAnswered(t *testing.T) {
	c, s, err := dial(t, true)
	if err != nil {
		t.Fatal(err)
	}
	c.OnMetrics(func() []wire.MetricFamily {
		return []wire.MetricFamily{{Name: "x", Kind: "counter"}}
	})
	drained := make(chan struct{})
	c.OnDrain(func() { close(drained) })
	s.send(&wire.Ping{Seq: 7})
	if pong := s.read().(*wire.Pong); pong.Seq != 7 {
		t.Fatalf("pong %+v", pong)
	}
	s.send(&wire.MetricsPull{Call: 3})
	if snap := s.read().(*wire.MetricsSnapshot); snap.Call != 3 || snap.Families[0].Name != "x" {
		t.Fatalf("snapshot %+v", snap)
	}
	s.send(&wire.Drain{})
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
	if snap := s.read().(*wire.MetricsSnapshot); snap.Call != 0 {
		t.Fatalf("last snapshot %+v", snap)
	}
	if _, ok := s.read().(*wire.Bye); !ok {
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
		r := s.read().(*wire.Resolve)
		s.send(&wire.Resolved{Call: r.Call, Model: "m", Mode: "gpu"})
		e := s.read().(*wire.Ensure)
		s.send(&wire.Ensured{Call: e.Call, Error: &wire.Failure{Code: "x", Status: 400}})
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
