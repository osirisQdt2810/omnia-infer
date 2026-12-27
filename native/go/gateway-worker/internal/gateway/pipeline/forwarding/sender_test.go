package forwarding

import (
	"bufio"
	"context"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"slices"
	"sync"
	"testing"
	"time"

	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/core/contracts"
)

// closingEngine promises to keep its connection and ends it after a streamed reply, as
// llama-server does: a request sent on it meanwhile is lost. With drops it reads each request
// whole and ends the connection without an answer.
type closingEngine struct {
	net.Listener
	drops             bool
	mu                sync.Mutex
	read              []string // the body of each request it read
	lost, connections int
}

func startClosingEngine(t *testing.T, drops bool) *closingEngine {
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	e := &closingEngine{Listener: listener, drops: drops}
	t.Cleanup(func() { listener.Close() })
	go func() {
		for {
			connection, err := listener.Accept()
			if err != nil {
				return
			}
			go e.serve(connection)
		}
	}()
	return e
}

func (e *closingEngine) serve(connection net.Conn) {
	defer connection.Close()
	reader := bufio.NewReader(connection)
	request, err := http.ReadRequest(reader)
	if err != nil {
		return
	}
	body, _ := io.ReadAll(request.Body)
	e.mu.Lock()
	e.read, e.connections = append(e.read, string(body)), e.connections+1
	e.mu.Unlock()
	if e.drops {
		return
	}
	said := "Keep-Alive: timeout=5, max=100"
	if request.Close {
		said = "Connection: close"
	}
	event := "data: {}\n\n"
	fmt.Fprintf(connection, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n%s\r\n"+
		"Transfer-Encoding: chunked\r\n\r\n%x\r\n%s\r\n0\r\n\r\n", said, len(event), event)
	if !request.Close {
		connection.SetReadDeadline(time.Now().Add(50 * time.Millisecond))
		if _, err := reader.ReadByte(); err == nil {
			e.mu.Lock()
			e.lost++
			e.mu.Unlock()
		}
	}
}

func (e *closingEngine) grant(headers map[string]string) *contracts.Admitted {
	return &contracts.Admitted{Key: "m#1/1", BaseURL: "http://" + e.Addr().String(),
		Headers: headers}
}

func ask(sender *Sender, grant *contracts.Admitted, n int) error {
	reply, err := sender.Send(context.Background(), grant, "/v1/chat/completions",
		[]byte(fmt.Sprintf("%02d", n)), nil)
	if err != nil {
		return err
	}
	defer reply.Stream.Close()
	_, err = io.ReadAll(reply.Stream)
	return err
}

func TestNoRequestIsLostOnAConnectionTheEngineEnds(t *testing.T) {
	engine, sender := startClosingEngine(t, false), NewSender("")
	grant := engine.grant(map[string]string{"Connection": "close"})
	want := []string{}
	for n := range 4 {
		if err := ask(sender, grant, n); err != nil {
			t.Fatal(n, err)
		}
	}
	var together sync.WaitGroup
	for n := range 36 {
		want = append(want, fmt.Sprintf("%02d", n))
		if n < 4 {
			continue
		}
		together.Add(1)
		go func() {
			defer together.Done()
			if err := ask(sender, grant, n); err != nil {
				t.Error(n, err)
			}
		}()
	}
	together.Wait()
	slices.Sort(engine.read)
	if !slices.Equal(engine.read, want) || engine.lost != 0 || engine.connections != 36 {
		t.Fatal(engine.read, engine.lost, engine.connections)
	}
}

// Such an engine taken at its word loses the next request: the test above holds something.
func TestTheFaultItKeepsAway(t *testing.T) {
	engine, sender := startClosingEngine(t, false), NewSender("")
	if err := ask(sender, engine.grant(nil), 0); err != nil {
		t.Fatal(err)
	}
	if err := ask(sender, engine.grant(nil), 1); err == nil {
		t.Fatal("the second request was answered")
	}
	if engine.lost != 1 || !slices.Equal(engine.read, []string{"00"}) {
		t.Fatal(engine.read, engine.lost)
	}
}

func TestARequestTheEngineReadIsNeverSentToItAgain(t *testing.T) {
	for _, headers := range []map[string]string{nil, {"Connection": "close"}} {
		engine, sender := startClosingEngine(t, true), NewSender("")
		err := ask(sender, engine.grant(headers), 0)
		if _, undelivered := err.(*NotDelivered); err == nil || undelivered {
			t.Fatal(err)
		}
		time.Sleep(20 * time.Millisecond)
		if !slices.Equal(engine.read, []string{"00"}) {
			t.Fatal(engine.read)
		}
	}
}

func TestTheGrantsHeadersGoWithTheRequest(t *testing.T) {
	var seen http.Header
	server := httptest.NewServer(http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
		seen = r.Header
	}))
	defer server.Close()
	grant := &contracts.Admitted{Key: "m#1/1", BaseURL: server.URL,
		Headers: map[string]string{"X-Omnia-Replica": "m#1/1"}}
	if _, err := NewSender("").Send(context.Background(), grant, "/x", nil, nil); err != nil {
		t.Fatal(err)
	}
	if got := seen.Get("X-Omnia-Replica"); got != "m#1/1" {
		t.Fatal(got)
	}
}
