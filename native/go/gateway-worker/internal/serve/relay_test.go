package serve

import (
	"bufio"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

// A WebSocket handshake is tunnelled to the supervisor: its 101 comes back, then bytes flow both
// ways (1.5: a live transcription); the supervisor sees the path and the client's address.
func TestAWebSocketIsTunnelledToTheSupervisor(t *testing.T) {
	seen := make(chan *http.Request, 1)
	supervisor := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		seen <- r
		conn, buf, err := w.(http.Hijacker).Hijack()
		if err != nil {
			t.Errorf("hijack: %v", err)
			return
		}
		defer conn.Close()
		_, _ = buf.WriteString("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n" +
			"Connection: Upgrade\r\n\r\n")
		_ = buf.Flush()
		line, _ := buf.ReadString('\n')
		_, _ = conn.Write([]byte("echo " + line))
	}))
	defer supervisor.Close()
	worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		newRelay(supervisor.URL).pass(w, r, nil)
	}))
	defer worker.Close()

	conn, err := net.Dial("tcp", strings.TrimPrefix(worker.URL, "http://"))
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close()
	_ = conn.SetDeadline(time.Now().Add(5 * time.Second))
	_, _ = io.WriteString(conn, "GET /v1/audio/stream HTTP/1.1\r\nHost: example\r\n"+
		"Upgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: a2V5\r\n"+
		"Sec-WebSocket-Version: 13\r\nAuthorization: Bearer x\r\n\r\n")
	reader := bufio.NewReader(conn)
	response, err := http.ReadResponse(reader, nil)
	if err != nil {
		t.Fatal(err)
	}
	if response.StatusCode != http.StatusSwitchingProtocols {
		t.Fatalf("status %d, want 101", response.StatusCode)
	}
	_, _ = io.WriteString(conn, "hello\n")
	line, err := reader.ReadString('\n')
	if err != nil || line != "echo hello\n" {
		t.Fatalf("got %q (%v), want the supervisor's echo", line, err)
	}
	r := <-seen
	if r.URL.Path != "/v1/audio/stream" || r.Header.Get("Authorization") != "Bearer x" ||
		r.Header.Get("X-Forwarded-For") != "127.0.0.1" {
		t.Fatalf("the supervisor saw %s %v", r.URL.Path, r.Header)
	}
}

// Only a request naming both Upgrade: websocket and Connection: upgrade is one.
func TestOnlyAWebSocketHandshakeIsAnUpgrade(t *testing.T) {
	for _, c := range []struct {
		upgrade, connection string
		want                bool
	}{
		{"websocket", "Upgrade", true}, {"WebSocket", "keep-alive, upgrade", true},
		{"websocket", "keep-alive", false}, {"h2c", "Upgrade", false}, {"", "", false},
	} {
		r := httptest.NewRequest(http.MethodGet, "/v1/audio/stream", nil)
		if c.upgrade != "" {
			r.Header.Set("Upgrade", c.upgrade)
		}
		if c.connection != "" {
			r.Header.Set("Connection", c.connection)
		}
		if got := isUpgrade(r); got != c.want {
			t.Errorf("Upgrade %q Connection %q: %v, want %v", c.upgrade, c.connection, got,
				c.want)
		}
	}
}
