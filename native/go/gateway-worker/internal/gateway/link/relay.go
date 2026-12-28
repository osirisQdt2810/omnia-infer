package link

import (
	"bytes"
	"io"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"strconv"
	"strings"
	"time"

	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/core/failures"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/core/pyjson"
)

// hopHeaders are hop-by-hop headers (RFC 7230 §6.1) and the framing the servers redo.
var hopHeaders = map[string]bool{"connection": true, "keep-alive": true,
	"proxy-authenticate": true, "proxy-authorization": true, "te": true, "trailer": true,
	"transfer-encoding": true, "upgrade": true, "content-length": true}

// Relay passes every request the worker does not serve itself (/admin, /metrics,
// GET /v1/models, the docs; and a body the worker leaves to the supervisor) on to the
// supervisor's own app, and its answer back chunk by chunk: the supervisor's guard, lockout and
// telemetry see the request exactly as one process would. The client's own X-Forwarded-For
// is passed on untouched; only where it sent none is one added, the address the worker
// accepted it from. A supervisor that cannot be reached is answered 502.
type Relay struct {
	base   string
	client *http.Client
}

// NewRelay relays to adminURL.
func NewRelay(adminURL string) *Relay {
	return &Relay{base: strings.TrimRight(adminURL, "/"), client: &http.Client{
		Transport: &http.Transport{Proxy: nil, DisableCompression: true,
			DialContext:         (&net.Dialer{Timeout: 5 * time.Second}).DialContext,
			MaxIdleConnsPerHost: 64},
		CheckRedirect: func(*http.Request, []*http.Request) error {
			return http.ErrUseLastResponse
		}}}
}

// Pass relays r; body, when not nil, is r's body already read. A WebSocket handshake (1.5:
// WebSocket /v1/audio/stream) is tunnelled instead.
func (p *Relay) Pass(w http.ResponseWriter, r *http.Request, body []byte) {
	if isUpgrade(r) {
		p.tunnel(w, r)
		return
	}
	target := p.base + (&url.URL{Path: r.URL.Path}).EscapedPath()
	if r.URL.RawQuery != "" {
		target += "?" + r.URL.RawQuery
	}
	var content io.Reader = r.Body
	if body != nil {
		content = bytes.NewReader(body)
	}
	request, err := http.NewRequestWithContext(r.Context(), r.Method, target, content)
	if err != nil {
		p.unanswered(w)
		return
	}
	if body != nil {
		request.ContentLength = int64(len(body))
	} else {
		request.ContentLength = r.ContentLength
	}
	for name, values := range r.Header {
		if hopHeaders[strings.ToLower(name)] {
			continue
		}
		request.Header[name] = values
	}
	if r.Host != "" {
		request.Host = r.Host
	}
	if len(r.Header.Values("X-Forwarded-For")) == 0 {
		if host, _, err := net.SplitHostPort(r.RemoteAddr); err == nil {
			request.Header.Set("X-Forwarded-For", host)
		}
	}
	if request.Header.Get("User-Agent") == "" {
		request.Header["User-Agent"] = nil // none added
	}
	response, err := p.client.Do(request)
	if err != nil {
		if r.Context().Err() == nil {
			p.unanswered(w)
		}
		return
	}
	defer response.Body.Close()
	h := w.Header()
	for name, values := range response.Header {
		lower := strings.ToLower(name)
		if (hopHeaders[lower] && lower != "content-length") || lower == "date" ||
			lower == "server" {
			continue
		}
		h[name] = values
	}
	w.WriteHeader(response.StatusCode)
	flusher, _ := w.(http.Flusher)
	buf := make([]byte, 32<<10)
	for {
		n, err := response.Body.Read(buf)
		if n > 0 {
			if _, werr := w.Write(buf[:n]); werr != nil {
				return // the client is gone: the supervisor's answer is closed at once
			}
			if flusher != nil {
				flusher.Flush()
			}
		}
		if err != nil {
			return
		}
	}
}

// tunnel passes a WebSocket handshake on to the supervisor, whose own guard checks it, and once
// it answers 101 the connection's bytes both ways until either side closes it (a live
// transcription, 1.5). The client's own X-Forwarded-For is passed on untouched; only where it
// sent none is one added, as Pass does.
func (p *Relay) tunnel(w http.ResponseWriter, r *http.Request) {
	target, err := url.Parse(p.base)
	if err != nil {
		p.unanswered(w)
		return
	}
	proxy := &httputil.ReverseProxy{
		Rewrite: func(out *httputil.ProxyRequest) {
			out.SetURL(target)
			out.Out.Host = r.Host
			if forwarded := r.Header.Values("X-Forwarded-For"); len(forwarded) > 0 {
				out.Out.Header["X-Forwarded-For"] = forwarded
			} else if host, _, err := net.SplitHostPort(r.RemoteAddr); err == nil {
				out.Out.Header.Set("X-Forwarded-For", host)
			}
		},
		Transport: p.client.Transport,
		ErrorHandler: func(w http.ResponseWriter, _ *http.Request, _ error) {
			p.unanswered(w)
		},
	}
	proxy.ServeHTTP(w, r)
}

// isUpgrade reports whether r asks to switch to the WebSocket protocol.
func isUpgrade(r *http.Request) bool {
	if !strings.EqualFold(strings.TrimSpace(r.Header.Get("Upgrade")), "websocket") {
		return false
	}
	for _, value := range r.Header.Values("Connection") {
		for _, token := range strings.Split(value, ",") {
			if strings.EqualFold(strings.TrimSpace(token), "upgrade") {
				return true
			}
		}
	}
	return false
}

// unanswered is the 502 a client gets when the supervisor did not answer.
func (p *Relay) unanswered(w http.ResponseWriter) {
	body := (&failures.Failure{Code: failures.CodeInternal, Message: "the gateway's supervisor did not answer; " +
		"try again shortly"}).BodyIn(pyjson.Default) // json.dumps, as the Python relay writes it
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Content-Length", strconv.Itoa(len(body)))
	w.WriteHeader(http.StatusBadGateway)
	_, _ = w.Write(body)
}
