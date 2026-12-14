package serve

import (
	"bytes"
	"io"
	"net"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"time"

	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/pyjson"
)

// hopHeaders are hop-by-hop headers (RFC 7230 §6.1) and the framing the servers redo.
var hopHeaders = map[string]bool{"connection": true, "keep-alive": true,
	"proxy-authenticate": true, "proxy-authorization": true, "te": true, "trailer": true,
	"transfer-encoding": true, "upgrade": true, "content-length": true}

// relay passes every request the worker does not serve itself (/admin, /metrics,
// GET /v1/models, the docs; and a body the worker leaves to the supervisor) on to the
// supervisor's own app, and its answer back chunk by chunk: the supervisor's guard, lockout and
// telemetry see the request exactly as one process would. The client's own X-Forwarded-For
// is passed on untouched; only where it sent none is one added, the address the worker
// accepted it from. A supervisor that cannot be reached is answered 502.
type relay struct {
	base   string
	client *http.Client
}

func newRelay(adminURL string) *relay {
	return &relay{base: strings.TrimRight(adminURL, "/"), client: &http.Client{
		Transport: &http.Transport{Proxy: nil, DisableCompression: true,
			DialContext:         (&net.Dialer{Timeout: 5 * time.Second}).DialContext,
			MaxIdleConnsPerHost: 64},
		CheckRedirect: func(*http.Request, []*http.Request) error {
			return http.ErrUseLastResponse
		}}}
}

// pass relays r; body, when not nil, is r's body already read.
func (p *relay) pass(w http.ResponseWriter, r *http.Request, body []byte) {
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

// unanswered is the 502 a client gets when the supervisor did not answer.
func (p *relay) unanswered(w http.ResponseWriter) {
	body := (&Failure{Code: codeInternal, Message: "the gateway's supervisor did not answer; " +
		"try again shortly"}).bodyIn(pyjson.Default) // json.dumps, as the Python relay writes it
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Content-Length", strconv.Itoa(len(body)))
	w.WriteHeader(http.StatusBadGateway)
	_, _ = w.Write(body)
}
