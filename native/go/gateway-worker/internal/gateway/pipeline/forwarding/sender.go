// Package forwarding carries one request to the engine it was given, and the reply back.
package forwarding

import (
	"bytes"
	"compress/flate"
	"compress/gzip"
	"context"
	"crypto/tls"
	"crypto/x509"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"strings"
	"time"

	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/core/contracts"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/router"
)

// unsentHeader is a node proxy's word that nothing reached the engine (omnia.agent.v1).
const unsentHeader = "X-Omnia-Unsent"

// Reply is what a forwarded request came back with: a whole body, or a stream (its ticket's
// end told to the supervisor once, by Finish).
type Reply struct {
	Status      int
	ContentType string
	Body        []byte
	Stream      io.ReadCloser
	Finish      func()
}

// NotDelivered is a send that never reached the engine; Unreachable: its node's proxy could
// not be reached at all.
type NotDelivered struct {
	Message     string
	Unreachable bool
	Cause       error
}

func (e *NotDelivered) Error() string { return e.Message }

// Sender sends each admitted request to its replica with the grant's headers: straight to an
// engine's loopback port, or through a node agent's proxy (its CA from Welcome).
type Sender struct {
	local, nodes *http.Client
}

// NewSender trusts nodesCA for the nodes' proxies.
func NewSender(nodesCA string) *Sender {
	transport := func(connect time.Duration, ca *x509.CertPool) *http.Transport {
		return &http.Transport{Proxy: nil, DisableCompression: true,
			DialContext:  (&net.Dialer{Timeout: connect, KeepAlive: 30 * time.Second}).DialContext,
			MaxIdleConns: 1024, MaxIdleConnsPerHost: 256, IdleConnTimeout: 90 * time.Second,
			ResponseHeaderTimeout: 600 * time.Second, TLSClientConfig: &tls.Config{RootCAs: ca}}
	}
	var pool *x509.CertPool
	if nodesCA != "" {
		pool = x509.NewCertPool()
		pool.AppendCertsFromPEM([]byte(nodesCA))
	}
	return &Sender{local: &http.Client{Transport: transport(10*time.Second, nil)},
		nodes: &http.Client{Transport: transport(5*time.Second, pool)}}
}

// Send is one request to grant's replica: a streamed reply as it begins, any other read whole.
func (s *Sender) Send(ctx context.Context, grant *contracts.Admitted, path string, body []byte,
	headers []router.Header) (*Reply, error) {
	client := s.local
	if grant.Proxied {
		client = s.nodes
	}
	request, err := http.NewRequestWithContext(ctx, http.MethodPost, grant.BaseURL+path,
		bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	for _, h := range headers {
		request.Header.Set(h.Name, h.Value)
	}
	for name, value := range grant.Headers {
		if strings.EqualFold(name, "Connection") {
			request.Close = strings.EqualFold(value, "close") // the engine does not keep one
			continue
		}
		request.Header.Set(name, value)
	}
	if request.Header.Get("User-Agent") == "" {
		request.Header.Set("User-Agent", "omnia-infer-gateway-worker")
	}
	replica := grant.Key
	if i := strings.LastIndexByte(replica, '/'); i >= 0 {
		replica = replica[:i]
	}
	response, err := client.Do(request)
	if err != nil {
		if connectFailed(err) {
			return nil, &NotDelivered{Message: fmt.Sprintf("%s refused it: %v", replica, err),
				Unreachable: grant.Proxied, Cause: err}
		}
		return nil, err
	}
	if grant.Proxied && response.Header.Get(unsentHeader) == "1" {
		response.Body.Close()
		return nil, &NotDelivered{Message: fmt.Sprintf("%s refused it: its node did not forward "+
			"the request (%d)", replica, response.StatusCode)}
	}
	out := &Reply{Status: response.StatusCode, ContentType: response.Header.Get("Content-Type")}
	if strings.Contains(out.ContentType, "text/event-stream") {
		out.Stream = response.Body
		return out, nil
	}
	defer response.Body.Close()
	data, err := io.ReadAll(decoded(response))
	if err != nil {
		return nil, err
	}
	out.Body = data
	return out, nil
}

// decoded is a whole reply's body as httpx's content: gzip and deflate undone.
func decoded(response *http.Response) io.Reader {
	switch strings.ToLower(strings.TrimSpace(response.Header.Get("Content-Encoding"))) {
	case "gzip":
		if r, err := gzip.NewReader(response.Body); err == nil {
			return r
		}
	case "deflate":
		return flate.NewReader(response.Body)
	}
	return response.Body
}

// connectFailed says whether nothing of the request reached the engine: the connection (or its
// TLS handshake) failed.
func connectFailed(err error) bool {
	var op *net.OpError
	if errors.As(err, &op) && op.Op == "dial" {
		return true
	}
	var unknown x509.UnknownAuthorityError
	var invalid x509.CertificateInvalidError
	var hostname x509.HostnameError
	var verification *tls.CertificateVerificationError
	return errors.As(err, &unknown) || errors.As(err, &invalid) || errors.As(err, &hostname) ||
		errors.As(err, &verification)
}
