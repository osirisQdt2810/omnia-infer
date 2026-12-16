package main

import (
	"crypto/subtle"
	"crypto/tls"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"strings"
	"syscall"
)

// A node agent's data port (PROCESS.md, a node agent): the gateway sends each request here with
// the epoch's data token and X-Omnia-Replica: <replica id>/<generation>; it reaches that run's
// engine on loopback, streamed back as it comes. 503 with X-Omnia-Unsent: 1 says nothing
// reached an engine (another run, none running, or the engine refused the connection).

const (
	replicaHeader = "X-Omnia-Replica"
	unsentHeader  = "X-Omnia-Unsent"
)

// One client to every engine on loopback, its connections kept alive between requests.
var engineTransport = &http.Transport{Proxy: nil, MaxIdleConnsPerHost: 16}

// errRunEnded: the named run is no longer this agent's ready one when the request is sent.
var errRunEnded = errors.New("the run ended")

// boundTransport sends to the engine only while the run the request named is still the one
// that owns the port (the Python proxy rechecks the same way just before it forwards).
type boundTransport struct {
	proxy *Proxy
	named string
	run   *Run
}

func (t boundTransport) RoundTrip(r *http.Request) (*http.Response, error) {
	if t.proxy.run(t.named) != t.run {
		return nil, errRunEnded
	}
	return engineTransport.RoundTrip(r)
}

type Proxy struct {
	agent    *Agent
	listener net.Listener
	server   *http.Server
}

func StartProxy(a *Agent) (*Proxy, error) {
	listener, err := net.Listen("tcp", a.o.DataListen)
	if err != nil {
		return nil, err
	}
	p := &Proxy{agent: a, listener: listener}
	p.server = &http.Server{Handler: p}
	if a.o.TLSCert != "" {
		pair, err := tls.LoadX509KeyPair(a.o.TLSCert, a.o.TLSKey)
		if err != nil {
			listener.Close()
			return nil, err
		}
		p.listener = tls.NewListener(listener, &tls.Config{Certificates: []tls.Certificate{pair},
			MinVersion: tls.VersionTLS12})
	}
	go p.server.Serve(p.listener)
	return p, nil
}

// Advertised: --data-url, else the address it bound (on loopback).
func (p *Proxy) Advertised() string {
	if p.agent.o.DataURL != "" {
		return p.agent.o.DataURL
	}
	scheme := "http"
	if p.agent.o.TLSCert != "" {
		scheme = "https"
	}
	return fmt.Sprintf("%s://%s", scheme, p.listener.Addr().String())
}

func (p *Proxy) Close() { p.server.Close() }

func (p *Proxy) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	p.agent.mu.Lock()
	token := p.agent.lease.DataToken
	p.agent.mu.Unlock()
	given := r.Header.Values("Authorization")
	if token == "" || len(given) != 1 ||
		subtle.ConstantTimeCompare([]byte(given[0]), []byte("Bearer "+token)) != 1 {
		http.Error(w, "unauthorized", http.StatusUnauthorized)
		return
	}
	named := r.Header.Get(replicaHeader)
	run := p.run(named)
	if run == nil {
		unsent(w)
		return
	}
	target := &url.URL{Scheme: "http", Host: fmt.Sprintf("127.0.0.1:%d", uint32(run.Order.Port))}
	proxy := &httputil.ReverseProxy{
		Rewrite: func(out *httputil.ProxyRequest) {
			out.SetURL(target)
			out.Out.Header.Del("Authorization")
			out.Out.Header.Del(replicaHeader)
			out.Out.Host = target.Host
		},
		Transport:     boundTransport{proxy: p, named: named, run: run},
		FlushInterval: -1,
		ErrorHandler: func(w http.ResponseWriter, _ *http.Request, err error) {
			if errors.Is(err, syscall.ECONNREFUSED) || errors.Is(err, errRunEnded) {
				unsent(w)
				return
			}
			http.Error(w, "the engine failed: "+err.Error(), http.StatusBadGateway)
		},
	}
	proxy.ServeHTTP(w, r)
}

// run: the ready run the header names, if it is this agent's current one.
func (p *Proxy) run(named string) *Run {
	id, generation, ok := strings.Cut(named, "/")
	if !ok {
		return nil
	}
	p.agent.mu.Lock()
	run := p.agent.book[id]
	p.agent.mu.Unlock()
	if run == nil || fmt.Sprint(uint32(run.Generation)) != generation {
		return nil
	}
	if report, alive := run.Report(); !alive || report.State != "REPLICA_STATE_READY" {
		return nil
	}
	return run
}

func unsent(w http.ResponseWriter) {
	w.Header().Set(unsentHeader, "1")
	http.Error(w, "no such run here", http.StatusServiceUnavailable)
}
