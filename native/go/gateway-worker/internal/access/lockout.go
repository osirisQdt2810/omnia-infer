package access

import (
	"sync"
	"time"
)

// The lockout's bounds, as the Python worker's.
const (
	maxFailures = 10               // wrong tokens within the window...
	window      = 10 * time.Minute // ...of ten minutes...
	block       = 15 * time.Minute // ...refuse that client for fifteen.
	sweepAbove  = 256              // past this many remembered clients, aged-out ones go
)

// Lockout refuses a client that keeps presenting wrong tokens. It counts only what this worker
// sees (a client on one keep-alive connection stays on one worker), as the Python worker's.
type Lockout struct {
	mu       sync.Mutex
	failures map[string][]time.Time
	blocked  map[string]time.Time
	now      func() time.Time
}

// NewLockout is an empty lockout.
func NewLockout() *Lockout {
	return &Lockout{failures: map[string][]time.Time{}, blocked: map[string]time.Time{},
		now: time.Now}
}

// Blocked is the time left on client's block, or 0.
func (l *Lockout) Blocked(client string) time.Duration {
	l.mu.Lock()
	defer l.mu.Unlock()
	left := l.blocked[client].Sub(l.now())
	if left <= 0 {
		delete(l.blocked, client)
		return 0
	}
	return left
}

// Failed counts a wrong token from client.
func (l *Lockout) Failed(client string) {
	l.mu.Lock()
	defer l.mu.Unlock()
	now := l.now()
	if len(l.failures)+len(l.blocked) > sweepAbove {
		l.sweep(now)
	}
	var recent []time.Time
	for _, at := range l.failures[client] {
		if now.Sub(at) < window {
			recent = append(recent, at)
		}
	}
	recent = append(recent, now)
	if len(recent) >= maxFailures {
		l.blocked[client] = now.Add(block)
		recent = nil
	}
	l.failures[client] = recent
}

// Succeeded forgets client's wrong tokens.
func (l *Lockout) Succeeded(client string) {
	l.mu.Lock()
	delete(l.failures, client)
	l.mu.Unlock()
}

func (l *Lockout) sweep(now time.Time) {
	for client, at := range l.failures {
		if len(at) == 0 || now.Sub(at[len(at)-1]) >= window {
			delete(l.failures, client)
		}
	}
	for client, until := range l.blocked {
		if !until.After(now) {
			delete(l.blocked, client)
		}
	}
}
