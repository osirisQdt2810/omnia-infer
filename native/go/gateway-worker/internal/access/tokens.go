// Package access is whether a request gets in, as the Python worker's AccessGuard decides:
// the home's token file (tokens.go), the lockout of a client that keeps presenting wrong tokens
// (lockout.go), and the scope each route needs (scopes.go).
package access

import (
	"crypto/sha256"
	"crypto/subtle"
	"encoding/hex"
	"encoding/json"
	"os"
	"sync"
	"time"
)

// Holder is who presented a token: its name, scopes and tenant.
type Holder struct {
	Name   string
	Scopes []string
	tenant string
}

// Tenant is the tenant it belongs to: its tenant field, else its own name.
func (h *Holder) Tenant() string {
	if h.tenant != "" {
		return h.tenant
	}
	return h.Name
}

// Permits says whether one of its scopes grants permission.
func (h *Holder) Permits(permission string) bool {
	for _, scope := range h.Scopes {
		if grants(scope, permission) {
			return true
		}
	}
	return false
}

// entry is one token of state/tokens.json, stored as its SHA-256 only.
type entry struct {
	Name           string   `json:"name"`
	SHA256         string   `json:"sha256"`
	PreviousSHA256 string   `json:"previous_sha256"`
	PreviousUntil  float64  `json:"previous_until"`
	Scopes         []string `json:"scopes"`
	Tenant         string   `json:"tenant"`
}

// Tokens is the home's token file, read again whenever it changes (revocation is immediate).
type Tokens struct {
	path string

	mu      sync.Mutex
	stamp   [2]int64 // mtime (ns) and size: what says it changed
	present bool
	entries []entry
}

// NewTokens reads path (state/tokens.json).
func NewTokens(path string) *Tokens { return &Tokens{path: path} }

// Verify is who holds the token presented (latin-1 header text, as Python reads it); nil for
// none. Every entry is compared, not stopping at the first, so timing does not tell where a
// token sits.
func (t *Tokens) Verify(presented string) (*Holder, error) {
	if presented == "" {
		return nil, nil
	}
	entries, err := t.load()
	if err != nil {
		return nil, err
	}
	sum := sha256.Sum256(latin1UTF8(presented))
	digest := hex.EncodeToString(sum[:])
	now := float64(time.Now().UnixNano()) / 1e9
	var match *Holder
	for _, e := range entries {
		current := subtle.ConstantTimeCompare([]byte(digest), []byte(e.SHA256)) == 1
		previous := subtle.ConstantTimeCompare([]byte(digest), []byte(e.PreviousSHA256)) == 1 &&
			now < e.PreviousUntil
		if current || previous {
			scopes := e.Scopes
			if len(scopes) == 0 {
				scopes = []string{"use"}
			}
			match = &Holder{Name: e.Name, Scopes: scopes, tenant: e.Tenant}
		}
	}
	return match, nil
}

// latin1UTF8 is a header value read as latin-1, encoded as UTF-8 (Python's
// presented.encode("utf-8")).
func latin1UTF8(s string) []byte {
	out := make([]byte, 0, len(s))
	for i := 0; i < len(s); i++ {
		c := s[i]
		if c < 0x80 {
			out = append(out, c)
		} else {
			out = append(out, 0xC0|c>>6, 0x80|c&0x3F)
		}
	}
	return out
}

func (t *Tokens) load() ([]entry, error) {
	t.mu.Lock()
	defer t.mu.Unlock()
	info, err := os.Stat(t.path)
	if os.IsNotExist(err) {
		t.present, t.entries = false, nil
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	stamp := [2]int64{info.ModTime().UnixNano(), info.Size()}
	if t.present && stamp == t.stamp {
		return t.entries, nil
	}
	raw, err := os.ReadFile(t.path)
	if err != nil {
		return nil, err
	}
	var data struct {
		Tokens []entry `json:"tokens"`
	}
	if len(raw) > 0 {
		if err := json.Unmarshal(raw, &data); err != nil {
			return nil, err
		}
	}
	t.entries, t.stamp, t.present = data.Tokens, stamp, true
	return t.entries, nil
}
