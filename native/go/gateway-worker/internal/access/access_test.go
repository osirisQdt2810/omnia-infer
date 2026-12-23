package access

import (
	"crypto/sha256"
	"encoding/hex"
	"os"
	"path/filepath"
	"strconv"
	"testing"
	"time"
)

func digest(token string) string {
	sum := sha256.Sum256([]byte(token))
	return hex.EncodeToString(sum[:])
}

func TestATokenIsVerifiedByItsDigestWithItsScopesAndTenant(t *testing.T) {
	path := filepath.Join(t.TempDir(), "tokens.json")
	until := float64(time.Now().Add(time.Hour).Unix())
	write := func(text string) {
		if err := os.WriteFile(path, []byte(text), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	write(`{"tokens": [{"name": "a", "sha256": "` + digest("omnia-a") + `"},
	  {"name": "b", "sha256": "` + digest("omnia-b2") + `", "previous_sha256": "` +
		digest("omnia-b1") + `", "previous_until": ` + jsonFloat(until) + `,
	   "scopes": ["models.read"], "tenant": "team"}]}`)
	tokens := NewTokens(path)
	a, err := tokens.Verify("omnia-a")
	if err != nil || a == nil || a.Name != "a" || a.Tenant() != "a" || !a.Permits(InferText) ||
		a.Permits(ClusterAdmin) {
		t.Fatalf("a: %+v %v", a, err)
	}
	b, _ := tokens.Verify("omnia-b1") // the rotated token, within its grace
	if b == nil || b.Tenant() != "team" || b.Permits(InferText) || !b.Permits(ModelsRead) {
		t.Fatalf("b: %+v", b)
	}
	if none, _ := tokens.Verify("omnia-c"); none != nil {
		t.Fatal("an unknown token was taken")
	}
	write(`{"tokens": []}`) // revoked: read again at once
	time.Sleep(10 * time.Millisecond)
	_ = os.Chtimes(path, time.Now().Add(time.Second), time.Now().Add(time.Second))
	if gone, _ := tokens.Verify("omnia-a"); gone != nil {
		t.Fatal("a revoked token still works")
	}
}

func jsonFloat(f float64) string { return strconv.FormatFloat(f, 'f', -1, 64) }

func TestNoTokenFileVerifiesNothing(t *testing.T) {
	if holder, err := NewTokens(filepath.Join(t.TempDir(), "none.json")).Verify("x"); holder != nil ||
		err != nil {
		t.Fatal(holder, err)
	}
}

func TestTheLockoutBlocksAClientAfterTenWrongTokensForFifteenMinutes(t *testing.T) {
	now := time.Unix(1000, 0)
	l := NewLockout()
	l.now = func() time.Time { return now }
	for i := 0; i < 9; i++ {
		l.Failed("203.0.113.7")
	}
	if l.Blocked("203.0.113.7") != 0 {
		t.Fatal("blocked after nine")
	}
	l.Failed("203.0.113.7")
	if left := l.Blocked("203.0.113.7"); left != 15*time.Minute {
		t.Fatalf("left %v", left)
	}
	if l.Blocked("198.51.100.1") != 0 {
		t.Fatal("another client is blocked")
	}
	now = now.Add(15 * time.Minute)
	if l.Blocked("203.0.113.7") != 0 {
		t.Fatal("still blocked after its fifteen minutes")
	}
	l.Failed("198.51.100.1")
	l.Succeeded("198.51.100.1")
	for i := 0; i < 9; i++ {
		l.Failed("198.51.100.1")
	}
	if l.Blocked("198.51.100.1") != 0 {
		t.Fatal("a success did not forget the failures before it")
	}
}

func TestFailuresOutsideTheWindowDoNotCount(t *testing.T) {
	now := time.Unix(1000, 0)
	l := NewLockout()
	l.now = func() time.Time { return now }
	for i := 0; i < 9; i++ {
		l.Failed("c")
	}
	now = now.Add(11 * time.Minute)
	l.Failed("c")
	if l.Blocked("c") != 0 {
		t.Fatal("old failures counted")
	}
}

func TestTheScopeTableFailsClosed(t *testing.T) {
	cases := map[[2]string]string{
		{"POST", "/v1/chat/completions"}:     InferText,
		{"POST", "/v1/embeddings"}:           InferEmbeddings,
		{"POST", "/v1/audio/transcriptions"}: InferAudio,
		{"POST", "/v1/images/generations"}:   InferImage,
		{"POST", "/v1/ocr"}:                  InferOcr,
		{"GET", "/v1/models"}:                ModelsRead,
		{"GET", "/metrics"}:                  ModelsRead,
		{"GET", "/admin/routes"}:             ClusterAdmin,
		{"POST", "/admin/models/x/prepare"}:  ModelsManage,
		{"PATCH", "/v1/chat/completions"}:    ClusterAdmin,
		{"GET", "/somewhere/else"}:           ClusterAdmin,
	}
	for request, want := range cases {
		if got := ScopeFor(request[0], request[1]); got != want {
			t.Errorf("%v: want %s, got %s", request, want, got)
		}
	}
}

func TestThePresentedKeyIsTheBearerElseTheApiKey(t *testing.T) {
	cases := []struct{ auth, key, want string }{
		{"Bearer abc", "", "abc"}, {"  bearer   abc  ", "", "abc"}, {"Basic abc", "k", "k"},
		{"Bearer ", " k ", "k"}, {"", "", ""}, {"Bearer a b", "", "a b"},
	}
	for _, c := range cases {
		if got := PresentedKey(c.auth, c.key); got != c.want {
			t.Errorf("%q %q: want %q, got %q", c.auth, c.key, c.want, got)
		}
	}
}

func TestARefusalSaysWhatOnlyAdminGrants(t *testing.T) {
	if got := Refusal("r", InferText); got != "this token lacks the infer.text scope "+
		"(omnia-infer token set r --scope infer.text)" {
		t.Fatal(got)
	}
	if got := Refusal("r", ClusterAdmin); got != "this token may use the server but not "+
		"change it; an admin token can (omnia-infer token issue <name> --admin)" {
		t.Fatal(got)
	}
}
