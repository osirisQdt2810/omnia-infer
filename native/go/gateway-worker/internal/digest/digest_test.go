package digest

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

// contracts/conformance/routing/v1/requests: what a request reads as (D21), the same chunks and
// session in every language.
var requests = filepath.Join("..", "..", "..", "..", "..", "contracts", "conformance", "routing",
	"v1", "requests")

func TestEveryRequestVectorReadsExactly(t *testing.T) {
	paths, _ := filepath.Glob(filepath.Join(requests, "*.json"))
	if len(paths) < 10 {
		t.Fatalf("only %d request vectors", len(paths))
	}
	for _, path := range paths {
		raw, _ := os.ReadFile(path)
		var vector struct {
			BodyText   *string           `json:"body_text"`
			BodyBase64 string            `json:"body_base64"`
			PadToBytes int               `json:"pad_to_bytes"`
			Headers    map[string]string `json:"headers"`
			Chunks     []string          `json:"chunks"`
			Session    string            `json:"session"`
		}
		if err := json.Unmarshal(raw, &vector); err != nil {
			t.Fatal(err)
		}
		body := []byte{}
		if vector.BodyText != nil {
			body = []byte(*vector.BodyText)
		} else {
			body, _ = base64.StdEncoding.DecodeString(vector.BodyBase64)
		}
		if vector.PadToBytes > len(body) {
			body = append(body, bytes.Repeat([]byte(" "), vector.PadToBytes-len(body))...)
		}
		var headers []Header
		for k, v := range vector.Headers {
			headers = append(headers, Header{k, v})
		}
		got := Read(body, headers)
		if !got.Canonical {
			t.Errorf("%s: not read canonically", path)
		}
		chunks := got.Hex()
		if len(vector.Chunks) == 0 && len(chunks) == 0 {
			chunks = vector.Chunks
		}
		if !equal(chunks, vector.Chunks) || got.Session != vector.Session {
			t.Errorf("%s:\n want %v %q\n got  %v %q", path, vector.Chunks, vector.Session,
				chunks, got.Session)
		}
	}
}

func equal(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func TestBlake2b64IsPythons(t *testing.T) {
	// hashlib.blake2b(b"", digest_size=8) and of 300 bytes (two blocks).
	if got := Sum64(nil); got != 0xe4a6a0577479b2b4 {
		t.Errorf("empty: %016x", got)
	}
	if got := Sum64(bytes.Repeat([]byte("a"), 300)); got != 0x8b397aa4c75429a2 {
		t.Errorf("two blocks: %016x", got)
	}
}

func TestANonTextRoleIsReadAsPythonsStr(t *testing.T) {
	a := Read([]byte(`{"messages":[{"role":null,"content":"x"}]}`), nil)
	if !a.Canonical {
		t.Fatal("a null role is str()'d")
	}
	b := Read([]byte(`{"messages":[{"role":["x"],"content":"x"}]}`), nil)
	if b.Canonical {
		t.Fatal("a list role is Python's repr: not read")
	}
}

func TestPromptBodyBounds(t *testing.T) {
	if _, ok := PromptBody([]byte{0xff}); ok {
		t.Error("not UTF-8")
	}
	if _, ok := PromptBody(bytes.Repeat([]byte("a"), PromptMaxBody+1)); ok {
		t.Error("over 1 MiB")
	}
	if _, ok := PromptBody(bytes.Repeat([]byte("\x01"), PromptMaxBody)); ok {
		t.Error("over 3 MiB written")
	}
	if !GivenTokens("/v1/completions", []byte(`{"prompt":[1,2,3]}`)) ||
		GivenTokens("/v1/chat/completions", []byte(`{"prompt":[1]}`)) ||
		GivenTokens("/v1/completions", []byte(`{"prompt":[true]}`)) {
		t.Error("given tokens")
	}
}
