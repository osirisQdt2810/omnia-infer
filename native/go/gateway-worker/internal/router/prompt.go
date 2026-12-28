package router

import (
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/core/pyjson"
)

// The bounds of a PromptInput (0.19, D31): the body sent, and its JSON encoding.
const (
	PromptMaxBody    = 1 << 20
	PromptMaxEncoded = 3 << 20
)

// PromptBody is PromptInput.of's body: the request body as text, or false when it is not sent
// (over 1 MiB, not UTF-8, or over 3 MiB once written as JSON).
func PromptBody(body []byte) (string, bool) {
	if len(body) > PromptMaxBody || !utf8.Valid(body) {
		return "", false
	}
	if len(body)*6 > PromptMaxEncoded && encodedLen(body) > PromptMaxEncoded {
		return "", false
	}
	return string(body), true
}

// encodedLen is len(json.dumps(text)): quotes and ASCII escapes counted.
func encodedLen(body []byte) int {
	n := 2
	for _, r := range string(body) {
		switch {
		case r == '"' || r == '\\' || r == '\n' || r == '\r' || r == '\t' || r == '\b' || r == '\f':
			n += 2
		case r < 0x20 || (r >= 0x7f && r < 0x10000):
			n += 6
		case r >= 0x10000:
			n += 12
		default:
			n++
		}
	}
	return n
}

// GivenTokens is TokenizeCall.given_tokens: whether a completion's prompt is already token ids
// (a non-empty list of integers from 0 to 2**32-1), so the supervisor may key it.
func GivenTokens(path string, body []byte) bool {
	if len(body) == 0 || len(body) > PromptMaxBody || !strings.HasSuffix(path, "/completions") ||
		strings.HasSuffix(path, "/chat/completions") {
		return false
	}
	v, err := pyjson.Loads(body)
	if err != nil || v.Kind != pyjson.Object {
		return false
	}
	prompt, ok := v.O.Get("prompt")
	if !ok || prompt.Kind != pyjson.Array || len(prompt.A) == 0 {
		return false
	}
	for _, item := range prompt.A {
		if item.Kind != pyjson.Int {
			return false
		}
		n, err := strconv.ParseUint(item.I, 10, 64)
		if err != nil || n >= 1<<32 {
			return false
		}
	}
	return true
}
