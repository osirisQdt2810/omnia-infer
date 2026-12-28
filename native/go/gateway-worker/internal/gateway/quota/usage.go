package quota

import (
	"bytes"
	"strconv"

	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/core/pyjson"
)

// Usage is what one reply used: its usage when the engine reports one, else an estimate.
type Usage struct {
	PromptTokens, CompletionTokens int64
	Estimated                      bool
	// CachedTokens: prompt_tokens_details.cached_tokens; -1 when the engine does not say.
	CachedTokens int64
}

// Total is the prompt and completion tokens.
func (u Usage) Total() int64 { return u.PromptTokens + u.CompletionTokens }

// nonNegativeInt is a JSON integer (never a bool) from 0 up, as Usage.of accepts one.
func nonNegativeInt(v pyjson.Value) (int64, bool) {
	if v.Kind != pyjson.Int {
		return 0, false
	}
	n, err := strconv.ParseInt(v.I, 10, 64)
	return n, err == nil && n >= 0
}

// usageOf is Usage.of: an OpenAI usage object; false when it is not one.
func usageOf(data pyjson.Value) (Usage, bool) {
	if data.Kind != pyjson.Object {
		return Usage{}, false
	}
	promptValue, _ := data.O.Get("prompt_tokens")
	prompt, ok := nonNegativeInt(promptValue)
	if !ok {
		return Usage{}, false
	}
	completion := int64(0)
	if v, present := data.O.Get("completion_tokens"); present {
		if completion, ok = nonNegativeInt(v); !ok {
			return Usage{}, false
		}
	}
	cached := int64(-1)
	if details, ok := data.O.Get("prompt_tokens_details"); ok && details.Kind == pyjson.Object {
		if v, ok := details.O.Get("cached_tokens"); ok {
			if n, ok := nonNegativeInt(v); ok {
				cached = n
			}
		}
	}
	return Usage{PromptTokens: prompt, CompletionTokens: completion, CachedTokens: cached}, true
}

// UsageOfBody is UsageTap.of_body: a whole JSON reply's usage, else an estimate (a quarter of
// the request's bytes as prompt tokens, none for the completion).
func UsageOfBody(body []byte, requestBytes int) Usage {
	if len(body) > 0 {
		if data, err := pyjson.Loads(body); err == nil && data.Kind == pyjson.Object {
			if usage, ok := data.O.Get("usage"); ok {
				if u, ok := usageOf(usage); ok {
					return u
				}
			}
		}
	}
	return Usage{PromptTokens: int64(requestBytes / 4), Estimated: true, CachedTokens: -1}
}

var (
	eventMark = []byte("data:")
	usageKey  = []byte(`"usage"`)
	doneMark  = []byte("[DONE]")
)

// TailBytes is how much of a stream's end a UsageTap keeps.
const TailBytes = 8192

// UsageTap is a streamed reply's usage: Feed sees every chunk (counting its SSE events and
// keeping the last TailBytes), Usage reads the last event carrying a usage, else estimates.
type UsageTap struct {
	requestBytes int
	events       int64
	tail         []byte
	carry        []byte
}

// NewUsageTap watches a stream whose request was requestBytes long.
func NewUsageTap(requestBytes int) *UsageTap { return &UsageTap{requestBytes: requestBytes} }

// Feed takes one chunk as relayed: its events counted (one split across chunks included).
func (t *UsageTap) Feed(chunk []byte) {
	joined := append(append([]byte{}, t.carry...), chunk...)
	t.events += int64(bytes.Count(joined, eventMark))
	keep := len(eventMark) - 1
	if len(joined) < keep {
		keep = len(joined)
	}
	t.carry = append(t.carry[:0], joined[len(joined)-keep:]...)
	t.tail = append(t.tail, chunk...)
	if len(t.tail) > 2*TailBytes {
		t.tail = append([]byte{}, t.tail[len(t.tail)-TailBytes:]...)
	}
}

// Usage is what the stream used, as far as it went.
func (t *UsageTap) Usage() Usage {
	tail := t.tail
	if len(tail) > TailBytes {
		tail = tail[len(tail)-TailBytes:]
	}
	var starts []int
	for i := 0; ; {
		at := bytes.Index(tail[i:], usageKey)
		if at < 0 {
			break
		}
		at += i
		k := skipSpace(tail, at+len(usageKey))
		if k < len(tail) && tail[k] == ':' {
			starts = append(starts, at)
		}
		i = at + len(usageKey)
	}
	for n := len(starts) - 1; n >= 0; n-- {
		at := starts[n]
		start := bytes.LastIndexByte(tail[:at], '\n') + 1
		end := bytes.IndexByte(tail[at:], '\n')
		line := tail[start:]
		if end >= 0 {
			line = tail[start : at+end]
		}
		line = bytes.Trim(line, " \t\n\r\x0b\x0c")
		if !bytes.HasPrefix(line, eventMark) {
			continue
		}
		data, err := pyjson.Loads(line[len(eventMark):])
		if err != nil || data.Kind != pyjson.Object {
			continue
		}
		if usage, ok := data.O.Get("usage"); ok {
			if u, ok := usageOf(usage); ok {
				return u
			}
		}
	}
	done := int64(0)
	if bytes.Contains(tail, doneMark) {
		done = 1
	}
	completion := t.events - done
	if completion < 0 {
		completion = 0
	}
	return Usage{PromptTokens: int64(t.requestBytes / 4), CompletionTokens: completion,
		Estimated: true, CachedTokens: -1}
}

// skipSpace is the first index from i that is not regex \s (ASCII white space).
func skipSpace(b []byte, i int) int {
	for i < len(b) {
		switch b[i] {
		case ' ', '\t', '\n', '\r', '\f', '\v':
			i++
		default:
			return i
		}
	}
	return i
}
