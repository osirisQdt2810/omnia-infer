package router

import (
	"encoding/binary"
	"fmt"
	"strings"
	"unicode"

	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/core/pyjson"
)

// The bounds RouteRequest reads within.
const (
	ChunkChars   = 512
	MaxChunks    = 64
	MaxBodyBytes = 1 << 20
	// SniffBytes: a body is a JSON object only with a "{" first in these, after white space.
	SniffBytes = 256
)

// sessionHeader is the header a client names its conversation with (any case).
const sessionHeader = "x-session-id"

// Request is what the router reads of one request: its chunk hashes and session digest.
type Request struct {
	Chunks  []uint64
	Session string
	// Canonical: the prompt text was read as the Python worker reads it. False: a body this
	// reader cannot be sure of (a non-text role, nesting too deep), sent with no digest.
	Canonical bool
}

// Hex is the chunks as 16 hex digits each, as RouteDigest carries them.
func (r Request) Hex() []string {
	out := make([]string, len(r.Chunks))
	for i, c := range r.Chunks {
		out[i] = fmt.Sprintf("%016x", c)
	}
	return out
}

// Header is one request header as the Python worker holds it (latin-1 text).
type Header struct {
	Name, Value string
}

// Read is RouteRequest.of(body, headers): the session from the X-Session-Id header (the first,
// any case, stripped), else the body's "user"; the prompt from a JSON object body's tools,
// messages, prompt or input; its leading full chunks hashed.
func Read(body []byte, headers []Header) Request {
	var session pyjson.Str
	for _, h := range headers {
		if strings.EqualFold(h.Name, sessionHeader) {
			session = strip(pyjson.FromLatin1(h.Value))
			break
		}
	}
	payload, sure := payloadOf(body)
	if len(session) == 0 && payload != nil {
		if user, ok := payload.Get("user"); ok && user.Kind == pyjson.String {
			session = strip(user.S)
		}
	}
	out := Request{Canonical: sure}
	if len(session) > 0 {
		out.Session = fmt.Sprintf("%016x", Sum64(pyjson.WTF8(session)))
	}
	if payload == nil {
		return out
	}
	text, ok := prompt(payload)
	if !ok {
		out.Canonical = false
		return out
	}
	out.Chunks = Chained(text)
	return out
}

// payloadOf is the body as a JSON object (nil for anything else); false when this reader
// cannot decide as Python does.
func payloadOf(body []byte) (*pyjson.Obj, bool) {
	if len(body) == 0 || len(body) > MaxBodyBytes || !Sniff(body) {
		return nil, true
	}
	v, err := pyjson.Loads(body)
	if err == pyjson.ErrUncertain {
		return nil, false
	}
	if err != nil || v.Kind != pyjson.Object {
		return nil, true
	}
	return v.O, true
}

// Sniff is body[:256].lstrip()[:1] == b"{": bytes.lstrip's ASCII white space, then a "{".
func Sniff(body []byte) bool {
	head := body
	if len(head) > SniffBytes {
		head = head[:SniffBytes]
	}
	for _, c := range head {
		switch c {
		case ' ', '\t', '\n', '\r', '\x0b', '\x0c':
			continue
		case '{':
			return true
		default:
			return false
		}
	}
	return false
}

// Chained is h_i = blake2b-64(h_(i-1) as 8 big-endian bytes + chunk_i as WTF-8) for the text's
// leading full chunks of 512 code points, at most 64.
func Chained(text pyjson.Str) []uint64 {
	count := len(text) / ChunkChars
	if count > MaxChunks {
		count = MaxChunks
	}
	out := make([]uint64, 0, count)
	var previous uint64
	var prefix [8]byte
	for i := 0; i < count; i++ {
		binary.BigEndian.PutUint64(prefix[:], previous)
		previous = Sum64(prefix[:], pyjson.WTF8(text[i*ChunkChars:(i+1)*ChunkChars]))
		out = append(out, previous)
	}
	return out
}

// prompt is RouteRequest._prompt: the tools dumped with sorted keys, then each message's role,
// \x1f, its content and \x1e; else prompt (a string, or its strings joined by \x1e); else input.
// False where Python's text holds what this reader does not write (str() of a non-text role).
func prompt(payload *pyjson.Obj) (pyjson.Str, bool) {
	var text pyjson.Str
	if tools, ok := payload.Get("tools"); ok && tools.Kind != pyjson.Null {
		text = decodeOwn(pyjson.Dumps(tools, pyjson.Sorted))
	}
	if messages, ok := payload.Get("messages"); ok && messages.Kind == pyjson.Array {
		for _, message := range messages.A {
			if message.Kind != pyjson.Object {
				continue
			}
			role := pyjson.Str{}
			if r, ok := message.O.Get("role"); ok {
				if role, ok = str(r); !ok {
					return nil, false
				}
			}
			content, _ := message.O.Get("content")
			text = append(text, role...)
			text = append(text, 0x1f)
			text = append(text, contentText(content)...)
			text = append(text, 0x1e)
		}
		return text, true
	}
	for _, field := range []string{"prompt", "input"} {
		value, ok := payload.Get(field)
		if !ok {
			continue
		}
		switch value.Kind {
		case pyjson.String:
			return append(text, value.S...), true
		case pyjson.Array:
			first := true
			for _, item := range value.A {
				if item.Kind != pyjson.String {
					continue
				}
				if !first {
					text = append(text, 0x1e)
				}
				first = false
				text = append(text, item.S...)
			}
			return text, true
		}
	}
	return text, true
}

// contentText is RouteRequest._content: a string as it is, each part's text, any other part
// (or content) dumped with sorted keys; nothing for null.
func contentText(content pyjson.Value) pyjson.Str {
	switch content.Kind {
	case pyjson.Null:
		return nil
	case pyjson.String:
		return content.S
	case pyjson.Array:
		var out pyjson.Str
		for _, part := range content.A {
			if part.Kind == pyjson.Object {
				if t, ok := part.O.Get("text"); ok && t.Kind == pyjson.String {
					out = append(out, t.S...)
					continue
				}
			}
			out = append(out, decodeOwn(pyjson.Dumps(part, pyjson.Sorted))...)
		}
		return out
	}
	return decodeOwn(pyjson.Dumps(content, pyjson.Sorted))
}

// decodeOwn is ASCII JSON text (what Sorted writes) as a Str.
func decodeOwn(ascii []byte) pyjson.Str {
	out := make(pyjson.Str, len(ascii))
	for i, c := range ascii {
		out[i] = rune(c)
	}
	return out
}

// str is f"{value}" of a scalar (Python's str()); false for a list or an object, whose str()
// is Python's repr, not written here.
func str(v pyjson.Value) (pyjson.Str, bool) {
	switch v.Kind {
	case pyjson.String:
		return v.S, true
	case pyjson.Null:
		return pyjson.FromString("None"), true
	case pyjson.Bool:
		if v.B {
			return pyjson.FromString("True"), true
		}
		return pyjson.FromString("False"), true
	case pyjson.Int:
		return pyjson.FromString(v.I), true
	case pyjson.Float:
		switch text := pyjson.FloatRepr(v.F); text {
		case "NaN":
			return pyjson.FromString("nan"), true
		case "Infinity":
			return pyjson.FromString("inf"), true
		case "-Infinity":
			return pyjson.FromString("-inf"), true
		default:
			return pyjson.FromString(text), true
		}
	}
	return nil, false
}

// strip is Python's str.strip(): Unicode white space (Go's, plus \x1c-\x1f, which Python
// counts as separators).
func strip(s pyjson.Str) pyjson.Str {
	space := func(r rune) bool { return (r >= 0x1c && r <= 0x1f) || unicode.IsSpace(r) }
	start, end := 0, len(s)
	for start < end && space(s[start]) {
		start++
	}
	for end > start && space(s[end-1]) {
		end--
	}
	return s[start:end]
}
