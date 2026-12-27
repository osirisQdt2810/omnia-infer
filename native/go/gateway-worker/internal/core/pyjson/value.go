// Package pyjson reads and writes JSON exactly as CPython's json module does, where the worker
// must produce the bytes a Python worker produces: the body sent to an engine
// (json.dumps of the parsed request), D21's canonical prompt text (json.dumps with sorted
// keys), the gateway channel's frames (sorted keys, compact) and the error bodies (compact,
// UTF-8).
//
// A string is held as Python holds it: a sequence of code points, where a lone surrogate
// (an escaped "\ud800" with no pair) is a code point of its own. An integer keeps its digits
// (Python's are unbounded), an object keeps its keys in first-seen order with the last value
// of a repeated key (dict(pairs)).
package pyjson

// Kind is a JSON value's type.
type Kind uint8

// The kinds of a Value.
const (
	Null Kind = iota
	Bool
	Int
	Float
	String
	Array
	Object
)

// Str is a Python str: its code points, lone surrogates included.
type Str []rune

// Value is one parsed JSON value.
type Value struct {
	Kind Kind
	B    bool
	// I is an integer's decimal digits, with a leading "-" when negative ("-0" reads as "0").
	I string
	F float64
	S Str
	A []Value
	O *Obj
}

// Obj is a JSON object: keys in the order first seen, each with the last value given.
type Obj struct {
	keys  []Str
	vals  []Value
	index map[string]int
}

// NewObj returns an empty object.
func NewObj() *Obj { return &Obj{index: map[string]int{}} }

// Len is the number of distinct keys.
func (o *Obj) Len() int { return len(o.keys) }

// Key is the i-th key, in first-seen order.
func (o *Obj) Key(i int) Str { return o.keys[i] }

// At is the i-th value.
func (o *Obj) At(i int) Value { return o.vals[i] }

// Set sets key to v: a new key goes last, a known one keeps its place (Python's dict).
func (o *Obj) Set(key Str, v Value) {
	k := key.Key()
	if i, ok := o.index[k]; ok {
		o.vals[i] = v
		return
	}
	o.index[k] = len(o.keys)
	o.keys = append(o.keys, key)
	o.vals = append(o.vals, v)
}

// Get is key's value, and whether the object has it.
func (o *Obj) Get(key string) (Value, bool) {
	i, ok := o.index[key]
	if !ok {
		return Value{}, false
	}
	return o.vals[i], true
}

// Key is a lossless map key for s (WTF-8: a lone surrogate encoded as its three bytes).
func (s Str) Key() string { return string(WTF8(s)) }

// String is s as Go text; a lone surrogate becomes U+FFFD (for logs and labels only).
func (s Str) String() string { return string([]rune(s)) }

// HasSurrogate says whether s holds a lone surrogate.
func (s Str) HasSurrogate() bool {
	for _, r := range s {
		if r >= 0xD800 && r <= 0xDFFF {
			return true
		}
	}
	return false
}

// FromString is a Go string as a Str: UTF-8, where a surrogate's own three bytes (WTF-8, as
// WTF8 writes them) read back as that surrogate; any other invalid byte as U+FFFD.
func FromString(s string) Str {
	for i := 0; i < len(s); i++ {
		if s[i] == 0xED {
			if runes, ok := decodeUTF8([]byte(s)); ok {
				return Str(runes)
			}
			break
		}
	}
	return Str([]rune(s))
}

// FromLatin1 is header bytes read as Python reads them (latin-1: each byte one code point).
func FromLatin1(s string) Str {
	out := make(Str, len(s))
	for i := 0; i < len(s); i++ {
		out[i] = rune(s[i])
	}
	return out
}

// WTF8 is s encoded as UTF-8, a lone surrogate as its own three bytes (Python's
// encode("utf-8", "surrogatepass")).
func WTF8(s Str) []byte {
	out := make([]byte, 0, len(s))
	for _, r := range s {
		switch {
		case r < 0x80:
			out = append(out, byte(r))
		case r < 0x800:
			out = append(out, byte(0xC0|r>>6), byte(0x80|r&0x3F))
		case r < 0x10000:
			out = append(out, byte(0xE0|r>>12), byte(0x80|(r>>6)&0x3F), byte(0x80|r&0x3F))
		default:
			out = append(out, byte(0xF0|r>>18), byte(0x80|(r>>12)&0x3F),
				byte(0x80|(r>>6)&0x3F), byte(0x80|r&0x3F))
		}
	}
	return out
}

// Text is a string value.
func Text(s string) Value { return Value{Kind: String, S: FromString(s)} }

// IsStr says whether v is a string, and gives it.
func (v Value) IsStr() (Str, bool) { return v.S, v.Kind == String }
