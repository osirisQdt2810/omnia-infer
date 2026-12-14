package pyjson

import (
	"math"
	"sort"
	"strconv"
	"strings"
)

// Style is how json.dumps is called.
type Style struct {
	// ASCII: ensure_ascii (every code point above 0x7e escaped).
	ASCII bool
	// SortKeys: sort_keys (keys by code point).
	SortKeys bool
	// Compact: separators (",", ":"); else (", ", ": "), the default with no indent.
	Compact bool
}

// The styles the worker writes with.
var (
	// Default is json.dumps(value): what reaches an engine.
	Default = Style{ASCII: true}
	// Sorted is json.dumps(value, sort_keys=True): D21's canonical text.
	Sorted = Style{ASCII: true, SortKeys: true}
	// Frame is json.dumps(value, sort_keys=True, separators=(",", ":")): a channel frame.
	Frame = Style{ASCII: true, SortKeys: true, Compact: true}
	// Response is Starlette's JSONResponse: compact, UTF-8.
	Response = Style{Compact: true}
)

// Dumps is json.dumps(v) in style st.
func Dumps(v Value, st Style) []byte {
	var b []byte
	return st.append(b, v)
}

func (st Style) append(b []byte, v Value) []byte {
	switch v.Kind {
	case Null:
		return append(b, "null"...)
	case Bool:
		if v.B {
			return append(b, "true"...)
		}
		return append(b, "false"...)
	case Int:
		return append(b, v.I...)
	case Float:
		return append(b, FloatRepr(v.F)...)
	case String:
		return st.AppendStr(b, v.S)
	case Array:
		b = append(b, '[')
		for i, item := range v.A {
			if i > 0 {
				b = st.itemSep(b)
			}
			b = st.append(b, item)
		}
		return append(b, ']')
	case Object:
		b = append(b, '{')
		order := make([]int, v.O.Len())
		for i := range order {
			order[i] = i
		}
		if st.SortKeys {
			sort.SliceStable(order, func(x, y int) bool {
				return Less(v.O.keys[order[x]], v.O.keys[order[y]])
			})
		}
		for n, i := range order {
			if n > 0 {
				b = st.itemSep(b)
			}
			b = st.AppendStr(b, v.O.keys[i])
			if st.Compact {
				b = append(b, ':')
			} else {
				b = append(b, ':', ' ')
			}
			b = st.append(b, v.O.vals[i])
		}
		return append(b, '}')
	}
	return b
}

func (st Style) itemSep(b []byte) []byte {
	if st.Compact {
		return append(b, ',')
	}
	return append(b, ',', ' ')
}

// Less orders two strings as Python compares str: by code point.
func Less(a, b Str) bool {
	for i := 0; i < len(a) && i < len(b); i++ {
		if a[i] != b[i] {
			return a[i] < b[i]
		}
	}
	return len(a) < len(b)
}

const hexDigits = "0123456789abcdef"

func appendU(b []byte, r rune) []byte {
	return append(b, '\\', 'u', hexDigits[r>>12&0xF], hexDigits[r>>8&0xF], hexDigits[r>>4&0xF],
		hexDigits[r&0xF])
}

// AppendStr appends s as a JSON string literal, escaped as json.dumps escapes it.
func (st Style) AppendStr(b []byte, s Str) []byte {
	b = append(b, '"')
	for _, r := range s {
		switch r {
		case '"':
			b = append(b, '\\', '"')
		case '\\':
			b = append(b, '\\', '\\')
		case '\n':
			b = append(b, '\\', 'n')
		case '\r':
			b = append(b, '\\', 'r')
		case '\t':
			b = append(b, '\\', 't')
		case '\b':
			b = append(b, '\\', 'b')
		case '\f':
			b = append(b, '\\', 'f')
		default:
			switch {
			case r < 0x20:
				b = appendU(b, r)
			case !st.ASCII:
				b = append(b, WTF8(Str{r})...)
			case r < 0x7F:
				b = append(b, byte(r))
			case r >= 0x10000:
				v := r - 0x10000
				b = appendU(b, 0xD800|(v>>10)&0x3FF)
				b = appendU(b, 0xDC00|v&0x3FF)
			default:
				b = appendU(b, r)
			}
		}
	}
	return append(b, '"')
}

// QuoteASCII is json.dumps(s) of a Go string: ASCII-escaped, quoted.
func QuoteASCII(s string) string { return string(Default.AppendStr(nil, FromString(s))) }

// FloatRepr is a float as json.dumps writes it: Python's repr (shortest round trip, with an
// exponent below 1e-4 and from 1e16), NaN and Infinity spelled as json writes them.
func FloatRepr(f float64) string {
	switch {
	case math.IsNaN(f):
		return "NaN"
	case math.IsInf(f, 1):
		return "Infinity"
	case math.IsInf(f, -1):
		return "-Infinity"
	}
	sign := ""
	if math.Signbit(f) {
		sign = "-"
		f = -f
	}
	if f == 0 {
		return sign + "0.0"
	}
	e := strconv.FormatFloat(f, 'e', -1, 64) // d[.ddd]e±XX
	mant, exp, _ := strings.Cut(e, "e")
	digits := strings.Replace(mant, ".", "", 1)
	x, _ := strconv.Atoi(exp)
	decpt := x + 1 // the value is 0.<digits> * 10^decpt
	switch {
	case decpt <= -4 || decpt > 16:
		out := digits[:1]
		if len(digits) > 1 {
			out += "." + digits[1:]
		}
		ex := decpt - 1
		es := "+"
		if ex < 0 {
			es = "-"
			ex = -ex
		}
		n := strconv.Itoa(ex)
		if len(n) < 2 {
			n = "0" + n
		}
		return sign + out + "e" + es + n
	case decpt <= 0:
		return sign + "0." + strings.Repeat("0", -decpt) + digits
	case decpt >= len(digits):
		return sign + digits + strings.Repeat("0", decpt-len(digits)) + ".0"
	default:
		return sign + digits[:decpt] + "." + digits[decpt:]
	}
}
