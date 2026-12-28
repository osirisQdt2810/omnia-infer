package pyjson

import (
	"strings"
	"unicode"
)

// Repr is Python's repr(str) of s, as the Python worker's messages quote an id
// (f"{ref.id!r}"): single quotes unless s holds a ' and no ", backslash escapes for the quote,
// \\, \t, \n, \r, and \x, \u or \U for what str.isprintable() refuses.
func Repr(s string) string { return ReprStr(FromString(s)) }

// ReprStr is Repr of a Python str.
func ReprStr(s Str) string {
	quote := '\''
	hasSingle, hasDouble := false, false
	for _, r := range s {
		if r == '\'' {
			hasSingle = true
		} else if r == '"' {
			hasDouble = true
		}
	}
	if hasSingle && !hasDouble {
		quote = '"'
	}
	var b strings.Builder
	b.WriteRune(quote)
	for _, r := range s {
		switch {
		case r == quote || r == '\\':
			b.WriteByte('\\')
			b.WriteRune(r)
		case r == '\t':
			b.WriteString(`\t`)
		case r == '\n':
			b.WriteString(`\n`)
		case r == '\r':
			b.WriteString(`\r`)
		case r < 0x20 || r == 0x7F:
			b.WriteString(`\x`)
			b.WriteByte(hexDigits[r>>4])
			b.WriteByte(hexDigits[r&0xF])
		case r < 0x7F:
			b.WriteRune(r)
		case printable(r):
			b.WriteRune(r)
		case r < 0x100:
			b.WriteString(`\x`)
			b.WriteByte(hexDigits[r>>4])
			b.WriteByte(hexDigits[r&0xF])
		case r < 0x10000:
			b.WriteString(`\u`)
			for shift := 12; shift >= 0; shift -= 4 {
				b.WriteByte(hexDigits[(r>>shift)&0xF])
			}
		default:
			b.WriteString(`\U`)
			for shift := 28; shift >= 0; shift -= 4 {
				b.WriteByte(hexDigits[(r>>shift)&0xF])
			}
		}
	}
	b.WriteRune(quote)
	return b.String()
}

// printable is str.isprintable() of one code point above ASCII: not a control, format,
// surrogate, private-use or unassigned code point, nor a separator other than the space.
func printable(r rune) bool {
	if r >= 0xD800 && r <= 0xDFFF {
		return false
	}
	if unicode.In(r, unicode.Cc, unicode.Cf, unicode.Co, unicode.Zl, unicode.Zp, unicode.Zs) {
		return false
	}
	return unicode.In(r, unicode.L, unicode.M, unicode.N, unicode.P, unicode.S)
}
