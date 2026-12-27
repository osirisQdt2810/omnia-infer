package pyjson

import (
	"errors"
	"math"
	"strconv"
)

// ErrInvalid is what json.loads raises (a ValueError): not JSON, or not UTF-8.
var ErrInvalid = errors.New("pyjson: not valid JSON")

// ErrUncertain is a body Python might read otherwise than this reader: nested deeper than
// MaxDepth (Python's recursion limit decides there), or an integer over Python's 4300-digit
// limit. A caller lets Python decide (the supervisor answers it).
var ErrUncertain = errors.New("pyjson: beyond what this reader decides like Python")

// MaxDepth is the deepest nesting read; deeper is ErrUncertain.
const MaxDepth = 400

// maxIntDigits is Python's int_max_str_digits default.
const maxIntDigits = 4300

// Loads parses data as json.loads(bytes) does: UTF-8 decoded with surrogatepass, a leading
// BOM skipped, Python's NaN/Infinity literals accepted, a repeated key's last value kept.
func Loads(data []byte) (Value, error) {
	if len(data) >= 3 && data[0] == 0xEF && data[1] == 0xBB && data[2] == 0xBF {
		data = data[3:] // json.loads reads such bytes as utf-8-sig
	}
	text, ok := decodeUTF8(data)
	if !ok {
		return Value{}, ErrInvalid
	}
	p := parser{s: text}
	p.space()
	v, err := p.value(0)
	if err != nil {
		return Value{}, err
	}
	p.space()
	if p.i != len(p.s) {
		return Value{}, ErrInvalid
	}
	return v, nil
}

// decodeUTF8 is bytes.decode("utf-8", "surrogatepass").
func decodeUTF8(b []byte) ([]rune, bool) {
	out := make([]rune, 0, len(b))
	for i := 0; i < len(b); {
		c := b[i]
		switch {
		case c < 0x80:
			out = append(out, rune(c))
			i++
		case c >= 0xC2 && c <= 0xDF:
			if i+1 >= len(b) || !cont(b[i+1]) {
				return nil, false
			}
			out = append(out, rune(c&0x1F)<<6|rune(b[i+1]&0x3F))
			i += 2
		case c >= 0xE0 && c <= 0xEF:
			if i+2 >= len(b) || !cont(b[i+1]) || !cont(b[i+2]) {
				return nil, false
			}
			r := rune(c&0x0F)<<12 | rune(b[i+1]&0x3F)<<6 | rune(b[i+2]&0x3F)
			if r < 0x800 { // overlong
				return nil, false
			}
			out = append(out, r) // surrogates pass (surrogatepass)
			i += 3
		case c >= 0xF0 && c <= 0xF4:
			if i+3 >= len(b) || !cont(b[i+1]) || !cont(b[i+2]) || !cont(b[i+3]) {
				return nil, false
			}
			r := rune(c&0x07)<<18 | rune(b[i+1]&0x3F)<<12 | rune(b[i+2]&0x3F)<<6 |
				rune(b[i+3]&0x3F)
			if r < 0x10000 || r > 0x10FFFF {
				return nil, false
			}
			out = append(out, r)
			i += 4
		default:
			return nil, false
		}
	}
	return out, true
}

func cont(b byte) bool { return b&0xC0 == 0x80 }

type parser struct {
	s []rune
	i int
}

func (p *parser) space() {
	for p.i < len(p.s) {
		switch p.s[p.i] {
		case ' ', '\t', '\n', '\r':
			p.i++
		default:
			return
		}
	}
}

func (p *parser) literal(word string) bool {
	if p.i+len(word) > len(p.s) {
		return false
	}
	for k := 0; k < len(word); k++ {
		if p.s[p.i+k] != rune(word[k]) {
			return false
		}
	}
	p.i += len(word)
	return true
}

func (p *parser) value(depth int) (Value, error) {
	if p.i >= len(p.s) {
		return Value{}, ErrInvalid
	}
	switch c := p.s[p.i]; {
	case c == '"':
		p.i++
		s, err := p.str()
		return Value{Kind: String, S: s}, err
	case c == '{':
		if depth >= MaxDepth {
			return Value{}, ErrUncertain
		}
		p.i++
		return p.object(depth + 1)
	case c == '[':
		if depth >= MaxDepth {
			return Value{}, ErrUncertain
		}
		p.i++
		return p.array(depth + 1)
	case c == 'n' && p.literal("null"):
		return Value{Kind: Null}, nil
	case c == 't' && p.literal("true"):
		return Value{Kind: Bool, B: true}, nil
	case c == 'f' && p.literal("false"):
		return Value{Kind: Bool}, nil
	case c == 'N' && p.literal("NaN"):
		return Value{Kind: Float, F: math.NaN()}, nil
	case c == 'I' && p.literal("Infinity"):
		return Value{Kind: Float, F: math.Inf(1)}, nil
	case c == '-' && p.i+1 < len(p.s) && p.s[p.i+1] == 'I':
		p.i++
		if p.literal("Infinity") {
			return Value{Kind: Float, F: math.Inf(-1)}, nil
		}
		return Value{}, ErrInvalid
	case c == '-' || (c >= '0' && c <= '9'):
		return p.number()
	}
	return Value{}, ErrInvalid
}

func (p *parser) number() (Value, error) {
	start := p.i
	if p.s[p.i] == '-' {
		p.i++
	}
	digits := p.i
	if p.i < len(p.s) && p.s[p.i] == '0' {
		p.i++
	} else {
		for p.i < len(p.s) && p.s[p.i] >= '0' && p.s[p.i] <= '9' {
			p.i++
		}
	}
	if p.i == digits {
		return Value{}, ErrInvalid
	}
	integer := true
	if p.i+1 < len(p.s) && p.s[p.i] == '.' && isDigit(p.s[p.i+1]) {
		integer = false
		p.i += 2
		for p.i < len(p.s) && isDigit(p.s[p.i]) {
			p.i++
		}
	}
	if p.i < len(p.s) && (p.s[p.i] == 'e' || p.s[p.i] == 'E') {
		k := p.i + 1
		if k < len(p.s) && (p.s[k] == '+' || p.s[k] == '-') {
			k++
		}
		if k < len(p.s) && isDigit(p.s[k]) {
			integer = false
			for k < len(p.s) && isDigit(p.s[k]) {
				k++
			}
			p.i = k
		}
	}
	lit := string(p.s[start:p.i])
	if integer {
		if p.i-digits > maxIntDigits {
			return Value{}, ErrUncertain
		}
		if lit == "-0" {
			lit = "0"
		}
		return Value{Kind: Int, I: lit}, nil
	}
	f, err := strconv.ParseFloat(lit, 64)
	if err != nil {
		var ne *strconv.NumError
		if !errors.As(err, &ne) || ne.Err != strconv.ErrRange {
			return Value{}, ErrInvalid
		}
		// Out of range: ParseFloat gives ±Inf or ±0 as Python's float() does.
	}
	return Value{Kind: Float, F: f}, nil
}

func isDigit(r rune) bool { return r >= '0' && r <= '9' }

func (p *parser) str() (Str, error) {
	out := Str{}
	for {
		if p.i >= len(p.s) {
			return nil, ErrInvalid
		}
		c := p.s[p.i]
		switch {
		case c == '"':
			p.i++
			return out, nil
		case c == '\\':
			p.i++
			if p.i >= len(p.s) {
				return nil, ErrInvalid
			}
			e := p.s[p.i]
			p.i++
			switch e {
			case '"', '\\', '/':
				out = append(out, e)
			case 'b':
				out = append(out, '\b')
			case 'f':
				out = append(out, '\f')
			case 'n':
				out = append(out, '\n')
			case 'r':
				out = append(out, '\r')
			case 't':
				out = append(out, '\t')
			case 'u':
				r, ok := p.hex4()
				if !ok {
					return nil, ErrInvalid
				}
				if r >= 0xD800 && r <= 0xDBFF && p.i+1 < len(p.s) && p.s[p.i] == '\\' &&
					p.s[p.i+1] == 'u' {
					save := p.i
					p.i += 2
					lo, ok := p.hex4()
					if ok && lo >= 0xDC00 && lo <= 0xDFFF {
						r = 0x10000 + (r-0xD800)<<10 + (lo - 0xDC00)
					} else {
						p.i = save // a lone high surrogate; the next escape read on its own
						if !ok {
							return nil, ErrInvalid
						}
					}
				}
				out = append(out, r)
			default:
				return nil, ErrInvalid
			}
		case c < 0x20:
			return nil, ErrInvalid // strict: no raw control characters
		default:
			out = append(out, c)
			p.i++
		}
	}
}

func (p *parser) hex4() (rune, bool) {
	if p.i+4 > len(p.s) {
		return 0, false
	}
	var r rune
	for k := 0; k < 4; k++ {
		c := p.s[p.i+k]
		switch {
		case c >= '0' && c <= '9':
			r = r<<4 | (c - '0')
		case c >= 'a' && c <= 'f':
			r = r<<4 | (c - 'a' + 10)
		case c >= 'A' && c <= 'F':
			r = r<<4 | (c - 'A' + 10)
		default:
			return 0, false
		}
	}
	p.i += 4
	return r, true
}

func (p *parser) object(depth int) (Value, error) {
	obj := NewObj()
	p.space()
	if p.i < len(p.s) && p.s[p.i] == '}' {
		p.i++
		return Value{Kind: Object, O: obj}, nil
	}
	for {
		if p.i >= len(p.s) || p.s[p.i] != '"' {
			return Value{}, ErrInvalid
		}
		p.i++
		key, err := p.str()
		if err != nil {
			return Value{}, err
		}
		p.space()
		if p.i >= len(p.s) || p.s[p.i] != ':' {
			return Value{}, ErrInvalid
		}
		p.i++
		p.space()
		v, err := p.value(depth)
		if err != nil {
			return Value{}, err
		}
		obj.Set(key, v)
		p.space()
		if p.i >= len(p.s) {
			return Value{}, ErrInvalid
		}
		switch p.s[p.i] {
		case ',':
			p.i++
			p.space()
		case '}':
			p.i++
			return Value{Kind: Object, O: obj}, nil
		default:
			return Value{}, ErrInvalid
		}
	}
}

func (p *parser) array(depth int) (Value, error) {
	var items []Value
	p.space()
	if p.i < len(p.s) && p.s[p.i] == ']' {
		p.i++
		return Value{Kind: Array, A: items}, nil
	}
	for {
		v, err := p.value(depth)
		if err != nil {
			return Value{}, err
		}
		items = append(items, v)
		p.space()
		if p.i >= len(p.s) {
			return Value{}, ErrInvalid
		}
		switch p.s[p.i] {
		case ',':
			p.i++
			p.space()
		case ']':
			p.i++
			return Value{Kind: Array, A: items}, nil
		default:
			return Value{}, ErrInvalid
		}
	}
}
