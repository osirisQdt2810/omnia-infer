package contracts

import (
	"errors"
	"fmt"
	"math"
	"reflect"
	"strconv"
	"strings"
	"sync"

	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/core/pyjson"
)

// ErrWire is a body that is not a valid message: not an object, a value of the wrong type, a
// number out of range or not finite, or two members of one oneof.
var ErrWire = errors.New("wire: not a valid message")

// Enum is a proto enum held as its number: its names, by number, the unspecified one first.
type Enum interface {
	EnumNames() []string
}

const uint32Max = math.MaxUint32

var enumType = reflect.TypeOf((*Enum)(nil)).Elem()

// field is one struct field as it travels: tag `pj:"<proto name>"`.
type field struct {
	index int
	wire  string
	camel string
}

var fieldCache sync.Map // reflect.Type -> []field

func fieldsOf(t reflect.Type) []field {
	if cached, ok := fieldCache.Load(t); ok {
		return cached.([]field)
	}
	var out []field
	for i := 0; i < t.NumField(); i++ {
		name := t.Field(i).Tag.Get("pj")
		if name == "" {
			continue
		}
		head, rest, _ := strings.Cut(name, "_")
		camel := head
		for _, word := range strings.Split(rest, "_") {
			if word != "" {
				camel += strings.ToUpper(word[:1]) + word[1:]
			}
		}
		out = append(out, field{index: i, wire: name, camel: camel})
	}
	fieldCache.Store(t, out)
	return out
}

func wireErr(name, format string, args ...any) error {
	return fmt.Errorf("%w: %s: %s", ErrWire, name, fmt.Sprintf(format, args...))
}

// Decode reads v (parsed JSON) into the message msg points at (a *struct): what is missing or
// null reads as its zero value; lowerCamelCase names are read too; unknown fields and enum
// names are ignored.
func Decode(v pyjson.Value, msg any) error {
	rv := reflect.ValueOf(msg).Elem()
	return decodeStruct(v, rv, rv.Type().Name())
}

func decodeStruct(v pyjson.Value, rv reflect.Value, name string) error {
	if v.Kind != pyjson.Object {
		return wireErr(name, "expects an object")
	}
	for _, f := range fieldsOf(rv.Type()) {
		raw, ok := v.O.Get(f.wire)
		if !ok || raw.Kind == pyjson.Null {
			raw, ok = v.O.Get(f.camel)
		}
		if !ok || raw.Kind == pyjson.Null {
			continue // zero value (or absent, for a field with presence)
		}
		if err := decodeInto(raw, rv.Field(f.index), f.wire); err != nil {
			return err
		}
	}
	return nil
}

func decodeInto(raw pyjson.Value, dst reflect.Value, name string) error {
	t := dst.Type()
	if t.Implements(enumType) {
		return decodeEnum(raw, dst, name)
	}
	switch t.Kind() {
	case reflect.Pointer:
		elem := reflect.New(t.Elem())
		if err := decodeInto(raw, elem.Elem(), name); err != nil {
			return err
		}
		dst.Set(elem)
		return nil
	case reflect.Struct:
		return decodeStruct(raw, dst, name)
	case reflect.Slice:
		if raw.Kind != pyjson.Array {
			return wireErr(name, "expected a list")
		}
		out := reflect.MakeSlice(t, 0, len(raw.A))
		for _, item := range raw.A {
			if item.Kind == pyjson.Null {
				continue
			}
			elem := reflect.New(t.Elem()).Elem()
			if err := decodeInto(item, elem, name); err != nil {
				return err
			}
			out = reflect.Append(out, elem)
		}
		dst.Set(out)
		return nil
	case reflect.Map:
		if raw.Kind != pyjson.Object {
			return wireErr(name, "expected an object")
		}
		out := reflect.MakeMapWithSize(t, raw.O.Len())
		for i := 0; i < raw.O.Len(); i++ {
			value := raw.O.At(i)
			if value.Kind != pyjson.String {
				return wireErr(name, "expected a string")
			}
			out.SetMapIndex(reflect.ValueOf(string(pyjson.WTF8(raw.O.Key(i)))),
				reflect.ValueOf(string(pyjson.WTF8(value.S))))
		}
		dst.Set(out)
		return nil
	case reflect.String:
		if raw.Kind != pyjson.String {
			return wireErr(name, "expected a string")
		}
		dst.SetString(string(pyjson.WTF8(raw.S)))
		return nil
	case reflect.Bool:
		if raw.Kind != pyjson.Bool {
			return wireErr(name, "expected a bool")
		}
		dst.SetBool(raw.B)
		return nil
	case reflect.Uint32:
		n, err := readUint32(raw, name)
		if err != nil {
			return err
		}
		dst.SetUint(uint64(n))
		return nil
	case reflect.Float64:
		f, err := readFloat(raw, name)
		if err != nil {
			return err
		}
		dst.SetFloat(f)
		return nil
	}
	return wireErr(name, "has no proto3 JSON form")
}

// readUint32 is an integer as ProtoJson reads one: a JSON integer, or a float or a decimal
// string that is integral; 0 to 2**32-1.
func readUint32(raw pyjson.Value, name string) (uint32, error) {
	switch raw.Kind {
	case pyjson.Int:
		n, err := strconv.ParseUint(raw.I, 10, 64)
		if err != nil || n > uint32Max {
			return 0, wireErr(name, "expected a uint32")
		}
		return uint32(n), nil
	case pyjson.Float, pyjson.String:
		f := raw.F
		if raw.Kind == pyjson.String {
			var ok bool
			if f, ok = pyFloat(raw.S); !ok {
				return 0, wireErr(name, "expected a uint32")
			}
		}
		if math.IsNaN(f) || math.IsInf(f, 0) || f != math.Trunc(f) || f < 0 || f > uint32Max {
			return 0, wireErr(name, "expected a uint32")
		}
		return uint32(f), nil
	}
	return 0, wireErr(name, "expected a uint32")
}

// readFloat is a double as ProtoJson reads one: a JSON number or a decimal string; finite.
func readFloat(raw pyjson.Value, name string) (float64, error) {
	var f float64
	switch raw.Kind {
	case pyjson.Int:
		var err error
		if f, err = strconv.ParseFloat(raw.I, 64); err != nil {
			return 0, wireErr(name, "expected a finite number")
		}
	case pyjson.Float:
		f = raw.F
	case pyjson.String:
		var ok bool
		if f, ok = pyFloat(raw.S); !ok {
			return 0, wireErr(name, "expected a number")
		}
	default:
		return 0, wireErr(name, "expected a finite number")
	}
	if math.IsNaN(f) || math.IsInf(f, 0) {
		return 0, wireErr(name, "expected a finite number")
	}
	return f, nil
}

// pyFloat is Python's float(str): surrounding white space, underscores between digits, and
// inf/nan spelled any case (refused afterwards as not finite).
func pyFloat(s pyjson.Str) (float64, bool) {
	text := strings.TrimSpace(s.String())
	if strings.Contains(text, "__") || strings.HasPrefix(text, "_") || strings.HasSuffix(text, "_") {
		return 0, false
	}
	text = strings.ReplaceAll(text, "_", "")
	lower := strings.ToLower(strings.TrimLeft(text, "+-"))
	if lower == "inf" || lower == "infinity" || lower == "nan" {
		return math.Inf(1), true
	}
	if strings.ContainsAny(lower, "xpi") { // Go reads hex floats and "inf" spellings Python does not
		return 0, false
	}
	f, err := strconv.ParseFloat(text, 64)
	if err != nil {
		var ne *strconv.NumError
		if errors.As(err, &ne) && ne.Err == strconv.ErrRange {
			return f, true
		}
		return 0, false
	}
	return f, true
}

func decodeEnum(raw pyjson.Value, dst reflect.Value, name string) error {
	names := reflect.Zero(dst.Type()).Interface().(Enum).EnumNames()
	index := int64(0)
	switch raw.Kind {
	case pyjson.String:
		text := string(pyjson.WTF8(raw.S))
		for i, n := range names {
			if n == text {
				index = int64(i)
			}
		}
	case pyjson.Int:
		n, err := strconv.ParseInt(raw.I, 10, 64)
		if err == nil && n >= 0 && n < int64(len(names)) {
			index = n
		}
	default:
		return wireErr(name, "expected an enum name")
	}
	dst.SetInt(index)
	return nil
}

// Encode writes the message msg points at as a proto3 JSON object: zero fields left out, a
// field with presence (a pointer) written whenever it is set.
func Encode(msg any) pyjson.Value {
	rv := reflect.ValueOf(msg)
	if rv.Kind() == reflect.Pointer {
		rv = rv.Elem()
	}
	return encodeStruct(rv)
}

func encodeStruct(rv reflect.Value) pyjson.Value {
	obj := pyjson.NewObj()
	for _, f := range fieldsOf(rv.Type()) {
		value := rv.Field(f.index)
		if value.Kind() == reflect.Pointer {
			if value.IsNil() {
				continue
			}
			// Presence: the value is written even at zero.
			obj.Set(pyjson.FromString(f.wire), encodeValue(value.Elem(), true))
			continue
		}
		if written, ok := encodeField(value); ok {
			obj.Set(pyjson.FromString(f.wire), written)
		}
	}
	return pyjson.Value{Kind: pyjson.Object, O: obj}
}

// encodeField is value as written, and false when it is its zero (left out).
func encodeField(value reflect.Value) (pyjson.Value, bool) {
	if value.Type().Implements(enumType) {
		return encodeValue(value, false), value.Int() != 0
	}
	switch value.Kind() {
	case reflect.Struct:
		written := encodeStruct(value)
		return written, written.O.Len() > 0
	case reflect.Slice, reflect.Map:
		return encodeValue(value, false), value.Len() > 0
	case reflect.String:
		return encodeValue(value, false), value.String() != ""
	case reflect.Bool:
		return encodeValue(value, false), value.Bool()
	case reflect.Uint32:
		return encodeValue(value, false), value.Uint() != 0
	case reflect.Float64:
		return encodeValue(value, false), value.Float() != 0
	}
	return pyjson.Value{}, false
}

func encodeValue(value reflect.Value, _ bool) pyjson.Value {
	if value.Type().Implements(enumType) {
		names := value.Interface().(Enum).EnumNames()
		i := int(value.Int())
		if i < 0 || i >= len(names) {
			i = 0
		}
		return pyjson.Text(names[i])
	}
	switch value.Kind() {
	case reflect.Struct:
		return encodeStruct(value)
	case reflect.Slice:
		items := make([]pyjson.Value, value.Len())
		for i := range items {
			items[i] = encodeValue(value.Index(i), false)
		}
		return pyjson.Value{Kind: pyjson.Array, A: items}
	case reflect.Map:
		obj := pyjson.NewObj()
		iter := value.MapRange()
		for iter.Next() {
			obj.Set(pyjson.FromString(iter.Key().String()), pyjson.Text(iter.Value().String()))
		}
		return pyjson.Value{Kind: pyjson.Object, O: obj}
	case reflect.String:
		return pyjson.Text(value.String())
	case reflect.Bool:
		return pyjson.Value{Kind: pyjson.Bool, B: value.Bool()}
	case reflect.Uint32:
		return pyjson.Value{Kind: pyjson.Int, I: strconv.FormatUint(value.Uint(), 10)}
	case reflect.Float64:
		return pyjson.Value{Kind: pyjson.Float, F: value.Float()}
	}
	return pyjson.Value{}
}

// Dumps is msg as compact proto3 JSON bytes (keys sorted).
func Dumps(msg any) []byte { return pyjson.Dumps(Encode(msg), pyjson.Frame) }

// Loads reads body (JSON) into msg (a *struct).
func Loads(body []byte, msg any) error {
	v, err := pyjson.Loads(body)
	if err != nil {
		return fmt.Errorf("%w: not JSON", ErrWire)
	}
	return Decode(v, msg)
}
