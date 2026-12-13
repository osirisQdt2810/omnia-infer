package main

import (
	"encoding/json"
	"strconv"
	"strings"
	"unicode"
)

// Reading proto3 JSON as agent.proto says a reader must: field names in lowerCamelCase as well
// as as written, and integers and doubles quoted as well as bare. (Unknown fields and enum names
// are already ignored or kept as strings.)

// U32 is a uint32 read from a JSON number or a quoted one.
type U32 uint32

func (n *U32) UnmarshalJSON(b []byte) error {
	v, err := strconv.ParseUint(strings.Trim(string(b), `"`), 10, 32)
	if err != nil {
		return err
	}
	*n = U32(v)
	return nil
}

// F64 is a double read from a JSON number or a quoted one.
type F64 float64

func (n *F64) UnmarshalJSON(b []byte) error {
	v, err := strconv.ParseFloat(strings.Trim(string(b), `"`), 64)
	if err != nil {
		return err
	}
	*n = F64(v)
	return nil
}

// decodeWire reads data into out, every lowerCamelCase field name read as its proto name.
func decodeWire(data []byte, out any) error {
	var raw any
	if err := json.Unmarshal(data, &raw); err != nil {
		return err
	}
	normal, err := json.Marshal(protoNames(raw, ""))
	if err != nil {
		return err
	}
	return json.Unmarshal(normal, out)
}

// protoNames renames every object key to its proto name (camelCase -> snake_case); a map
// field's own keys (env) are values, never renamed.
func protoNames(node any, parent string) any {
	switch v := node.(type) {
	case map[string]any:
		out := make(map[string]any, len(v))
		for key, value := range v {
			name := key
			if parent != "env" {
				name = snake(key)
			}
			out[name] = protoNames(value, name)
		}
		return out
	case []any:
		for i, value := range v {
			v[i] = protoNames(value, parent)
		}
	}
	return node
}

func snake(name string) string {
	var b strings.Builder
	for i, r := range name {
		if unicode.IsUpper(r) {
			if i > 0 {
				b.WriteByte('_')
			}
			b.WriteRune(unicode.ToLower(r))
			continue
		}
		b.WriteRune(r)
	}
	return b.String()
}
