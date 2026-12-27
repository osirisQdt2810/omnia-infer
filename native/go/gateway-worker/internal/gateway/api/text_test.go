package api

import (
	"strings"
	"testing"
)

func TestOnlyABodyFastAPIWouldTakeAsIsIsReadHere(t *testing.T) {
	cases := []struct {
		body, contentType string
		chat, ok          bool
	}{
		{`{"model": "m", "messages": [{"role": "user", "content": [1]}]}`, "", true, true},
		{`{"model": "m", "stream": true, "temperature": 1, "max_tokens": null}`,
			"application/json; charset=utf-8", true, true},
		{`{"model": "m", "prompt": [1, 2]}`, "application/vnd.x+json", false, true},
		{`{"model": "m"}`, "text/plain", true, false},
		{`{"messages": []}`, "", true, false},
		{`{"model": 5}`, "", true, false},
		{`{"model": "m", "stream": "yes"}`, "", true, false},
		{`{"model": "m", "max_tokens": 1.0}`, "", true, false},
		{`{"model": "m", "temperature": 1` + strings.Repeat("0", 400) + `}`, "", true, false},
		{`{"model": "m", "temperature": NaN}`, "", true, true},
		{`{"model": "m", "messages": [{"content": "x"}]}`, "", true, false},
		{`{"model": "m", "messages": [{"role": "u"}]}`, "", false, true},
		{`{"model": "m", "messages": {}}`, "", true, false},
		{`[1]`, "", true, false},
		{``, "", true, false},
		{`{not json`, "", true, false},
	}
	for _, c := range cases {
		if _, ok := readText([]byte(c.body), c.contentType, c.chat); ok != c.ok {
			t.Errorf("%s (%q, chat %v): read %v", c.body, c.contentType, c.chat, ok)
		}
	}
}
