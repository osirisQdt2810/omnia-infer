package pipeline

import "testing"

func TestAMediaTypeGainsStarlettesCharset(t *testing.T) {
	for in, want := range map[string]string{"text/event-stream": "text/event-stream; " +
		"charset=utf-8", "text/plain; charset=latin-1": "text/plain; charset=latin-1",
		"application/json": "application/json"} {
		if got := withCharset(in); got != want {
			t.Errorf("%s: %s", in, got)
		}
	}
}
