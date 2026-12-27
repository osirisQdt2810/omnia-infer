package forwarding

import (
	"testing"

	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/core/pyjson"
)

func TestTheEngineGetsThePythonWorkersBody(t *testing.T) {
	body := []byte(`{"messages":[{"role":"user","content":"hé"}],"model":"x","t":1.50}`)
	parsed, _ := pyjson.Loads(body)
	got := string(Body(body, &parsed, "fake"))
	if got != "{\"messages\": [{\"role\": \"user\", \"content\": \"h\\u00e9\"}], "+
		"\"model\": \"fake\", \"t\": 1.5}" {
		t.Fatal(got)
	}
	form := []byte("--b\r\n...")
	if string(Body(form, nil, "fake")) != string(form) {
		t.Fatal("a form was rewritten")
	}
}
