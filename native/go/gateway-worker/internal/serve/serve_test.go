package serve

import (
	"net/http"
	"strings"
	"testing"

	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/pyjson"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/wire"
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

func TestATranscriptionFormNamesItsModelAsPythonReadsIt(t *testing.T) {
	form := "--b\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\r\n" +
		"RIFF--b-not-a-delimiter\r\n--b\r\nContent-Disposition: form-data; name=\"model\"\r\n" +
		"\r\nstt-model\r\n--b\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nsecond\r\n" +
		"--b--\r\n"
	if model, sure := requestedModel([]byte(form), "multipart/form-data; boundary=b"); !sure ||
		model != "stt-model" {
		t.Fatalf("%q %v", model, sure)
	}
	if model, sure := requestedModel([]byte("--b\r\nnever closes"), "multipart/form-data; "+
		"boundary=b"); !sure || model != "" {
		t.Fatalf("a malformed form names no model: %q %v", model, sure)
	}
	if _, sure := requestedModel([]byte("--b\r\nContent-Disposition: form-data;;\r\n\r\nx\r\n"+
		"--b--"), "multipart/form-data; boundary=b"); sure {
		t.Fatal("a header this reader cannot parse was decided here")
	}
	if model, sure := requestedModel([]byte(`{"model": "m"}`), "application/json"); !sure ||
		model != "m" {
		t.Fatalf("json: %q %v", model, sure)
	}
	if _, sure := requestedModel([]byte(`{"model": 5}`), ""); sure {
		t.Fatal("str() of a number is Python's to write")
	}
}

func TestTheEngineGetsThePythonWorkersBody(t *testing.T) {
	body := []byte(`{"messages":[{"role":"user","content":"hé"}],"model":"x","t":1.50}`)
	parsed, _ := pyjson.Loads(body)
	got := string(forwardedBody(&call{body: body, parsed: &parsed}, "fake"))
	if got != "{\"messages\": [{\"role\": \"user\", \"content\": \"h\\u00e9\"}], "+
		"\"model\": \"fake\", \"t\": 1.5}" {
		t.Fatal(got)
	}
	form := []byte("--b\r\n...")
	if string(forwardedBody(&call{body: form}, "fake")) != string(form) {
		t.Fatal("a form was rewritten")
	}
}

func TestEveryRefusalIsAnsweredAsOneProcessAnswersIt(t *testing.T) {
	cases := []struct {
		reason wire.RefusalReason
		status int
		code   string
		retry  int
		body   string
	}{
		{wire.RefusalQueueFull, 503, "queue_full", 5,
			`{"error":{"message":"full","type":"queue_full","code":"queue_full","param":null}}`},
		{wire.RefusalDisplaced, 429, "queue_full", 5, `{"error":{"message":"full","type":` +
			`"queue_full","code":"queue_full","param":null,"reason":"fair_share"}}`},
		{wire.RefusalSaturated, 429, "queue_full", 3, ""},
		{wire.RefusalEngineBusy, 503, "engine_busy", 15, `{"error":{"message":"'m' cannot ` +
			`start right now: full","type":"engine_busy","code":"engine_busy","param":null}}`},
		{wire.RefusalLoadTimeout, 503, "model_not_ready", 15, ""},
		{wire.RefusalInsufficientMemory, 503, "gpu_unavailable", 120, ""},
		{wire.RefusalInUseByAnotherUser, 503, "gpu_unavailable", 120, ""},
	}
	for _, c := range cases {
		f, err := refusal("m", "cpu", &wire.Refused{Reason: c.reason, Message: "full",
			RetryAfter: 3})
		if err != nil || f.Status != c.status || f.Code != c.code || f.RetryAfter != c.retry {
			t.Errorf("%v: %+v %v", c.reason, f, err)
			continue
		}
		if c.body != "" && string(f.Body()) != c.body {
			t.Errorf("%v: %s", c.reason, f.Body())
		}
	}
	if _, err := refusal("m", "cpu", &wire.Refused{Reason: wire.RefusalNotRegistered}); err == nil {
		t.Error("not registered")
	}
	if _, err := refusal("m", "cpu", &wire.Refused{Reason: wire.RefusalUnavailable}); err == nil {
		t.Error("unavailable")
	}
}

func TestARemoteFailureIsAnsweredAsRaised(t *testing.T) {
	retry := uint32(7)
	f, err := remoteFailure(&wire.Failure{Code: "unknown_model", Message: "no", Status: 400,
		Extra: []wire.Label{{Name: "model", Value: "x"}}, RetryAfter: &retry})
	if err != nil || string(f.Body()) != `{"error":{"message":"no","type":"unknown_model",`+
		`"code":"unknown_model","param":null,"model":"x"}}` || f.RetryAfter != 7 {
		t.Fatalf("%s %v", f.Body(), err)
	}
	if _, err := remoteFailure(&wire.Failure{Message: "boom"}); err == nil {
		t.Fatal("a failure no code names is the supervisor failing")
	}
}

func TestTheModeHeaderIsCpuOrGpu(t *testing.T) {
	for raw, want := range map[string]string{"": "", " GPU ": "gpu", "cpu\t": "cpu"} {
		c := &call{headers: []header{{"x-omnia-mode", raw}}}
		if mode, f := c.mode(); f != nil || mode != want {
			t.Errorf("%q: %q %v", raw, mode, f)
		}
	}
	_, f := (&call{headers: []header{{"x-omnia-mode", " TPU"}}}).mode()
	if f == nil || f.Param != "X-Omnia-Mode" || f.Message != `X-Omnia-Mode must be "cpu" or `+
		`"gpu", not 'tpu'` {
		t.Fatalf("%+v", f)
	}
}

func TestAMediaTypeGainsStarlettesCharset(t *testing.T) {
	for in, want := range map[string]string{"text/event-stream": "text/event-stream; " +
		"charset=utf-8", "text/plain; charset=latin-1": "text/plain; charset=latin-1",
		"application/json": "application/json"} {
		if got := withCharset(in); got != want {
			t.Errorf("%s: %s", in, got)
		}
	}
}

func TestTheClientIsTheLastForwardedHop(t *testing.T) {
	r := &http.Request{RemoteAddr: "127.0.0.1:5", Header: http.Header{}}
	if clientAddress(r) != "127.0.0.1" {
		t.Fatal(clientAddress(r))
	}
	r.Header.Add("X-Forwarded-For", "198.51.100.1, 203.0.113.9")
	r.Header.Add("X-Forwarded-For", " 192.0.2.4 ,")
	if clientAddress(r) != "192.0.2.4" {
		t.Fatal(clientAddress(r))
	}
}

func TestTheTableProvesAnAnswerOnlyAsOneProcessWould(t *testing.T) {
	routes := newTestRoutes(t, []wire.ModelRoutes{
		{Model: "m", Mode: 1, Kind: "text", Replicas: []wire.RouteReplica{{State: wire.RouteReady}}},
		{Model: "s", Mode: 1, Kind: "text", Replicas: []wire.RouteReplica{{State: wire.RouteStarting}}},
		{Model: "s", Mode: 2, Kind: "text", Replicas: []wire.RouteReplica{{State: wire.RouteReady}}},
		{Model: "e", Mode: 2, Kind: "embeddings"},
	})
	s := &Server{routes: routes}
	check := func(kind, model, mode string, want ref, ok bool) {
		t.Helper()
		got, found := s.fromTable(kind, model, mode)
		if found != ok || (ok && got != want) {
			t.Errorf("%s %s %s: %+v %v", kind, model, mode, got, found)
		}
	}
	check("text", "m", "", ref{"m", "cpu"}, true)
	check("text", "s", "", ref{}, false) // the CPU's replica still starts: the supervisor says
	check("text", "s", "gpu", ref{"s", "gpu"}, true)
	check("text", "e", "gpu", ref{}, false) // another kind
	check("text", "", "", ref{}, false)
	check("", "e", "gpu", ref{"e", "gpu"}, true)
}
