package telemetry

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"
)

func TestATextLineIsTaggedWithTheWorker(t *testing.T) {
	var out bytes.Buffer
	l := NewLogger(&out, "gw-1", "text")
	l.Access("POST /v1/chat/completions 200 0.010s", "rid", nil)
	l.Warn("careful %d", 3)
	l.Debug("never")
	if out.String() != "INFO     [gw-1] POST /v1/chat/completions 200 0.010s [id rid]\n"+
		"WARNING  [gw-1] careful 3\n" {
		t.Fatalf("%q", out.String())
	}
}

func TestAJsonLineHoldsTheAccessFieldsAndTheProcess(t *testing.T) {
	var out bytes.Buffer
	NewLogger(&out, "gw-0", "json").Access("said", "rid", []Field{{"status", 200},
		{"seconds", 0.123456}, {"route", "/health"}})
	var line map[string]any
	if err := json.Unmarshal(out.Bytes(), &line); err != nil {
		t.Fatal(err)
	}
	if line["process"] != "gw-0" || line["request_id"] != "rid" || line["status"] != 200.0 ||
		line["seconds"] != 0.1235 || line["logger"] != "omnia_infer.access" ||
		line["level"] != "INFO" || !strings.HasSuffix(line["ts"].(string), "+00:00") {
		t.Fatalf("%v", line)
	}
	if !strings.HasPrefix(out.String(), `{"level": "INFO", "logger"`) {
		t.Fatalf("keys not sorted as Python's: %s", out.String())
	}
}
