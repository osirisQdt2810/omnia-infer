package contracts

import (
	"bytes"
	"encoding/hex"
	"encoding/json"
	"errors"
	"io"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/core/pyjson"
)

// The repository's own conformance vectors (contracts/conformance/gateway/v1): the worker
// reads and writes every gateway.v1 message as they pin.
var vectors = filepath.Join("..", "..", "..", "..", "..", "..", "contracts", "conformance")

// newMessage is a new message named as the vectors name it (its proto name).
func newMessage(t *testing.T, name string) any {
	t.Helper()
	extra := map[string]any{"RouteDigest": &RouteDigest{}, "FlowTerms": &FlowTerms{},
		"PromptInput": &PromptInput{}, "Label": &Label{}, "Failure": &Failure{},
		"MetricSample": &MetricSample{}, "MetricFamily": &MetricFamily{}}
	if msg, ok := extra[name]; ok {
		return msg
	}
	for _, make := range frameMembers {
		msg := make()
		if reflect.TypeOf(msg).Elem().Name() == name {
			return msg
		}
	}
	t.Fatalf("no message %s", name)
	return nil
}

// canonical is a vector's JSON as Python writes it back: keys sorted, compact.
func canonical(t *testing.T, raw json.RawMessage) string {
	t.Helper()
	v, err := pyjson.Loads(raw)
	if err != nil {
		t.Fatal(err)
	}
	return string(pyjson.Dumps(v, pyjson.Frame))
}

// roundTrip reads input as message name and writes it back.
func roundTrip(t *testing.T, name string, input json.RawMessage) (string, error) {
	t.Helper()
	v, err := pyjson.Loads(input)
	if err != nil {
		return "", err
	}
	if name == "Frame" {
		msg, err := DecodeFrame(v)
		if err != nil {
			return "", err
		}
		if msg == nil {
			return "{}", nil
		}
		return string(DumpFrame(msg)), nil
	}
	msg := newMessage(t, name)
	if err := Decode(v, msg); err != nil {
		return "", err
	}
	return string(Dumps(msg)), nil
}

func files(t *testing.T, folder string) []string {
	t.Helper()
	paths, err := filepath.Glob(filepath.Join(vectors, "gateway", "v1", folder, "*.json"))
	if err != nil || len(paths) == 0 {
		t.Fatalf("no vectors in %s", folder)
	}
	return paths
}

func TestEveryMessageReadsAndWritesBackByteEqual(t *testing.T) {
	for _, path := range files(t, "messages") {
		raw, _ := os.ReadFile(path)
		name := strings.SplitN(filepath.Base(path), ".", 2)[0]
		got, err := roundTrip(t, name, raw)
		if err != nil {
			t.Fatalf("%s: %v", path, err)
		}
		if want := canonical(t, raw); got != want {
			t.Errorf("%s:\n want %s\n got  %s", path, want, got)
		}
	}
}

func TestATolerantReaderReadsWhatItMust(t *testing.T) {
	for _, path := range files(t, "tolerant") {
		raw, _ := os.ReadFile(path)
		var vector struct {
			Message  string          `json:"message"`
			Input    json.RawMessage `json:"input"`
			Expected json.RawMessage `json:"expected"`
		}
		if err := json.Unmarshal(raw, &vector); err != nil {
			t.Fatal(err)
		}
		got, err := roundTrip(t, vector.Message, vector.Input)
		if err != nil {
			t.Fatalf("%s: %v", path, err)
		}
		if want := canonical(t, vector.Expected); got != want {
			t.Errorf("%s:\n want %s\n got  %s", path, want, got)
		}
	}
}

func TestEveryInvalidBodyIsRefused(t *testing.T) {
	for _, path := range files(t, "invalid") {
		raw, _ := os.ReadFile(path)
		var vector struct {
			Message string          `json:"message"`
			Input   json.RawMessage `json:"input"`
		}
		if err := json.Unmarshal(raw, &vector); err != nil {
			t.Fatal(err)
		}
		if _, err := roundTrip(t, vector.Message, vector.Input); !errors.Is(err, ErrWire) {
			t.Errorf("%s: accepted (%v)", path, err)
		}
	}
}

// pieces reads data as two reads of the given cut.
type pieces struct {
	parts [][]byte
}

func (p *pieces) Read(b []byte) (int, error) {
	for len(p.parts) > 0 && len(p.parts[0]) == 0 {
		p.parts = p.parts[1:]
	}
	if len(p.parts) == 0 {
		return 0, io.EOF
	}
	n := copy(b, p.parts[0])
	p.parts[0] = p.parts[0][n:]
	return n, nil
}

func TestEachStreamReadsAsItsVectorSaysHoweverItIsSplit(t *testing.T) {
	for _, path := range files(t, "envelope") {
		raw, _ := os.ReadFile(path)
		var vector struct {
			Hex      string   `json:"hex"`
			Payloads []string `json:"payloads"`
			Error    bool     `json:"error"`
		}
		if err := json.Unmarshal(raw, &vector); err != nil {
			t.Fatal(err)
		}
		data, _ := hex.DecodeString(vector.Hex)
		for cut := 0; cut <= len(data); cut++ {
			reader := &pieces{parts: [][]byte{append([]byte{}, data[:cut]...),
				append([]byte{}, data[cut:]...)}}
			var got []string
			broken := false
			for {
				payload, err := ReadFrame(reader)
				if err == io.EOF {
					break
				}
				if err != nil {
					broken = errors.Is(err, ErrBroken)
					if !broken {
						t.Fatal(err)
					}
					break
				}
				got = append(got, string(payload))
			}
			if broken != vector.Error || strings.Join(got, "\x00") != strings.Join(vector.Payloads, "\x00") {
				t.Fatalf("%s cut at %d: %v %v", path, cut, got, broken)
			}
		}
		if !vector.Error {
			var written []byte
			for _, p := range vector.Payloads {
				framed, err := Frame([]byte(p))
				if err != nil {
					t.Fatal(err)
				}
				written = append(written, framed...)
			}
			if !bytes.Equal(written, data) {
				t.Errorf("%s: written %x", path, written)
			}
		}
	}
	if _, err := Frame(make([]byte, MaxFrame+1)); err != ErrTooLarge {
		t.Fatal("a frame over 4 MiB was written")
	}
}
