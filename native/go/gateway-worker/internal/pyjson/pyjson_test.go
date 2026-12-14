package pyjson

import (
	"encoding/base64"
	"encoding/json"
	"math"
	"os"
	"strconv"
	"testing"
)

// testdata/cases.json was written by CPython 3.14's json module and repr: each case's input,
// and what json.dumps writes of it in every style the worker uses.
type fixture struct {
	Cases []struct {
		In       string `json:"in"`
		Default  string `json:"default"`
		Sorted   string `json:"sorted"`
		Frame    string `json:"frame"`
		Response string `json:"response"`
	} `json:"cases"`
	Bad    []string          `json:"bad"`
	Reprs  map[string]string `json:"reprs"`
	Floats map[string]string `json:"floats"`
}

func load(t *testing.T) fixture {
	t.Helper()
	raw, err := os.ReadFile("testdata/cases.json")
	if err != nil {
		t.Fatal(err)
	}
	var f fixture
	if err := json.Unmarshal(raw, &f); err != nil {
		t.Fatal(err)
	}
	return f
}

func TestDumpsWritesWhatPythonWrites(t *testing.T) {
	for _, c := range load(t).Cases {
		in, _ := base64.StdEncoding.DecodeString(c.In)
		v, err := Loads(in)
		if err != nil {
			t.Fatalf("%q: %v", in, err)
		}
		resp, _ := base64.StdEncoding.DecodeString(c.Response)
		for name, pair := range map[string][2]string{
			"default":  {c.Default, string(Dumps(v, Default))},
			"sorted":   {c.Sorted, string(Dumps(v, Sorted))},
			"frame":    {c.Frame, string(Dumps(v, Frame))},
			"response": {string(resp), string(Dumps(v, Response))},
		} {
			if pair[0] != pair[1] {
				t.Errorf("%s of %q:\n want %s\n got  %s", name, in, pair[0], pair[1])
			}
		}
	}
}

func TestLoadsRefusesWhatPythonRefuses(t *testing.T) {
	for _, b := range load(t).Bad {
		data := []byte(b)
		if b == "\u00ff" {
			data = []byte{0xff}
		}
		if _, err := Loads(data); err == nil {
			t.Errorf("%q was accepted", b)
		}
	}
}

func TestReprQuotesAsPython(t *testing.T) {
	for in, want := range load(t).Reprs {
		if got := Repr(in); got != want {
			t.Errorf("repr(%q): want %s, got %s", in, want, got)
		}
	}
}

func TestFloatReprIsPythons(t *testing.T) {
	for want, hex := range load(t).Floats {
		f, err := strconv.ParseFloat(hex, 64)
		if err != nil {
			t.Fatal(err)
		}
		if got := FloatRepr(f); got != want {
			t.Errorf("repr(%s): want %s, got %s", hex, want, got)
		}
	}
	if FloatRepr(math.Copysign(0, -1)) != "-0.0" || FloatRepr(0) != "0.0" {
		t.Error("zero")
	}
}

func TestDeepNestingIsLeftToPython(t *testing.T) {
	deep := make([]byte, 0, 2*(MaxDepth+1))
	for i := 0; i <= MaxDepth; i++ {
		deep = append(deep, '[')
	}
	for i := 0; i <= MaxDepth; i++ {
		deep = append(deep, ']')
	}
	if _, err := Loads(deep); err != ErrUncertain {
		t.Fatalf("got %v", err)
	}
}

func TestARepeatedKeyKeepsItsPlaceAndTakesTheLastValue(t *testing.T) {
	v, err := Loads([]byte(`{"a": 1, "b": 2, "a": 3}`))
	if err != nil {
		t.Fatal(err)
	}
	if got := string(Dumps(v, Default)); got != `{"a": 3, "b": 2}` {
		t.Fatal(got)
	}
}
