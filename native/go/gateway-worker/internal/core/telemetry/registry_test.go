package telemetry

import (
	"testing"

	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/core/contracts"
)

func labels(s contracts.MetricSample) string {
	out := ""
	for _, l := range s.Labels {
		out += l.Name + "=" + l.Value + ","
	}
	return out
}

func TestAHistogramIsWrittenAsPythonsRegistryWritesIt(t *testing.T) {
	var r Registry
	h := r.NewHistogram("x_seconds", "X.", []float64{0.5, 1}, "model")
	h.Observe(0.5, "b")
	h.Observe(2, "b")
	h.Observe(0.1, "a")
	f := r.Families()[0]
	if f.Kind != "histogram" || len(f.Samples) != 10 {
		t.Fatalf("%+v", f)
	}
	// Sorted by label values; cumulative buckets with le written as Python's repr.
	want := []string{"model=a,le=0.5,", "model=a,le=1.0,", "model=a,le=+Inf,", "model=a,",
		"model=a,", "model=b,le=0.5,", "model=b,le=1.0,", "model=b,le=+Inf,"}
	for i, w := range want {
		if got := labels(f.Samples[i]); got != w {
			t.Errorf("sample %d: %s, want %s", i, got, w)
		}
	}
	if f.Samples[6].Value != 1 || f.Samples[7].Value != 2 || f.Samples[8].Value != 2.5 {
		t.Fatalf("values %+v", f.Samples[5:])
	}
}

func TestACounterWithNoLabelsAlwaysHasItsSample(t *testing.T) {
	var r Registry
	r.NewCounter("y_total", "Y.")
	if f := r.Families()[0]; len(f.Samples) != 1 || f.Samples[0].Value != 0 {
		t.Fatalf("%+v", f)
	}
}
