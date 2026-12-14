// Package metrics is the worker's registry: counters, histograms and callback gauges, each a
// family of series keyed by label values, sent to the supervisor as MetricsSnapshot families
// exactly as the Python worker's registry sends them (registry.go); and the families a gateway
// worker records, by name, help and labels the same as the Python worker's (worker.go).
package metrics

import (
	"math"
	"sort"
	"strings"
	"sync"

	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/pyjson"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/wire"
)

// LatencyBuckets fit request-scale seconds (the Python registry's default).
var LatencyBuckets = []float64{0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60,
	120, 300, 600}

// family is one metric of a registry.
type family interface {
	snapshot() wire.MetricFamily
}

// Registry holds every family, in the order made.
type Registry struct {
	mu       sync.Mutex
	families []family
}

func (r *Registry) add(f family) {
	r.mu.Lock()
	r.families = append(r.families, f)
	r.mu.Unlock()
}

// Families is every family now, non-finite samples left out (proto3 JSON has no NaN).
func (r *Registry) Families() []wire.MetricFamily {
	r.mu.Lock()
	families := append([]family(nil), r.families...)
	r.mu.Unlock()
	out := make([]wire.MetricFamily, len(families))
	for i, f := range families {
		snap := f.snapshot()
		kept := snap.Samples[:0]
		for _, s := range snap.Samples {
			if !math.IsNaN(s.Value) && !math.IsInf(s.Value, 0) {
				kept = append(kept, s)
			}
		}
		snap.Samples = kept
		out[i] = snap
	}
	return out
}

const sep = "\x00"

func key(values []string) string { return strings.Join(values, sep) }

func labelsOf(names []string, joined string) []wire.Label {
	if len(names) == 0 {
		return nil
	}
	values := strings.Split(joined, sep)
	out := make([]wire.Label, len(names))
	for i, n := range names {
		out[i] = wire.Label{Name: n, Value: values[i]}
	}
	return out
}

// sortedKeys orders series as Python sorts their label-value tuples.
func sortedKeys[V any](m map[string]V) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool {
		a, b := strings.Split(keys[i], sep), strings.Split(keys[j], sep)
		for n := 0; n < len(a) && n < len(b); n++ {
			if a[n] != b[n] {
				return pyjson.Less(pyjson.FromString(a[n]), pyjson.FromString(b[n]))
			}
		}
		return len(a) < len(b)
	})
	return keys
}

// Counter is a value per label set that only goes up.
type Counter struct {
	name, help string
	labels     []string
	mu         sync.Mutex
	values     map[string]float64
}

// NewCounter makes a counter on r.
func (r *Registry) NewCounter(name, help string, labels ...string) *Counter {
	c := &Counter{name: name, help: help, labels: labels, values: map[string]float64{}}
	if len(labels) == 0 {
		c.values[""] = 0
	}
	r.add(c)
	return c
}

// Add adds amount to the series of values (in the declared label order).
func (c *Counter) Add(amount float64, values ...string) {
	k := key(values)
	c.mu.Lock()
	c.values[k] += amount
	c.mu.Unlock()
}

// Inc adds one.
func (c *Counter) Inc(values ...string) { c.Add(1, values...) }

func (c *Counter) snapshot() wire.MetricFamily {
	c.mu.Lock()
	defer c.mu.Unlock()
	f := wire.MetricFamily{Name: c.name, Help: c.help, Kind: "counter"}
	for _, k := range sortedKeys(c.values) {
		f.Samples = append(f.Samples, wire.MetricSample{Name: c.name,
			Labels: labelsOf(c.labels, k), Value: c.values[k]})
	}
	return f
}

// Histogram counts values at or under each bucket bound, per label set, with sum and count.
type Histogram struct {
	name, help string
	labels     []string
	buckets    []float64
	mu         sync.Mutex
	series     map[string]*histSeries
}

type histSeries struct {
	counts []uint64
	sum    float64
	count  uint64
}

// NewHistogram makes a histogram on r over buckets (LatencyBuckets when nil).
func (r *Registry) NewHistogram(name, help string, buckets []float64, labels ...string) *Histogram {
	if buckets == nil {
		buckets = LatencyBuckets
	}
	h := &Histogram{name: name, help: help, labels: labels, buckets: buckets,
		series: map[string]*histSeries{}}
	r.add(h)
	return h
}

// Observe counts value into the series of values.
func (h *Histogram) Observe(value float64, values ...string) {
	k := key(values)
	index := sort.SearchFloat64s(h.buckets, value) // bisect_left: the first bound >= value
	h.mu.Lock()
	s := h.series[k]
	if s == nil {
		s = &histSeries{counts: make([]uint64, len(h.buckets))}
		h.series[k] = s
	}
	if index < len(s.counts) {
		s.counts[index]++
	}
	s.sum += value
	s.count++
	h.mu.Unlock()
}

func (h *Histogram) snapshot() wire.MetricFamily {
	h.mu.Lock()
	defer h.mu.Unlock()
	f := wire.MetricFamily{Name: h.name, Help: h.help, Kind: "histogram"}
	for _, k := range sortedKeys(h.series) {
		s := h.series[k]
		labels := labelsOf(h.labels, k)
		var running uint64
		for i, bound := range h.buckets {
			running += s.counts[i]
			f.Samples = append(f.Samples, wire.MetricSample{Name: h.name + "_bucket",
				Labels: withLe(labels, pyjson.FloatRepr(bound)), Value: float64(running)})
		}
		f.Samples = append(f.Samples,
			wire.MetricSample{Name: h.name + "_bucket", Labels: withLe(labels, "+Inf"),
				Value: float64(s.count)},
			wire.MetricSample{Name: h.name + "_sum", Labels: labels, Value: s.sum},
			wire.MetricSample{Name: h.name + "_count", Labels: labels, Value: float64(s.count)})
	}
	return f
}

func withLe(labels []wire.Label, le string) []wire.Label {
	out := make([]wire.Label, 0, len(labels)+1)
	out = append(out, labels...)
	return append(out, wire.Label{Name: "le", Value: le})
}

// Row is one gauge reading: its label values, in order, and its value.
type Row struct {
	Values []string
	Value  float64
}

// Gauge is read each time the registry is: rows under one label set summed.
type Gauge struct {
	name, help string
	labels     []string
	read       func() []Row
}

// NewGauge makes a callback gauge on r.
func (r *Registry) NewGauge(name, help string, read func() []Row, labels ...string) {
	r.add(&Gauge{name: name, help: help, labels: labels, read: read})
}

func (g *Gauge) snapshot() wire.MetricFamily {
	totals := map[string]float64{}
	for _, row := range g.read() {
		totals[key(row.Values)] += row.Value
	}
	f := wire.MetricFamily{Name: g.name, Help: g.help, Kind: "gauge"}
	for _, k := range sortedKeys(totals) {
		f.Samples = append(f.Samples, wire.MetricSample{Name: g.name,
			Labels: labelsOf(g.labels, k), Value: totals[k]})
	}
	return f
}
