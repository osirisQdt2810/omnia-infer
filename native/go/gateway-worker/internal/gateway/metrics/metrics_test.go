package metrics

import "testing"

func TestTheWorkersFamiliesAreThePythonWorkersInItsOrder(t *testing.T) {
	w := NewWorker("gw-1", "1.1.0", func() float64 { return 2 }, func() map[string]int64 {
		return map[string]int64{"t": 3}
	})
	w.Took()
	w.Finished("/v1/chat/completions", "POST", 200, "m", "cpu", 0.01, 0.005, 0.02, "completed")
	w.CachedTokens("m", 5, 4, 10)
	var names []string
	for _, f := range w.Registry.Families() {
		names = append(names, f.Name)
	}
	want := []string{"omnia_infer_gateway_cpu_seconds", "omnia_infer_gateway_worker_requests_total",
		"omnia_infer_gateway_admit_seconds", "omnia_infer_gateway_worker_info",
		"omnia_infer_gateway_unread_prompts_total", "omnia_infer_requests_total",
		"omnia_infer_request_seconds", "omnia_infer_first_chunk_seconds",
		"omnia_infer_stream_seconds", "omnia_infer_refusals_total", "omnia_infer_calibrations_total",
		"omnia_infer_tenant_requests_total", "omnia_infer_tenant_tokens_total",
		"omnia_infer_tenant_request_seconds", "omnia_infer_tenant_first_chunk_seconds",
		"omnia_infer_tenant_requests_in_flight", "omnia_infer_queue_wait_seconds",
		"omnia_infer_loads_total", "omnia_infer_load_seconds", "omnia_infer_placements_total",
		"omnia_infer_placement_wait_seconds", "omnia_infer_router_picks_total",
		"omnia_infer_router_prefix_chunks_total", "omnia_infer_router_saturated_total",
		"omnia_infer_router_cached_tokens_total", "omnia_infer_router_prompt_tokens_total"}
	if len(names) != len(want) {
		t.Fatalf("%d families: %v", len(names), names)
	}
	for i := range want {
		if names[i] != want[i] {
			t.Errorf("%d: %s, want %s", i, names[i], want[i])
		}
	}
}
