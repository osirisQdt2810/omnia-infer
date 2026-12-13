package main

import (
	"context"
	"net/http"
	"net/http/httptest"
	"testing"
)

// A reader takes lowerCamelCase names and quoted numbers (agent.proto), and never renames a
// map field's own keys.
func TestDecodeWireReadsCamelCaseAndQuotedNumbers(t *testing.T) {
	var batch CommandBatch
	data := `{"commands": [{"commandId": "7", "place": {"order": {"replicaId": "m#1",
		"generation": 3, "port": "4100", "offloadFraction": "0.25"},
		"launch": {"argv": ["e"], "env": {"CUDA_VISIBLE_DEVICES": "1"}, "healthPath": "/h",
		"readyTimeoutSeconds": 60}}}], "reregister": true, "fieldFromTheFuture": {"x": 1}}`
	if err := decodeWire([]byte(data), &batch); err != nil {
		t.Fatal(err)
	}
	c := batch.Commands[0]
	if c.CommandID != 7 || c.Place.Order.ReplicaID != "m#1" || c.Place.Order.Port != 4100 ||
		c.Place.Order.Generation != 3 || c.Place.Order.OffloadFraction != 0.25 {
		t.Fatalf("read %+v", c.Place.Order)
	}
	if c.Place.Launch.Env["CUDA_VISIBLE_DEVICES"] != "1" || c.Place.Launch.ReadyTimeoutSeconds != 60 {
		t.Fatalf("read %+v", c.Place.Launch)
	}
	if !batch.Reregister {
		t.Fatal("reregister lost")
	}
}

// A redirect is never followed: the bearer would go with it.
func TestLinkFollowsNoRedirect(t *testing.T) {
	followed := false
	target := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		followed = true
	}))
	defer target.Close()
	coordinator := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, target.URL, http.StatusTemporaryRedirect)
	}))
	defer coordinator.Close()
	link, _ := NewLink(coordinator.URL, "secret", "")
	var lease Lease
	if err := link.Call(context.Background(), "Register", Registration{}, &lease, 5e9); err == nil {
		t.Fatal("a redirect answered as a lease")
	}
	if followed {
		t.Fatal("the redirect was followed")
	}
}

// A run stopped before its process starts starts nothing; one whose start failed is not
// reported starting.
func TestAStoppedRunNeverSpawnsAndAFailedOneIsNotStarting(t *testing.T) {
	run := NewRun(LoadOrder{ReplicaID: "m#1"}, WorkerLaunch{Argv: []string{"true"}})
	run.Stop("asked")
	if _, err := run.Spawn(); err == nil {
		t.Fatal("spawned after a stop")
	}
	failed := NewRun(LoadOrder{ReplicaID: "m#2"}, WorkerLaunch{Argv: []string{"true"}})
	failed.Fail()
	if _, shown := failed.Report(); shown || failed.Alive() {
		t.Fatal("a failed start is still reported")
	}
}
