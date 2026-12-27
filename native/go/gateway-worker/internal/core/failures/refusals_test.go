package failures

import (
	"testing"

	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/core/contracts"
)

func TestEveryRefusalIsAnsweredAsOneProcessAnswersIt(t *testing.T) {
	cases := []struct {
		reason contracts.RefusalReason
		status int
		code   string
		retry  int
		body   string
	}{
		{contracts.RefusalQueueFull, 503, "queue_full", 5,
			`{"error":{"message":"full","type":"queue_full","code":"queue_full","param":null}}`},
		{contracts.RefusalDisplaced, 429, "queue_full", 5, `{"error":{"message":"full","type":` +
			`"queue_full","code":"queue_full","param":null,"reason":"fair_share"}}`},
		{contracts.RefusalSaturated, 429, "queue_full", 3, ""},
		{contracts.RefusalEngineBusy, 503, "engine_busy", 15, `{"error":{"message":"'m' cannot ` +
			`start right now: full","type":"engine_busy","code":"engine_busy","param":null}}`},
		{contracts.RefusalLoadTimeout, 503, "model_not_ready", 15, ""},
		{contracts.RefusalInsufficientMemory, 503, "gpu_unavailable", 120, ""},
		{contracts.RefusalInUseByAnotherUser, 503, "gpu_unavailable", 120, ""},
	}
	for _, c := range cases {
		f, err := Refusal("m", "cpu", &contracts.Refused{Reason: c.reason, Message: "full",
			RetryAfter: 3})
		if err != nil || f.Status != c.status || f.Code != c.code || f.RetryAfter != c.retry {
			t.Errorf("%v: %+v %v", c.reason, f, err)
			continue
		}
		if c.body != "" && string(f.Body()) != c.body {
			t.Errorf("%v: %s", c.reason, f.Body())
		}
	}
	if _, err := Refusal("m", "cpu", &contracts.Refused{Reason: contracts.RefusalNotRegistered}); err == nil {
		t.Error("not registered")
	}
	if _, err := Refusal("m", "cpu", &contracts.Refused{Reason: contracts.RefusalUnavailable}); err == nil {
		t.Error("unavailable")
	}
}

func TestARemoteFailureIsAnsweredAsRaised(t *testing.T) {
	retry := uint32(7)
	f, err := Remote(&contracts.Failure{Code: "unknown_model", Message: "no", Status: 400,
		Extra: []contracts.Label{{Name: "model", Value: "x"}}, RetryAfter: &retry})
	if err != nil || string(f.Body()) != `{"error":{"message":"no","type":"unknown_model",`+
		`"code":"unknown_model","param":null,"model":"x"}}` || f.RetryAfter != 7 {
		t.Fatalf("%s %v", f.Body(), err)
	}
	if _, err := Remote(&contracts.Failure{Message: "boom"}); err == nil {
		t.Fatal("a failure no code names is the supervisor failing")
	}
}
