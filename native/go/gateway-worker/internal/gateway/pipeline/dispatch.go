package pipeline

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"time"

	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/core/contracts"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/core/failures"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/core/pyjson"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/gateway/pipeline/forwarding"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/gateway/quota"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/router"
)

// resendPause is the pause before a request that was not sent is sent again.
const resendPause = 100 * time.Millisecond

// forward is Dispatch over a LineAdmission: admitted at the supervisor (the request's digest when
// its row routes on it, its body when the row's replicas stream KV events, its tenant's flow),
// sent to the grant's replica, the ticket released with the send's outcome. A pool the
// supervisor no longer has is ensured and asked once more; with resend_unsent a request that
// never reached the engine is admitted and sent again until the model's load wait.
func (p *Pipeline) forward(ctx context.Context, e *Exchange, c *Call, target ref,
	admission *quota.Admission) (*forwarding.Reply, *failures.Failure, error) {
	row := p.routes.Row(target.id, target.mode)
	headers := forwarding.EngineHeaders(c.Headers, e.ID)
	var admitDigest *contracts.RouteDigest
	var prompt *contracts.PromptInput
	if row != nil && row.Profile != nil && len(row.Replicas) > 0 {
		read := router.Read(c.Body, headers)
		if read.Canonical {
			admitDigest = &contracts.RouteDigest{Chunks: read.Hex(), Session: read.Session}
			if keyed(row) && (len(read.Chunks) > 0 || router.GivenTokens(c.Path, c.Body)) {
				if text, ok := router.PromptBody(c.Body); ok {
					prompt = &contracts.PromptInput{Path: c.Path, Body: text}
				}
			}
		} else {
			p.metrics.UnreadPrompt()
		}
	}
	var flow *contracts.FlowTerms
	if admission != nil {
		weight := admission.Terms.Weight
		if weight == 0 {
			weight = 1.0
		}
		flow = &contracts.FlowTerms{Tenant: admission.Tenant, Weight: weight,
			Rank: admission.Terms.Priority.Rank()}
	}
	wait := p.loadWait(row)
	deadline := time.Now().Add(wait)
	body := forwarding.Body(c.Body, c.Parsed, target.id)
	first, ensured := true, false
	for {
		admit := &contracts.Admit{Model: target.id, Mode: target.mode, RequestID: e.ID,
			Digest: admitDigest, Flow: flow, Prompt: prompt}
		if !first {
			admit.WaitSeconds = max(0.001, time.Until(deadline).Seconds())
		}
		first = false
		began := time.Now()
		grant, refused, err := p.channel.Admit(ctx, admit)
		if err != nil {
			return nil, nil, err
		}
		if refused != nil {
			failure, err := failures.Refusal(target.id, target.mode, refused)
			var notRegistered *failures.NotRegistered
			if errors.As(err, &notRegistered) && !ensured {
				ensured = true
				if failure, err := p.ensureRemote(ctx, target); failure != nil || err != nil {
					return nil, nil, joinFailure(failure, err)
				}
				continue
			}
			return nil, failure, err
		}
		p.metrics.Admitted(time.Since(began).Seconds() - grant.WaitedSeconds)
		if grant.PredictedTokens != nil && admitDigest != nil {
			e.predicted, e.prompt = int64(*grant.PredictedTokens), 0
		}
		out, err := p.sent(ctx, grant, c.Path, body, headers)
		var unsent *forwarding.NotDelivered
		if !errors.As(err, &unsent) {
			return out, nil, err
		}
		if !grant.ResendUnsent {
			return nil, nil, unsent.Cause
		}
		if time.Now().Add(resendPause).After(deadline) || time.Now().Add(resendPause).Equal(deadline) {
			return nil, failures.LoadTimeout(target.id, target.mode, fmt.Sprintf("%s could not take the "+
				"request within %.0fs: %s", pyjson.Repr(target.id), wait.Seconds(), unsent)), nil
		}
		p.log.Info("[%s] a request that was not sent is sent again: %s", target.id, unsent)
		select {
		case <-time.After(resendPause):
		case <-ctx.Done():
			return nil, nil, ctx.Err()
		}
	}
}

// joinFailure carries an ensure's refusal (or error) out of forward as an error: the
// supervisor's refusal is answered as raised.
func joinFailure(failure *failures.Failure, err error) error {
	if failure != nil {
		return failure
	}
	return err
}

// keyed says whether the supervisor may key the request: a replica of the row streams KV
// events.
func keyed(row *contracts.ModelRoutes) bool {
	for _, r := range row.Replicas {
		if r.KvBlockTokens > 0 {
			return true
		}
	}
	return false
}

// loadWait is how long a request may wait to be sent: its row's load wait, else [queue]
// load_wait_seconds.
func (p *Pipeline) loadWait(row *contracts.ModelRoutes) time.Duration {
	seconds := p.defaultWait
	if row != nil && row.Limits.LoadWaitSeconds > 0 {
		seconds = row.Limits.LoadWaitSeconds
	}
	return time.Duration(seconds * float64(time.Second))
}

// sent sends to grant's replica and releases its ticket with the outcome.
func (p *Pipeline) sent(ctx context.Context, grant *contracts.Admitted, path string, body []byte,
	headers []router.Header) (*forwarding.Reply, error) {
	out, err := p.sender.Send(ctx, grant, path, body, headers)
	var unsent *forwarding.NotDelivered
	switch {
	case errors.As(err, &unsent):
		outcome := contracts.OutcomeUnsent
		if unsent.Unreachable {
			outcome = contracts.OutcomeUnreachable
		}
		p.channel.Release(grant.Ticket, outcome)
		return nil, err
	case err != nil:
		p.channel.Release(grant.Ticket, contracts.OutcomeFailed)
		return nil, err
	}
	if out.Stream != nil {
		p.channel.Release(grant.Ticket, contracts.OutcomeStreaming)
		var once sync.Once
		ticket := grant.Ticket
		out.Finish = func() { once.Do(func() { p.channel.StreamEnded(ticket) }) }
	} else {
		p.channel.Release(grant.Ticket, contracts.OutcomeDone)
		out.Finish = func() {}
	}
	return out, nil
}
