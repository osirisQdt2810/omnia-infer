package pipeline

import (
	"net/http"
	"strings"

	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/gateway/pipeline/forwarding"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/gateway/quota"
)

// tokenKinds are the kinds whose replies say what they used.
func tokenKind(kind string) bool { return kind == "text" || kind == "embeddings" }

// answer relays the reply: a stream chunk by chunk, anything else whole, with what it used
// charged (tenancy) and paired with a precise route's prediction (D25).
func (p *Pipeline) answer(e *Exchange, c *Call, reply *forwarding.Reply, admission *quota.Admission) {
	paired := e.predicted >= 0 && tokenKind(c.Kind)
	if reply.Stream != nil && admission != nil && !tokenKind(c.Kind) {
		admission.End(nil) // what it used is not read from a stream of this kind: ended now
	}
	if reply.Stream != nil {
		var tap *quota.UsageTap
		if paired || (admission != nil && tokenKind(c.Kind)) {
			tap = quota.NewUsageTap(len(c.Body))
		}
		p.relayStream(e, reply, tap, func(u *quota.Usage) {
			if admission != nil {
				if tokenKind(c.Kind) {
					admission.End(u)
				} else {
					admission.End(nil)
				}
			}
			if paired && u != nil {
				p.pair(e, u)
			}
		})
		return
	}
	var usage *quota.Usage
	if (admission != nil && tokenKind(c.Kind)) || paired {
		u := quota.UsageOfBody(reply.Body, len(c.Body))
		usage = &u
	}
	if admission != nil {
		if tokenKind(c.Kind) {
			admission.End(usage)
		} else {
			admission.End(nil)
		}
	}
	if paired && usage != nil {
		p.pair(e, usage)
	}
	contentType := reply.ContentType
	if contentType == "" {
		contentType = "application/json"
	}
	e.Respond(reply.Status, withCharset(contentType), reply.Body)
}

// pair counts the predicted and the reported cached tokens together, when the engine reports
// them.
func (p *Pipeline) pair(e *Exchange, u *quota.Usage) {
	if u.CachedTokens >= 0 && !u.Estimated {
		p.metrics.CachedTokens(e.model, e.predicted, u.CachedTokens, u.PromptTokens)
	}
}

// withCharset is Starlette's media type: a text/* one without a charset gains "; charset=utf-8".
func withCharset(contentType string) string {
	if strings.HasPrefix(contentType, "text/") &&
		!strings.Contains(strings.ToLower(contentType), "charset=") {
		return contentType + "; charset=utf-8"
	}
	return contentType
}

// relayStream passes a streamed reply on chunk by chunk; however it ends (completed, its
// client gone, its engine gone), the supervisor is told the stream ended and ended() is given
// what it used.
func (p *Pipeline) relayStream(e *Exchange, reply *forwarding.Reply, tap *quota.UsageTap,
	ended func(*quota.Usage)) {
	defer func() {
		reply.Stream.Close()
		reply.Finish()
		if tap != nil {
			u := tap.Usage()
			ended(&u)
		} else {
			ended(nil)
		}
	}()
	e.header(reply.Status, withCharset(reply.ContentType), -1)
	if flusher, ok := e.Writer.(http.Flusher); ok {
		flusher.Flush()
	}
	gone := e.Request.Context().Done()
	buf := make([]byte, 32<<10)
	for {
		n, err := reply.Stream.Read(buf)
		if n > 0 {
			if tap != nil {
				tap.Feed(buf[:n])
			}
			if !e.chunk(buf[:n]) {
				return
			}
		}
		if err != nil {
			// The end, or the engine gone mid-stream: either way the client sees the end.
			select {
			case <-gone:
				e.Gone()
			default:
				e.ended()
			}
			return
		}
		select {
		case <-gone:
			e.Gone()
			return
		default:
		}
	}
}
