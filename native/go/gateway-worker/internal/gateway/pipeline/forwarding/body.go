package forwarding

import (
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/core/pyjson"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/router"
)

// dropHeaders never reach an engine (ForwardedRequest.DROP_HEADERS): hop-by-hop ones, the
// inbound framing, the caller's credentials and the mode header.
var dropHeaders = map[string]bool{"content-length": true, "host": true, "connection": true,
	"keep-alive": true, "proxy-authenticate": true, "proxy-authorization": true, "te": true,
	"trailer": true, "transfer-encoding": true, "upgrade": true, "authorization": true,
	"cookie": true, "x-api-key": true, "x-omnia-mode": true}

// Body is ForwardedRequest.body: the request's model set to the replica's own, the
// body written as json.dumps writes it; anything but a JSON object sent as it came.
func Body(body []byte, parsed *pyjson.Value, model string) []byte {
	if model == "" || !router.Sniff(body) {
		return body
	}
	v := parsed
	if v == nil {
		read, err := pyjson.Loads(body)
		if err != nil || read.Kind != pyjson.Object {
			return body
		}
		v = &read
	}
	if v.Kind != pyjson.Object {
		return body
	}
	v.O.Set(pyjson.FromString("model"), pyjson.Text(model))
	return pyjson.Dumps(*v, pyjson.Default)
}

// EngineHeaders is the client's headers without those an engine never sees, the request's own
// id in place of any the client sent.
func EngineHeaders(headers []router.Header, requestID string) []router.Header {
	out := make([]router.Header, 0, len(headers)+1)
	for _, h := range headers {
		if dropHeaders[h.Name] || h.Name == "x-request-id" {
			continue
		}
		out = append(out, h)
	}
	return append(out, router.Header{Name: "X-Request-Id", Value: requestID})
}
