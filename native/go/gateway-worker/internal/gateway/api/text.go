package api

import (
	"math"
	"mime"
	"strconv"
	"strings"

	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/core/pyjson"
)

// The worker reads a body itself only where it is sure to decide as the Python worker does: a
// JSON object FastAPI would read and its schema accept. Anything else (no body, another content
// type, invalid JSON, a value FastAPI would coerce or refuse) goes to the supervisor, whose own
// copy of the route answers it exactly as one process does (a 400 with pydantic's words, say).
// So the worker never accepts what Python refuses, nor refuses what Python accepts.

// jsonContent says whether FastAPI reads a body of this content type as JSON: none, or
// application/json (application/*+json too).
func jsonContent(contentType string) bool {
	if contentType == "" {
		return true
	}
	media, _, err := mime.ParseMediaType(contentType)
	if err != nil {
		return false
	}
	main, sub, _ := strings.Cut(media, "/")
	return main == "application" && (sub == "json" || strings.HasSuffix(sub, "+json"))
}

// number is what pydantic takes for an Optional[float]: null, a float, or an integer a float
// can hold (one past its range is refused).
func number(v pyjson.Value) bool {
	switch v.Kind {
	case pyjson.Null, pyjson.Float:
		return true
	case pyjson.Int:
		f, err := strconv.ParseFloat(v.I, 64)
		return err == nil && !math.IsInf(f, 0)
	}
	return false
}

// textRequest is a chat or completion body the worker serves itself, parsed.
type textRequest struct {
	model  string
	stream bool
	parsed pyjson.Value
}

// readText reads a /v1/chat/completions (chat) or /v1/completions body by the schema FastAPI
// validates it with (ChatCompletionRequest, CompletionRequest), strictly: a string model; a
// bool stream; a number or null temperature; an integer or null max_tokens; chat's messages a
// list of objects, each with a string role. False: the supervisor answers it.
func readText(body []byte, contentType string, chat bool) (textRequest, bool) {
	if len(body) == 0 || !jsonContent(contentType) {
		return textRequest{}, false
	}
	v, err := pyjson.Loads(body)
	if err != nil || v.Kind != pyjson.Object {
		return textRequest{}, false
	}
	model, ok := v.O.Get("model")
	if !ok || model.Kind != pyjson.String || model.S.HasSurrogate() {
		return textRequest{}, false
	}
	out := textRequest{model: model.S.String(), parsed: v}
	if stream, ok := v.O.Get("stream"); ok {
		if stream.Kind != pyjson.Bool {
			return textRequest{}, false
		}
		out.stream = stream.B
	}
	if t, ok := v.O.Get("temperature"); ok && !number(t) {
		return textRequest{}, false
	}
	if m, ok := v.O.Get("max_tokens"); ok && m.Kind != pyjson.Null && m.Kind != pyjson.Int {
		return textRequest{}, false
	}
	if chat {
		if messages, ok := v.O.Get("messages"); ok {
			if messages.Kind != pyjson.Array {
				return textRequest{}, false
			}
			for _, message := range messages.A {
				if message.Kind != pyjson.Object {
					return textRequest{}, false
				}
				role, ok := message.O.Get("role")
				if !ok || role.Kind != pyjson.String {
					return textRequest{}, false
				}
			}
		}
	}
	return out, true
}
