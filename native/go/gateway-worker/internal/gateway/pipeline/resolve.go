package pipeline

import (
	"context"
	"errors"
	"strings"

	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/core/contracts"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/core/failures"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/core/pyjson"
)

// modeHeader names a request's mode; it never reaches an engine.
const modeHeader = "X-Omnia-Mode"

// ref is one model in one mode.
type ref struct{ id, mode string }

func (c *Call) header(name string) (string, bool) {
	for _, h := range c.Headers {
		if h.Name == name {
			return h.Value, true
		}
	}
	return "", false
}

// mode is the X-Omnia-Mode header's mode ("" for none), or the 400 for anything but cpu or gpu.
func (c *Call) mode() (string, *failures.Failure) {
	raw, _ := c.header(strings.ToLower(modeHeader))
	text := strings.ToLower(pyStrip(raw))
	switch text {
	case "", "cpu", "gpu":
		return text, nil
	}
	f := failures.New(400, failures.CodeBadRequest, modeHeader+` must be "cpu" or "gpu", not `+
		pyjson.ReprStr(pyjson.FromLatin1(text)), -1)
	f.Param = modeHeader
	return "", f
}

// pyStrip is str.strip() of latin-1 header text: ASCII white space, \x1c-\x1f, \x85 and \xa0.
func pyStrip(s string) string {
	space := func(c byte) bool {
		return c == ' ' || (c >= '\t' && c <= '\r') || (c >= 0x1c && c <= 0x1f) || c == 0x85 ||
			c == 0xa0
	}
	start, end := 0, len(s)
	for start < end && space(s[start]) {
		start++
	}
	for end > start && space(s[end-1]) {
		end--
	}
	return s[start:end]
}

// resolve is TableResolver.resolve: the model and mode the request runs on, from the route
// table when it proves the answer, else from the supervisor.
func (p *Pipeline) resolve(ctx context.Context, c *Call) (ref, *failures.Failure, error) {
	mode, failure := c.mode()
	if failure != nil {
		return ref{}, failure, nil
	}
	if found, ok := p.fromTable(c.Kind, c.Model, mode); ok {
		return found, nil, nil
	}
	resolved, err := p.channel.Resolve(ctx, c.Kind, c.Model, mode)
	if err != nil {
		return ref{}, nil, err
	}
	if failure, err := failures.Remote(resolved.Error); failure != nil || err != nil {
		return ref{}, failure, err
	}
	if resolved.Mode != "cpu" && resolved.Mode != "gpu" {
		return ref{}, nil, errors.New("the supervisor resolved no mode")
	}
	return ref{resolved.Model, resolved.Mode}, nil, nil
}

// fromTable is the answer the table proves: the request names a model and a mode the table has
// a row of, or names no mode and a row of the model has a READY replica (the CPU's first, with
// no CPU row still starting); the row's kind must be the request's.
func (p *Pipeline) fromTable(kind, model, mode string) (ref, bool) {
	if model == "" {
		return ref{}, false
	}
	fits := func(row *contracts.ModelRoutes) bool { return row != nil && (kind == "" || row.Kind == kind) }
	if mode != "" {
		return ref{model, mode}, fits(p.routes.Row(model, mode))
	}
	for _, candidate := range []string{"cpu", "gpu"} {
		row := p.routes.Row(model, candidate)
		if row == nil {
			continue
		}
		for _, replica := range row.Replicas {
			if replica.State == contracts.RouteReady {
				return ref{model, candidate}, fits(row)
			}
		}
		if len(row.Replicas) > 0 {
			return ref{}, false // a replica still starting: only the supervisor can say
		}
	}
	return ref{}, false
}

// ensure is TableResolver.ensure: nothing for a pool the table lists; any other ensured by the
// supervisor.
func (p *Pipeline) ensure(ctx context.Context, target ref) (*failures.Failure, error) {
	if p.routes.Row(target.id, target.mode) != nil {
		return nil, nil
	}
	return p.ensureRemote(ctx, target)
}

func (p *Pipeline) ensureRemote(ctx context.Context, target ref) (*failures.Failure, error) {
	ensured, err := p.channel.Ensure(ctx, target.id, target.mode)
	if err != nil {
		return nil, err
	}
	return failures.Remote(ensured.Error)
}
