package api

import (
	"strconv"

	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/core/failures"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/gateway/api/policy"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/gateway/pipeline"
)

// admitted is the access guard: the lockout, then (but for /health) a token that grants the
// route's permission; under tenancy the request is the token's tenant's.
func (s *Server) admitted(e *pipeline.Exchange) bool {
	client := pipeline.ClientAddress(e.Request)
	if left := s.lockout.Blocked(client); left > 0 {
		e.Fail(failures.New(429, failures.CodeLocked, "too many wrong tokens; try again later", -1),
			[2]string{"Retry-After", strconv.Itoa(int(left.Seconds()) + 1)})
		return false
	}
	if e.Request.URL.Path == routeHealth {
		return true
	}
	holder, err := s.tokens.Verify(policy.PresentedKey(e.Request.Header.Get("Authorization"),
		e.Request.Header.Get("X-Api-Key")))
	if err != nil {
		s.log.Error("the token file cannot be read: %v", err)
		e.Fail(failures.Internal(e.ID))
		return false
	}
	if holder == nil {
		s.lockout.Failed(client)
		e.Fail(failures.New(401, failures.CodeUnauthorized, "invalid or missing API key", -1),
			[2]string{"WWW-Authenticate", "Bearer"})
		return false
	}
	s.lockout.Succeeded(client)
	needed := policy.ScopeFor(e.Request.Method, e.Request.URL.Path)
	if !holder.Permits(needed) {
		e.Fail(failures.New(403, failures.CodeForbidden, policy.Refusal(holder.Name, needed), -1))
		return false
	}
	if s.tenancy {
		e.Tenant = holder.Tenant()
	}
	return true
}
