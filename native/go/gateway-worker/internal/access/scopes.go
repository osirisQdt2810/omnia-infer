package access

import "strings"

// The permissions a route may need.
const (
	InferText       = "infer.text"
	InferAudio      = "infer.audio"
	InferImage      = "infer.image"
	InferEmbeddings = "infer.embeddings"
	InferOcr        = "infer.ocr"
	ModelsRead      = "models.read"
	ModelsOperate   = "models.operate"
	ModelsManage    = "models.manage"
	ClusterAdmin    = "cluster.admin"
)

var everyPermission = []string{InferText, InferAudio, InferImage, InferEmbeddings, InferOcr,
	ModelsRead, ModelsOperate, ModelsManage, ClusterAdmin}

// use grants exactly its 0.15 rights (and infer.ocr, 1.6's new kind); admin every permission; a
// permission's name itself.
var use = map[string]bool{InferText: true, InferAudio: true, InferImage: true,
	InferEmbeddings: true, InferOcr: true, ModelsRead: true, ModelsOperate: true}

func grants(scope, permission string) bool {
	switch scope {
	case "use":
		return use[permission]
	case "admin":
		return true
	}
	for _, p := range everyPermission {
		if scope == p {
			return scope == permission
		}
	}
	return false
}

// scopeRow is one row of ScopePolicy's table: "*" one segment, a trailing "/*" the rest.
type scopeRow struct{ method, pattern, permission string }

var scopeTable = []scopeRow{
	{"GET", "/v1/*", ModelsRead},
	{"POST", "/v1/*", InferText},
	{"POST", "/v1/embeddings", InferEmbeddings},
	{"POST", "/v1/audio/*", InferAudio},
	{"POST", "/v1/images/*", InferImage},
	{"POST", "/v1/ocr", InferOcr},
	{"GET", "/admin/*", ModelsRead},
	{"GET", "/admin/nodes", ClusterAdmin},
	{"GET", "/admin/routes", ClusterAdmin},
	{"POST", "/admin/gateway/recycle", ClusterAdmin},
	{"GET", "/admin/tenants/*", ClusterAdmin},
	{"PUT", "/admin/tenants/*", ClusterAdmin},
	{"DELETE", "/admin/tenants/*", ClusterAdmin},
	{"GET", "/metrics", ModelsRead},
	{"PUT", "/admin/settings", ModelsOperate},
	{"POST", "/admin/warm", ModelsOperate},
	{"POST", "/admin/stop", ModelsOperate},
	{"POST", "/admin/models/*/prepare", ModelsManage},
	{"POST", "/admin/models/*/fetch", ModelsManage},
	{"DELETE", "/admin/models/*", ModelsManage},
	{"DELETE", "/admin/jobs/*", ModelsManage},
}

// ScopeFor is the permission method on path needs: the last row that matches; an unmatched
// route needs cluster.admin (fails closed).
func ScopeFor(method, path string) string {
	matched := ""
	for _, row := range scopeTable {
		if row.method == strings.ToUpper(method) && matches(row.pattern, path) {
			matched = row.permission
		}
	}
	if matched == "" {
		return ClusterAdmin
	}
	return matched
}

func matches(pattern, path string) bool {
	patternParts := nonEmpty(strings.Split(pattern, "/"))
	pathParts := nonEmpty(strings.Split(path, "/"))
	if len(patternParts) > 0 && patternParts[len(patternParts)-1] == "*" {
		patternParts = patternParts[:len(patternParts)-1]
		if len(pathParts) > len(patternParts) {
			pathParts = pathParts[:len(patternParts)]
		}
	}
	if len(patternParts) != len(pathParts) {
		return false
	}
	for i, p := range patternParts {
		if p != "*" && p != pathParts[i] {
			return false
		}
	}
	return true
}

func nonEmpty(parts []string) []string {
	out := parts[:0]
	for _, p := range parts {
		if p != "" {
			out = append(out, p)
		}
	}
	return out
}

// Refusal is why a token is refused permission: 0.15's words for what only admin grants.
func Refusal(name, permission string) string {
	if !use[permission] {
		return "this token may use the server but not change it; an admin token can " +
			"(omnia-infer token issue <name> --admin)"
	}
	return "this token lacks the " + permission + " scope (omnia-infer token set " + name +
		" --scope " + permission + ")"
}

// PresentedKey is the key from whichever header the client used: a Bearer authorization,
// else X-Api-Key.
func PresentedKey(authorization, apiKey string) string {
	if trimmed := strings.TrimSpace(authorization); trimmed != "" {
		fields := strings.Fields(trimmed)
		if len(fields) >= 2 && strings.ToLower(fields[0]) == "bearer" {
			if rest := strings.TrimSpace(trimmed[len(fields[0]):]); rest != "" {
				return rest
			}
		}
	}
	return strings.TrimSpace(apiKey)
}
