package api

import (
	"bytes"
	"mime"
	"strings"

	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/core/pyjson"
)

// requestedModel is ModelResolver.requested_model: a multipart form's model field, else a JSON
// body's model; "" for none. False where the worker cannot be sure Python reads it the same.
func requestedModel(body []byte, contentType string) (string, bool) {
	if strings.HasPrefix(strings.ToLower(contentType), "multipart/form-data") {
		return formModel(body, contentType)
	}
	if len(body) == 0 {
		return "", true
	}
	v, err := pyjson.Loads(body)
	if err == pyjson.ErrUncertain {
		return "", false
	}
	if err != nil || v.Kind != pyjson.Object {
		return "", true
	}
	model, ok := v.O.Get("model")
	if !ok {
		return "", true
	}
	switch {
	case model.Kind == pyjson.String && !model.S.HasSurrogate():
		return model.S.String(), true
	case model.Kind == pyjson.Null || (model.Kind == pyjson.Bool && !model.B):
		return "", true
	}
	return "", false // str() of another value: Python's own rules
}

// formModel is MultipartForm.parse(...).get("model") (fields only): the body split on its
// boundary as bytes, each part's Content-Disposition read for its name and filename.
func formModel(body []byte, contentType string) (string, bool) {
	_, params, err := mime.ParseMediaType(contentType)
	if err != nil {
		return "", false
	}
	boundary := params["boundary"]
	if boundary == "" {
		return "", true // FormError: the model is ""
	}
	delimiter := []byte("--" + boundary)
	start := 0
	if !bytes.HasPrefix(body, delimiter) {
		start = bytes.Index(body, append([]byte("\r\n"), delimiter...))
		if start < 0 {
			return "", true
		}
		start += 2
	}
	model := ""
	found := false
	for {
		start += len(delimiter)
		if bytes.HasPrefix(body[min(start, len(body)):], []byte("--")) {
			break
		}
		end := partEnd(body, delimiter, start)
		if end < 0 {
			return "", true
		}
		limit := min(end+2, len(body))
		headEnd := bytes.Index(body[start:limit], []byte("\r\n\r\n"))
		if headEnd < 0 {
			return "", true
		}
		headEnd += start
		name, filename, sure := disposition(body[start:headEnd])
		if !sure {
			return "", false
		}
		if name != "" && filename == nil && name == "model" && !found {
			model = strings.ToValidUTF8(string(body[headEnd+4:end]), "�")
			found = true
		}
		start = end + 2
	}
	return model, true
}

// partEnd is where the part beginning at start ends: the next CRLF and delimiter followed by
// CRLF, "--" or white space; -1 for none.
func partEnd(body, delimiter []byte, start int) int {
	marker := append([]byte("\r\n"), delimiter...)
	from := start
	for {
		at := bytes.Index(body[min(from, len(body)):], marker)
		if at < 0 {
			return -1
		}
		at += from
		after := body[min(at+len(marker), len(body)):min(at+len(marker)+2, len(body))]
		if bytes.Equal(after, []byte("\r\n")) || bytes.Equal(after, []byte("--")) ||
			(len(after) > 0 && (after[0] == ' ' || after[0] == '\t')) {
			return at
		}
		from = at + 1
	}
}

// disposition is a part's Content-Disposition name and filename (nil: none); false when the
// headers are beyond what the worker reads like Python's email parser.
func disposition(head []byte) (string, *string, bool) {
	text := strings.TrimLeft(strings.ToValidUTF8(string(head), "�"), "\r\n")
	value := ""
	for _, line := range strings.Split(text, "\r\n") {
		if line == "" {
			continue
		}
		if line[0] == ' ' || line[0] == '\t' {
			return "", nil, false // a folded header
		}
		key, rest, ok := strings.Cut(line, ":")
		if !ok {
			return "", nil, false
		}
		if strings.EqualFold(strings.TrimSpace(key), "content-disposition") {
			if value != "" {
				return "", nil, false
			}
			value = strings.TrimSpace(rest)
		}
	}
	if value == "" {
		return "", nil, true
	}
	_, params, err := mime.ParseMediaType(value)
	if err != nil {
		return "", nil, false
	}
	name := params["name"]
	if filename, ok := params["filename"]; ok {
		return name, &filename, true
	}
	return name, nil, true
}
