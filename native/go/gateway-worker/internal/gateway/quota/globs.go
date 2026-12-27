package quota

import (
	"regexp"
	"strings"
	"sync"
)

// fnmatch is fnmatch.fnmatchcase(name, glob): "*" any run, "?" one character, "[seq]" and
// "[!seq]" a set, case-sensitive over the whole name ("/" an ordinary character).
func fnmatch(glob, name string) bool {
	re, ok := globCache.Load(glob)
	if !ok {
		compiled, err := regexp.Compile(translate(glob))
		if err != nil {
			return false
		}
		globCache.Store(glob, compiled)
		re = compiled
	}
	return re.(*regexp.Regexp).MatchString(name)
}

var globCache sync.Map

// translate is fnmatch.translate: the glob as an anchored regular expression.
func translate(glob string) string {
	var b strings.Builder
	b.WriteString(`(?s)^`)
	runes := []rune(glob)
	for i := 0; i < len(runes); i++ {
		switch c := runes[i]; c {
		case '*':
			b.WriteString(`.*`)
		case '?':
			b.WriteString(`.`)
		case '[':
			j := i + 1
			if j < len(runes) && runes[j] == '!' {
				j++
			}
			if j < len(runes) && runes[j] == ']' {
				j++
			}
			for j < len(runes) && runes[j] != ']' {
				j++
			}
			if j >= len(runes) {
				b.WriteString(`\[`)
				continue
			}
			set := runes[i+1 : j]
			b.WriteByte('[')
			if len(set) > 0 && set[0] == '!' {
				b.WriteByte('^')
				set = set[1:]
			}
			for _, r := range set {
				if r == '\\' || r == '[' || r == ']' || r == '^' {
					b.WriteByte('\\')
				}
				b.WriteRune(r)
			}
			b.WriteByte(']')
			i = j
		default:
			b.WriteString(regexp.QuoteMeta(string(c)))
		}
	}
	b.WriteString(`$`)
	return b.String()
}
