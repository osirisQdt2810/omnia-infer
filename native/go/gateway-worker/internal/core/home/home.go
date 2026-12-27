// Package home is what the worker reads of the server's home: where its tokens are, and one wait.
package home

import (
	"bufio"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

// defaultLoadWait is [queue] load_wait_seconds when the config does not say.
const defaultLoadWait = 300.0

// TokensFile is the home's token file.
func TokensFile(home string) string { return filepath.Join(home, "state", "tokens.json") }

// LoadWait is config.toml's [queue] load_wait_seconds: how long a request may wait to be sent
// when its row says nothing. A plain key under a [queue] header is read; anything the Python
// gateway would refuse there stops the worker as it would stop that one.
func LoadWait(home string) (float64, error) {
	file, err := os.Open(filepath.Join(home, "config.toml"))
	if os.IsNotExist(err) {
		return defaultLoadWait, nil
	}
	if err != nil {
		return 0, err
	}
	defer file.Close()
	table := ""
	scanner := bufio.NewScanner(file)
	scanner.Buffer(make([]byte, 64<<10), 1<<20)
	for scanner.Scan() {
		line := strings.TrimSpace(stripComment(scanner.Text()))
		if strings.HasPrefix(line, "[") {
			table = strings.TrimSpace(strings.Trim(line, "[]"))
			continue
		}
		key, value, ok := strings.Cut(line, "=")
		if !ok || table != "queue" || strings.TrimSpace(key) != "load_wait_seconds" {
			continue
		}
		raw := strings.ReplaceAll(strings.TrimSpace(value), "_", "")
		seconds, err := strconv.ParseFloat(raw, 64)
		if err != nil || seconds <= 0 || strings.ContainsAny(raw, "\"'") {
			return 0, fmt.Errorf("[queue] load_wait_seconds must be a number above 0, not %s",
				strings.TrimSpace(value))
		}
		return seconds, nil
	}
	return defaultLoadWait, scanner.Err()
}

// stripComment drops a # comment outside a quoted string.
func stripComment(line string) string {
	quote := byte(0)
	for i := 0; i < len(line); i++ {
		switch c := line[i]; {
		case quote != 0 && c == quote:
			quote = 0
		case quote == 0 && (c == '"' || c == '\''):
			quote = c
		case quote == 0 && c == '#':
			return line[:i]
		}
	}
	return line
}
