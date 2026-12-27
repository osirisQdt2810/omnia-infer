// Package telemetry is the worker's log and its counters. This file writes the worker's log lines as the Python worker's LogSetup does: text
// ("INFO     [gw-1] message [id <request id>]") or one ASCII JSON object a line (keys sorted:
// ts, level, logger, message, request_id, the access line's fields, process), on stderr, at
// INFO and above.
package telemetry

import (
	"fmt"
	"io"
	"math"
	"strconv"
	"sync"
	"time"

	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/core/pyjson"
)

// Logger is one process's log.
type Logger struct {
	mu      sync.Mutex
	out     io.Writer
	process string
	json    bool
	// Name is the logger a line is said to come from (Python's module name).
	Name string
}

// NewLogger logs to out as process, in format "text" or "json".
func NewLogger(out io.Writer, process, format string) *Logger {
	return &Logger{out: out, process: process, json: format == "json",
		Name: "omnia_infer.bootstrap.commands.node.gateway.command"}
}

// Field is one field of a JSON line: a string, an int or a float value.
type Field struct {
	Name  string
	Value any
}

// Info, Warn and Error write a line at their level; Debug writes nothing (the level is INFO).
func (l *Logger) Info(format string, args ...any) {
	l.line("INFO", l.Name, fmt.Sprintf(format, args...), "")
}

// Warn writes a WARNING line.
func (l *Logger) Warn(format string, args ...any) {
	l.line("WARNING", l.Name, fmt.Sprintf(format, args...), "")
}

// Error writes an ERROR line.
func (l *Logger) Error(format string, args ...any) {
	l.line("ERROR", l.Name, fmt.Sprintf(format, args...), "")
}

// Debug is below the level: nothing is written.
func (l *Logger) Debug(string, ...any) {}

// Access writes a request's access line (at INFO; quiet lines are DEBUG, not written).
func (l *Logger) Access(message, requestID string, fields []Field) {
	l.line("INFO", "omnia_infer.access", message, requestID, fields...)
}

func (l *Logger) line(level, logger, message, requestID string, fields ...Field) {
	var text []byte
	if l.json {
		obj := pyjson.NewObj()
		set := func(k string, v pyjson.Value) { obj.Set(pyjson.FromString(k), v) }
		set("ts", pyjson.Text(time.Now().UTC().Format("2006-01-02T15:04:05.000+00:00")))
		set("level", pyjson.Text(level))
		set("logger", pyjson.Text(logger))
		set("message", pyjson.Text(message))
		if requestID != "" {
			set("request_id", pyjson.Text(requestID))
		}
		for _, f := range fields {
			switch v := f.Value.(type) {
			case string:
				set(f.Name, pyjson.Text(v))
			case int:
				set(f.Name, pyjson.Value{Kind: pyjson.Int, I: strconv.Itoa(v)})
			case float64:
				set(f.Name, pyjson.Value{Kind: pyjson.Float, F: Round4(v)})
			}
		}
		if l.process != "" {
			set("process", pyjson.Text(l.process))
		}
		text = pyjson.Dumps(pyjson.Value{Kind: pyjson.Object, O: obj}, pyjson.Sorted)
	} else {
		tag := ""
		if l.process != "" {
			tag = "[" + l.process + "] "
		}
		suffix := ""
		if requestID != "" {
			suffix = " [id " + requestID + "]"
		}
		text = []byte(fmt.Sprintf("%-8s %s%s%s", level, tag, message, suffix))
	}
	text = append(text, '\n')
	l.mu.Lock()
	_, _ = l.out.Write(text)
	l.mu.Unlock()
}

// Round4 is round(x, 4).
func Round4(x float64) float64 { return math.RoundToEven(x*1e4) / 1e4 }
