// Command gateway-worker is omnia-infer's native gateway worker (1.1, D44): one process of a
// multi-process gateway, written from omnia.gateway.v1's contract alone
// (contracts/omnia/gateway/v1/gateway.proto and PROCESS.md) in Go's standard library. The
// supervisor starts it in place of its own Python worker when [gateway] worker = "go":
//
//	gateway-worker gateway --worker-id ID --channel HOST:PORT --control URL --admin URL
//	                       --home DIR [--listen-fd FD]
//
// The run's secret comes in OMNIA_INFER_GATEWAY_SECRET, read and removed from the environment.
// Exit codes: 0 drained (or the supervisor gone), 2 refused, 1 failed, 4 its listener lost.
package main

import (
	"flag"
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/core/pyjson"
	"github.com/osirisQdt2810/omnia-infer/native/go/gateway-worker/internal/core/telemetry"
)

// Version is the omnia-infer release this worker was built for, set at build time
// (-ldflags "-X main.Version=..."): it must equal the supervisor's, or the supervisor refuses
// it at Hello.
var Version = "dev"

// The exit codes of PROCESS.md.
const (
	exitDrained      = 0
	exitFailed       = 1
	exitRefused      = 2
	exitListenerLost = 4
)

const (
	secretEnv    = "OMNIA_INFER_GATEWAY_SECRET"
	logFormatEnv = "OMNIA_INFER_LOG_FORMAT"
)

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

// run is the command: its exit code.
func run(args []string, stdout, stderr io.Writer) int {
	if len(args) == 1 && (args[0] == "--version" || args[0] == "version") {
		fmt.Fprintln(stdout, Version)
		return 0
	}
	if len(args) == 0 || args[0] != "gateway" {
		fmt.Fprintln(stderr, "usage: gateway-worker gateway --worker-id ID --channel HOST:PORT "+
			"--control URL --admin URL --home DIR [--listen-fd FD]")
		return exitRefused
	}
	flags := flag.NewFlagSet("gateway", flag.ContinueOnError)
	flags.SetOutput(stderr)
	w := &worker{}
	flags.StringVar(&w.id, "worker-id", "", "its id: gw-0, gw-1, ...")
	flags.StringVar(&w.channel, "channel", "", "the supervisor's gateway channel")
	flags.StringVar(&w.control, "control", "", "the supervisor's control listener")
	flags.StringVar(&w.admin, "admin", "", "where every request it does not serve is relayed")
	flags.StringVar(&w.home, "home", "", "the home whose state/tokens.json it checks")
	flags.IntVar(&w.listenFD, "listen-fd", -1, "POSIX: the listening socket's descriptor")
	if err := flags.Parse(args[1:]); err != nil {
		return exitRefused
	}
	if w.id == "" || w.channel == "" || w.control == "" || w.admin == "" || w.home == "" {
		fmt.Fprintln(stderr, "gateway-worker: --worker-id, --channel, --control, --admin and "+
			"--home are required")
		return exitRefused
	}
	w.stdout, w.stderr = stdout, stderr
	w.secret = os.Getenv(secretEnv)
	os.Unsetenv(secretEnv)
	format := strings.TrimSpace(os.Getenv(logFormatEnv))
	if format != "json" {
		format = "text"
	}
	w.log = telemetry.NewLogger(stderr, w.id, format)
	if w.secret == "" {
		return w.failure(secretEnv+" is not set: a gateway worker is started by serve "+
			"([gateway] workers)", "gateway_secret", exitRefused)
	}
	return w.run()
}

// failure reports a failure both ways, as omnia-infer's commands do: one JSON line on stdout
// and an English reason on stderr; the exit code.
func (w *worker) failure(message, code string, exit int) int {
	line := pyjson.NewObj()
	for _, kv := range [][2]string{{"event", "error"}, {"code", code}, {"message", message}} {
		line.Set(pyjson.FromString(kv[0]), pyjson.Text(kv[1]))
	}
	fmt.Fprintln(w.stdout, string(pyjson.Dumps(pyjson.Value{Kind: pyjson.Object, O: line},
		pyjson.Default)))
	fmt.Fprintln(w.stderr, "omnia-infer: "+message)
	return exit
}
