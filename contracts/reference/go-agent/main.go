// Command omnia-agent is a minimal node agent for omnia.agent.v1, written from the contract
// alone (contracts/omnia/agent/v1/agent.proto and PROCESS.md) with the standard library only.
// It exists to prove the contract is complete: CI runs omnia-infer's agent swap suite against
// it (OMNIA_INFER_AGENT_COMMAND). It is never shipped.
package main

import (
	"errors"
	"flag"
	"fmt"
	"net"
	"net/url"
	"os"
	"strconv"
	"strings"
)

// Exit codes (PROCESS.md): 0 stopped, 2 refused, 1 anything else.
const (
	exitStopped = 0
	exitFailed  = 1
	exitRefused = 2
)

const secretEnv = "OMNIA_INFER_AGENT_SECRET"

// Version is what this agent registers with: the coordinator takes a node of its own
// major.minor only, so CI sets it to omnia-infer's version (-ldflags "-X main.Version=...").
var Version = "1.0.0"

type repeated []string

func (r *repeated) String() string     { return strings.Join(*r, ",") }
func (r *repeated) Set(v string) error { *r = append(*r, v); return nil }

// Options is the agent's command line, as PROCESS.md lists it.
type Options struct {
	Coordinator  string
	AgentID      string
	Slices       []string
	Devices      []int
	Home         string
	ModelsDir    string
	FakeDevices  string
	DrainSeconds float64
	DataListen   string
	DataURL      string
	TLSCert      string
	TLSKey       string
	CA           string
	TokenFile    string
}

// Remote tells a node agent (another machine's, with a data port) from a host's own.
func (o *Options) Remote() bool { return o.DataListen != "" }

func parse(args []string) (*Options, error) {
	if len(args) == 0 || args[0] != "agent" {
		return nil, errors.New("usage: omnia-agent agent --coordinator URL --agent-id ID --slice NAME ...")
	}
	fs := flag.NewFlagSet("agent", flag.ContinueOnError)
	o := &Options{}
	var slices, devices repeated
	fs.StringVar(&o.Coordinator, "coordinator", "", "the coordinator's control listener")
	fs.StringVar(&o.AgentID, "agent-id", "", "this agent's id")
	fs.Var(&slices, "slice", "a kind of device it owns (repeated)")
	fs.Var(&devices, "device", "a GPU index it owns (repeated)")
	fs.StringVar(&o.Home, "home", "", "its home")
	fs.StringVar(&o.ModelsDir, "models-dir", "", "its weights folder")
	fs.StringVar(&o.FakeDevices, "fake-devices", "", "test mode: a JSON list of Device")
	fs.Float64Var(&o.DrainSeconds, "drain-seconds", 120, "how long a stop drains first")
	fs.StringVar(&o.DataListen, "data-listen", "", "a node agent's data port, host:port")
	fs.StringVar(&o.DataURL, "data-url", "", "the address the gateway reaches the proxy by")
	fs.StringVar(&o.TLSCert, "tls-cert", "", "the proxy's certificate (PEM)")
	fs.StringVar(&o.TLSKey, "tls-key", "", "the proxy's key (PEM)")
	fs.StringVar(&o.CA, "ca", "", "the CA the coordinator's certificate is checked against")
	fs.StringVar(&o.TokenFile, "token-file", "", "the node token, read from a file")
	if err := fs.Parse(args[1:]); err != nil {
		return nil, err
	}
	o.Slices = slices
	for _, d := range devices {
		n, err := strconv.Atoi(d)
		if err != nil {
			return nil, fmt.Errorf("--device %q is not an index", d)
		}
		o.Devices = append(o.Devices, n)
	}
	if o.Coordinator == "" || o.AgentID == "" || len(o.Slices) == 0 {
		return nil, errors.New("--coordinator, --agent-id and --slice are required")
	}
	if !secure(o.Coordinator) {
		return nil, fmt.Errorf("--coordinator %s must be https (plain http only to a loopback address)", o.Coordinator)
	}
	if o.ModelsDir == "" && o.Home != "" {
		o.ModelsDir = o.Home + string(os.PathSeparator) + "models"
	}
	if o.Remote() {
		host, _, err := net.SplitHostPort(o.DataListen)
		if err != nil {
			return nil, fmt.Errorf("--data-listen must be host:port, not %q", o.DataListen)
		}
		if (o.TLSCert == "") != (o.TLSKey == "") {
			return nil, errors.New("--tls-cert and --tls-key go together")
		}
		if !loopback(host) && o.TLSCert == "" {
			return nil, errors.New("--data-listen off loopback needs --tls-cert and --tls-key")
		}
	}
	return o, nil
}

// secure: https, or plain http to a loopback address.
func secure(raw string) bool {
	u, err := url.Parse(raw)
	if err != nil {
		return false
	}
	return u.Scheme == "https" || (u.Scheme == "http" && loopback(u.Hostname()))
}

func loopback(host string) bool {
	if host == "localhost" {
		return true
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}

func main() {
	o, err := parse(os.Args[1:])
	if err != nil {
		fmt.Fprintln(os.Stderr, "agent:", err)
		os.Exit(exitRefused)
	}
	secret := os.Getenv(secretEnv)
	os.Unsetenv(secretEnv) // no engine it starts inherits it
	if o.TokenFile != "" {
		if token := readToken(o.TokenFile); token != "" {
			secret = token
		}
	}
	if secret == "" {
		fmt.Fprintln(os.Stderr, "agent:", secretEnv, "is not set (nor --token-file)")
		os.Exit(exitRefused)
	}
	agent, err := NewAgent(o, secret)
	if err != nil {
		fmt.Fprintln(os.Stderr, "agent:", err)
		os.Exit(exitRefused)
	}
	os.Exit(agent.Run())
}

func readToken(path string) string {
	data, err := os.ReadFile(path)
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(data))
}
