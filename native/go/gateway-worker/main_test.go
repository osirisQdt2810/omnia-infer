package main

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestTheVersionIsSaid(t *testing.T) {
	var out bytes.Buffer
	if code := run([]string{"--version"}, &out, &out); code != 0 || out.String() != Version+"\n" {
		t.Fatalf("%d %q", code, out.String())
	}
}

func TestAWrongCommandLineIsRefused(t *testing.T) {
	var out bytes.Buffer
	for _, args := range [][]string{{}, {"serve"}, {"gateway", "--worker-id", "gw-0"},
		{"gateway", "--no-such-flag"}} {
		if code := run(args, &out, &out); code != exitRefused {
			t.Errorf("%v: exit %d", args, code)
		}
	}
}

func TestAWorkerWithNoSecretIsRefusedAndSaysSoBothWays(t *testing.T) {
	t.Setenv(secretEnv, "")
	var stdout, stderr bytes.Buffer
	code := run([]string{"gateway", "--worker-id", "gw-0", "--channel", "127.0.0.1:1",
		"--control", "http://c", "--admin", "http://a", "--home", t.TempDir()}, &stdout, &stderr)
	if code != exitRefused || !strings.HasPrefix(stdout.String(),
		`{"event": "error", "code": "gateway_secret", "message": `) ||
		!strings.HasPrefix(stderr.String(), "omnia-infer: OMNIA_INFER_GATEWAY_SECRET is not set") {
		t.Fatalf("%d %q %q", code, stdout.String(), stderr.String())
	}
}

func TestAnUnreachableSupervisorFailsAndTheSecretIsRemoved(t *testing.T) {
	t.Setenv(secretEnv, "s")
	var stdout, stderr bytes.Buffer
	code := run([]string{"gateway", "--worker-id", "gw-0", "--channel", "127.0.0.1:1",
		"--control", "http://c", "--admin", "http://a", "--home", t.TempDir()}, &stdout, &stderr)
	if code != exitFailed || !strings.Contains(stdout.String(), `"gateway_unreachable"`) {
		t.Fatalf("%d %q", code, stdout.String())
	}
	if _, set := os.LookupEnv(secretEnv); set {
		t.Fatal("the secret stayed in the environment")
	}
}

func TestTheQueueLoadWaitIsReadFromTheConfig(t *testing.T) {
	home := t.TempDir()
	if wait, err := loadWait(home); err != nil || wait != 300 {
		t.Fatalf("no config: %v %v", wait, err)
	}
	write := func(text string) {
		if err := os.WriteFile(filepath.Join(home, "config.toml"), []byte(text), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	write("[gateway]\nload_wait_seconds = 9\n\n[queue] # the waits\nload_wait_seconds = 12.5 " +
		"# seconds\n")
	if wait, err := loadWait(home); err != nil || wait != 12.5 {
		t.Fatalf("%v %v", wait, err)
	}
	write("[queue]\nload_wait_seconds = \"10\"\n")
	if _, err := loadWait(home); err == nil {
		t.Fatal("a string was taken")
	}
	write("[queue]\nload_wait_seconds = 0\n")
	if _, err := loadWait(home); err == nil {
		t.Fatal("0 was taken")
	}
}
