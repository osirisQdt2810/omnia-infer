package home

import (
	"os"
	"path/filepath"
	"testing"
)

func TestTheQueueLoadWaitIsReadFromTheConfig(t *testing.T) {
	home := t.TempDir()
	if wait, err := LoadWait(home); err != nil || wait != 300 {
		t.Fatalf("no config: %v %v", wait, err)
	}
	write := func(text string) {
		if err := os.WriteFile(filepath.Join(home, "config.toml"), []byte(text), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	write("[gateway]\nload_wait_seconds = 9\n\n[queue] # the waits\nload_wait_seconds = 12.5 " +
		"# seconds\n")
	if wait, err := LoadWait(home); err != nil || wait != 12.5 {
		t.Fatalf("%v %v", wait, err)
	}
	write("[queue]\nload_wait_seconds = \"10\"\n")
	if _, err := LoadWait(home); err == nil {
		t.Fatal("a string was taken")
	}
	write("[queue]\nload_wait_seconds = 0\n")
	if _, err := LoadWait(home); err == nil {
		t.Fatal("0 was taken")
	}
}
