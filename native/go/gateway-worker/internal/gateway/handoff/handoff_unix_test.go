//go:build !windows

package handoff

import (
	"net"
	"testing"
)

func TestAnInheritedDescriptorIsAdopted(t *testing.T) {
	bound, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer bound.Close()
	file, err := bound.(*net.TCPListener).File()
	if err != nil {
		t.Fatal(err)
	}
	defer file.Close()
	adopted, err := Adopt(int(file.Fd()), "")
	if err != nil {
		t.Fatal(err)
	}
	defer adopted.Close()
	go func() {
		if conn, err := net.Dial("tcp", bound.Addr().String()); err == nil {
			conn.Close()
		}
	}()
	conn, err := adopted.Accept()
	if err != nil {
		t.Fatal(err)
	}
	conn.Close()
	if _, err := Adopt(-1, ""); err != ErrNoSocket {
		t.Fatalf("no descriptor: %v", err)
	}
	if _, err := Adopt(3, "c2hhcmU="); err == nil {
		t.Fatal("a shared socket on POSIX")
	}
}
