//go:build !windows

package handoff

import (
	"errors"
	"net"
	"os"
)

// Adopt is the worker's copy of the public socket: its inherited descriptor fd (-1: none).
func Adopt(fd int, share string) (net.Listener, error) {
	if share != "" {
		return nil, errors.New("a shared socket is Windows' (POSIX passes its descriptor)")
	}
	if fd < 0 {
		return nil, ErrNoSocket
	}
	file := os.NewFile(uintptr(fd), "listener")
	defer file.Close() // FileListener holds its own duplicate
	return net.FileListener(file)
}
