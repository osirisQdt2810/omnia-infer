// Package handoff adopts the public socket the supervisor bound once (D28): on POSIX the
// descriptor it inherited (--listen-fd, handoff_unix.go); on Windows the socket shared with it
// in Welcome.listen_share (WSADuplicateSocketW's protocol info, base64), opened with WSASocketW
// and accepted on with blocking calls, since Go's net.FileListener is not supported there
// (handoff_windows.go).
package handoff

import "errors"

// ErrNoSocket is a worker given neither a descriptor nor a shared socket.
var ErrNoSocket = errors.New("a gateway worker needs --listen-fd (POSIX) or a shared socket")
