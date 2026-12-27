//go:build windows

package handoff

import (
	"encoding/base64"
	"fmt"
	"io"
	"net"
	"os"
	"sync"
	"syscall"
	"time"
	"unsafe"
)

var (
	ws2         = syscall.NewLazyDLL("ws2_32.dll")
	wsaSocketW  = ws2.NewProc("WSASocketW")
	procAccept  = ws2.NewProc("accept")
	procRecv    = ws2.NewProc("recv")
	procSend    = ws2.NewProc("send")
	procClose   = ws2.NewProc("closesocket")
	procSockets = ws2.NewProc("getsockname")
	procSetopt  = ws2.NewProc("setsockopt")
	procShut    = ws2.NewProc("shutdown")
	procPoll    = ws2.NewProc("WSAPoll")
	procDup     = ws2.NewProc("WSADuplicateSocketW")
)

const (
	fromProtocolInfo   = ^uintptr(0) // FROM_PROTOCOL_INFO (-1)
	wsaFlagOverlapped  = 0x01
	wsaFlagNoInherit   = 0x80
	invalidSocket      = ^uintptr(0)
	protocolInfoBytes  = 628 // sizeof(WSAPROTOCOL_INFOW)
	ipprotoTCP         = 6
	tcpNoDelay         = 1
	sdSend             = 1 // SD_SEND
	pollReadNormal     = 0x0100
	pollInvalid        = 0x0004
	pollMillis         = 200
	sockaddrStorageLen = 128
	reimports          = 10 // how often an import seen unbound is made again
)

// Adopt is the worker's copy of the public socket: the one share (base64 protocol info)
// describes; fd is POSIX's.
func Adopt(fd int, share string) (net.Listener, error) {
	if share == "" {
		return nil, ErrNoSocket
	}
	info, err := base64.StdEncoding.DecodeString(share)
	if err != nil || len(info) < protocolInfoBytes {
		return nil, fmt.Errorf("the shared socket is not a WSAPROTOCOL_INFOW (%d bytes)", len(info))
	}
	var data syscall.WSAData
	if err := syscall.WSAStartup(0x0202, &data); err != nil {
		return nil, err
	}
	s, err := importSocket(info)
	if err != nil {
		return nil, err
	}
	// Workers importing the socket at the same moment were seen to leave one import with a
	// stale view of it (unbound: every accept fails), though the socket itself listens. That
	// import is made again, from this process's own handle, until it sees the socket bound.
	for attempt := 0; !bound(s) && attempt < reimports; attempt++ {
		time.Sleep(time.Duration(attempt) * 20 * time.Millisecond)
		var own [protocolInfoBytes]byte
		if r, _, errno := procDup.Call(uintptr(s), uintptr(os.Getpid()),
			uintptr(unsafe.Pointer(&own[0]))); r != 0 {
			return nil, fmt.Errorf("WSADuplicateSocketW: %v", errno)
		}
		again, err := importSocket(own[:])
		if err != nil {
			return nil, err
		}
		procClose.Call(uintptr(s))
		s = again
	}
	if !bound(s) {
		procClose.Call(uintptr(s))
		return nil, fmt.Errorf("the shared socket is not bound in this process")
	}
	l := &listener{s: s, done: make(chan struct{})}
	l.addr = localAddr(l.s)
	return l, nil
}

// importSocket is this process's socket for a WSAPROTOCOL_INFOW.
func importSocket(info []byte) (syscall.Handle, error) {
	s, _, errno := wsaSocketW.Call(fromProtocolInfo, fromProtocolInfo, fromProtocolInfo,
		uintptr(unsafe.Pointer(&info[0])), 0, wsaFlagOverlapped|wsaFlagNoInherit)
	if s == invalidSocket {
		return 0, fmt.Errorf("WSASocketW: %v", errno)
	}
	return syscall.Handle(s), nil
}

// bound says whether s has a local address (getsockname succeeds).
func bound(s syscall.Handle) bool {
	var storage [sockaddrStorageLen]byte
	size := int32(len(storage))
	r, _, _ := procSockets.Call(uintptr(s), uintptr(unsafe.Pointer(&storage[0])),
		uintptr(unsafe.Pointer(&size)))
	return r == 0
}

// listener accepts on a raw socket with blocking accept() calls.
type listener struct {
	s    syscall.Handle
	addr net.Addr
	once sync.Once
	done chan struct{}
}

func (l *listener) Accept() (net.Conn, error) {
	var storage [sockaddrStorageLen]byte
	size := int32(len(storage))
	s, _, errno := procAccept.Call(uintptr(l.s), uintptr(unsafe.Pointer(&storage[0])),
		uintptr(unsafe.Pointer(&size)))
	if s == invalidSocket {
		select {
		case <-l.done:
			return nil, net.ErrClosed
		default:
		}
		return nil, &net.OpError{Op: "accept", Net: "tcp", Addr: l.addr, Err: os.NewSyscallError("accept", errno)}
	}
	one := int32(1)
	procSetopt.Call(s, ipprotoTCP, tcpNoDelay, uintptr(unsafe.Pointer(&one)), 4)
	return newConn(syscall.Handle(s), l.addr, sockaddr(storage[:size])), nil
}

func (l *listener) Close() error {
	l.once.Do(func() {
		close(l.done)
		procClose.Call(uintptr(l.s))
	})
	return nil
}

func (l *listener) Addr() net.Addr { return l.addr }

func localAddr(s syscall.Handle) net.Addr {
	var storage [sockaddrStorageLen]byte
	size := int32(len(storage))
	r, _, _ := procSockets.Call(uintptr(s), uintptr(unsafe.Pointer(&storage[0])),
		uintptr(unsafe.Pointer(&size)))
	if r != 0 {
		return &net.TCPAddr{}
	}
	return sockaddr(storage[:size])
}

// sockaddr reads a sockaddr_in or sockaddr_in6.
func sockaddr(b []byte) net.Addr {
	if len(b) < 8 {
		return &net.TCPAddr{}
	}
	family := uint16(b[0]) | uint16(b[1])<<8
	port := int(b[2])<<8 | int(b[3])
	switch {
	case family == syscall.AF_INET:
		return &net.TCPAddr{IP: net.IPv4(b[4], b[5], b[6], b[7]), Port: port}
	case family == syscall.AF_INET6 && len(b) >= 24:
		ip := make(net.IP, 16)
		copy(ip, b[8:24])
		return &net.TCPAddr{IP: ip, Port: port}
	}
	return &net.TCPAddr{}
}

// conn is an accepted raw socket. One goroutine receives into a channel, so a Read can end at
// its deadline (net/http aborts its background read that way) without touching the socket. It
// waits for data with WSAPoll and receives only what is there: a receive left pending when the
// socket is closed would be cancelled, and Windows resets a TCP connection whose receive is
// cancelled, losing the answer still on its way to the client.
type conn struct {
	s           syscall.Handle
	local, peer net.Addr
	data        chan []byte
	pending     []byte
	readErr     error
	mu          sync.Mutex
	deadline    time.Time
	wake        chan struct{}
	closed      chan struct{}
	once        sync.Once
	writeMu     sync.Mutex
}

func newConn(s syscall.Handle, local, peer net.Addr) *conn {
	c := &conn{s: s, local: local, peer: peer, data: make(chan []byte, 4),
		wake: make(chan struct{}, 1), closed: make(chan struct{})}
	go c.pump()
	return c
}

// pollFD is a WSAPOLLFD.
type pollFD struct {
	fd      uintptr
	events  int16
	revents int16
}

func (c *conn) pump() {
	for {
		select {
		case <-c.closed:
			return
		default:
		}
		fd := pollFD{fd: uintptr(c.s), events: pollReadNormal}
		ready, _, errno := procPoll.Call(uintptr(unsafe.Pointer(&fd)), 1, pollMillis)
		if int32(ready) == 0 {
			continue
		}
		if int32(ready) < 0 || fd.revents&pollInvalid != 0 {
			c.end(os.NewSyscallError("WSAPoll", errno))
			return
		}
		buf := make([]byte, 32<<10)
		n, _, errno := procRecv.Call(uintptr(c.s), uintptr(unsafe.Pointer(&buf[0])),
			uintptr(len(buf)), 0)
		received := int32(n)
		if received <= 0 {
			if received == 0 {
				c.end(io.EOF)
			} else {
				c.end(os.NewSyscallError("recv", errno))
			}
			return
		}
		select {
		case c.data <- buf[:received]:
		case <-c.closed:
			return
		}
	}
}

// end closes the data channel with err, the reason reads end.
func (c *conn) end(err error) {
	c.mu.Lock()
	c.readErr = err
	c.mu.Unlock()
	close(c.data)
}

func (c *conn) Read(p []byte) (int, error) {
	if len(c.pending) > 0 {
		n := copy(p, c.pending)
		c.pending = c.pending[n:]
		return n, nil
	}
	for {
		c.mu.Lock()
		deadline := c.deadline
		c.mu.Unlock()
		var timeout <-chan time.Time
		var timer *time.Timer
		if !deadline.IsZero() {
			left := time.Until(deadline)
			if left <= 0 {
				return 0, os.ErrDeadlineExceeded
			}
			timer = time.NewTimer(left)
			timeout = timer.C
		}
		n, again, err := c.await(p, timeout)
		if timer != nil {
			timer.Stop()
		}
		if !again {
			return n, err
		}
	}
}

// await is one wait for data, the deadline, a deadline change (again) or the close.
func (c *conn) await(p []byte, timeout <-chan time.Time) (int, bool, error) {
	{
		select {
		case b, ok := <-c.data:
			if !ok {
				c.mu.Lock()
				err := c.readErr
				c.mu.Unlock()
				return 0, false, err
			}
			n := copy(p, b)
			c.pending = b[n:]
			return n, false, nil
		case <-timeout:
			return 0, false, os.ErrDeadlineExceeded
		case <-c.wake:
			return 0, true, nil
		case <-c.closed:
			return 0, false, net.ErrClosed
		}
	}
}

func (c *conn) Write(p []byte) (int, error) {
	c.writeMu.Lock()
	defer c.writeMu.Unlock()
	written := 0
	for written < len(p) {
		select {
		case <-c.closed:
			return written, net.ErrClosed
		default:
		}
		n, _, errno := procSend.Call(uintptr(c.s), uintptr(unsafe.Pointer(&p[written])),
			uintptr(len(p)-written), 0)
		if int32(n) <= 0 {
			return written, os.NewSyscallError("send", errno)
		}
		written += int(int32(n))
	}
	return written, nil
}

func (c *conn) Close() error {
	c.once.Do(func() {
		close(c.closed)
		procClose.Call(uintptr(c.s))
	})
	return nil
}

// CloseWrite sends the end of the stream (shutdown SD_SEND) while reads go on: net/http calls it
// before it closes a connection it answered last, so a client reads the whole answer before the
// close (a socket closed with data unread would be reset, losing what was in flight).
func (c *conn) CloseWrite() error {
	if r, _, errno := procShut.Call(uintptr(c.s), sdSend); r != 0 {
		return os.NewSyscallError("shutdown", errno)
	}
	return nil
}

func (c *conn) LocalAddr() net.Addr  { return c.local }
func (c *conn) RemoteAddr() net.Addr { return c.peer }

func (c *conn) SetDeadline(t time.Time) error { return c.SetReadDeadline(t) }

func (c *conn) SetReadDeadline(t time.Time) error {
	c.mu.Lock()
	c.deadline = t
	c.mu.Unlock()
	select {
	case c.wake <- struct{}{}:
	default:
	}
	return nil
}

// SetWriteDeadline is not kept: a write blocks until the client takes it or goes.
func (c *conn) SetWriteDeadline(time.Time) error { return nil }
