// Package contracts is the gateway channel's bytes: Connect envelopes (envelope.go), proto3 JSON
// read and written by the portable rules every omnia contract pins (codec.go), and the
// messages of omnia.gateway.v1, omnia.routing.v1 and omnia.quota.v1 the worker speaks.
package contracts

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io"
)

// MaxFrame is the largest payload one envelope carries.
const MaxFrame = 4 << 20

// ErrBroken is a stream that broke the framing: a reserved flag, a frame over MaxFrame, or its
// end inside a frame.
var ErrBroken = errors.New("wire: the stream broke the framing")

// ErrTooLarge is a payload this side may not write (nothing was written).
var ErrTooLarge = errors.New("wire: a frame over 4 MiB")

// ReadFrame is the next frame's payload; io.EOF at a clean end (between frames).
func ReadFrame(r io.Reader) ([]byte, error) {
	var head [5]byte
	n, err := io.ReadFull(r, head[:])
	if err != nil {
		if n == 0 && (err == io.EOF || err == io.ErrUnexpectedEOF) {
			return nil, io.EOF
		}
		if err == io.ErrUnexpectedEOF {
			return nil, fmt.Errorf("%w: the stream ended inside a frame's head", ErrBroken)
		}
		return nil, err
	}
	if head[0] != 0 {
		return nil, fmt.Errorf("%w: a frame with reserved flags %#02x", ErrBroken, head[0])
	}
	length := binary.BigEndian.Uint32(head[1:])
	if length > MaxFrame {
		return nil, fmt.Errorf("%w: a frame of %d bytes", ErrBroken, length)
	}
	payload := make([]byte, length)
	if _, err := io.ReadFull(r, payload); err != nil {
		if err == io.EOF || err == io.ErrUnexpectedEOF {
			return nil, fmt.Errorf("%w: the stream ended inside a frame", ErrBroken)
		}
		return nil, err
	}
	return payload, nil
}

// Frame is payload framed: a zero flag, its big-endian length, the payload.
func Frame(payload []byte) ([]byte, error) {
	if len(payload) > MaxFrame {
		return nil, ErrTooLarge
	}
	out := make([]byte, 5+len(payload))
	binary.BigEndian.PutUint32(out[1:5], uint32(len(payload)))
	copy(out[5:], payload)
	return out, nil
}
