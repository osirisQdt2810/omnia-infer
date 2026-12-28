package pipeline

import (
	"net/http"
	"testing"
)

func TestTheClientIsTheLastForwardedHop(t *testing.T) {
	r := &http.Request{RemoteAddr: "127.0.0.1:5", Header: http.Header{}}
	if ClientAddress(r) != "127.0.0.1" {
		t.Fatal(ClientAddress(r))
	}
	r.Header.Add("X-Forwarded-For", "198.51.100.1, 203.0.113.9")
	r.Header.Add("X-Forwarded-For", " 192.0.2.4 ,")
	if ClientAddress(r) != "192.0.2.4" {
		t.Fatal(ClientAddress(r))
	}
}
