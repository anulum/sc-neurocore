// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li

package main

import (
	"net"
	"net/http"
	"net/http/httptest"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/gorilla/websocket"
)

// TestRingPublication blocks a writer before storage and observes the published count.
func TestRingPublication(t *testing.T) {
	b := NewRingBuffer(3)
	b.mu.RLock()
	done := make(chan struct{})
	go func() { b.Push(SpikeEvent{Sequence: 7}); close(done) }()
	deadline := time.Now().Add(5 * time.Second)
	for b.mu.TryRLock() {
		b.mu.RUnlock()
		if time.Now().After(deadline) {
			b.mu.RUnlock()
			<-done
			t.Fatal("writer did not queue")
		}
		runtime.Gosched()
	}
	head := b.Head()
	b.mu.RUnlock()
	<-done
	if head != 0 || b.Head() != 1 || b.Snapshot(1)[0].Sequence != 7 {
		t.Fatalf("head before storage = %d, after = %d", head, b.Head())
	}
}

// TestRingOverwriteDuringSnapshot requires a contiguous window even during repeated wraps.
func TestRingOverwriteDuringSnapshot(t *testing.T) {
	b := NewRingBuffer(3)
	for i := uint64(1); i <= 3; i++ {
		b.Push(SpikeEvent{Sequence: i})
	}
	done := make(chan struct{})
	go func() {
		defer close(done)
		for i := uint64(4); i <= 20000; i++ {
			b.Push(SpikeEvent{Sequence: i})
		}
	}()
	defer func() { <-done }()
	for {
		events := b.Snapshot(0)
		if len(events) != 3 || events[0].Sequence == 0 || events[0].Sequence+1 != events[1].Sequence || events[1].Sequence+1 != events[2].Sequence {
			t.Fatalf("torn snapshot: %v", events)
		}
		select {
		case <-done:
			return
		default:
			runtime.Gosched()
		}
	}
}

// handshakeListener delays completion of the server write after the client receives HTTP 101.
type handshakeListener struct {
	net.Listener
	resume chan struct{}
}

// Accept wraps the actual loopback connection.
func (l handshakeListener) Accept() (net.Conn, error) {
	c, err := l.Listener.Accept()
	if err != nil {
		return nil, err
	}
	return &handshakeConn{Conn: c, resume: l.resume}, nil
}

// handshakeConn keeps the server inside Upgrade while the first event is processed.
type handshakeConn struct {
	net.Conn
	resume chan struct{}
}

// Write forwards data before waiting for the test to release the server.
func (c *handshakeConn) Write(p []byte) (int, error) {
	n, err := c.Conn.Write(p)
	<-c.resume
	return n, err
}

// TestFirstBroadcastAfterHandshake delivers a spike while Upgrade is still returning.
func TestFirstBroadcastAfterHandshake(t *testing.T) {
	hub := NewHub(NewRingBuffer(3))
	go hub.Run()
	defer close(hub.broadcast)
	server := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { serveWs(hub, w, r) }))
	resume := make(chan struct{})
	server.Listener = handshakeListener{server.Listener, resume}
	socket := make(chan net.Conn, 1)
	server.Config.ConnState = func(c net.Conn, state http.ConnState) {
		if state == http.StateHijacked {
			socket <- c
		}
	}
	server.Start()
	defer server.Close()
	defer func() {
		if resume != nil {
			close(resume)
		}
	}()
	conn, _, err := websocket.DefaultDialer.Dial("ws"+strings.TrimPrefix(server.URL, "http"), nil)
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close()
	if active := hub.GetMetrics().ClientsActive; active != 0 {
		t.Fatalf("pending upgrade counted as %d active connections", active)
	}
	hub.Ingest(SpikeEvent{Sequence: 42})
	deadline := time.Now().Add(3 * time.Second)
	for hub.GetMetrics().EventsBroadcast == 0 {
		if time.Now().After(deadline) {
			t.Fatal("upgrade blocked hub")
		}
		runtime.Gosched()
	}
	close(resume)
	resume = nil
	if err := conn.SetReadDeadline(time.Now().Add(2 * time.Second)); err != nil {
		t.Fatal(err)
	}
	var evt SpikeEvent
	if err := conn.ReadJSON(&evt); err != nil {
		t.Fatal(err)
	}
	if evt.Sequence != 42 {
		t.Fatalf("first event %d", evt.Sequence)
	}
	if active := hub.GetMetrics().ClientsActive; active != 1 {
		t.Fatalf("established connections = %d", active)
	}
	// Shut down only the server's write side. The reader remains open, so
	// the failed broadcast must remove the client without waiting for EOF.
	serverConn := (<-socket).(*handshakeConn).Conn.(*net.TCPConn)
	if err := serverConn.CloseWrite(); err != nil {
		t.Fatal(err)
	}
	hub.Ingest(SpikeEvent{Sequence: 43})
	deadline = time.Now().Add(3 * time.Second)
	for hub.GetMetrics().ClientsActive != 0 {
		if time.Now().After(deadline) {
			t.Fatal("disconnected client still registered")
		}
		runtime.Gosched()
	}
}
