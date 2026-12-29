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
	"sync/atomic"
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

// waitForActiveClients polls the hub until exactly want upgrades are established.
func waitForActiveClients(t *testing.T, hub *Hub, want int) {
	t.Helper()
	deadline := time.Now().Add(3 * time.Second)
	for hub.GetMetrics().ClientsActive != want {
		if time.Now().After(deadline) {
			t.Fatalf("active clients = %d, want %d", hub.GetMetrics().ClientsActive, want)
		}
		runtime.Gosched()
	}
}

// smallSendBufferListener gives each accepted server socket a small kernel send buffer.
type smallSendBufferListener struct {
	net.Listener
}

// Accept shrinks the actual TCP send buffer so a client that stops reading fills it quickly.
func (l smallSendBufferListener) Accept() (net.Conn, error) {
	c, err := l.Listener.Accept()
	if err != nil {
		return nil, err
	}
	if err := c.(*net.TCPConn).SetWriteBuffer(4096); err != nil {
		c.Close()
		return nil, err
	}
	return c, nil
}

// smallReceiveBuffer connects with a small kernel receive buffer, so a client that does not read soon refuses more.
var smallReceiveBuffer = websocket.Dialer{NetDial: func(network, address string) (net.Conn, error) {
	c, err := net.Dial(network, address)
	if err != nil {
		return nil, err
	}
	if err := c.(*net.TCPConn).SetReadBuffer(4096); err != nil {
		c.Close()
		return nil, err
	}
	return c, nil
}}

// TestStalledClientDoesNotDelayAnother keeps fan-out flowing to a client that still reads.
func TestStalledClientDoesNotDelayAnother(t *testing.T) {
	hub := NewHub(NewRingBuffer(8))
	go hub.Run()
	defer close(hub.broadcast)
	server := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { serveWs(hub, w, r) }))
	server.Listener = smallSendBufferListener{server.Listener}
	server.Start()
	defer server.Close()
	url := "ws" + strings.TrimPrefix(server.URL, "http")
	stalled, _, err := smallReceiveBuffer.Dial(url, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer stalled.Close()
	reader, _, err := websocket.DefaultDialer.Dial(url, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer reader.Close()
	waitForActiveClients(t, hub, 2)
	const sentinel = uint64(1 << 40)
	var latest atomic.Uint64
	seen := make(chan struct{})
	go func() {
		for {
			var evt SpikeEvent
			if err := reader.ReadJSON(&evt); err != nil {
				return
			}
			latest.Store(evt.Sequence)
			if evt.Sequence == sentinel {
				close(seen)
				return
			}
		}
	}()
	// The stalled client never reads, so its socket buffers and then its
	// queue of cap(hub.broadcast) messages fill well before 600 fan-outs.
	for i := uint64(1); i <= 2000; i++ {
		hub.Ingest(SpikeEvent{Sequence: i})
		time.Sleep(20 * time.Microsecond)
	}
	// Read the counter without the hub lock: a blocked fan-out would hold it.
	deadline := time.Now().Add(5 * time.Second)
	for atomic.LoadUint64(&hub.metrics.EventsBroadcast) < 600 {
		if time.Now().After(deadline) {
			t.Fatalf("a stalled client blocked the fan-out after %d broadcasts", atomic.LoadUint64(&hub.metrics.EventsBroadcast))
		}
		runtime.Gosched()
	}
	hub.Ingest(SpikeEvent{Sequence: sentinel})
	select {
	case <-seen:
	case <-time.After(5 * time.Second):
		t.Fatalf("the reading client stopped at sequence %d behind a stalled client", latest.Load())
	}
}

// TestNewHubLimitsEachMessage checks the time limit that the running service gives one message.
func TestNewHubLimitsEachMessage(t *testing.T) {
	if limit := NewHub(NewRingBuffer(1)).messageTimeout; limit != 15*time.Second {
		t.Fatalf("one message may take %s", limit)
	}
}

// TestStalledClientIsDisconnected ends the connection of a client that accepts nothing for the message time limit.
func TestStalledClientIsDisconnected(t *testing.T) {
	hub := NewHub(NewRingBuffer(8))
	hub.messageTimeout = 200 * time.Millisecond
	go hub.Run()
	defer close(hub.broadcast)
	server := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { serveWs(hub, w, r) }))
	server.Listener = smallSendBufferListener{server.Listener}
	server.Start()
	defer server.Close()
	stalled, _, err := smallReceiveBuffer.Dial("ws"+strings.TrimPrefix(server.URL, "http"), nil)
	if err != nil {
		t.Fatal(err)
	}
	defer stalled.Close()
	waitForActiveClients(t, hub, 1)
	deadline := time.Now().Add(time.Minute)
	for sequence := uint64(1); hub.GetMetrics().ClientsActive != 0; sequence++ {
		if time.Now().After(deadline) {
			t.Fatal("a client that never reads kept its connection")
		}
		hub.Ingest(SpikeEvent{Sequence: sequence})
		time.Sleep(100 * time.Microsecond)
	}
}

// TestFailedUpgradeLeavesActiveClientsUnchanged counts only completed upgrades.
func TestFailedUpgradeLeavesActiveClientsUnchanged(t *testing.T) {
	hub := NewHub(NewRingBuffer(3))
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { serveWs(hub, w, r) }))
	defer server.Close()
	conn, _, err := websocket.DefaultDialer.Dial("ws"+strings.TrimPrefix(server.URL, "http"), nil)
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close()
	waitForActiveClients(t, hub, 1)
	// A plain GET to the WebSocket path is a real request that fails the upgrade.
	response, err := http.Get(server.URL)
	if err != nil {
		t.Fatal(err)
	}
	response.Body.Close()
	if response.StatusCode != http.StatusBadRequest {
		t.Fatalf("plain GET answered %d", response.StatusCode)
	}
	// The failed request subscribed before Upgrade answered, so one queue left
	// means its cleanup has run.
	deadline := time.Now().Add(3 * time.Second)
	for {
		hub.mu.Lock()
		subscribed := len(hub.clients)
		hub.mu.Unlock()
		if subscribed == 1 {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("failed upgrade left %d subscriptions", subscribed)
		}
		runtime.Gosched()
	}
	if active := hub.GetMetrics().ClientsActive; active != 1 {
		t.Fatalf("a failed upgrade changed active clients to %d", active)
	}
}
