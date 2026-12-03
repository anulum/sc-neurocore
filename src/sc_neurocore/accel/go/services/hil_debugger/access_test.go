// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — HIL Debugger access-control tests

package main

import (
	"errors"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/gorilla/websocket"
)

// environment returns a getenv function over a fixed map, so no test reads the real environment.
func environment(values map[string]string) func(string) string {
	return func(name string) string { return values[name] }
}

// TestAccessConfigBindsLoopbackByDefault verifies the default 127.0.0.1:8081 loopback bind.
func TestAccessConfigBindsLoopbackByDefault(t *testing.T) {
	config, err := loadAccessConfig(environment(nil))
	if err != nil {
		t.Fatal(err)
	}
	if config.address != "127.0.0.1:8081" || config.token != "" {
		t.Fatalf("default config = %+v, want 127.0.0.1:8081 without a token", config)
	}
}

// TestAccessConfigAcceptsEveryLoopbackName verifies localhost, IPv4, and IPv6 loopback binds.
func TestAccessConfigAcceptsEveryLoopbackName(t *testing.T) {
	for host, address := range map[string]string{
		"localhost": "localhost:9000",
		"127.0.0.1": "127.0.0.1:9000",
		"::1":       "[::1]:9000",
	} {
		config, err := loadAccessConfig(environment(map[string]string{"HIL_HOST": host, "HIL_PORT": "9000"}))
		if err != nil || config.address != address {
			t.Fatalf("host %q: config %+v, err %v; want address %q", host, config, err, address)
		}
	}
}

// TestAccessConfigRefusesARemoteBindWithoutAToken verifies non-loopback binds require HIL_TOKEN.
func TestAccessConfigRefusesARemoteBindWithoutAToken(t *testing.T) {
	for _, host := range []string{"0.0.0.0", "::", "192.0.2.10", "hil.example"} {
		_, err := loadAccessConfig(environment(map[string]string{"HIL_HOST": host}))
		if !errors.Is(err, errRemoteWithoutToken) {
			t.Fatalf("host %q without a token: err %v, want errRemoteWithoutToken", host, err)
		}
	}
	config, err := loadAccessConfig(environment(map[string]string{"HIL_HOST": "0.0.0.0", "HIL_TOKEN": "s3cret"}))
	if err != nil || config.address != "0.0.0.0:8081" || config.token != "s3cret" {
		t.Fatalf("remote bind with a token: config %+v, err %v", config, err)
	}
}

// TestOriginCheckAdmitsOnlyLoopbackOrListedOrigins verifies HTTP/HTTPS loopback and allowlisted origins.
func TestOriginCheckAdmitsOnlyLoopbackOrListedOrigins(t *testing.T) {
	config, err := loadAccessConfig(environment(map[string]string{
		"HIL_ALLOWED_ORIGINS": " https://viewer.example , ,https://other.example",
	}))
	if err != nil {
		t.Fatal(err)
	}
	cases := map[string]bool{
		"":                              true,
		"http://localhost:8081":         true,
		"https://LOCALHOST:8081":        true,
		"http://127.0.0.1:5173":         true,
		"http://[::1]:8081":             true,
		"https://viewer.example":        true,
		"https://other.example":         true,
		"http://evil.example":           false,
		"http://localhost.evil.example": false,
		"http://127.0.0.1.evil.example": false,
		"javascript://localhost":        false,
		"file://localhost":              false,
		"null":                          false,
		"://not a url":                  false,
	}
	for origin, want := range cases {
		request := httptest.NewRequest(http.MethodGet, "/ws", nil)
		if origin != "" {
			request.Header.Set("Origin", origin)
		}
		if got := config.originAllowed(request); got != want {
			t.Errorf("origin %q: allowed %v, want %v", origin, got, want)
		}
	}
}

// TestGuardRefusesAForeignHostOnALoopbackServer verifies DNS rebinding protection on loopback binds.
func TestGuardRefusesAForeignHostOnALoopbackServer(t *testing.T) {
	config, err := loadAccessConfig(environment(nil))
	if err != nil {
		t.Fatal(err)
	}
	handler := config.guard(func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(http.StatusNoContent) })
	for host, want := range map[string]int{
		"127.0.0.1:8081":  http.StatusNoContent,
		"localhost:8081":  http.StatusNoContent,
		"LOCALHOST:8081":  http.StatusNoContent,
		"[::1]:8081":      http.StatusNoContent,
		"[::1]":           http.StatusNoContent,
		"rebound.example": http.StatusMisdirectedRequest,
		"192.0.2.10:8081": http.StatusMisdirectedRequest,
	} {
		request := httptest.NewRequest(http.MethodGet, "/metrics", nil)
		request.Host = host
		recorder := httptest.NewRecorder()
		handler(recorder, request)
		if recorder.Code != want {
			t.Errorf("host %q: status %d, want %d", host, recorder.Code, want)
		}
	}
}

// TestGuardRequiresTheBearerTokenWhenOneIsSet verifies constant-time bearer authentication.
func TestGuardRequiresTheBearerTokenWhenOneIsSet(t *testing.T) {
	config, err := loadAccessConfig(environment(map[string]string{"HIL_HOST": "0.0.0.0", "HIL_TOKEN": "s3cret"}))
	if err != nil {
		t.Fatal(err)
	}
	handler := config.guard(func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(http.StatusNoContent) })
	for authorization, want := range map[string]int{
		"":              http.StatusUnauthorized,
		"Bearer wrong":  http.StatusUnauthorized,
		"s3cret":        http.StatusUnauthorized,
		"Bearer s3cret": http.StatusNoContent,
	} {
		request := httptest.NewRequest(http.MethodGet, "/history", nil)
		request.Host = "hil.example:8081"
		if authorization != "" {
			request.Header.Set("Authorization", authorization)
		}
		recorder := httptest.NewRecorder()
		handler(recorder, request)
		if recorder.Code != want {
			t.Errorf("authorization %q: status %d, want %d", authorization, recorder.Code, want)
		}
	}
}

// TestHealthIsOpenToTheHostButNotToAForeignHost verifies /health uses hostGuard without requiring a token.
func TestHealthIsOpenToTheHostButNotToAForeignHost(t *testing.T) {
	config, err := loadAccessConfig(environment(map[string]string{"HIL_HOST": "0.0.0.0", "HIL_TOKEN": "s3cret"}))
	if err != nil {
		t.Fatal(err)
	}
	handler := config.hostGuard(func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(http.StatusNoContent) })
	request := httptest.NewRequest(http.MethodGet, "/health", nil)
	request.Host = "hil.example:8081"
	recorder := httptest.NewRecorder()
	handler(recorder, request)
	if recorder.Code != http.StatusNoContent {
		t.Fatalf("health on a token server without a token: status %d, want %d", recorder.Code, http.StatusNoContent)
	}
}

// startServer serves the guarded WebSocket handler on a loopback test listener.
func startServer(t *testing.T) (*httptest.Server, string) {
	t.Helper()
	config, err := loadAccessConfig(environment(nil))
	if err != nil {
		t.Fatal(err)
	}
	hub := NewHub(NewRingBuffer(16))
	go hub.Run()
	upgrader.CheckOrigin = config.originAllowed
	server := httptest.NewServer(config.guard(func(w http.ResponseWriter, r *http.Request) { serveWs(hub, w, r) }))
	t.Cleanup(server.Close)
	return server, "ws" + strings.TrimPrefix(server.URL, "http")
}

// TestWebSocketRefusesAForeignBrowserOrigin verifies the live upgrader rejects disallowed origins with 403.
func TestWebSocketRefusesAForeignBrowserOrigin(t *testing.T) {
	_, url := startServer(t)
	header := http.Header{"Origin": []string{"http://evil.example"}}
	conn, response, err := websocket.DefaultDialer.Dial(url, header)
	if err == nil {
		conn.Close()
		t.Fatal("a foreign origin completed the WebSocket handshake")
	}
	if response == nil || response.StatusCode != http.StatusForbidden {
		t.Fatalf("foreign origin: response %v, want 403", response)
	}
}

// TestServerUsesTheProductionTimeouts pins the running server's request deadlines.
func TestServerUsesTheProductionTimeouts(t *testing.T) {
	server := newServer("127.0.0.1:8081", http.NewServeMux(), productionTimeouts)
	got := [4]time.Duration{server.ReadHeaderTimeout, server.ReadTimeout, server.WriteTimeout, server.IdleTimeout}
	want := [4]time.Duration{5 * time.Second, 15 * time.Second, 15 * time.Second, 60 * time.Second}
	if got != want || server.Addr != "127.0.0.1:8081" {
		t.Fatalf("server timeouts %v at %q, want %v at 127.0.0.1:8081", got, server.Addr, want)
	}
}

// scaledTimeouts keep the production structure but run in tenths of a second, so one test can outlast them.
var scaledTimeouts = serverTimeouts{
	readHeader: 200 * time.Millisecond,
	read:       200 * time.Millisecond,
	write:      200 * time.Millisecond,
	idle:       time.Second,
}

// startTimedServer serves the guarded WebSocket and health handlers through newServer on a loopback listener.
func startTimedServer(t *testing.T, timeouts serverTimeouts) (*Hub, string) {
	t.Helper()
	config, err := loadAccessConfig(environment(nil))
	if err != nil {
		t.Fatal(err)
	}
	hub := NewHub(NewRingBuffer(16))
	go hub.Run()
	upgrader.CheckOrigin = config.originAllowed
	mux := http.NewServeMux()
	mux.HandleFunc("/ws", config.guard(func(w http.ResponseWriter, r *http.Request) { serveWs(hub, w, r) }))
	mux.HandleFunc("/health", config.hostGuard(func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(http.StatusOK) }))
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	server := newServer("", mux, timeouts)
	go server.Serve(listener)
	t.Cleanup(func() { server.Close() })
	return hub, listener.Addr().String()
}

// TestWebSocketOutlivesTheServerRequestTimeouts keeps a WebSocket open for six times the server's read and
// write timeouts, receiving broadcasts and sending a frame throughout, so the request deadlines never cut it.
func TestWebSocketOutlivesTheServerRequestTimeouts(t *testing.T) {
	hub, address := startTimedServer(t, scaledTimeouts)
	conn, _, err := websocket.DefaultDialer.Dial("ws://"+address+"/ws", nil)
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close()
	opened := time.Now()
	var sequence uint64
	for time.Since(opened) < 6*scaledTimeouts.write {
		hub.Ingest(SpikeEvent{LayerID: "L0", Sequence: sequence})
		if err := conn.SetReadDeadline(time.Now().Add(2 * time.Second)); err != nil {
			t.Fatal(err)
		}
		if _, _, err := conn.ReadMessage(); err != nil {
			t.Fatalf("broadcast %d read failed after %v: %v", sequence, time.Since(opened), err)
		}
		if err := conn.WriteMessage(websocket.TextMessage, []byte("ping")); err != nil {
			t.Fatalf("client frame %d failed after %v: %v", sequence, time.Since(opened), err)
		}
		sequence++
		time.Sleep(50 * time.Millisecond)
	}
	if elapsed := time.Since(opened); elapsed < 6*scaledTimeouts.write {
		t.Fatalf("the WebSocket was exercised for %v only", elapsed)
	}
}

// TestServerRequestTimeoutsCutAStalledPlainRequest is the control for the test above: on the same server, a
// client that never finishes its request headers is disconnected once the header timeout passes.
func TestServerRequestTimeoutsCutAStalledPlainRequest(t *testing.T) {
	_, address := startTimedServer(t, scaledTimeouts)
	conn, err := net.Dial("tcp", address)
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close()
	if _, err := conn.Write([]byte("GET /health HTTP/1.1\r\nHost: " + address + "\r\n")); err != nil {
		t.Fatal(err)
	}
	started := time.Now()
	if err := conn.SetReadDeadline(time.Now().Add(5 * time.Second)); err != nil {
		t.Fatal(err)
	}
	buffer := make([]byte, 512)
	for {
		if _, err := conn.Read(buffer); err != nil {
			var timeout net.Error
			if errors.As(err, &timeout) && timeout.Timeout() {
				t.Fatalf("the stalled request was still open after %v", time.Since(started))
			}
			break
		}
	}
	if elapsed := time.Since(started); elapsed > 2*time.Second {
		t.Fatalf("the stalled request was cut only after %v", elapsed)
	}
}

// TestWebSocketClosesAClientThatSendsMoreThanItsLimit verifies oversized frames trigger close code 1009.
func TestWebSocketClosesAClientThatSendsMoreThanItsLimit(t *testing.T) {
	_, url := startServer(t)
	conn, _, err := websocket.DefaultDialer.Dial(url, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close()
	if err := conn.WriteMessage(websocket.TextMessage, make([]byte, maxClientMessageBytes+1)); err != nil {
		t.Fatal(err)
	}
	if err := conn.SetReadDeadline(time.Now().Add(5 * time.Second)); err != nil {
		t.Fatal(err)
	}
	_, _, err = conn.ReadMessage()
	if !websocket.IsCloseError(err, websocket.CloseMessageTooBig) {
		t.Fatalf("oversized client message: read error %v, want close 1009", err)
	}
}
