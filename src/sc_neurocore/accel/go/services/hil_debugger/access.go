// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — HIL Debugger access control

package main

import (
	"crypto/subtle"
	"errors"
	"net"
	"net/http"
	"net/url"
	"strings"
)

const (
	defaultHost = "127.0.0.1"
	defaultPort = "8081"
	// maxClientMessageBytes bounds a viewer's frames: the server reads them only to notice a close.
	maxClientMessageBytes = 1024
)

// errRemoteWithoutToken refuses to serve beyond this machine without a bearer token.
var errRemoteWithoutToken = errors.New(
	"HIL_HOST is not a loopback address; set HIL_TOKEN to serve beyond this host",
)

// accessConfig is the server's network exposure, read once from the environment.
type accessConfig struct {
	address        string
	loopback       bool
	token          string
	allowedOrigins map[string]bool
}

// loadAccessConfig reads HIL_HOST, HIL_PORT, HIL_TOKEN and HIL_ALLOWED_ORIGINS through getenv.
//
// The server binds the loopback address unless HIL_HOST names another one, and a
// non-loopback bind is refused unless HIL_TOKEN is set.
func loadAccessConfig(getenv func(string) string) (accessConfig, error) {
	host := getenv("HIL_HOST")
	if host == "" {
		host = defaultHost
	}
	port := getenv("HIL_PORT")
	if port == "" {
		port = defaultPort
	}
	token := getenv("HIL_TOKEN")
	loopback := isLoopbackHost(host)
	if !loopback && token == "" {
		return accessConfig{}, errRemoteWithoutToken
	}
	allowed := map[string]bool{}
	for _, origin := range strings.Split(getenv("HIL_ALLOWED_ORIGINS"), ",") {
		if origin = strings.TrimSpace(origin); origin != "" {
			allowed[origin] = true
		}
	}
	return accessConfig{net.JoinHostPort(host, port), loopback, token, allowed}, nil
}

// isLoopbackHost reports whether host names only this machine.
func isLoopbackHost(host string) bool {
	if strings.EqualFold(host, "localhost") {
		return true
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}

// originAllowed admits a request without an Origin header (a non-browser client), an
// http/https loopback origin, or an origin listed in HIL_ALLOWED_ORIGINS.
func (c accessConfig) originAllowed(r *http.Request) bool {
	origin := r.Header.Get("Origin")
	if origin == "" || c.allowedOrigins[origin] {
		return true
	}
	parsed, err := url.Parse(origin)
	if err != nil || (parsed.Scheme != "http" && parsed.Scheme != "https") {
		return false
	}
	return isLoopbackHost(parsed.Hostname())
}

// hostGuard refuses, on a loopback server, a request whose Host header names another
// machine, so a rebound domain cannot read the server through a browser.
func (c accessConfig) hostGuard(next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		host := (&url.URL{Host: r.Host}).Hostname()
		if c.loopback && !isLoopbackHost(host) {
			http.Error(w, "misdirected request", http.StatusMisdirectedRequest)
			return
		}
		next(w, r)
	}
}

// guard applies hostGuard and, when a token is configured, requires it as a bearer token.
func (c accessConfig) guard(next http.HandlerFunc) http.HandlerFunc {
	if c.token == "" {
		return c.hostGuard(next)
	}
	expected := []byte("Bearer " + c.token)
	return c.hostGuard(func(w http.ResponseWriter, r *http.Request) {
		if subtle.ConstantTimeCompare([]byte(r.Header.Get("Authorization")), expected) != 1 {
			http.Error(w, "unauthorized", http.StatusUnauthorized)
			return
		}
		next(w, r)
	})
}
