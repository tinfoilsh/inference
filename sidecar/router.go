package main

// Routing mode: one sidecar without a model server forwards each routed
// request, byte for byte, to the backend named by its model field or subdomain.

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"os"
	"slices"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/flynn/noise"

	"github.com/tinfoilsh/inference/sidecar/policy"
)

const (
	backendsVariable    = policy.BackendsVariable
	routedPathsVariable = "SIDECAR_ROUTED_PATHS"
	routeByModel        = policy.RouteByModel
	routeBySubdomain    = policy.RouteBySubdomain

	// The platform sets the enclave's own domain in this variable and the
	// host each request was sent to in this header.
	domainVariable      = "DOMAIN"
	forwardedHostHeader = "X-Forwarded-Host"

	subprotocolHeader   = "Sec-WebSocket-Protocol"
	realtimeSubprotocol = "realtime"

	healthPath  = "/health"
	modelsPath  = "/v1/models"
	metricsPath = "/metrics"
	modelField  = "model"

	// Largest body buffered to read its model field, when no header names the model.
	maxRoutedBytes = 4 << 20

	backendFetchTimeout = 10 * time.Second
	headerReadTimeout   = 15 * time.Second
	// A connection with no request on it is kept this long: longer than
	// Go's own clients keep one, so that a proxy in front closes first.
	idleConnectionTimeout = 2 * time.Minute
	metricsContentType    = "text/plain; version=0.0.4; charset=utf-8"
)

type backend struct {
	name     string
	upstream *url.URL
	proxy    *httputil.ReverseProxy
	// handler is the proxy, behind the request policy when the backend has routes.
	handler http.Handler
}

type router struct {
	backends    map[string]*backend
	routedPaths []string
	domain      string
	client      *http.Client
}

// credentialSubprotocols are prefixes of subprotocols that are never echoed.
var credentialSubprotocols = []string{
	"openai-insecure-api-key.",
	"openai-organization.",
	"openai-project.",
}

// route serves the routing mode until the listener fails.
func route(listenPort, pathList string) {
	settings := policy.SettingsFrom(os.Getenv)
	entries, err := settings.RoutedBackends()
	if err != nil {
		log.Fatal(err)
	}
	backends := newBackends(entries)
	paths := splitList(pathList)
	var domain string
	switch strings.TrimSpace(settings.RouteBy) {
	case "", routeByModel:
		if len(paths) == 0 {
			log.Fatalf("%s must name at least one path", routedPathsVariable)
		}
		log.Printf("routing %s by model to %s", strings.Join(paths, ", "), strings.Join(backendNames(backends), ", "))
	case routeBySubdomain:
		if domain = strings.ToLower(strings.TrimSpace(os.Getenv(domainVariable))); domain == "" {
			log.Fatalf("%s must be set to route by subdomain", domainVariable)
		}
		log.Printf("routing subdomains of %s to %s", domain, strings.Join(backendNames(backends), ", "))
	}
	routes, err := settings.RoutingRoutes()
	if err != nil {
		log.Fatalf("request policy: %v", err)
	}
	options, err := settings.Options()
	if err != nil {
		log.Fatalf("request policy: %v", err)
	}
	sessionKey, err := sessionKeyOf(options)
	if err != nil {
		log.Fatalf("request policy: %v", err)
	}
	guardBackends(backends, routes, options, sessionKey)
	server := newServer(net.JoinHostPort("", listenPort), newRouter(backends, paths, domain))
	log.Fatalf("listener stopped: %v", server.ListenAndServe())
}

// newRouter routes by subdomain when domain is set, else by model field.
func newRouter(backends map[string]*backend, routedPaths []string, domain string) http.Handler {
	return &router{
		backends:    backends,
		routedPaths: routedPaths,
		domain:      domain,
		client:      &http.Client{Timeout: backendFetchTimeout},
	}
}

func (r *router) ServeHTTP(writer http.ResponseWriter, request *http.Request) {
	if r.domain != "" {
		r.serveSubdomain(writer, request)
		return
	}
	path := request.URL.Path
	routed := slices.Contains(r.routedPaths, path)
	if !routed && path != healthPath && path != modelsPath && path != metricsPath {
		http.NotFound(writer, request)
		return
	}
	expected := http.MethodGet
	if routed {
		expected = http.MethodPost
	}
	if request.Method != expected {
		http.Error(writer, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	switch {
	case routed:
		r.forward(writer, request)
	case path == modelsPath:
		r.mergedModels(writer)
	case path == metricsPath:
		r.mergedMetrics(writer)
	default:
		writer.Header().Set("Content-Type", "text/plain; charset=utf-8")
		_, _ = io.WriteString(writer, "ok")
	}
}

// serveSubdomain forwards to the backend the model header names, else to the
// one named by the host's leftmost label.
func (r *router) serveSubdomain(writer http.ResponseWriter, request *http.Request) {
	model, err := namedModel(request.Header)
	if err != nil {
		writeRefusal(writer, err)
		return
	}
	if model == "" {
		model = subdomainModel(request.Header.Get(forwardedHostHeader), r.domain)
	}
	if model == "" {
		if request.URL.Path != healthPath {
			http.NotFound(writer, request)
			return
		}
		if request.Method != http.MethodGet {
			http.Error(writer, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		writer.Header().Set("Content-Type", "text/plain; charset=utf-8")
		_, _ = io.WriteString(writer, "ok")
		return
	}
	target, known := r.backends[model]
	if !known {
		http.Error(writer, fmt.Sprintf("unknown model: %q", model), http.StatusNotFound)
		return
	}
	target.handler.ServeHTTP(writer, request)
}

// guardBackends puts the request policy in front of each backend with routes.
func guardBackends(backends map[string]*backend, routes map[string][]string, options policy.Options, sessionKey *noise.DHKey) {
	for _, name := range backendNames(backends) {
		if admitted, listed := routes[name]; listed {
			target := backends[name]
			server := modelServer{upstream: target.upstream, model: name, sessionKey: sessionKey}
			target.handler = withRequestPolicy(target.proxy, newRequestPolicy(admitted, server, options))
			log.Printf("backend %s admits %s", name, strings.Join(admitted, ", "))
		}
	}
}

// subdomainModel returns the leftmost label of a host that is under domain.
func subdomainModel(host, domain string) string {
	if name, _, err := net.SplitHostPort(host); err == nil {
		host = name
	}
	host = strings.ToLower(strings.TrimSpace(host))
	labels, isSubdomain := strings.CutSuffix(host, "."+domain)
	if !isSubdomain {
		return ""
	}
	model, _, _ := strings.Cut(labels, ".")
	return model
}

// echoSafeSubprotocol echoes one offered subprotocol that holds no credential.
func echoSafeSubprotocol(response *http.Response) error {
	if response.StatusCode != http.StatusSwitchingProtocols || response.Request == nil {
		return nil
	}
	offered := splitList(strings.Join(response.Request.Header.Values(subprotocolHeader), ","))
	selected := response.Header.Get(subprotocolHeader)
	if slices.Contains(offered, selected) && (selected == noiseSubprotocol || safeSubprotocol([]string{selected}) == selected) {
		response.Header.Set(subprotocolHeader, selected)
		return nil
	}
	if chosen := safeSubprotocol(offered); chosen != "" {
		response.Header.Set(subprotocolHeader, chosen)
	} else {
		response.Header.Del(subprotocolHeader)
	}
	return nil
}

// safeSubprotocol picks the subprotocol to echo: "realtime" when offered, else
// the first without a credential, else none. It never picks noiseSubprotocol.
func safeSubprotocol(offered []string) string {
	var safe []string
	for _, protocol := range offered {
		if protocol == noiseSubprotocol {
			continue
		}
		if !slices.ContainsFunc(credentialSubprotocols, func(prefix string) bool {
			return len(protocol) >= len(prefix) && strings.EqualFold(protocol[:len(prefix)], prefix)
		}) {
			safe = append(safe, protocol)
		}
	}
	if slices.Contains(safe, realtimeSubprotocol) {
		return realtimeSubprotocol
	}
	if len(safe) > 0 {
		return safe[0]
	}
	return ""
}

// forward sends the request to the backend the model header names, else to
// the one its body's model field names.
func (r *router) forward(writer http.ResponseWriter, request *http.Request) {
	model, err := namedModel(request.Header)
	if err != nil {
		writeRefusal(writer, err)
		return
	}
	if model == "" {
		body, err := io.ReadAll(io.LimitReader(request.Body, maxRoutedBytes+1))
		if err != nil {
			http.Error(writer, "cannot read request body", http.StatusBadRequest)
			return
		}
		if len(body) > maxRoutedBytes {
			http.Error(writer, "request body is too large", http.StatusRequestEntityTooLarge)
			return
		}
		if model, err = requestedModel(body); err != nil {
			writeRefusal(writer, err)
			return
		}
		request.Body = io.NopCloser(bytes.NewReader(body))
		request.ContentLength = int64(len(body))
		request.Header.Del("Content-Length")
	}
	target, known := r.backends[model]
	if !known {
		message := fmt.Sprintf("unknown model: %q (available: %s)", model, strings.Join(backendNames(r.backends), ", "))
		http.Error(writer, message, http.StatusNotFound)
		return
	}
	target.proxy.ServeHTTP(writer, request)
}

// requestedModel returns the model a body names, read as a strict parser would.
func requestedModel(body []byte) (string, error) {
	if !utf8.Valid(body) {
		return "", refuse(ruleEncoding, "request body must be UTF-8")
	}
	if err := rejectDuplicateKeys(body); err != nil {
		return "", err
	}
	var document map[string]json.RawMessage
	if err := json.Unmarshal(body, &document); err != nil || document == nil {
		return "", refuse(ruleJSON, "request body must be a JSON object")
	}
	var model string
	if err := json.Unmarshal(document[modelField], &model); err != nil || model == "" {
		return "", refuse(ruleFieldValue, "field %q must name a model", modelField)
	}
	return model, nil
}

// mergedModels answers with every backend's model list in one list.
func (r *router) mergedModels(writer http.ResponseWriter) {
	type entry = map[string]any
	merged := struct {
		Object string  `json:"object"`
		Data   []entry `json:"data"`
	}{Object: "list", Data: []entry{}}
	for _, name := range backendNames(r.backends) {
		body, err := r.fetch(r.backends[name], modelsPath)
		if err != nil {
			log.Printf("model list from %s: %v", name, err)
			continue
		}
		var list struct {
			Data []entry `json:"data"`
		}
		if err := json.Unmarshal(body, &list); err != nil {
			log.Printf("model list from %s: %v", name, err)
			continue
		}
		merged.Data = append(merged.Data, list.Data...)
	}
	writer.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(writer).Encode(merged)
}

// mergedMetrics joins the backends' metrics pages without their comment lines.
func (r *router) mergedMetrics(writer http.ResponseWriter) {
	writer.Header().Set("Content-Type", metricsContentType)
	for _, name := range backendNames(r.backends) {
		body, err := r.fetch(r.backends[name], metricsPath)
		if err != nil {
			log.Printf("metrics from %s: %v", name, err)
			continue
		}
		for line := range strings.SplitSeq(string(body), "\n") {
			if line == "" || strings.HasPrefix(line, "#") {
				continue
			}
			_, _ = io.WriteString(writer, line+"\n")
		}
	}
}

func (r *router) fetch(target *backend, path string) ([]byte, error) {
	response, err := r.client.Get(target.upstream.JoinPath(path).String())
	if err != nil {
		return nil, err
	}
	defer response.Body.Close()
	return io.ReadAll(response.Body)
}

func newBackends(entries []policy.Backend) map[string]*backend {
	backends := map[string]*backend{}
	for _, entry := range entries {
		name, upstream := entry.Name, entry.URL
		proxy := &httputil.ReverseProxy{
			Rewrite: func(request *httputil.ProxyRequest) {
				request.SetURL(upstream)
				request.SetXForwarded()
			},
			ModifyResponse: echoSafeSubprotocol,
			ErrorHandler: func(writer http.ResponseWriter, request *http.Request, err error) {
				log.Printf("%s %s via %s: %v", request.Method, request.URL.Path, name, err)
				http.Error(writer, "bad gateway", http.StatusBadGateway)
			},
		}
		backends[name] = &backend{name: name, upstream: upstream, proxy: proxy, handler: proxy}
	}
	return backends
}

func backendNames(backends map[string]*backend) []string {
	names := make([]string, 0, len(backends))
	for name := range backends {
		names = append(names, name)
	}
	slices.Sort(names)
	return names
}

func splitList(list string) []string {
	var items []string
	for item := range strings.SplitSeq(list, ",") {
		if item = strings.TrimSpace(item); item != "" {
			items = append(items, item)
		}
	}
	return items
}
