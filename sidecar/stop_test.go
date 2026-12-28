package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"net/http/httptrace"
	"net/textproto"
	"net/url"
	"regexp"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/tinfoilsh/inference/sidecar/policy"
)

const (
	testRequestID  = "0123456789abcdef0123456789abcdef"
	otherRequestID = "fedcba9876543210fedcba9876543210"
	// completionsPath streams too, and its streams are not for a stop.
	completionsPath = "/v1/completions"
	// enginePrompt is the prompt tokens the counting engine counts, cached of them.
	enginePrompt = 11
	engineCached = 5

	// What the paced engine streams: a first chunk that splits the prompt
	// into cached and other tokens, and chunks that count without the split.
	roleChunk  = `data: {"id":"chunk","choices":[{"index":0,"delta":{"role":"assistant","content":""}}],"usage":{"prompt_tokens":11,"completion_tokens":0,"total_tokens":11,"prompt_tokens_details":{"cached_tokens":5}}}` + "\n\n"
	firstChunk = `data: {"id":"chunk","choices":[{"index":0,"delta":{"content":"one"}}],"usage":{"prompt_tokens":11,"completion_tokens":1,"total_tokens":12}}` + "\n\n"
	nextChunk  = `data: {"id":"chunk","choices":[{"index":0,"delta":{"content":" two"}}],"usage":{"prompt_tokens":11,"completion_tokens":2,"total_tokens":13}}` + "\n\n"
	lastChunk  = `data: {"id":"chunk","choices":[],"usage":{"prompt_tokens":11,"completion_tokens":3,"total_tokens":14,"prompt_tokens_details":{"cached_tokens":5}}}` + "\n\n"

	streamBody = `{"model":"lab","messages":[{"role":"user","content":"Hi"}],"stream":true}`
	// endOfStream is the piece that makes the paced engine end the stream that takes it.
	endOfStream = ""
)

// padding is what the sidecar adds to a chat chunk, of a length it draws.
var padding = regexp.MustCompile(`"p":"[a-z0-9]+"`)

func unpadded(payload string) string {
	return padding.ReplaceAllString(payload, `"p":""`)
}

// countingEngine streams texts as the engine does. It counts on every chunk
// when its command forces usage or a request's stream options ask for both
// switches, and ends with a chunk of counts alone when the command forces
// usage or the options ask for it.
type countingEngine struct {
	forced bool
	texts  []string

	mutex sync.Mutex
	// bodies are the request bodies received, in order.
	bodies []string
}

func (e *countingEngine) received() []string {
	e.mutex.Lock()
	defer e.mutex.Unlock()
	return append([]string{}, e.bodies...)
}

func (e *countingEngine) ServeHTTP(writer http.ResponseWriter, request *http.Request) {
	body, _ := io.ReadAll(request.Body)
	e.mutex.Lock()
	e.bodies = append(e.bodies, string(body))
	e.mutex.Unlock()
	var asked struct {
		Options struct {
			Include bool `json:"include_usage"`
			Running bool `json:"continuous_usage_stats"`
		} `json:"stream_options"`
	}
	_ = json.Unmarshal(body, &asked)
	include := e.forced || asked.Options.Include
	running := e.forced || asked.Options.Include && asked.Options.Running

	writer.Header().Set("Content-Type", "text/event-stream; charset=utf-8")
	for index, text := range e.texts {
		choice := fmt.Sprintf(`{"index":0,"text":%q}`, text)
		if request.URL.Path == chatCompletionsPath {
			choice = fmt.Sprintf(`{"index":0,"delta":{"content":%q}}`, text)
		}
		counts := ""
		if running {
			counts = fmt.Sprintf(`,"usage":{"prompt_tokens":%d,"completion_tokens":%d,"total_tokens":%d}`, enginePrompt, index+1, enginePrompt+index+1)
		}
		fmt.Fprintf(writer, "data: {\"id\":\"chunk\",\"choices\":[%s]%s}\n\n", choice, counts)
		writer.(http.Flusher).Flush()
	}
	if include {
		fmt.Fprintf(writer, "data: {\"id\":\"chunk\",\"choices\":[],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d,\"prompt_tokens_details\":{\"cached_tokens\":%d}}}\n\n",
			enginePrompt, len(e.texts), enginePrompt+len(e.texts), engineCached)
	}
	io.WriteString(writer, doneEvent+"\n\n")
}

// gatewayHeaders are what a gateway sets on a metered request it names.
func gatewayHeaders(id string) http.Header {
	return http.Header{usageRequestHeader: {"true"}, requestIDHeader: {id}}
}

// postTo sends body to path with headers and returns the response, read to
// its end, and its payload.
func postTo(t *testing.T, address, path, body string, headers http.Header) (*http.Response, string) {
	t.Helper()
	request, err := http.NewRequest(http.MethodPost, address+path, strings.NewReader(body))
	if err != nil {
		t.Fatalf("cannot build request: %v", err)
	}
	for name, values := range headers {
		request.Header[name] = values
	}
	response, err := http.DefaultClient.Do(request)
	if err != nil {
		t.Fatalf("request failed: %v", err)
	}
	defer response.Body.Close()
	payload, err := io.ReadAll(response.Body)
	if err != nil {
		t.Fatalf("cannot read response: %v", err)
	}
	return response, string(payload)
}

func TestARequestIDIsSixteenBytesInLowercaseHexadecimal(t *testing.T) {
	for name, test := range map[string]struct {
		values []string
		valid  bool
	}{
		"an id":             {[]string{testRequestID}, true},
		"no header":         {nil, false},
		"an empty value":    {[]string{""}, false},
		"uppercase digits":  {[]string{strings.ToUpper(testRequestID)}, false},
		"one digit short":   {[]string{testRequestID[1:]}, false},
		"one digit long":    {[]string{testRequestID + "0"}, false},
		"another character": {[]string{testRequestID[:31] + "g"}, false},
		"a space inside":    {[]string{testRequestID[:15] + " " + testRequestID[16:]}, false},
		"a non-ASCII digit": {[]string{testRequestID[:30] + "١"}, false},
		"two ids":           {[]string{testRequestID, testRequestID}, false},
	} {
		header := http.Header{}
		for _, value := range test.values {
			header.Add(requestIDHeader, value)
		}
		id, valid := requestID(header)
		if valid != test.valid || valid && id != testRequestID {
			t.Errorf("%s: id %q, valid=%t, want valid=%t", name, id, valid, test.valid)
		}
	}
}

// pacedEngine starts a stream for every request and writes to it what a test
// sends, piece by piece, until it is sent endOfStream, the test closes pieces
// or the caller goes.
type pacedEngine struct {
	pieces chan string
	// gone receives once for each request whose caller went before its end.
	gone chan struct{}

	mutex sync.Mutex
	// requests are the method and path of each request received.
	requests []string
}

func newPacedEngine() *pacedEngine {
	return &pacedEngine{pieces: make(chan string), gone: make(chan struct{}, 16)}
}

func (e *pacedEngine) received() []string {
	e.mutex.Lock()
	defer e.mutex.Unlock()
	return slices.Clone(e.requests)
}

func (e *pacedEngine) ServeHTTP(writer http.ResponseWriter, request *http.Request) {
	e.mutex.Lock()
	e.requests = append(e.requests, request.Method+" "+request.URL.Path)
	e.mutex.Unlock()
	_, _ = io.Copy(io.Discard, request.Body)
	writer.Header().Set("Content-Type", "text/event-stream; charset=utf-8")
	writer.WriteHeader(http.StatusOK)
	writer.(http.Flusher).Flush()
	for {
		select {
		case piece, more := <-e.pieces:
			if !more || piece == endOfStream {
				return
			}
			_, _ = io.WriteString(writer, piece)
			writer.(http.Flusher).Flush()
		case <-request.Context().Done():
			e.gone <- struct{}{}
			return
		}
	}
}

// send hands the engine a piece to write, which one of its streams takes.
func (e *pacedEngine) send(t *testing.T, piece string) {
	t.Helper()
	select {
	case e.pieces <- piece:
	case <-time.After(streamWait):
		t.Fatal("no stream of the engine took the piece")
	}
}

// left waits for the engine to see that a caller of its went away.
func (e *pacedEngine) left(t *testing.T) {
	t.Helper()
	select {
	case <-e.gone:
	case <-time.After(streamWait):
		t.Fatal("the engine's request was not ended")
	}
}

// startFrontEnd runs everything a request passes in front of an engine that
// counts on every chunk, with the given request policy and a registry of the
// requests a stop can end.
func startFrontEnd(t *testing.T, engine http.Handler, admitted requestPolicy) (*httptest.Server, *stopRegistry) {
	t.Helper()
	server := modelServer{countsEveryChunk: true, stops: newStopRegistry()}
	return startFrontEndOf(t, engine, admitted, server), server.stops
}

// startFrontEndOf runs everything a request passes in front of engine, which
// is server's model server, with the given quirks.
func startFrontEndOf(t *testing.T, engine http.Handler, admitted requestPolicy, server modelServer, rules ...quirk) *httptest.Server {
	t.Helper()
	origin := httptest.NewServer(engine)
	target, err := url.Parse(origin.URL)
	if err != nil {
		t.Fatalf("cannot parse upstream URL: %v", err)
	}
	server.upstream, server.model = target, "lab"
	live, err := newLiveness(server, nil, admitted, "")
	if err != nil {
		t.Fatal(err)
	}
	front := httptest.NewServer(newFrontEnd(server, rules, admitted, nil, live))
	// The front end is closed first, so that its requests to the engine have ended.
	t.Cleanup(origin.Close)
	t.Cleanup(front.Close)
	return front
}

// startHeldFrontEnd runs what a request passes where its body is held for a
// request worker, in front of engine. The proxy to the engine stands in for
// the one to a worker as well: no worker listens in a test.
func startHeldFrontEnd(t *testing.T, engine http.Handler, admitted requestPolicy, server modelServer) (*httptest.Server, *requestWorkers) {
	t.Helper()
	origin := httptest.NewServer(engine)
	target, err := url.Parse(origin.URL)
	if err != nil {
		t.Fatalf("cannot parse upstream URL: %v", err)
	}
	server.upstream, server.model = target, "lab"
	workers := newRequestWorkers(nil)
	workers.ready.Store(true)
	proxy := newHandler(server, nil)
	held := workers.route(proxy, proxy)
	front := httptest.NewServer(server.stops.watch(workers.arriving(withRequestPolicy(held, admitted))))
	t.Cleanup(origin.Close)
	t.Cleanup(front.Close)
	return front, workers
}

// strictChat is a strict request policy with the chat route.
func strictChat() requestPolicy {
	return newRequestPolicy([]string{policy.RouteChat}, modelServer{}, defaultTestOptions)
}

// openStream sends a request and returns its response once that has started.
func openStream(t *testing.T, address, path, body string, headers http.Header) (*http.Response, context.CancelFunc) {
	t.Helper()
	ctx, cancel := context.WithTimeout(t.Context(), streamWait)
	t.Cleanup(cancel)
	request, err := http.NewRequestWithContext(ctx, http.MethodPost, address+path, strings.NewReader(body))
	if err != nil {
		t.Fatalf("cannot build request: %v", err)
	}
	for name, values := range headers {
		request.Header[name] = values
	}
	response, err := http.DefaultClient.Do(request)
	if err != nil {
		t.Fatalf("the response did not start: %v", err)
	}
	t.Cleanup(func() { response.Body.Close() })
	return response, cancel
}

// nextEvent reads one event of a stream.
func nextEvent(t *testing.T, stream *bufio.Reader) string {
	t.Helper()
	var event strings.Builder
	for {
		line, err := stream.ReadString('\n')
		event.WriteString(line)
		if err != nil {
			t.Fatalf("the stream gave %q and then %v", event.String(), err)
		}
		if line == "\n" {
			return event.String()
		}
	}
}

// stopRequest asks for the request under id to be stopped, with method.
func stopRequest(t *testing.T, address, method string, ids ...string) *http.Response {
	t.Helper()
	request, err := http.NewRequest(method, address+stopPath, nil)
	if err != nil {
		t.Fatalf("cannot build request: %v", err)
	}
	for _, id := range ids {
		request.Header.Add(requestIDHeader, id)
	}
	response, err := http.DefaultClient.Do(request)
	if err != nil {
		t.Fatalf("the stop was not answered: %v", err)
	}
	response.Body.Close()
	return response
}

func stop(t *testing.T, address, id string) int {
	t.Helper()
	return stopRequest(t, address, http.MethodPost, id).StatusCode
}

// stopAs asks for the request under id to be stopped, with a credential.
func stopAs(t *testing.T, address, id, credential string) int {
	t.Helper()
	request, err := http.NewRequest(http.MethodPost, address+stopPath, nil)
	if err != nil {
		t.Fatalf("cannot build request: %v", err)
	}
	request.Header.Set(requestIDHeader, id)
	request.Header.Set(authorizationHeader, credential)
	response, err := http.DefaultClient.Do(request)
	if err != nil {
		t.Fatalf("the stop was not answered: %v", err)
	}
	response.Body.Close()
	return response.StatusCode
}

// awaitHeld waits for the registry to hold want requests.
func awaitHeld(t *testing.T, registry *stopRegistry, want int) {
	t.Helper()
	held := func() int {
		registry.mutex.Lock()
		defer registry.mutex.Unlock()
		return len(registry.inFlight)
	}
	for deadline := time.Now().Add(streamWait); held() != want; time.Sleep(time.Millisecond) {
		if time.Now().After(deadline) {
			t.Fatalf("the registry holds %d requests, want %d", held(), want)
		}
	}
}

func TestAStopEndsAStreamWithTheCountsSoFar(t *testing.T) {
	credentials := func(headers http.Header) http.Header {
		headers.Set("Content-Type", "application/json")
		headers.Set(authorizationHeader, vectorCredential)
		return headers
	}
	for name, test := range map[string]struct {
		admitted requestPolicy
		path     string
		body     string
		pieces   []string
		trailer  string
	}{
		"a chat stream": {
			requestPolicy{}, chatCompletionsPath, streamBody, []string{roleChunk, firstChunk, nextChunk},
			"prompt=11,completion=2,total=13,cached_prompt_tokens=5,uncached_prompt_tokens=6,model=lab",
		},
		"a chat stream behind a strict policy": {
			strictChat(), chatCompletionsPath, chatBody(`,"stream":true`), []string{roleChunk, firstChunk},
			"prompt=11,completion=1,total=12,cached_prompt_tokens=5,uncached_prompt_tokens=6,model=lab",
		},
	} {
		t.Run(name, func(t *testing.T) {
			engine := newPacedEngine()
			front, registry := startFrontEnd(t, engine, test.admitted)
			response, _ := openStream(t, front.URL, test.path, test.body, credentials(gatewayHeaders(testRequestID)))
			if response.StatusCode != http.StatusOK || response.Header.Get(stoppableHeader) != stoppableValue {
				t.Fatalf("status %d, %s: %q", response.StatusCode, stoppableHeader, response.Header.Get(stoppableHeader))
			}
			stream := bufio.NewReader(response.Body)
			for _, piece := range test.pieces {
				engine.send(t, piece)
				nextEvent(t, stream)
			}

			if status := stopAs(t, front.URL, testRequestID, vectorCredential); status != http.StatusNoContent {
				t.Fatalf("the stop answered %d", status)
			}
			rest, err := io.ReadAll(stream)
			if err != nil || len(rest) != 0 {
				t.Errorf("after the stop the stream gave %q and ended with %v", rest, err)
			}
			if got := response.Trailer.Get(usageResponseHeader); got != test.trailer {
				t.Errorf("trailer = %q, want %q", got, test.trailer)
			}
			engine.left(t)
			if status := stopAs(t, front.URL, testRequestID, vectorCredential); status != http.StatusNotFound {
				t.Errorf("a second stop answered %d", status)
			}
			awaitHeld(t, registry, 0)
			if requests := engine.received(); len(requests) != 1 {
				t.Errorf("the engine received %q", requests)
			}
		})
	}
}

func TestOnlyTheCallerOfARequestStopsIt(t *testing.T) {
	fronts := map[string]func(engine http.Handler, server modelServer) *httptest.Server{
		"no request policy": func(engine http.Handler, server modelServer) *httptest.Server {
			return startFrontEndOf(t, engine, requestPolicy{}, server)
		},
		// The policy takes the credential off the request it passes on.
		"a strict request policy": func(engine http.Handler, server modelServer) *httptest.Server {
			return startFrontEndOf(t, engine, strictChat(), server)
		},
		"a strict request policy and a body held for a worker": func(engine http.Handler, server modelServer) *httptest.Server {
			front, _ := startHeldFrontEnd(t, engine, strictChat(), server)
			return front
		},
	}
	for place, start := range fronts {
		engine := newPacedEngine()
		server := modelServer{countsEveryChunk: true, stops: newStopRegistry()}
		front := start(engine, server)
		headers := gatewayHeaders(testRequestID)
		headers.Set("Content-Type", "application/json")
		headers.Set(authorizationHeader, vectorCredential)
		response, _ := openStream(t, front.URL, chatCompletionsPath, chatBody(`,"stream":true`), headers)
		if response.Header.Get(stoppableHeader) != stoppableValue {
			t.Fatalf("%s: status %d, %s: %q", place, response.StatusCode, stoppableHeader, response.Header.Get(stoppableHeader))
		}
		stream := bufio.NewReader(response.Body)
		engine.send(t, roleChunk)
		nextEvent(t, stream)

		for name, credential := range map[string]string{
			"another caller's credential":        otherCallerHeader,
			"the credential in another spelling": strings.ToUpper(vectorCredential),
			"the credential with more after it":  vectorCredential + "0",
		} {
			if status := stopAs(t, front.URL, testRequestID, credential); status != http.StatusNotFound {
				t.Errorf("%s: a stop with %s answered %d", place, name, status)
			}
		}
		if status := stop(t, front.URL, testRequestID); status != http.StatusNotFound {
			t.Errorf("%s: a stop without a credential answered %d", place, status)
		}
		// The stream is still the caller's to read and to stop.
		engine.send(t, firstChunk)
		if event := nextEvent(t, stream); !strings.Contains(event, `"content":"one"`) {
			t.Errorf("%s: after the refused stops the stream gave %q", place, event)
		}

		server.stops.mutex.Lock()
		kept := fmt.Sprintf("%+v", *server.stops.inFlight[testRequestID])
		digest := server.stops.inFlight[testRequestID].caller
		server.stops.mutex.Unlock()
		if strings.Contains(kept, strings.TrimPrefix(vectorCredential, "Bearer ")) || !saltShape.MatchString(digest) {
			t.Errorf("%s: the registry keeps %s", place, kept)
		}

		if status := stopAs(t, front.URL, testRequestID, vectorCredential); status != http.StatusNoContent {
			t.Fatalf("%s: the caller's own stop answered %d", place, status)
		}
		if rest, err := io.ReadAll(stream); err != nil || len(rest) != 0 {
			t.Errorf("%s: after the stop the stream gave %q and ended with %v", place, rest, err)
		}
		if got, want := response.Trailer.Get(usageResponseHeader), "prompt=11,completion=1,total=12,cached_prompt_tokens=5,uncached_prompt_tokens=6,model=lab"; got != want {
			t.Errorf("%s: trailer = %q, want %q", place, got, want)
		}
		engine.left(t)
	}
	// A digest is of no use outside the registry that made it.
	if one, other := newStopRegistry(), newStopRegistry(); one.callerOf(http.Header{authorizationHeader: {vectorCredential}}) == other.callerOf(http.Header{authorizationHeader: {vectorCredential}}) {
		t.Error("two registries digest a credential to the same value")
	}
}

func TestTheIDOfARequestStaysInTheSidecar(t *testing.T) {
	var mutex sync.Mutex
	var seen []string
	engine := http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		mutex.Lock()
		seen = append(seen, fmt.Sprintf("%s %s id %q metered %q", request.Method, request.URL.Path,
			request.Header.Values(requestIDHeader), request.Header.Get(usageRequestHeader)))
		mutex.Unlock()
		streamOf(deltaEvent, countsEvent, doneEvent).ServeHTTP(writer, request)
	})
	send := func(address, method, path, body string, headers http.Header) {
		request, err := http.NewRequest(method, address+path, strings.NewReader(body))
		if err != nil {
			t.Fatal(err)
		}
		for name, values := range headers {
			request.Header[name] = values
		}
		response, err := http.DefaultClient.Do(request)
		if err != nil {
			t.Fatal(err)
		}
		_, _ = io.Copy(io.Discard, response.Body)
		response.Body.Close()
	}
	counting := modelServer{countsEveryChunk: true, stops: newStopRegistry()}
	held, _ := startHeldFrontEnd(t, engine, requestPolicy{}, counting)
	for place, address := range map[string]string{
		"read as it comes":                startFrontEndOf(t, engine, requestPolicy{}, counting).URL,
		"held for a worker":               held.URL,
		"in a sidecar without a registry": startFrontEndOf(t, engine, requestPolicy{}, modelServer{}).URL,
	} {
		mutex.Lock()
		seen = nil
		mutex.Unlock()
		named := gatewayHeaders(testRequestID)
		send(address, http.MethodPost, chatCompletionsPath, streamBody, named)
		send(address, http.MethodPost, chatCompletionsPath, streamBody, gatewayHeaders(strings.ToUpper(testRequestID)))
		send(address, http.MethodPost, chatCompletionsPath, streamBody, http.Header{requestIDHeader: {testRequestID, otherRequestID}})
		send(address, http.MethodPost, responsesPath, `{"model":"lab","input":"Hi","stream":true}`, named)
		send(address, http.MethodGet, modelsPath, "", named)
		mutex.Lock()
		if len(seen) != 5 {
			t.Errorf("%s: the engine received %q", place, seen)
		}
		for index, request := range seen {
			if !strings.Contains(request, "id []") || index == 0 && !strings.Contains(request, `metered "true"`) {
				t.Errorf("%s: the engine received %s", place, request)
			}
		}
		mutex.Unlock()
	}
}

func TestAStopBeforeAnyChunkEndsTheStreamWithoutCounts(t *testing.T) {
	engine := newPacedEngine()
	front, registry := startFrontEnd(t, engine, requestPolicy{})
	response, _ := openStream(t, front.URL, chatCompletionsPath, streamBody, gatewayHeaders(testRequestID))
	if response.Header.Get(stoppableHeader) != stoppableValue {
		t.Fatalf("a stream that has sent no chunk does not say it can be stopped: %v", response.Header)
	}
	if status := stop(t, front.URL, testRequestID); status != http.StatusNoContent {
		t.Fatalf("the stop answered %d", status)
	}
	payload, err := io.ReadAll(response.Body)
	if err != nil || len(payload) != 0 {
		t.Errorf("the stream gave %q and ended with %v", payload, err)
	}
	if values, announced := response.Trailer[usageResponseHeader]; !announced || len(values) != 0 {
		t.Errorf("trailer = %q (announced: %t) for a stream without counts", values, announced)
	}
	engine.left(t)
	awaitHeld(t, registry, 0)
}

func TestAStopLeavesOutWhatTheEngineHadNotFinished(t *testing.T) {
	engine := newPacedEngine()
	front, _ := startFrontEnd(t, engine, requestPolicy{})
	response, _ := openStream(t, front.URL, chatCompletionsPath, streamBody, gatewayHeaders(testRequestID))
	stream := bufio.NewReader(response.Body)
	engine.send(t, firstChunk)
	nextEvent(t, stream)
	// The start of an event, which the stop cuts off.
	engine.send(t, strings.TrimSuffix(nextChunk, "}}\n\n"))
	if status := stop(t, front.URL, testRequestID); status != http.StatusNoContent {
		t.Fatalf("the stop answered %d", status)
	}
	rest, err := io.ReadAll(stream)
	if err != nil || len(rest) != 0 {
		t.Errorf("after the stop the stream gave %q and ended with %v", rest, err)
	}
	if got, want := response.Trailer.Get(usageResponseHeader), "prompt=11,completion=1,total=12,model=lab"; got != want {
		t.Errorf("trailer = %q, want %q", got, want)
	}
}

func TestAStreamThatFailsWithoutAStopStillEndsInAnError(t *testing.T) {
	front, registry := startFrontEnd(t, http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		writer.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(writer, firstChunk)
		writer.(http.Flusher).Flush()
		panic(http.ErrAbortHandler)
	}), requestPolicy{})
	response, _ := openStream(t, front.URL, chatCompletionsPath, streamBody, gatewayHeaders(testRequestID))
	if response.Header.Get(stoppableHeader) != stoppableValue {
		t.Fatalf("the stream does not say it can be stopped: %v", response.Header)
	}
	if payload, err := io.ReadAll(response.Body); err == nil {
		t.Errorf("a stream the engine broke off ended as a whole one: %q", payload)
	}
	if got := response.Trailer.Get(usageResponseHeader); got != "" {
		t.Errorf("trailer = %q for a stream the engine broke off", got)
	}
	awaitHeld(t, registry, 0)
}

func TestAStopIsAnsweredByWhatItNames(t *testing.T) {
	engine := newPacedEngine()
	front, registry := startFrontEnd(t, engine, requestPolicy{})

	// A request that has ended, and one in flight that no stop can end.
	ended, _ := openStream(t, front.URL, chatCompletionsPath, streamBody, gatewayHeaders(testRequestID))
	engine.send(t, firstChunk)
	engine.send(t, endOfStream)
	if _, err := io.ReadAll(ended.Body); err != nil {
		t.Fatalf("the stream did not end by itself: %v", err)
	}
	awaitHeld(t, registry, 0)
	unnamed, _ := openStream(t, front.URL, chatCompletionsPath, streamBody, http.Header{usageRequestHeader: {"true"}})

	for name, test := range map[string]struct {
		method string
		ids    []string
		status int
	}{
		"a request that has ended":     {http.MethodPost, []string{testRequestID}, http.StatusNotFound},
		"an id no request had":         {http.MethodPost, []string{otherRequestID}, http.StatusNotFound},
		"no id":                        {http.MethodPost, nil, http.StatusBadRequest},
		"an id of another form":        {http.MethodPost, []string{strings.ToUpper(testRequestID)}, http.StatusBadRequest},
		"an id that is too short":      {http.MethodPost, []string{testRequestID[2:]}, http.StatusBadRequest},
		"two ids":                      {http.MethodPost, []string{testRequestID, otherRequestID}, http.StatusBadRequest},
		"a read":                       {http.MethodGet, []string{testRequestID}, http.StatusMethodNotAllowed},
		"a read without an id":         {http.MethodGet, nil, http.StatusMethodNotAllowed},
		"another method that writes":   {http.MethodPut, []string{testRequestID}, http.StatusMethodNotAllowed},
		"a removal":                    {http.MethodDelete, []string{testRequestID}, http.StatusMethodNotAllowed},
		"a question about the methods": {http.MethodOptions, []string{testRequestID}, http.StatusMethodNotAllowed},
	} {
		response := stopRequest(t, front.URL, test.method, test.ids...)
		if response.StatusCode != test.status {
			t.Errorf("%s: status %d, want %d", name, response.StatusCode, test.status)
		}
		if allowed := response.Header.Get("Allow"); (allowed == http.MethodPost) != (test.status == http.StatusMethodNotAllowed) {
			t.Errorf("%s: Allow = %q", name, allowed)
		}
	}

	engine.send(t, endOfStream)
	if _, err := io.ReadAll(unnamed.Body); err != nil {
		t.Errorf("a stream no stop named was ended: %v", err)
	}
	if requests := engine.received(); len(requests) != 2 {
		t.Errorf("the engine received %q", requests)
	}
}

func TestEveryAnswerToAStopSaysThatTheSidecarGaveIt(t *testing.T) {
	engine := newPacedEngine()
	server := modelServer{countsEveryChunk: true, stops: newStopRegistry()}
	// The request policy answers what is not the stop's path, as anything in
	// front of the sidecar might.
	front := startFrontEndOf(t, engine, strictChat(), server)
	headers := gatewayHeaders(testRequestID)
	headers.Set("Content-Type", "application/json")
	headers.Set(authorizationHeader, vectorCredential)
	stream, _ := openStream(t, front.URL, chatCompletionsPath, chatBody(`,"stream":true`), headers)
	if stream.Header.Get(stopAnswerHeader) != "" {
		t.Errorf("the answer to a chat request says %s: %q", stopAnswerHeader, stream.Header.Get(stopAnswerHeader))
	}
	send := func(method, path, id, credential string) *http.Response {
		request, err := http.NewRequest(method, front.URL+path, nil)
		if err != nil {
			t.Fatal(err)
		}
		if id != "" {
			request.Header.Set(requestIDHeader, id)
		}
		request.Header.Set(authorizationHeader, credential)
		response, err := http.DefaultClient.Do(request)
		if err != nil {
			t.Fatal(err)
		}
		response.Body.Close()
		return response
	}
	// The stop that ends the request comes last.
	for _, test := range []struct {
		name               string
		method, path       string
		id, credential     string
		status             int
		answeredByTheStops bool
	}{
		{"a read", http.MethodGet, stopPath, testRequestID, vectorCredential, http.StatusMethodNotAllowed, true},
		{"a stop without an id", http.MethodPost, stopPath, "", vectorCredential, http.StatusBadRequest, true},
		{"a stop with an id of another form", http.MethodPost, stopPath, testRequestID[1:], vectorCredential, http.StatusBadRequest, true},
		{"a stop for an id no request has", http.MethodPost, stopPath, otherRequestID, vectorCredential, http.StatusNotFound, true},
		{"a stop of another caller", http.MethodPost, stopPath, testRequestID, otherCallerHeader, http.StatusNotFound, true},
		{"a stop sent to another path", http.MethodPost, stopPath + "/", testRequestID, vectorCredential, http.StatusNotFound, false},
		{"the caller's stop", http.MethodPost, stopPath, testRequestID, vectorCredential, http.StatusNoContent, true},
		{"the caller's stop again", http.MethodPost, stopPath, testRequestID, vectorCredential, http.StatusNotFound, true},
	} {
		response := send(test.method, test.path, test.id, test.credential)
		want := ""
		if test.answeredByTheStops {
			want = stopAnswered
		}
		if said := strings.Join(response.Header.Values(stopAnswerHeader), ","); response.StatusCode != test.status || said != want {
			t.Errorf("%s: status %d, %s = %q, want %d and %q", test.name, response.StatusCode, stopAnswerHeader, said, test.status, want)
		}
	}

	// A sidecar that can stop nothing answers a stop itself as well.
	without := startFrontEndOf(t, engine, requestPolicy{}, modelServer{})
	request, err := http.NewRequest(http.MethodPost, without.URL+stopPath, nil)
	if err != nil {
		t.Fatal(err)
	}
	request.Header.Set(requestIDHeader, testRequestID)
	response, err := http.DefaultClient.Do(request)
	if err != nil {
		t.Fatal(err)
	}
	response.Body.Close()
	if response.StatusCode != http.StatusNotFound || response.Header.Get(stopAnswerHeader) != stopAnswered {
		t.Errorf("without a registry: status %d, %s = %q", response.StatusCode, stopAnswerHeader, response.Header.Get(stopAnswerHeader))
	}
}

func TestAStopNeverReachesTheModelServer(t *testing.T) {
	for name, admitted := range map[string]requestPolicy{"no request policy": {}, "a strict request policy": strictChat()} {
		var received []string
		front, _ := startFrontEnd(t, http.HandlerFunc(func(_ http.ResponseWriter, request *http.Request) {
			received = append(received, request.Method+" "+request.URL.Path)
		}), admitted)
		for _, test := range []struct {
			method string
			ids    []string
			status int
		}{
			{http.MethodPost, []string{testRequestID}, http.StatusNotFound},
			{http.MethodPost, nil, http.StatusBadRequest},
			{http.MethodGet, nil, http.StatusMethodNotAllowed},
			{http.MethodHead, []string{testRequestID}, http.StatusMethodNotAllowed},
		} {
			if response := stopRequest(t, front.URL, test.method, test.ids...); response.StatusCode != test.status {
				t.Errorf("%s: %s with ids %q answered %d, want %d", name, test.method, test.ids, response.StatusCode, test.status)
			}
		}
		// A stop with a body, which the sidecar does not read.
		request, err := http.NewRequest(http.MethodPost, front.URL+stopPath, strings.NewReader(streamBody))
		if err != nil {
			t.Fatal(err)
		}
		request.Header.Set(requestIDHeader, testRequestID)
		response, err := http.DefaultClient.Do(request)
		if err != nil {
			t.Fatal(err)
		}
		response.Body.Close()
		if response.StatusCode != http.StatusNotFound {
			t.Errorf("%s: a stop with a body answered %d", name, response.StatusCode)
		}
		if len(received) != 0 {
			t.Errorf("%s: the model server received %q", name, received)
		}
	}
}

func TestTheLaunchCommandDecidesWhetherAStreamCanBeStopped(t *testing.T) {
	command := []string{"vllm", "serve", "/tinfoil/mpk/mpk-0", "--served-model-name", "lab", "--port", "8001"}
	for name, test := range map[string]struct {
		command []string
		counts  bool
	}{
		"a command that forces usage":              {append(slices.Clone(command), "--enable-force-include-usage"), true},
		"a command that leaves usage to a request": {command, false},
	} {
		server := newModelServer(test.command, defaultUpstreamPort)
		if server.upstream.Port() != defaultUpstreamPort || server.model != "lab" || server.countsEveryChunk != test.counts {
			t.Errorf("%s: the server is at %s, named %q, counting every chunk: %t", name, server.upstream, server.model, server.countsEveryChunk)
		}
		if server.stops == nil || server.stops.limit != maxStoppableRequests || server.stops == newModelServer(test.command, defaultUpstreamPort).stops {
			t.Fatalf("%s: the server has no registry of its own for %d requests", name, maxStoppableRequests)
		}

		engine := newPacedEngine()
		front := startFrontEndOf(t, engine, requestPolicy{}, server)
		response, _ := openStream(t, front.URL, chatCompletionsPath, streamBody, gatewayHeaders(testRequestID))
		says, want := unstoppableValue, http.StatusNotFound
		if test.counts {
			says, want = stoppableValue, http.StatusNoContent
		}
		if said := response.Header.Get(stoppableHeader); said != says {
			t.Errorf("%s: %s = %q, want %q", name, stoppableHeader, said, says)
		}
		if status := stop(t, front.URL, testRequestID); status != want {
			t.Errorf("%s: a stop answered %d, want %d", name, status, want)
		}
		close(engine.pieces)
		if _, err := io.ReadAll(response.Body); err != nil {
			t.Errorf("%s: the stream ended with %v", name, err)
		}
	}
}

func TestASidecarWithoutARegistryStopsNothingAndServesOn(t *testing.T) {
	engine := &countingEngine{forced: true, texts: []string{"one"}}
	front := startFrontEndOf(t, engine, requestPolicy{}, modelServer{countsEveryChunk: true})
	if status := stop(t, front.URL, testRequestID); status != http.StatusNotFound {
		t.Errorf("a stop answered %d", status)
	}
	response, payload := postTo(t, front.URL, chatCompletionsPath, streamBody, gatewayHeaders(testRequestID))
	if response.StatusCode != http.StatusOK || !strings.Contains(payload, `"content":"one"`) || response.Header.Get(stoppableHeader) != unstoppableValue {
		t.Errorf("status %d, %s: %q, payload %q", response.StatusCode, stoppableHeader, response.Header.Get(stoppableHeader), payload)
	}
	if received := engine.received(); len(received) != 1 {
		t.Errorf("the engine received %d requests", len(received))
	}
}

func TestTheAnswerToANamedRequestSaysWhetherAStopCanEndIt(t *testing.T) {
	const (
		chat      = `{"model":"lab","messages":[{"role":"user","content":"Hi"}],"stream":true}`
		responses = `{"model":"lab","input":"Hi","stream":true}`
		// What the answer says: that a stop can end the request, that none
		// can, or nothing.
		yes, no, nothing = stoppableValue, unstoppableValue, ""
	)
	choices := func(count string) string { return strings.Replace(chat, `"stream"`, `"n":`+count+`,"stream"`, 1) }
	stream := streamOf(deltaEvent, countsEvent, doneEvent)
	document := http.HandlerFunc(func(writer http.ResponseWriter, _ *http.Request) {
		writer.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(writer, `{"id":"answer","usage":{"prompt_tokens":11,"completion_tokens":3,"total_tokens":14}}`)
	})
	failing := func(status int) http.Handler {
		return http.HandlerFunc(func(writer http.ResponseWriter, _ *http.Request) {
			writer.Header().Set("Content-Type", "application/json")
			writer.WriteHeader(status)
			_, _ = io.WriteString(writer, `{"error":{"message":"no","type":"BadRequestError","param":null,"code":400}}`)
		})
	}
	// An engine that says of its own that a stop can end its stream.
	claiming := http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		writer.Header().Set(stoppableHeader, stoppableValue)
		document.ServeHTTP(writer, request)
	})
	named := gatewayHeaders(testRequestID)
	for name, test := range map[string]struct {
		method  string
		path    string
		headers http.Header
		body    string
		engine  http.Handler
		// uncounted is set for an engine that does not count on every chunk by itself.
		uncounted bool
		says      string
	}{
		"a chat stream":                         {http.MethodPost, chatCompletionsPath, named, chat, stream, false, yes},
		"one choice asked for by number":        {http.MethodPost, chatCompletionsPath, named, choices("1"), stream, false, yes},
		"a choice count of null":                {http.MethodPost, chatCompletionsPath, named, choices("null"), stream, false, yes},
		"a stream the body did not name":        {http.MethodPost, chatCompletionsPath, named, `{"model":"lab","messages":[]}`, stream, false, yes},
		"a stream of two choices":               {http.MethodPost, chatCompletionsPath, named, choices("2"), stream, false, no},
		"a choice count that is no number":      {http.MethodPost, chatCompletionsPath, named, choices(`"1"`), stream, false, no},
		"two choices in too long a number":      {http.MethodPost, chatCompletionsPath, named, choices("2." + strings.Repeat("0", maxMemberBytes)), stream, false, no},
		"a choice count that is no value":       {http.MethodPost, chatCompletionsPath, named, choices("one"), stream, false, no},
		"a body that is no object":              {http.MethodPost, chatCompletionsPath, named, `[` + chat + `]`, stream, false, no},
		"a body that is not JSON":               {http.MethodPost, chatCompletionsPath, named, `stream, please`, stream, false, no},
		"an engine that counts only when asked": {http.MethodPost, chatCompletionsPath, named, chat, stream, true, no},
		"a completion stream":                   {http.MethodPost, completionsPath, named, `{"model":"lab","prompt":"Hi","stream":true}`, stream, false, no},
		"a responses stream":                    {http.MethodPost, responsesPath, named, responses, stream, false, no},
		"a stream that is read and not posted":  {http.MethodGet, chatCompletionsPath, named, "", stream, false, no},
		"a stream asked for and not given":      {http.MethodPost, chatCompletionsPath, named, chat, document, false, no},
		"an answer that is no stream":           {http.MethodPost, chatCompletionsPath, named, `{"model":"lab","messages":[]}`, document, false, no},
		"a request the engine refuses":          {http.MethodPost, chatCompletionsPath, named, chat, failing(http.StatusBadRequest), false, no},
		"a request the engine fails":            {http.MethodPost, chatCompletionsPath, named, chat, failing(http.StatusInternalServerError), false, no},
		"an engine that says yes of its own":    {http.MethodPost, chatCompletionsPath, named, chat, claiming, false, no},
		"a read of the engine's models":         {http.MethodGet, modelsPath, named, "", document, false, no},
		"a request without an id":               {http.MethodPost, chatCompletionsPath, http.Header{usageRequestHeader: {"true"}}, chat, stream, false, nothing},
		"a request that is not metered":         {http.MethodPost, chatCompletionsPath, http.Header{requestIDHeader: {testRequestID}}, chat, stream, false, nothing},
		"a request with an id of another form":  {http.MethodPost, chatCompletionsPath, gatewayHeaders(testRequestID + "00"), chat, stream, false, nothing},
		"a request with two ids":                {http.MethodPost, chatCompletionsPath, http.Header{usageRequestHeader: {"true"}, requestIDHeader: {testRequestID, otherRequestID}}, chat, stream, false, nothing},
		"a request with nothing of a gateway's": {http.MethodPost, chatCompletionsPath, nil, chat, stream, false, nothing},
		"an answer that is no stream, no id":    {http.MethodPost, chatCompletionsPath, http.Header{usageRequestHeader: {"true"}}, chat, document, false, nothing},
		"a refused request without an id":       {http.MethodPost, chatCompletionsPath, http.Header{usageRequestHeader: {"true"}}, chat, failing(http.StatusBadRequest), false, nothing},
	} {
		// A body is read as it comes, or whole where it is held for a worker.
		for _, held := range []bool{false, true} {
			server := modelServer{countsEveryChunk: !test.uncounted, stops: newStopRegistry()}
			var front *httptest.Server
			if held {
				front, _ = startHeldFrontEnd(t, test.engine, requestPolicy{}, server)
			} else {
				front = startFrontEndOf(t, test.engine, requestPolicy{}, server)
			}
			request, err := http.NewRequest(test.method, front.URL+test.path, strings.NewReader(test.body))
			if err != nil {
				t.Fatal(err)
			}
			for header, values := range test.headers {
				request.Header[header] = values
			}
			response, err := http.DefaultClient.Do(request)
			if err != nil {
				t.Fatalf("%s: %v", name, err)
			}
			_, _ = io.Copy(io.Discard, response.Body)
			response.Body.Close()
			if said := strings.Join(response.Header.Values(stoppableHeader), ","); said != test.says {
				t.Errorf("%s, body held for a worker: %t: %s = %q, want %q", name, held, stoppableHeader, said, test.says)
			}
			awaitHeld(t, server.stops, 0)
		}
	}
}

func TestAnInterimResponseLeavesTheFinalAnswerItsWordOnAStop(t *testing.T) {
	const (
		chat      = `{"model":"lab","messages":[{"role":"user","content":"Hi"}],"stream":true}`
		responses = `{"model":"lab","input":"Hi","stream":true}`
		hints     = "Link"
	)
	stream := streamOf(deltaEvent, countsEvent, doneEvent)
	engines := map[string]http.Handler{
		// The engine's server answers "100 Continue" when the body is read
		// of a request that waits for that.
		"an engine that tells its caller to go on": http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
			_, _ = io.Copy(io.Discard, request.Body)
			stream.ServeHTTP(writer, request)
		}),
		"an engine that sends hints first": http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
			_, _ = io.Copy(io.Discard, request.Body)
			writer.Header().Set(hints, "</style.css>; rel=preload")
			writer.WriteHeader(http.StatusEarlyHints)
			writer.Header().Del(hints)
			stream.ServeHTTP(writer, request)
		}),
		// Hints that say of their own that a stop can end the request.
		"an engine that sends hints twice, with a word on a stop": http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
			_, _ = io.Copy(io.Discard, request.Body)
			for range 2 {
				writer.Header().Set(hints, "</style.css>; rel=preload")
				writer.Header().Set(stoppableHeader, stoppableValue)
				writer.WriteHeader(http.StatusEarlyHints)
			}
			writer.Header().Del(hints)
			writer.Header().Del(stoppableHeader)
			stream.ServeHTTP(writer, request)
		}),
		"an engine that sends hints and then refuses": http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
			_, _ = io.Copy(io.Discard, request.Body)
			writer.Header().Set(hints, "</style.css>; rel=preload")
			writer.WriteHeader(http.StatusEarlyHints)
			writer.Header().Del(hints)
			writer.Header().Set("Content-Type", "application/json")
			writer.WriteHeader(http.StatusBadRequest)
			_, _ = io.WriteString(writer, `{"error":{"message":"no","type":"BadRequestError","param":null,"code":400}}`)
		}),
	}
	requests := map[string]struct {
		path, body string
		headers    http.Header
		// says is what the final answer of an engine that streams says.
		says string
	}{
		"a chat stream of one choice":  {chatCompletionsPath, chat, gatewayHeaders(testRequestID), stoppableValue},
		"a chat stream of two choices": {chatCompletionsPath, strings.Replace(chat, `"stream"`, `"n":2,"stream"`, 1), gatewayHeaders(testRequestID), unstoppableValue},
		"a responses stream":           {responsesPath, responses, gatewayHeaders(testRequestID), unstoppableValue},
		"a chat stream without an id":  {chatCompletionsPath, chat, http.Header{usageRequestHeader: {"true"}}, ""},
	}
	for engineName, engine := range engines {
		for requestName, test := range requests {
			// A body is read as it comes, or whole where it is held for a worker.
			for _, held := range []bool{false, true} {
				name := fmt.Sprintf("%s, %s, body held for a worker: %t", engineName, requestName, held)
				server := modelServer{countsEveryChunk: true, stops: newStopRegistry()}
				var front *httptest.Server
				if held {
					front, _ = startHeldFrontEnd(t, engine, requestPolicy{}, server)
				} else {
					front = startFrontEndOf(t, engine, requestPolicy{}, server)
				}
				var interim []string
				trace := &httptrace.ClientTrace{Got1xxResponse: func(status int, header textproto.MIMEHeader) error {
					interim = append(interim, fmt.Sprintf("%d %q", status, header[stoppableHeader]))
					return nil
				}}
				request, err := http.NewRequestWithContext(httptrace.WithClientTrace(t.Context(), trace), http.MethodPost, front.URL+test.path, strings.NewReader(test.body))
				if err != nil {
					t.Fatal(err)
				}
				for header, values := range test.headers {
					request.Header[header] = values
				}
				request.Header.Set("Expect", "100-continue")
				// A transport of the test's own, so that the request waits for the word to go on.
				client := &http.Client{Transport: &http.Transport{ExpectContinueTimeout: streamWait}}
				response, err := client.Do(request)
				if err != nil {
					t.Fatalf("%s: %v", name, err)
				}
				_, _ = io.Copy(io.Discard, response.Body)
				response.Body.Close()
				client.CloseIdleConnections()

				says := test.says
				if response.StatusCode != http.StatusOK && says != "" {
					says = unstoppableValue
				}
				if said := strings.Join(response.Header.Values(stoppableHeader), ","); said != says {
					t.Errorf("%s: status %d, %s = %q, want %q", name, response.StatusCode, stoppableHeader, said, says)
				}
				if len(interim) == 0 {
					t.Errorf("%s: no interim response reached the caller", name)
				}
				for _, got := range interim {
					// Without an id an interim response is passed on as the engine sent it.
					if test.says != "" && !strings.HasSuffix(got, " []") {
						t.Errorf("%s: an interim response says %s", name, got)
					}
				}
				awaitHeld(t, server.stops, 0)
			}
		}
	}
}

func TestAnAnswerWrittenWithoutAStatusSaysItsWordOnAStopToo(t *testing.T) {
	registry := newStopRegistry()
	for name, answer := range map[string]http.HandlerFunc{
		"an answer that is written at once": func(writer http.ResponseWriter, _ *http.Request) {
			_, _ = io.WriteString(writer, "ok")
		},
		"an answer that is flushed first": func(writer http.ResponseWriter, _ *http.Request) {
			_ = http.NewResponseController(writer).Flush()
			_, _ = io.WriteString(writer, "ok")
		},
		"an answer with a status": func(writer http.ResponseWriter, _ *http.Request) {
			writer.WriteHeader(http.StatusAccepted)
			_, _ = io.WriteString(writer, "ok")
		},
	} {
		front := httptest.NewServer(registry.watch(answer))
		response, payload := postTo(t, front.URL, chatCompletionsPath, streamBody, gatewayHeaders(testRequestID))
		if said := strings.Join(response.Header.Values(stoppableHeader), ","); said != unstoppableValue || payload != "ok" {
			t.Errorf("%s: %s = %q, payload %q", name, stoppableHeader, said, payload)
		}
		unnamed, _ := postTo(t, front.URL, chatCompletionsPath, streamBody, nil)
		if said := unnamed.Header.Values(stoppableHeader); len(said) != 0 {
			t.Errorf("%s: without an id %s = %q", name, stoppableHeader, said)
		}
		front.Close()
	}

	// A change of protocol is a final answer too, read here off the connection.
	front := httptest.NewServer(registry.watch(http.HandlerFunc(func(writer http.ResponseWriter, _ *http.Request) {
		writer.WriteHeader(http.StatusSwitchingProtocols)
	})))
	defer front.Close()
	connection, err := net.Dial("tcp", front.Listener.Addr().String())
	if err != nil {
		t.Fatal(err)
	}
	defer connection.Close()
	request, err := http.NewRequest(http.MethodGet, front.URL+chatCompletionsPath, nil)
	if err != nil {
		t.Fatal(err)
	}
	request.Header = gatewayHeaders(testRequestID)
	if err := request.Write(connection); err != nil {
		t.Fatal(err)
	}
	response, err := http.ReadResponse(bufio.NewReader(connection), request)
	if err != nil {
		t.Fatal(err)
	}
	if said := strings.Join(response.Header.Values(stoppableHeader), ","); response.StatusCode != http.StatusSwitchingProtocols || said != unstoppableValue {
		t.Errorf("a change of protocol: status %d, %s = %q", response.StatusCode, stoppableHeader, said)
	}
}

func TestTheSidecarsOwnAnswerToANamedRequestSaysThatNoStopCanEndIt(t *testing.T) {
	var forwarded int
	engine := http.HandlerFunc(func(http.ResponseWriter, *http.Request) { forwarded++ })
	front := startFrontEndOf(t, engine, strictChat(), modelServer{countsEveryChunk: true, stops: newStopRegistry()})
	for name, test := range map[string]struct {
		headers http.Header
		says    string
	}{
		"a named request":         {gatewayHeaders(testRequestID), unstoppableValue},
		"a request without an id": {http.Header{usageRequestHeader: {"true"}}, ""},
	} {
		// The request policy refuses a path it has no route for.
		response, _ := postTo(t, front.URL, completionsPath, `{"model":"lab","prompt":"Hi","stream":true}`, test.headers)
		if said := strings.Join(response.Header.Values(stoppableHeader), ","); response.StatusCode != http.StatusNotFound || said != test.says {
			t.Errorf("%s: status %d, %s = %q, want %q", name, response.StatusCode, stoppableHeader, said, test.says)
		}
	}
	if forwarded != 0 {
		t.Errorf("the engine received %d requests", forwarded)
	}
}

func TestAChoiceCountThatWasNotReadIsNotTakenForOne(t *testing.T) {
	// The request policy admits the number, which the engine reads as two.
	body := chatBody(`,"stream":true,"n":2.` + strings.Repeat("0", maxMemberBytes))
	headers := gatewayHeaders(testRequestID)
	headers.Set("Content-Type", "application/json")
	headers.Set(authorizationHeader, vectorCredential)
	var received string
	engine := http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		forwarded, _ := io.ReadAll(request.Body)
		received = string(forwarded)
		streamOf(deltaEvent, countsEvent, doneEvent).ServeHTTP(writer, request)
	})
	server := modelServer{countsEveryChunk: true, stops: newStopRegistry()}
	front, _ := startHeldFrontEnd(t, engine, strictChat(), server)
	response, _ := postTo(t, front.URL, chatCompletionsPath, body, headers)
	if response.StatusCode != http.StatusOK || !strings.Contains(received, `"n":2.0000`) {
		t.Fatalf("status %d, the engine got a body of %d bytes", response.StatusCode, len(received))
	}
	if said := response.Header.Get(stoppableHeader); said != unstoppableValue {
		t.Errorf("a stream of two choices says %s: %q", stoppableHeader, said)
	}
}

func TestARequestWithAnIDReachesTheEngineAndItsCallerAsOneWithout(t *testing.T) {
	credentials := func(headers http.Header) http.Header {
		headers.Set("Content-Type", "application/json")
		headers.Set(authorizationHeader, vectorCredential)
		return headers
	}
	fronts := map[string]func(engine http.Handler, server modelServer) *httptest.Server{
		"no request policy": func(engine http.Handler, server modelServer) *httptest.Server {
			return startFrontEndOf(t, engine, requestPolicy{}, server)
		},
		"a strict request policy": func(engine http.Handler, server modelServer) *httptest.Server {
			return startFrontEndOf(t, engine, strictChat(), server)
		},
		"a body held for a worker": func(engine http.Handler, server modelServer) *httptest.Server {
			front, _ := startHeldFrontEnd(t, engine, requestPolicy{}, server)
			return front
		},
	}
	for place, start := range fronts {
		for _, forced := range []bool{false, true} {
			for _, options := range []string{
				``,
				`,"stream_options":{"include_usage":true}`,
				`,"stream_options":{"include_usage":true,"continuous_usage_stats":true}`,
			} {
				name := fmt.Sprintf("%s, usage forced: %t, options %q", place, forced, options)
				engine := &countingEngine{forced: forced, texts: []string{"one", " two", " three"}}
				front := start(engine, modelServer{countsEveryChunk: forced, stops: newStopRegistry()})
				sent := chatBody(`,"stream":true` + options)
				plain, plainPayload := postTo(t, front.URL, chatCompletionsPath, sent, credentials(http.Header{usageRequestHeader: {"true"}}))
				named, namedPayload := postTo(t, front.URL, chatCompletionsPath, sent, credentials(gatewayHeaders(testRequestID)))

				if received := engine.received(); len(received) != 2 || received[0] != received[1] || !strings.Contains(received[1], `"stream":true`+options) {
					t.Fatalf("%s: the engine got %q", name, received)
				}
				// The sidecar draws the length of a chunk's padding.
				if unpadded(namedPayload) != unpadded(plainPayload) {
					t.Errorf("%s: with an id the caller was sent\n%s\nand without one\n%s", name, namedPayload, plainPayload)
				}
				if got, want := named.Trailer.Get(usageResponseHeader), plain.Trailer.Get(usageResponseHeader); got != want {
					t.Errorf("%s: trailer %q with an id and %q without", name, got, want)
				}
				says := unstoppableValue
				if forced {
					says = stoppableValue
				}
				if named.Header.Get(stoppableHeader) != says || plain.Header.Get(stoppableHeader) != "" {
					t.Errorf("%s: %s is %q with an id and %q without", name, stoppableHeader, named.Header.Get(stoppableHeader), plain.Header.Get(stoppableHeader))
				}
			}
		}
	}
}

func TestTheRequestsAStopCanEndAreBounded(t *testing.T) {
	engine := newPacedEngine()
	front, registry := startFrontEnd(t, engine, requestPolicy{})
	registry.limit = 1

	first, _ := openStream(t, front.URL, chatCompletionsPath, streamBody, gatewayHeaders(testRequestID))
	second, _ := openStream(t, front.URL, chatCompletionsPath, streamBody, gatewayHeaders(otherRequestID))
	if first.Header.Get(stoppableHeader) != stoppableValue || second.Header.Get(stoppableHeader) != unstoppableValue {
		t.Fatalf("%s is %q on the first stream and %q on the one over the bound",
			stoppableHeader, first.Header.Get(stoppableHeader), second.Header.Get(stoppableHeader))
	}
	awaitHeld(t, registry, 1)
	if status := stop(t, front.URL, otherRequestID); status != http.StatusNotFound {
		t.Errorf("a stop for the stream over the bound answered %d", status)
	}

	// The stream over the bound runs on.
	if status := stop(t, front.URL, testRequestID); status != http.StatusNoContent {
		t.Fatalf("the stop answered %d", status)
	}
	engine.left(t)
	engine.send(t, firstChunk)
	if event := nextEvent(t, bufio.NewReader(second.Body)); !strings.Contains(event, `"content":"one"`) {
		t.Errorf("the stream over the bound gave %q", event)
	}

	// The place of the stopped request is free for the next one.
	third, _ := openStream(t, front.URL, chatCompletionsPath, streamBody, gatewayHeaders(testRequestID))
	if third.Header.Get(stoppableHeader) != stoppableValue {
		t.Errorf("a stream that found a free place does not say it can be stopped: %v", third.Header)
	}
	close(engine.pieces)
}

func TestARequestThatEndsCanNoLongerBeStopped(t *testing.T) {
	t.Run("by itself", func(t *testing.T) {
		engine := newPacedEngine()
		front, registry := startFrontEnd(t, engine, requestPolicy{})
		response, _ := openStream(t, front.URL, chatCompletionsPath, streamBody, gatewayHeaders(testRequestID))
		awaitHeld(t, registry, 1)
		engine.send(t, firstChunk)
		engine.send(t, lastChunk)
		close(engine.pieces)
		if _, err := io.ReadAll(response.Body); err != nil {
			t.Fatalf("the stream did not end by itself: %v", err)
		}
		if got, want := response.Trailer.Get(usageResponseHeader), "prompt=11,completion=3,total=14,cached_prompt_tokens=5,uncached_prompt_tokens=6,model=lab"; got != want {
			t.Errorf("trailer = %q, want %q", got, want)
		}
		awaitHeld(t, registry, 0)
		if status := stop(t, front.URL, testRequestID); status != http.StatusNotFound {
			t.Errorf("a stop after the end answered %d", status)
		}
	})
	t.Run("when its caller goes", func(t *testing.T) {
		engine := newPacedEngine()
		front, registry := startFrontEnd(t, engine, requestPolicy{})
		response, leave := openStream(t, front.URL, chatCompletionsPath, streamBody, gatewayHeaders(testRequestID))
		stream := bufio.NewReader(response.Body)
		engine.send(t, firstChunk)
		nextEvent(t, stream)
		awaitHeld(t, registry, 1)
		leave()
		engine.left(t)
		awaitHeld(t, registry, 0)
		if status := stop(t, front.URL, testRequestID); status != http.StatusNotFound {
			t.Errorf("a stop after the caller went answered %d", status)
		}
	})
}

func TestASecondRequestUnderAnIDLeavesTheFirstToBeStopped(t *testing.T) {
	engine := newPacedEngine()
	front, registry := startFrontEnd(t, engine, requestPolicy{})
	first, _ := openStream(t, front.URL, chatCompletionsPath, streamBody, gatewayHeaders(testRequestID))
	engine.send(t, firstChunk)
	nextEvent(t, bufio.NewReader(first.Body))
	second, _ := openStream(t, front.URL, chatCompletionsPath, streamBody, gatewayHeaders(testRequestID))
	if first.Header.Get(stoppableHeader) != stoppableValue || second.Header.Get(stoppableHeader) != unstoppableValue {
		t.Fatalf("%s is %q on the first stream and %q on the second under its id",
			stoppableHeader, first.Header.Get(stoppableHeader), second.Header.Get(stoppableHeader))
	}
	if status := stop(t, front.URL, testRequestID); status != http.StatusNoContent {
		t.Fatalf("the stop answered %d", status)
	}
	if rest, err := io.ReadAll(first.Body); err != nil || len(rest) != 0 {
		t.Errorf("the first stream gave %q and ended with %v", rest, err)
	}
	engine.left(t)

	// The second stream is the one the engine still writes to, and it ends by itself.
	engine.send(t, nextChunk)
	close(engine.pieces)
	payload, err := io.ReadAll(second.Body)
	if err != nil || !strings.Contains(string(payload), `"content":" two"`) {
		t.Errorf("the second stream gave %q and ended with %v", payload, err)
	}
	awaitHeld(t, registry, 0)
}

func TestAStopGivesBackWhatItsRequestHeld(t *testing.T) {
	engine := newPacedEngine()
	front, workers := startHeldFrontEnd(t, engine, requestPolicy{}, modelServer{countsEveryChunk: true, stops: newStopRegistry()})
	workers.slots = make(chan struct{}, 1)

	response, _ := openStream(t, front.URL, chatCompletionsPath, streamBody, gatewayHeaders(testRequestID))
	if response.Header.Get(stoppableHeader) != stoppableValue || len(workers.slots) != 1 || available(workers.bodies) == waitingBodyBytes {
		t.Fatalf("%s: %q, %d workers taken, %d bytes free for bodies", stoppableHeader, response.Header.Get(stoppableHeader), len(workers.slots), available(workers.bodies))
	}
	stream := bufio.NewReader(response.Body)
	engine.send(t, roleChunk)
	nextEvent(t, stream)
	if status := stop(t, front.URL, testRequestID); status != http.StatusNoContent {
		t.Fatalf("the stop answered %d", status)
	}
	if rest, err := io.ReadAll(stream); err != nil || len(rest) != 0 {
		t.Errorf("after the stop the stream gave %q and ended with %v", rest, err)
	}
	if got, want := response.Trailer.Get(usageResponseHeader), "prompt=11,completion=0,total=11,cached_prompt_tokens=5,uncached_prompt_tokens=6,model=lab"; got != want {
		t.Errorf("trailer = %q, want %q", got, want)
	}
	engine.left(t)
	for deadline := time.Now().Add(streamWait); len(workers.slots) != 0 || available(workers.bodies) != waitingBodyBytes; time.Sleep(time.Millisecond) {
		if time.Now().After(deadline) {
			t.Fatalf("after the stop %d workers are taken and %d bytes are free for bodies", len(workers.slots), available(workers.bodies))
		}
	}

	// The one worker serves the next request.
	next, _ := openStream(t, front.URL, chatCompletionsPath, streamBody, gatewayHeaders(otherRequestID))
	engine.send(t, endOfStream)
	if _, err := io.ReadAll(next.Body); err != nil || next.StatusCode != http.StatusOK {
		t.Errorf("the next request answered %d and ended with %v", next.StatusCode, err)
	}
}

func TestAnEndedRequestLeavesItsIDToTheRequestThatTookIt(t *testing.T) {
	registry := newStopRegistry()
	named := func() (*namedRequest, context.Context) {
		request, end := context.WithCancelCause(t.Context())
		return &namedRequest{id: testRequestID, caller: registry.callerOf(nil), request: request, end: end}, request
	}
	first, firstRequest := named()
	second, secondRequest := named()
	if !registry.add(first) || registry.add(second) {
		t.Fatal("an id was not held by the first request alone")
	}
	if !registry.stop(testRequestID, nil) || context.Cause(firstRequest) != errStopped {
		t.Fatal("the first request was not stopped")
	}
	if !registry.add(second) {
		t.Fatal("the id of a stopped request could not be taken")
	}
	// The first request ends only here: a request ends some time after its stop.
	registry.remove(first)
	if !registry.stop(testRequestID, nil) || context.Cause(secondRequest) != errStopped {
		t.Error("the end of the first request took the second one's place")
	}
	if registry.stop(testRequestID, nil) {
		t.Error("an id was stopped a third time")
	}
}

func TestAQuirkStillRewritesARequestThatCanBeStopped(t *testing.T) {
	var mutex sync.Mutex
	var received string
	engine := http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		body, _ := io.ReadAll(request.Body)
		mutex.Lock()
		received = string(body)
		mutex.Unlock()
		streamOf(deltaEvent, countsEvent, doneEvent).ServeHTTP(writer, request)
	})
	server := modelServer{countsEveryChunk: true, stops: newStopRegistry()}
	front := startFrontEndOf(t, engine, requestPolicy{}, server, developerRole)
	body := `{"model":"lab","messages":[{"role":"developer","content":"Be brief."},{"role":"user","content":"Hi"}],"stream":true}`
	response, _ := postTo(t, front.URL, chatCompletionsPath, body, gatewayHeaders(testRequestID))
	mutex.Lock()
	defer mutex.Unlock()
	if want := strings.Replace(body, `"developer"`, `"system"`, 1); received != want {
		t.Errorf("the engine got %q, want %q", received, want)
	}
	if response.Header.Get(stoppableHeader) != stoppableValue {
		t.Errorf("%s = %q", stoppableHeader, response.Header.Get(stoppableHeader))
	}
}

func TestPromptDetailsAreCarriedOnlyWhereAStopCanEndTheStream(t *testing.T) {
	const (
		split   = "prompt=11,completion=1,total=12,cached_prompt_tokens=5,uncached_prompt_tokens=6,model=lab"
		unsplit = "prompt=11,completion=1,total=12,model=lab"
	)
	for name, test := range map[string]struct {
		headers http.Header
		counts  bool
		trailer string
	}{
		"a stream that can be stopped":          {gatewayHeaders(testRequestID), true, split},
		"a request without an id":               {http.Header{usageRequestHeader: {"true"}}, true, unsplit},
		"an engine that counts only when asked": {gatewayHeaders(testRequestID), false, unsplit},
		"a request with an id of another form":  {gatewayHeaders(testRequestID[1:]), true, unsplit},
	} {
		engine := newPacedEngine()
		front := startFrontEndOf(t, engine, requestPolicy{}, modelServer{countsEveryChunk: test.counts, stops: newStopRegistry()})
		response, _ := openStream(t, front.URL, chatCompletionsPath, streamBody, test.headers)
		// A stream that ends by itself with no chunk of counts alone.
		engine.send(t, roleChunk)
		engine.send(t, firstChunk)
		engine.send(t, endOfStream)
		if _, err := io.ReadAll(response.Body); err != nil {
			t.Fatalf("%s: the stream ended with %v", name, err)
		}
		if got := response.Trailer.Get(usageResponseHeader); got != test.trailer {
			t.Errorf("%s: trailer = %q, want %q", name, got, test.trailer)
		}
	}
}

func TestAChunksOwnPromptDetailsAreNotReplacedByEarlierOnes(t *testing.T) {
	const ownDetails = `data: {"id":"chunk","choices":[{"index":0,"delta":{"content":"one"}}],"usage":{"prompt_tokens":11,"completion_tokens":1,"total_tokens":12,"prompt_tokens_details":{"cached_tokens":7}}}` + "\n\n"
	engine := newPacedEngine()
	front, _ := startFrontEnd(t, engine, requestPolicy{})
	response, _ := openStream(t, front.URL, chatCompletionsPath, streamBody, gatewayHeaders(testRequestID))
	stream := bufio.NewReader(response.Body)
	engine.send(t, roleChunk)
	nextEvent(t, stream)
	engine.send(t, ownDetails)
	nextEvent(t, stream)
	if status := stop(t, front.URL, testRequestID); status != http.StatusNoContent {
		t.Fatalf("the stop answered %d", status)
	}
	if _, err := io.ReadAll(stream); err != nil {
		t.Fatalf("the stream ended with %v", err)
	}
	if got, want := response.Trailer.Get(usageResponseHeader), "prompt=11,completion=1,total=12,cached_prompt_tokens=7,uncached_prompt_tokens=4,model=lab"; got != want {
		t.Errorf("trailer = %q, want %q", got, want)
	}
}

// scriptedBody is a model server's answer that a test hands out read by read.
type scriptedBody struct {
	reads []func() (string, error)
}

func (b *scriptedBody) Read(buffer []byte) (int, error) {
	if len(b.reads) == 0 {
		return 0, io.EOF
	}
	piece, err := b.reads[0]()
	b.reads = b.reads[1:]
	return copy(buffer, piece), err
}

func (*scriptedBody) Close() error { return nil }

func TestAChunkReadAfterAStopIsNeitherPassedOnNorCounted(t *testing.T) {
	served, end := context.WithCancelCause(t.Context())
	defer end(nil)
	stoppable := &namedRequest{id: testRequestID, request: served, end: end}
	trailer := http.Header{usageResponseHeader: nil}
	// The second chunk is whole and has counts, and the stop comes before it is read.
	answer := &scriptedBody{reads: []func() (string, error){
		func() (string, error) { return firstChunk, nil },
		func() (string, error) {
			end(errStopped)
			return nextChunk, nil
		},
	}}
	stream := newStreamFilter(answer, trailer, false, "lab", stoppable)
	payload, err := io.ReadAll(stream)
	if err != nil || !strings.Contains(string(payload), `"content":"one"`) || strings.Contains(string(payload), `"content":" two"`) {
		t.Errorf("the stream gave %q and ended with %v", payload, err)
	}
	if got, want := trailer.Get(usageResponseHeader), "prompt=11,completion=1,total=12,model=lab"; got != want {
		t.Errorf("trailer = %q, want the counts of the last chunk passed on, %q", got, want)
	}
}

func TestOnlyAStopEndsABrokenStreamAsAWholeOne(t *testing.T) {
	broken := errors.New("the connection to the model server broke")
	for name, test := range map[string]struct {
		// reason is why the request ended before its stream broke: nil for a
		// request that had not ended.
		ended   bool
		reason  error
		stopped bool
	}{
		"a request that goes on":             {false, nil, false},
		"a request whose caller went":        {true, context.Canceled, false},
		"a request that ended for no reason": {true, nil, false},
		"a request that ended for its own":   {true, broken, false},
		"a request that a stop ended":        {true, errStopped, true},
	} {
		served, end := context.WithCancelCause(t.Context())
		stoppable := &namedRequest{id: testRequestID, request: served, end: end}
		trailer := http.Header{usageResponseHeader: nil}
		answer := &scriptedBody{reads: []func() (string, error){
			func() (string, error) { return firstChunk, nil },
			func() (string, error) {
				if test.ended {
					end(test.reason)
				}
				return "", broken
			},
		}}
		payload, err := io.ReadAll(newStreamFilter(answer, trailer, false, "lab", stoppable))
		end(nil)
		if whole := err == nil; whole != test.stopped || !strings.Contains(string(payload), `"content":"one"`) {
			t.Errorf("%s: the stream gave %q and ended with %v", name, payload, err)
		}
		if counted := trailer.Get(usageResponseHeader) != ""; counted != test.stopped {
			t.Errorf("%s: trailer = %q", name, trailer.Get(usageResponseHeader))
		}
	}
}

func TestOnlyTheStopPathItselfStopsARequest(t *testing.T) {
	engine := newPacedEngine()
	server := modelServer{countsEveryChunk: true, stops: newStopRegistry()}
	// The request policy answers the paths that are not the stop's.
	front := startFrontEndOf(t, engine, strictChat(), server)
	headers := gatewayHeaders(testRequestID)
	headers.Set("Content-Type", "application/json")
	headers.Set(authorizationHeader, vectorCredential)
	response, _ := openStream(t, front.URL, chatCompletionsPath, chatBody(`,"stream":true`), headers)
	stream := bufio.NewReader(response.Body)
	for _, path := range []string{stopPath + "/", stopPath + "/" + testRequestID, stopPath + "s", "/" + stopPath, strings.ToUpper(stopPath), "/v1" + stopPath} {
		request, err := http.NewRequest(http.MethodPost, front.URL+path, nil)
		if err != nil {
			t.Fatal(err)
		}
		request.Header.Set(requestIDHeader, testRequestID)
		request.Header.Set(authorizationHeader, vectorCredential)
		answer, err := http.DefaultClient.Do(request)
		if err != nil {
			t.Fatal(err)
		}
		answer.Body.Close()
		if answer.StatusCode != http.StatusNotFound {
			t.Errorf("a stop sent to %s answered %d", path, answer.StatusCode)
		}
	}
	// The stream goes on until a stop comes on the stop's path.
	awaitHeld(t, server.stops, 1)
	engine.send(t, firstChunk)
	if event := nextEvent(t, stream); !strings.Contains(event, `"content":"one"`) {
		t.Errorf("the stream gave %q", event)
	}
	if status := stopAs(t, front.URL, testRequestID, vectorCredential); status != http.StatusNoContent {
		t.Errorf("the stop answered %d", status)
	}
	if requests := engine.received(); len(requests) != 1 {
		t.Errorf("the engine received %q", requests)
	}
}

func TestARegistryHoldsAsManyRequestsAsItsBound(t *testing.T) {
	registry := newStopRegistry()
	name := func(number int) *namedRequest {
		_, end := context.WithCancelCause(t.Context())
		t.Cleanup(func() { end(nil) })
		return &namedRequest{id: fmt.Sprintf("%032x", number), caller: registry.callerOf(nil), end: end}
	}
	for number := range maxStoppableRequests {
		if !registry.add(name(number)) {
			t.Fatalf("request %d of %d found no place", number+1, maxStoppableRequests)
		}
	}
	if registry.add(name(maxStoppableRequests)) {
		t.Fatalf("a request found a place beyond the bound of %d", maxStoppableRequests)
	}
	if !registry.stop(fmt.Sprintf("%032x", 0), nil) || !registry.add(name(maxStoppableRequests)) {
		t.Error("the place of a stopped request was not free for the next one")
	}
}
