package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"log"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/tinfoilsh/inference/sidecar/policy"
)

func TestRequestWorkersDefaultToSingleUse(t *testing.T) {
	for spec, want := range map[string]bool{"": true, "single-use": true, " shared ": false} {
		got, err := selectRequestWorkers(spec)
		if err != nil || got != want {
			t.Errorf("%q selected %v (%v)", spec, got, err)
		}
	}
	if _, err := selectRequestWorkers("off"); err == nil {
		t.Error("an unknown value was accepted")
	}
}

func TestCommandsKeepTheServeArguments(t *testing.T) {
	serve := []string{"/tinfoil/model", "--served-model-name", "lab"}
	engine := engineCommand(serve, "18001")
	want := []string{"python3", "-I", engineProgram, "/tinfoil/model", "--served-model-name", "lab", "--host", "127.0.0.1", "--port", "18001"}
	if !slices.Equal(engine, want) {
		t.Errorf("engine command %q", engine)
	}
	environment := map[string]string{idleWorkersVariable: "4", forkersVariable: "8", workersMemoryVariable: "2048"}
	supervisor, err := supervisorCommand(serve, func(name string) string { return environment[name] })
	if err != nil {
		t.Fatal(err)
	}
	want = []string{
		"python3", "-I", supervisorProgram, "--ready-fd", "3", "--idle-workers", "4", "--forkers", "8", "--workers-memory-mb", "2048",
		"--", "/tinfoil/model", "--served-model-name", "lab",
	}
	if !slices.Equal(supervisor, want) {
		t.Errorf("supervisor command %q", supervisor)
	}
	environment[maxWorkersVariable] = "many"
	if _, err := supervisorCommand(serve, func(name string) string { return environment[name] }); err == nil {
		t.Error("a worker count that is not a number was accepted")
	}
}

func TestTheSupervisorAsksForHugePagesUnlessAConfigTurnsThemOff(t *testing.T) {
	inherited := []string{"HOME=/home/model"}
	want := []string{
		"HOME=/home/model",
		"GLIBC_TUNABLES=glibc.malloc.hugetlb=1:glibc.malloc.top_pad=67108864:glibc.malloc.mmap_threshold=33554432",
	}
	for _, on := range []string{"", "1"} {
		if got, err := supervisorEnvironment(inherited, on); err != nil || !slices.Equal(got, want) {
			t.Errorf("huge pages %q: environment %q, error %v", on, got, err)
		}
	}
	if len(inherited) != 1 {
		t.Error("the sidecar's own environment was changed")
	}
	if got, err := supervisorEnvironment(inherited, "0"); err != nil || !slices.Equal(got, inherited) {
		t.Errorf("huge pages off: environment %q, error %v", got, err)
	}
	chosen := []string{"GLIBC_TUNABLES=glibc.malloc.arena_max=2"}
	if got, err := supervisorEnvironment(chosen, ""); err != nil || !slices.Equal(got, chosen) {
		t.Errorf("a config's own tunables were replaced: %q, error %v", got, err)
	}
	if _, err := supervisorEnvironment(inherited, "yes"); err == nil {
		t.Error("a value that is neither 0 nor 1 was accepted")
	}
}

func TestOnlyUncontrolledRoutesReachTheLongLivedServer(t *testing.T) {
	answer := func(name string) http.Handler {
		return http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
			writer.Header().Set("X-Served-By", name)
			for _, header := range credentialHeaders {
				writer.Header().Add("X-Saw-Credentials", request.Header.Get(header))
			}
		})
	}
	workers := newRequestWorkers(nil)
	handler := workers.route(answer("engine"), answer("worker"))
	servedBy := func(method, path string) (int, string) {
		recorder := httptest.NewRecorder()
		request := httptest.NewRequest(method, path, nil)
		for _, header := range credentialHeaders {
			request.Header.Set(header, "secret")
		}
		handler.ServeHTTP(recorder, request)
		saw := strings.Join(recorder.Header().Values("X-Saw-Credentials"), "")
		if recorder.Header().Get("X-Served-By") == "engine" && saw != "" {
			t.Errorf("%s %s reached the long-lived server with the caller's credentials", method, path)
		}
		if recorder.Header().Get("X-Served-By") == "worker" && saw != strings.Repeat("secret", len(credentialHeaders)) {
			t.Errorf("%s %s reached a worker with credentials %q", method, path, saw)
		}
		return recorder.Code, recorder.Header().Get("X-Served-By")
	}
	if code, _ := servedBy(http.MethodGet, "/health"); code != http.StatusServiceUnavailable {
		t.Errorf("health answered %d before the workers were ready", code)
	}
	workers.ready.Store(true)
	for _, test := range []struct{ method, path, want string }{
		{http.MethodGet, "/health", "engine"},
		{http.MethodGet, "/metrics", "engine"},
		{http.MethodGet, "/v1/models", "engine"},
		{http.MethodPost, "/v1/models", "worker"},
		{http.MethodPost, "/v1/chat/completions", "worker"},
		{http.MethodPost, "/tokenize", "worker"},
		{http.MethodGet, "/v1/realtime", "worker"},
		{http.MethodPost, "/health", "worker"},
		{http.MethodGet, "/health/", "worker"},
	} {
		if _, got := servedBy(test.method, test.path); got != test.want {
			t.Errorf("%s %s was served by the %s", test.method, test.path, got)
		}
	}
}

func TestTheRealtimeGatewayReachesTheServerThroughAWorker(t *testing.T) {
	upstream, _ := url.Parse("http://127.0.0.1:1")
	issued := newAdmissions()
	server := modelServer{upstream: upstream, model: "lab", issue: issued.issue}
	connected := 0
	server.connect = func(context.Context) (net.Conn, error) {
		connected++
		return nil, errors.New("no worker in this test")
	}
	guarded := newRequestPolicy([]string{policy.RouteRealtime}, server, policy.Options{})
	gateway, ok := guarded.realtime.(*realtimeGateway)
	if !ok {
		t.Fatal("the policy has no realtime gateway")
	}
	if _, err := gateway.dial(); err == nil || connected != 1 {
		t.Errorf("the gateway dialed the server itself (connect calls: %d, error: %v)", connected, err)
	}
	if len(issued.pending) != 0 {
		t.Error("the token of a session that found no worker was kept")
	}
}

func TestARealtimeSessionShowsTheGateItsToken(t *testing.T) {
	worker := newFakeModelServer(t)
	upstream, _ := url.Parse(worker.URL)
	issued := newAdmissions()
	gateway := newRealtimeGateway(upstream, realtimeTestModel, testRealtimeLimits())
	gateway.issue = issued.issue
	gateway.connect = func(ctx context.Context) (net.Conn, error) {
		var dialer net.Dialer
		return dialer.DialContext(ctx, "tcp", worker.Listener.Addr().String())
	}
	// open starts a session and returns the token its worker was sent, and what ends it.
	open := func() (string, func() error) {
		backend, err := gateway.dial()
		if err != nil {
			t.Fatal(err)
		}
		worker.mu.Lock()
		defer worker.mu.Unlock()
		return worker.headers[len(worker.headers)-1].Get(handoffTokenHeader), backend.Close
	}

	// The worker's gate connection shows the token once the session is open.
	token, end := open()
	defer end()
	session := newWorkerRequests()
	if err := newGate("", issued).bind(wholeParts([]byte(token)), session); err != nil || session.asked != (admission{}) {
		t.Fatalf("the gate did not bind the session to token %q: %v, %+v", token, err, session.asked)
	}
	if _, err := testLimits.admitRequest(fixture(t, "text"), testArrival, session); err != nil {
		t.Errorf("a request of the session was refused: %v", err)
	}

	// A token that no worker showed is forgotten when its connection closes.
	token, end = open()
	_ = end()
	if _, known := issued.claim(token); known || token == "" {
		t.Errorf("token %q outlived its session", token)
	}
}

func TestEveryForwardedRequestGetsItsOwnToken(t *testing.T) {
	issued := newAdmissions()
	first, forget := issued.issue(admission{priority: 2})
	second, _ := issued.issue(admission{})
	if first == second || len(first) != 2*handoffTokenBytes {
		t.Fatalf("tokens %q and %q", first, second)
	}
	forget()
	if _, known := issued.claim(first); known {
		t.Error("a forgotten token could still be shown")
	}
	if _, known := issued.claim(second); !known {
		t.Error("an issued token could not be shown")
	}
}

func TestAWorkerIsTakenOnlyByAWholeRequest(t *testing.T) {
	var forwarded int64
	workers := newRequestWorkers(nil)
	workers.ready.Store(true)
	handler := workers.route(http.NotFoundHandler(), http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		forwarded = request.ContentLength
		body, _ := io.ReadAll(request.Body)
		if int64(len(body)) != forwarded {
			t.Errorf("a body of %d bytes was announced as %d", len(body), forwarded)
		}
	}))
	// A body of unknown length, as a caller that streams it would send.
	request := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", io.NopCloser(strings.NewReader(`{"a":1}`)))
	request.ContentLength = -1
	handler.ServeHTTP(httptest.NewRecorder(), request)
	if forwarded != 7 {
		t.Errorf("the worker was handed a request of length %d", forwarded)
	}

	forwarded = 0
	oversized := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", io.LimitReader(zeroes{}, maxRequestBytes+1))
	recorder := httptest.NewRecorder()
	handler.ServeHTTP(recorder, oversized)
	if recorder.Code != http.StatusRequestEntityTooLarge || forwarded != 0 {
		t.Errorf("an oversized request answered %d and reached a worker with %d bytes", recorder.Code, forwarded)
	}
}

// asked returns the admission and the body the workers handler passes on.
func asked(t *testing.T, wrap func(http.Handler) http.Handler, request *http.Request) (admission, string) {
	t.Helper()
	var recorded admission
	var forwarded []byte
	workers := newRequestWorkers(nil)
	workers.ready.Store(true)
	forward := withRequestBody(http.HandlerFunc(func(_ http.ResponseWriter, request *http.Request) {
		recorded, _ = request.Context().Value(admissionKey{}).(admission)
		forwarded, _ = io.ReadAll(request.Body)
	}), nil)
	recorder := httptest.NewRecorder()
	wrap(workers.route(http.NotFoundHandler(), forward)).ServeHTTP(recorder, request)
	if recorder.Code != http.StatusOK {
		t.Fatalf("status %d: %s", recorder.Code, recorder.Body)
	}
	return recorded, string(forwarded)
}

func TestMembersAreReadAsTheWholeDocumentWouldBe(t *testing.T) {
	names := []string{streamOptionsField, priorityField, cacheSaltField}
	for _, body := range []string{
		`{}`,
		` { } `,
		`{"priority":3,"cache_salt":"s","stream_options":{"include_usage":true}}`,
		`{"messages":[{"role":"user","content":"a \"quoted\" } ] word \\"}],"priority":-2}`,
		`{"a":{"priority":9,"b":[1,{"cache_salt":"inner"}]},"cache_salt":"outer"}`,
		`{"priority":1,"priority":2}`,
		`{"cache_salt":"first","cache_salt":7}`,
		"{\"cache\\u005fsalt\":\"escaped name\"}",
		`{"priority" : 4 , "n":1e3,"t":true,"z":null , "cache_salt" : "s" }`,
		`{"stream_options":null,"priority":1.5}`,
		`[{"priority":3}]`,
		`"priority"`,
		`{"priority":3} trailing`,
		`{"priority":3`,
		`{"priority":}`,
		`{"cache_salt":"unterminated}`,
		`{priority:3}`,
		``,
	} {
		whole := decode([]byte(body))
		var want map[string]any
		if whole != nil {
			want = map[string]any{}
			for _, name := range names {
				if value, present := whole[name]; present {
					want[name] = value
				}
			}
		}
		if got := decodeMembers([]byte(body), names...); !reflect.DeepEqual(got, want) {
			t.Errorf("%s: members %v, the whole document has %v", body, got, want)
		}
	}
	// What is not asked for is not decoded, whatever its size.
	large := `{"messages":[` + strings.Repeat("0,", 1<<20) + `0],"priority":5}`
	allocated := testing.AllocsPerRun(10, func() { decodeMembers([]byte(large), names...) })
	if allocated > 16 {
		t.Errorf("reading three members of a large body made %.0f allocations", allocated)
	}
	oversized := `{"cache_salt":"` + strings.Repeat("s", maxMemberBytes) + `","priority":5}`
	if got := decodeMembers([]byte(oversized), names...); len(got) != 2 || got[priorityField] != 5.0 || got[cacheSaltField] != (unread{}) {
		t.Errorf("an oversized member was read or left out: %d members, the oversized one a %T", len(got), got[cacheSaltField])
	}
}

func TestAMemberThatWasNotReadIsNotTakenForAbsent(t *testing.T) {
	long := strings.Repeat("0", maxMemberBytes)
	names := []string{choicesField, streamOptionsField, cacheSaltField}
	for name, body := range map[string]string{
		"members too long to read":       `{"n":2.` + long + `,"stream_options":{"include_usage":true,"pad":"` + long + `"},"cache_salt":"` + long + `"}`,
		"members that are no values":     `{"n":one,"stream_options":yes,"cache_salt":salt}`,
		"members given again, too long":  `{"n":1,"stream_options":{"include_usage":true},"cache_salt":"s","n":1.` + long + `,"stream_options":[` + long + `],"cache_salt":"` + long + `"}`,
		"members named in another way":   `{"\u006e":2.` + long + `,"stream\u005foptions":{"include_usage":true,"pad":"` + long + `"},"cache\u005fsalt":"` + long + `"}`,
		"members with space around them": "{ \"n\" :\n2." + long + " , \"stream_options\" : [" + long + "] , \"cache_salt\"\t:\"" + long + "\" }",
	} {
		document := decodeMembers([]byte(body), names...)
		for _, member := range names {
			if document[member] != (unread{}) {
				t.Errorf("%s: %s was read as a %T", name, member, document[member])
			}
		}
		if asksForOneChoice(document) {
			t.Errorf("%s: a choice count that was not read counts as one choice", name)
		}
		if askedForUsageChunk(document) {
			t.Errorf("%s: stream options that were not read ask for the last chunk", name)
		}
		if asked := admissionOf(http.Header{}, document); asked.cacheSalt != "" {
			t.Errorf("%s: a salt that was not read is %q", name, asked.cacheSalt)
		}
	}
	// A member given again counts as the engine reads it: by its last value.
	last := decodeMembers([]byte(`{"n":2.`+long+`,"n":1}`), names...)
	if last[choicesField] != 1.0 || !asksForOneChoice(last) {
		t.Errorf("a choice count given again was read as %v", last[choicesField])
	}
}

func TestWhatARequestAsksForIsReadFromTheWholeBody(t *testing.T) {
	body := `{"padding":"` + strings.Repeat("a", maxBufferBytes) + `","priority":9,"cache_salt":"s"}`
	request := httptest.NewRequest(http.MethodPost, chatPath, strings.NewReader(body))
	request.Header.Set(priorityHeader, "4")
	got, forwarded := asked(t, func(next http.Handler) http.Handler { return next }, request)
	if want := (admission{priority: 4, cacheSalt: "s"}); got != want {
		t.Errorf("a body of %d bytes asks for %+v", len(body), got)
	}
	if forwarded != body {
		t.Errorf("the body was forwarded as %d bytes, not its %d", len(forwarded), len(body))
	}
}

func TestWhatARequestAsksForIsWhatThePolicyForwarded(t *testing.T) {
	const callerSalt = "project-a"
	options := policy.Options{Media: policy.DefaultMedia}
	enforce := func(next http.Handler) http.Handler {
		return withRequestPolicy(next, newRequestPolicy(policy.DefaultRoutes, modelServer{}, options))
	}
	salts := map[string]string{}
	for _, credential := range []string{vectorCredential, otherCallerHeader} {
		request := httptest.NewRequest(http.MethodPost, chatPath, strings.NewReader(chatBody(`,"cache_salt":"`+callerSalt+`","priority":2`)))
		request.Header.Set("Content-Type", "application/json")
		request.Header.Set(authorizationHeader, credential)
		request.Header.Set(priorityHeader, "-1")
		got, forwarded := asked(t, enforce, request)
		inBody, _ := decode([]byte(forwarded))[cacheSaltField].(string)
		if got.cacheSalt != inBody || !saltShape.MatchString(got.cacheSalt) || got.priority != -1 {
			t.Errorf("the request asks for %+v and its forwarded body carries salt %q", got, inBody)
		}
		if strings.Contains(forwarded, priorityField) {
			t.Errorf("the body's own priority was forwarded: %q", forwarded)
		}
		if strings.Contains(forwarded, callerSalt) {
			t.Errorf("the caller's own salt was forwarded: %q", forwarded)
		}
		salts[credential] = got.cacheSalt
	}
	if salts[vectorCredential] == salts[otherCallerHeader] {
		t.Error("two callers that chose one salt were given one cache space")
	}
}

func TestARequestWaitsForAWorkerOnlySoLong(t *testing.T) {
	workers := newRequestWorkers(nil)
	workers.slots = make(chan struct{}, 1)
	workers.wait = 50 * time.Millisecond
	release, err := workers.take(context.Background())
	if err != nil {
		t.Fatalf("the first request got no worker: %v", err)
	}
	if _, err := workers.take(context.Background()); !errors.Is(err, errAllTaken) {
		t.Errorf("a request that waited out its time: %v", err)
	}
	gone, leave := context.WithCancel(context.Background())
	leave()
	if _, err := workers.take(gone); !errors.Is(err, context.Canceled) {
		t.Errorf("a request whose caller has gone: %v", err)
	}
	workers.wait = 5 * time.Second
	got := make(chan error)
	go func() {
		_, err := workers.take(context.Background())
		got <- err
	}()
	for workers.waiting.Load() == 0 {
		time.Sleep(time.Millisecond)
	}
	release()
	if err := <-got; err != nil || len(workers.slots) != 1 || workers.waiting.Load() != 0 {
		t.Errorf("a waiting request after a worker was given back: %v, %d taken, %d waiting", err, len(workers.slots), workers.waiting.Load())
	}
	workers.waiting.Store(workerLine)
	if _, err := workers.take(context.Background()); !errors.Is(err, errAllTaken) || workers.waiting.Load() != workerLine {
		t.Errorf("a request beyond the line: %v", err)
	}
}

func TestAConnectionOfTheSidecarsOwnTakesAWorkerToo(t *testing.T) {
	workers := newRequestWorkers(nil)
	workers.slots = make(chan struct{}, 1)
	workers.wait = 20 * time.Millisecond
	// No worker listens in this test: the place is given back at once.
	if _, err := workers.connect(context.Background()); err == nil || len(workers.slots) != 0 {
		t.Errorf("a connection that found no worker: %v, %d places taken", err, len(workers.slots))
	}
	workers.slots <- struct{}{}
	if _, err := workers.connect(context.Background()); !errors.Is(err, errAllTaken) {
		t.Errorf("a connection with every worker taken: %v", err)
	}
	ours, theirs := net.Pipe()
	defer theirs.Close()
	held := &heldConnection{Conn: ours, release: func() { <-workers.slots }}
	_ = held.Close()
	_ = held.Close()
	if len(workers.slots) != 0 {
		t.Errorf("%d places are taken after the connection was closed", len(workers.slots))
	}
}

func TestSaturationAndLossAnswerInTheServersShape(t *testing.T) {
	decoded := func(recorder *httptest.ResponseRecorder) (string, float64) {
		var answer struct {
			Error struct {
				Type string
				Code float64
			}
		}
		if err := json.Unmarshal(recorder.Body.Bytes(), &answer); err != nil {
			t.Errorf("an answer that is not JSON: %q", recorder.Body.String())
		}
		return answer.Error.Type, answer.Error.Code
	}
	served := 0
	workers := newRequestWorkers(nil)
	handler := workers.route(http.NotFoundHandler(), http.HandlerFunc(func(http.ResponseWriter, *http.Request) { served++ }))
	post := func(handler http.Handler) *httptest.ResponseRecorder {
		recorder := httptest.NewRecorder()
		handler.ServeHTTP(recorder, httptest.NewRequest(http.MethodPost, chatPath, strings.NewReader(chatBody(""))))
		return recorder
	}

	starting := post(handler)
	if kind, code := decoded(starting); starting.Code != http.StatusServiceUnavailable || kind != errorUnavailable || code != http.StatusServiceUnavailable {
		t.Errorf("while workers start: %d %s", starting.Code, starting.Body)
	}

	workers.ready.Store(true)
	workers.slots = make(chan struct{}, 1)
	workers.slots <- struct{}{}
	workers.wait = 20 * time.Millisecond
	full := post(handler)
	if kind, _ := decoded(full); full.Code != http.StatusServiceUnavailable || kind != errorUnavailable || full.Header().Get("Retry-After") != retryAfter || served != 0 {
		t.Errorf("with every worker taken: %d %s, served %d", full.Code, full.Body, served)
	}
	<-workers.slots
	if answered := post(handler); answered.Code != http.StatusOK || served != 1 || len(workers.slots) != 0 {
		t.Errorf("with a worker free: %d, served %d, %d still taken", answered.Code, served, len(workers.slots))
	}

	// No worker listens in this test, which is what a lost one looks like.
	lost := post(newWorkersHandler(modelServer{}, nil, newAdmissions()))
	if kind, code := decoded(lost); lost.Code != http.StatusBadGateway || kind != errorBadGateway || code != http.StatusBadGateway {
		t.Errorf("with the worker lost: %d %s", lost.Code, lost.Body)
	}
}

func TestTheSupervisorSaysHowManyWorkersThereMayBe(t *testing.T) {
	for message, want := range map[string][2]int{"ready 80\n": {80, 1}, "ready\n": {0, 1}, "": {0, 0}} {
		alive, ready := readyWorkers(message)
		if alive != want[0] || ready != (want[1] == 1) {
			t.Errorf("%q was read as %d, %v", message, alive, ready)
		}
	}
	workers := newRequestWorkers(nil)
	workers.slots = make(chan struct{}, 4)
	workers.slots <- struct{}{}
	workers.waiting.Store(2)
	request := httptest.NewRequest(http.MethodGet, metricsPath, nil)
	response := &http.Response{StatusCode: http.StatusOK, Header: http.Header{}, Body: io.NopCloser(strings.NewReader("vllm 1\n")), Request: request}
	workers.appendTo(response)
	page, _ := io.ReadAll(response.Body)
	for _, line := range []string{"vllm 1\n", workersBusyMetric + " 1\n", workersMaxMetric + " 4\n", workersWaitingMetric + " 2\n"} {
		if !strings.Contains(string(page), line) {
			t.Errorf("the metrics page lacks %q:\n%s", line, page)
		}
	}
}

func TestTheSidecarEndsWithAFailureWhenAProcessEndsUnasked(t *testing.T) {
	for _, test := range []struct {
		status   int
		stopping bool
		want     int
	}{{0, false, 1}, {0, true, 0}, {3, false, 3}, {137, true, 137}} {
		if got := endStatus(test.status, test.stopping); got != test.want {
			t.Errorf("a process that ended with %d, told to stop %v: the sidecar ends with %d", test.status, test.stopping, got)
		}
	}
	server := newServer("127.0.0.1:0", http.NotFoundHandler())
	if server.ReadHeaderTimeout != headerReadTimeout || server.IdleTimeout != idleConnectionTimeout {
		t.Errorf("the server waits %v for a request's head and keeps an idle connection %v", server.ReadHeaderTimeout, server.IdleTimeout)
	}
}

func TestAnAnnouncedBodyGetsItsMemoryOnlyIfThereIsRoom(t *testing.T) {
	const budget = 1 << 10
	workers := newRequestWorkers(nil)
	workers.ready.Store(true)
	workers.bodies = newMemoryBudget(budget)
	handler := workers.arriving(workers.route(http.NotFoundHandler(), http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		_, _ = io.Copy(writer, request.Body)
	})))
	announced := func(length int64, body io.Reader) *httptest.ResponseRecorder {
		request := httptest.NewRequest(http.MethodPost, chatPath, body)
		request.ContentLength = length
		recorder := httptest.NewRecorder()
		handler.ServeHTTP(recorder, request)
		return recorder
	}
	// A body that announces more than there is room for is not waited for.
	never, _ := io.Pipe()
	if answer := announced(budget+1, never); answer.Code != http.StatusServiceUnavailable {
		t.Errorf("a body that announced more than may wait answered %d", answer.Code)
	}
	whole := strings.Repeat("a", budget)
	if answer := announced(budget, strings.NewReader(whole)); answer.Code != http.StatusOK || answer.Body.String() != whole {
		t.Errorf("a body that fits answered %d with %d bytes", answer.Code, answer.Body.Len())
	}
	if held := budget - available(workers.bodies); held != 0 {
		t.Errorf("%d bytes are still held with no request left", held)
	}
}

func TestAnAnnouncedBodyHoldsWhatHasArrivedOfIt(t *testing.T) {
	// Many callers each announce a quarter of the budget, send a byte and stop.
	const (
		budget    = 64 * bodyFirstBytes
		announced = budget / 4
		callers   = 16
	)
	workers := newRequestWorkers(nil)
	workers.ready.Store(true)
	workers.bodies = newMemoryBudget(budget)
	handler := workers.arriving(workers.route(http.NotFoundHandler(), http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		_, _ = io.Copy(writer, request.Body)
	})))
	var stalled []*io.PipeWriter
	answers := make(chan int, callers)
	for range callers {
		body, caller := io.Pipe()
		stalled = append(stalled, caller)
		request := httptest.NewRequest(http.MethodPost, chatPath, body)
		request.ContentLength = announced
		go func() {
			recorder := httptest.NewRecorder()
			handler.ServeHTTP(recorder, request)
			answers <- recorder.Code
		}()
		go func() { _, _ = caller.Write([]byte{'a'}) }()
	}
	for deadline := time.Now().Add(5 * time.Second); budget-available(workers.bodies) != callers*bodyFirstBytes; {
		if time.Now().After(deadline) {
			t.Fatalf("%d callers that sent a byte each hold %d bytes", callers, budget-available(workers.bodies))
		}
		time.Sleep(time.Millisecond)
	}
	whole := chatBody("")
	recorder := httptest.NewRecorder()
	handler.ServeHTTP(recorder, httptest.NewRequest(http.MethodPost, chatPath, strings.NewReader(whole)))
	if recorder.Code != http.StatusOK || recorder.Body.String() != whole {
		t.Errorf("a request beside callers that announce and do not send answered %d", recorder.Code)
	}
	// A body that does arrive is given its memory in steps, all of it.
	arriving := bytes.Repeat([]byte{'b'}, announced)
	request := httptest.NewRequest(http.MethodPost, chatPath, bytes.NewReader(arriving))
	recorder = httptest.NewRecorder()
	handler.ServeHTTP(recorder, request)
	if recorder.Code != http.StatusOK || !bytes.Equal(recorder.Body.Bytes(), arriving) {
		t.Errorf("a body of %d bytes that arrived answered %d with %d bytes", announced, recorder.Code, recorder.Body.Len())
	}
	for _, caller := range stalled {
		caller.Close()
	}
	for range callers {
		<-answers
	}
	if held := budget - available(workers.bodies); held != 0 {
		t.Errorf("%d bytes are still held with no request left", held)
	}
}

func TestBodiesWaitingForWorkersAreBounded(t *testing.T) {
	const budget = 1 << 10
	workers := newRequestWorkers(nil)
	workers.ready.Store(true)
	workers.bodies = newMemoryBudget(budget)
	held := make(chan struct{})
	release := make(chan struct{})
	handler := workers.arriving(workers.route(http.NotFoundHandler(), http.HandlerFunc(func(http.ResponseWriter, *http.Request) {
		held <- struct{}{}
		<-release
	})))
	post := func(size int) int {
		recorder := httptest.NewRecorder()
		handler.ServeHTTP(recorder, httptest.NewRequest(http.MethodPost, chatPath, io.LimitReader(zeroes{}, int64(size))))
		return recorder.Code
	}
	first := make(chan int)
	go func() { first <- post(budget) }()
	<-held
	if status := post(1); status != http.StatusServiceUnavailable {
		t.Errorf("a body beyond what may wait answered %d", status)
	}
	close(release)
	if status := <-first; status != http.StatusOK {
		t.Errorf("the body that fit answered %d", status)
	}
	go func() { <-held }()
	if status := post(budget); status != http.StatusOK {
		t.Errorf("a body answered %d after the ones before it were over", status)
	}
	if held := budget - available(workers.bodies); held != 0 {
		t.Errorf("%d bytes are still held with no request left", held)
	}
}

func TestABodyThatStopsArrivingGivesUpItsPlace(t *testing.T) {
	const idle = 50 * time.Millisecond
	// The request policy, where there is one, is the first to read a body.
	guarded := func(next http.Handler) http.Handler {
		return withRequestPolicy(next, newRequestPolicy(policy.DefaultRoutes, modelServer{}, defaultTestOptions))
	}
	for name, guard := range map[string]func(http.Handler) http.Handler{
		"with no request policy":   func(next http.Handler) http.Handler { return next },
		"under the request policy": guarded,
	} {
		t.Run(name, func(t *testing.T) {
			workers := newRequestWorkers(nil)
			workers.ready.Store(true)
			workers.bodyIdle = idle
			echo := http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
				// An answer may take longer than a body may stall.
				time.Sleep(3 * idle)
				if err := request.Context().Err(); err != nil {
					t.Errorf("the request ended while it was being answered: %v", err)
				}
				_, _ = io.Copy(writer, request.Body)
			})
			server := httptest.NewServer(workers.arriving(guard(workers.route(http.NotFoundHandler(), echo))))
			defer server.Close()

			whole := chatBody("")
			request, err := http.NewRequest(http.MethodPost, server.URL+chatPath, strings.NewReader(whole))
			if err != nil {
				t.Fatal(err)
			}
			request.Header.Set("Content-Type", "application/json")
			request.Header.Set(authorizationHeader, testCredential)
			response, err := http.DefaultClient.Do(request)
			if err != nil {
				t.Fatal(err)
			}
			answer, _ := io.ReadAll(response.Body)
			response.Body.Close()
			if response.StatusCode != http.StatusOK || unsalted(t, answer) != whole {
				t.Errorf("a whole body answered %d %q", response.StatusCode, answer)
			}

			connection, err := net.Dial("tcp", server.Listener.Addr().String())
			if err != nil {
				t.Fatal(err)
			}
			defer connection.Close()
			_, _ = io.WriteString(connection, "POST "+chatPath+" HTTP/1.1\r\nHost: sidecar\r\n"+
				"Content-Type: application/json\r\nContent-Length: 10\r\n\r\n{\"")
			_ = connection.SetReadDeadline(time.Now().Add(100 * idle))
			stalled, err := http.ReadResponse(bufio.NewReader(connection), nil)
			if err != nil {
				t.Fatal(err)
			}
			stalled.Body.Close()
			if stalled.StatusCode != http.StatusRequestTimeout {
				t.Errorf("a body that stopped arriving answered %d", stalled.StatusCode)
			}
			if held := waitingBodyBytes - available(workers.bodies); held != 0 {
				t.Errorf("%d bytes are still held with no request left", held)
			}
		})
	}
}

func TestABodyThatStopsArrivingIsBoundedWithoutWorkersToo(t *testing.T) {
	const idle = 50 * time.Millisecond
	guarded := func(routes ...string) http.Handler {
		return withRequestPolicy(http.NotFoundHandler(), newRequestPolicy(routes, modelServer{}, defaultTestOptions))
	}
	chat := "POST " + chatPath + " HTTP/1.1\r\nHost: sidecar\r\nContent-Type: application/json\r\nContent-Length: 10\r\n\r\n{\""
	upload := "POST " + policy.TranscriptionsPath + " HTTP/1.1\r\nHost: sidecar\r\n" +
		"Content-Type: multipart/form-data; boundary=part\r\nContent-Length: 1000\r\n\r\n--part\r\n"
	// Whoever reads the body first tells the caller the same.
	for name, test := range map[string]struct {
		reader  http.Handler
		request string
	}{
		"under the request policy":               {guarded(policy.DefaultRoutes...), chat},
		"with no request policy":                 {withRequestBody(http.NotFoundHandler(), nil), chat},
		"for an upload under the request policy": {guarded(policy.RouteTranscription), upload},
	} {
		t.Run(name, func(t *testing.T) {
			server := httptest.NewServer(withArrivingBodies(test.reader, nil, idle))
			defer server.Close()
			connection, err := net.Dial("tcp", server.Listener.Addr().String())
			if err != nil {
				t.Fatal(err)
			}
			defer connection.Close()
			_, _ = io.WriteString(connection, test.request)
			_ = connection.SetReadDeadline(time.Now().Add(100 * idle))
			stalled, err := http.ReadResponse(bufio.NewReader(connection), nil)
			if err != nil {
				t.Fatal(err)
			}
			stalled.Body.Close()
			if stalled.StatusCode != http.StatusRequestTimeout {
				t.Errorf("a body that stopped arriving answered %d", stalled.StatusCode)
			}
		})
	}
}

func TestACallerThatStopsTakingItsAnswerGivesTheWorkerUp(t *testing.T) {
	const idle = 50 * time.Millisecond
	over := make(chan error, 1)
	server := httptest.NewServer(withTakenAnswers(http.HandlerFunc(func(writer http.ResponseWriter, _ *http.Request) {
		piece := make([]byte, 1<<20)
		// Far more than the connection's buffers hold.
		for range 1 << 10 {
			if _, err := writer.Write(piece); err != nil {
				over <- err
				return
			}
			if err := http.NewResponseController(writer).Flush(); err != nil {
				over <- err
				return
			}
		}
		over <- nil
	}), idle))
	defer server.Close()

	connection, err := net.Dial("tcp", server.Listener.Addr().String())
	if err != nil {
		t.Fatal(err)
	}
	defer connection.Close()
	_, _ = io.WriteString(connection, "GET /v1/chat/completions HTTP/1.1\r\nHost: sidecar\r\n\r\n")
	select {
	case err := <-over:
		if err == nil {
			t.Error("the whole answer was written to a caller that read none of it")
		}
	case <-time.After(100 * idle):
		t.Error("the worker was still held by a caller that read nothing")
	}
}

func TestACallerThatReadsGetsAnAnswerHoweverSlowlyItIsMade(t *testing.T) {
	const idle = 50 * time.Millisecond
	server := httptest.NewServer(withTakenAnswers(http.HandlerFunc(func(writer http.ResponseWriter, _ *http.Request) {
		for range 3 {
			_, _ = io.WriteString(writer, "piece ")
			_ = http.NewResponseController(writer).Flush()
			time.Sleep(2 * idle)
		}
	}), idle))
	defer server.Close()
	// The second answer reuses the connection, after longer than a piece may wait.
	for range 2 {
		response, err := server.Client().Get(server.URL + chatPath)
		if err != nil {
			t.Fatal(err)
		}
		answer, err := io.ReadAll(response.Body)
		response.Body.Close()
		if err != nil || string(answer) != "piece piece piece " {
			t.Errorf("a slow answer arrived as %q: %v", answer, err)
		}
		time.Sleep(2 * idle)
	}
}

func available(budget *memoryBudget) int64 {
	budget.mutex.Lock()
	defer budget.mutex.Unlock()
	return budget.available
}

func TestStageTimesAreLoggedForARequestThatReachesAWorker(t *testing.T) {
	var logged bytes.Buffer
	log.SetOutput(&logged)
	defer log.SetOutput(os.Stderr)
	workers := newRequestWorkers(nil)
	workers.ready.Store(true)
	handler := withStageTimes(workers.route(http.NotFoundHandler(), http.HandlerFunc(func(_ http.ResponseWriter, request *http.Request) {
		if stagesOf(request.Context()) == nil {
			t.Error("the worker's handler was not given the request's stage times")
		}
	})))
	handler.ServeHTTP(httptest.NewRecorder(), httptest.NewRequest(http.MethodPost, chatPath, strings.NewReader(`{"a":1}`)))
	if line := logged.String(); strings.Count(line, "stage times: sidecar id= path="+strconv.Quote(chatPath)) != 1 || !strings.Contains(line, "body_bytes=7 ") {
		t.Errorf("logged %q", line)
	}
	// A request the long-lived server answers has no stages of its own.
	logged.Reset()
	handler.ServeHTTP(httptest.NewRecorder(), httptest.NewRequest(http.MethodGet, "/health", nil))
	if logged.Len() != 0 {
		t.Errorf("logged %q for a request that took no worker", logged.String())
	}
}

type zeroes struct{}

func (zeroes) Read(buffer []byte) (int, error) {
	clear(buffer)
	return len(buffer), nil
}
