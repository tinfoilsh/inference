package main

// Single-use request workers: a fresh, confined process serves each connection.

import (
	"bufio"
	"bytes"
	"context"
	"crypto/rand"
	_ "embed"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"math"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"os"
	"os/exec"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

const (
	requestWorkersVariable = "SIDECAR_REQUEST_WORKERS"
	// workersShared is the opt-out: vLLM's own server parses every request.
	workersSingleUse = "single-use"
	workersShared    = "shared"

	// speechServerFlag hands `vllm serve` to the text-to-speech server.
	speechServerFlag = "--omni"

	idleWorkersVariable = "SIDECAR_IDLE_WORKERS"
	maxWorkersVariable  = "SIDECAR_MAX_WORKERS"
	// forkersVariable is how many processes fork workers side by side.
	forkersVariable = "SIDECAR_FORKERS"
	// workersHugePagesVariable set to 0 turns the supervisor's huge pages off.
	workersHugePagesVariable = "SIDECAR_WORKERS_HUGE_PAGES"
	// workersMemoryVariable bounds, in MiB, what all workers hold together.
	workersMemoryVariable = "SIDECAR_WORKERS_MEMORY_MB"

	pythonCommand     = "python3"
	isolatedFlag      = "-I"
	engineProgram     = "/opt/tinfoil/single_use/engine.py"
	supervisorProgram = "/opt/tinfoil/single_use/supervisor.py"
	readyDescriptor   = 3 // the first of exec.Cmd.ExtraFiles
	workersHost       = "workers"

	// handoffTokenHeader carries a request's token from the sidecar to its worker.
	handoffTokenHeader = "X-Tinfoil-Handoff"
	handoffTokenBytes  = 16

	// hugePagesTunables set the supervisor's allocator up for huge pages.
	tunablesVariable  = "GLIBC_TUNABLES"
	hugePagesTunables = "glibc.malloc.hugetlb=1:glibc.malloc.top_pad=67108864:glibc.malloc.mmap_threshold=33554432"

	// readyMessageBytes is more than the supervisor writes when it is ready.
	readyMessageBytes = 64

	// Bounds on the bodies held for workers and on pauses in a body or an answer.
	waitingBodyBytes  = 1 << 30
	bodyIdleTimeout   = 60 * time.Second
	answerIdleTimeout = 60 * time.Second
	// bodyFirstBytes is the memory a body of announced length starts with.
	bodyFirstBytes = 64 << 10

	// How long a request waits for a worker, how many may wait, the retry hint.
	workerWait = 30 * time.Second
	workerLine = 1024
	retryAfter = "1"

	errorUnavailable = "ServiceUnavailableError"
	errorBadGateway  = "BadGatewayError"

	workersBusyMetric    = "tinfoil_request_workers_busy"
	workersMaxMetric     = "tinfoil_request_workers_max"
	workersWaitingMetric = "tinfoil_request_workers_waiting_requests"
)

var errAllTaken = errors.New("every request worker is taken; try again")

// workerStats is appended to the metrics page; nil without request workers.
var workerStats *requestWorkers

// writeAPIError answers in the JSON shape of the model server's own errors.
func writeAPIError(writer http.ResponseWriter, status int, kind, message string) {
	writer.Header().Set("Content-Type", "application/json")
	writer.WriteHeader(status)
	_ = json.NewEncoder(writer).Encode(map[string]any{
		"error": map[string]any{"message": message, "type": kind, "param": nil, "code": status},
	})
}

// singleUseArguments are added to `vllm serve` to switch the media cache off.
//
//go:embed policy/single_use_arguments.txt
var singleUseArgumentList string

var singleUseArguments = strings.Fields(singleUseArgumentList)

// enginePaths are the routes the long-lived server answers itself.
var enginePaths = []string{"/health", "/load", "/metrics", "/ping", "/v1/models", "/version"}

func selectRequestWorkers(spec string) (bool, error) {
	switch strings.TrimSpace(spec) {
	case "", workersSingleUse:
		return true, nil
	case workersShared:
		return false, nil
	default:
		return false, fmt.Errorf("unknown value %q", spec)
	}
}

// engineCommand is the command that serves and lets the gate reach its engine.
func engineCommand(serve []string, upstreamPort string) []string {
	command := []string{pythonCommand, isolatedFlag, engineProgram}
	return upstreamCommand(append(command, serve...), upstreamPort)
}

// supervisorSettings pair each supervisor flag with the variable that sets it.
var supervisorSettings = [][2]string{
	{"--idle-workers", idleWorkersVariable},
	{"--max-workers", maxWorkersVariable},
	{"--forkers", forkersVariable},
	{"--workers-memory-mb", workersMemoryVariable},
}

func supervisorCommand(serve []string, environment func(string) string) ([]string, error) {
	command := []string{pythonCommand, isolatedFlag, supervisorProgram, "--ready-fd", strconv.Itoa(readyDescriptor)}
	for _, setting := range supervisorSettings {
		flag, variable := setting[0], setting[1]
		value := environment(variable)
		if value == "" {
			continue
		}
		if count, err := strconv.Atoi(value); err != nil || count < 1 {
			return nil, fmt.Errorf("%s must be a positive integer", variable)
		}
		command = append(command, flag, value)
	}
	return append(append(command, "--"), serve...), nil
}

// supervisorEnvironment adds hugePagesTunables unless the config sets its own.
func supervisorEnvironment(environment []string, hugePages string) ([]string, error) {
	switch hugePages {
	case "0":
		return environment, nil
	case "", "1":
	default:
		return nil, fmt.Errorf("%s must be 0 or 1", workersHugePagesVariable)
	}
	if slices.ContainsFunc(environment, func(entry string) bool { return strings.HasPrefix(entry, tunablesVariable+"=") }) {
		return environment, nil
	}
	return append(slices.Clone(environment), tunablesVariable+"="+hugePagesTunables), nil
}

// requestWorkers is the running supervisor as the sidecar sees it.
type requestWorkers struct {
	ready  atomic.Bool
	issued *admissions
	// Bounds on held request bodies and on a pause in a body or an answer.
	bodies     *memoryBudget
	bodyIdle   time.Duration
	answerIdle time.Duration
	// slots has a place per worker that may be alive; nil until that is known.
	slots   chan struct{}
	waiting atomic.Int64
	wait    time.Duration
}

func newRequestWorkers(issued *admissions) *requestWorkers {
	return &requestWorkers{
		issued:     issued,
		bodies:     newMemoryBudget(waitingBodyBytes),
		bodyIdle:   bodyIdleTimeout,
		answerIdle: answerIdleTimeout,
		wait:       workerWait,
	}
}

// take waits for a free worker and returns the function that gives it back.
func (w *requestWorkers) take(ctx context.Context) (func(), error) {
	slots := w.slots
	if slots == nil {
		return func() {}, nil
	}
	release := func() { <-slots }
	select {
	case slots <- struct{}{}:
		return release, nil
	default:
	}
	if w.waiting.Add(1) > workerLine {
		w.waiting.Add(-1)
		return nil, errAllTaken
	}
	defer w.waiting.Add(-1)
	patience := time.NewTimer(w.wait)
	defer patience.Stop()
	select {
	case slots <- struct{}{}:
		return release, nil
	case <-patience.C:
		return nil, errAllTaken
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

// connect takes a worker for as long as the connection it returns is open.
func (w *requestWorkers) connect(ctx context.Context) (net.Conn, error) {
	release, err := w.take(ctx)
	if err != nil {
		return nil, err
	}
	connection, err := connectWorker(ctx)
	if err != nil {
		release()
		return nil, err
	}
	return &heldConnection{Conn: connection, release: release}, nil
}

// heldConnection gives its worker's place back when it is closed.
type heldConnection struct {
	net.Conn
	release func()
	closed  sync.Once
}

func (c *heldConnection) Close() error {
	c.closed.Do(c.release)
	return c.Conn.Close()
}

// appendTo adds the worker gauges to a metrics page.
func (w *requestWorkers) appendTo(response *http.Response) {
	if w == nil || w.slots == nil || response.Header.Get("Content-Encoding") != "" {
		return
	}
	var page strings.Builder
	for _, metric := range []struct {
		name, help string
		value      int64
	}{
		{workersBusyMetric, "Request workers that are serving a request.", int64(len(w.slots))},
		{workersMaxMetric, "Request workers that may be alive at once.", int64(cap(w.slots))},
		{workersWaitingMetric, "Requests that wait for a request worker.", w.waiting.Load()},
	} {
		fmt.Fprintf(&page, "\n# HELP %s %s\n# TYPE %s gauge\n%s %d", metric.name, metric.help, metric.name, metric.name, metric.value)
	}
	response.Header.Del("Content-Length")
	response.ContentLength = -1
	response.Body = &requestBody{
		Reader: io.MultiReader(response.Body, strings.NewReader(page.String()+"\n")),
		Closer: response.Body,
	}
}

// readyWorkers parses the ready message: a word, then the most workers alive.
func readyWorkers(message string) (int, bool) {
	words := strings.Fields(message)
	if len(words) == 0 {
		return 0, false
	}
	alive := 0
	if len(words) > 1 {
		alive, _ = strconv.Atoi(words[1])
	}
	return alive, true
}

// startRequestWorkers starts the gate and the supervisor the caller waits for.
func startRequestWorkers(serve []string) (*requestWorkers, *exec.Cmd, error) {
	command, err := supervisorCommand(serve, os.Getenv)
	if err != nil {
		return nil, nil, err
	}
	environment, err := supervisorEnvironment(os.Environ(), os.Getenv(workersHugePagesVariable))
	if err != nil {
		return nil, nil, err
	}
	listener, err := net.Listen("unix", gateAddress)
	if err != nil {
		return nil, nil, err
	}
	issued := newAdmissions()
	handoffGate := newGate(engineAddress, issued)
	handoffGate.logStages = logsStageTimes()
	go handoffGate.learnLimits()
	go handoffGate.serve(listener)

	readyReader, readyWriter, err := os.Pipe()
	if err != nil {
		return nil, nil, err
	}
	supervisor := exec.Command(command[0], command[1:]...)
	supervisor.Stdin, supervisor.Stdout, supervisor.Stderr = nil, os.Stdout, os.Stderr
	supervisor.ExtraFiles = []*os.File{readyWriter}
	supervisor.Env = environment
	if err := supervisor.Start(); err != nil {
		return nil, nil, err
	}
	readyWriter.Close()

	workers := newRequestWorkers(issued)
	go func() {
		defer readyReader.Close()
		// One read: forked workers hold the pipe open, so it does not end.
		message := make([]byte, readyMessageBytes)
		count, _ := readyReader.Read(message)
		if alive, ready := readyWorkers(string(message[:count])); ready {
			if alive > 0 {
				workers.slots = make(chan struct{}, alive)
			}
			workers.ready.Store(true)
			log.Printf("request workers are ready, at most %d at once", alive)
		}
	}()
	return workers, supervisor, nil
}

// admission is the queue priority and cache salt a forwarded request asked for.
type admission struct {
	priority  int64
	cacheSalt string
}

type admissionKey struct{}

func admissionOf(document map[string]any) admission {
	var asked admission
	if priority, ok := document[priorityField].(float64); ok && priority == math.Trunc(priority) &&
		priority >= math.MinInt32 && priority <= math.MaxInt32 {
		asked.priority = int64(priority)
	}
	asked.cacheSalt, _ = document[cacheSaltField].(string)
	return asked
}

// admissions maps the token of each forwarded request to what it asked for.
type admissions struct {
	mutex   sync.Mutex
	pending map[string]admission
}

func newAdmissions() *admissions {
	return &admissions{pending: map[string]admission{}}
}

// issue returns a new token for a request, and a function that forgets it.
func (a *admissions) issue(asked admission) (string, func()) {
	random := make([]byte, handoffTokenBytes)
	if _, err := rand.Read(random); err != nil {
		log.Fatalf("cannot read random bytes: %v", err)
	}
	token := hex.EncodeToString(random)
	a.mutex.Lock()
	a.pending[token] = asked
	a.mutex.Unlock()
	return token, func() {
		a.mutex.Lock()
		delete(a.pending, token)
		a.mutex.Unlock()
	}
}

// claim returns what the request behind a token asked for. A token works once.
func (a *admissions) claim(token string) (admission, bool) {
	a.mutex.Lock()
	defer a.mutex.Unlock()
	asked, known := a.pending[token]
	delete(a.pending, token)
	return asked, known
}

// connectWorker opens a connection that an idle worker accepts.
func connectWorker(ctx context.Context) (net.Conn, error) {
	var dialer net.Dialer
	return dialer.DialContext(ctx, "unix", workersAddress)
}

// newWorkersHandler forwards each request to a worker on its own connection.
func newWorkersHandler(rules []quirk, issued *admissions) http.Handler {
	proxy := &httputil.ReverseProxy{
		Rewrite: func(request *httputil.ProxyRequest) {
			request.SetURL(&url.URL{Scheme: "http", Host: workersHost})
			request.Out.Host = request.In.Host
			asked, _ := request.In.Context().Value(admissionKey{}).(admission)
			token, forget := issued.issue(asked)
			request.Out.Header.Set(handoffTokenHeader, token)
			if stages := stagesOf(request.In.Context()); stages != nil {
				stages.id = stageID(token)
			}
			context.AfterFunc(request.In.Context(), forget)
		},
		Transport: &http.Transport{
			DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
				connection, err := connectWorker(ctx)
				if stages := stagesOf(ctx); stages != nil && err == nil {
					stages.connected = time.Now()
				}
				return connection, err
			},
			DisableKeepAlives:  true,
			DisableCompression: true,
		},
		FlushInterval: -1,
		ModifyResponse: func(response *http.Response) error {
			if stages := stagesOf(response.Request.Context()); stages != nil {
				stages.answered = time.Now()
			}
			return modifyResponse(response)
		},
		ErrorHandler: func(writer http.ResponseWriter, request *http.Request, err error) {
			if request.Context().Err() == nil {
				log.Printf("request worker: no answer for %s: %v", request.URL.Path, err)
			}
			writeAPIError(writer, http.StatusBadGateway, errorBadGateway, "the request's worker ended before it answered")
		},
	}
	return withRequestBody(proxy, rules)
}

// route sends reads of enginePaths to engine and all else to a worker.
func (w *requestWorkers) route(engine, workers http.Handler) http.Handler {
	return http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		if !w.ready.Load() {
			writeAPIError(writer, http.StatusServiceUnavailable, errorUnavailable, "request workers are starting")
			return
		}
		reads := request.Method == http.MethodGet || request.Method == http.MethodHead
		if reads && slices.Contains(enginePaths, request.URL.Path) {
			for _, header := range credentialHeaders {
				request.Header.Del(header)
			}
			engine.ServeHTTP(writer, request)
			return
		}
		stages := stagesOf(request.Context())
		if stages != nil {
			stages.admitted = time.Now()
		}
		// A worker is taken only once the whole request has arrived.
		if request.Body != nil && request.Body != http.NoBody {
			body, err := arrive(request)
			if err != nil {
				refused := unreadBody(err)
				writer.Header().Set("Connection", "close")
				http.Error(writer, refused.reason, refused.status)
				return
			}
			request.Body = body
			request.ContentLength = int64(len(body.bytes))
			request.TransferEncoding = nil
			if stages != nil {
				stages.bodyBytes = len(body.bytes)
			}
		}
		if stages != nil {
			stages.whole = time.Now()
		}
		release, err := w.take(request.Context())
		if errors.Is(err, errAllTaken) {
			writer.Header().Set("Retry-After", retryAfter)
			writeAPIError(writer, http.StatusServiceUnavailable, errorUnavailable, err.Error())
			return
		}
		if err != nil {
			// The caller has gone.
			return
		}
		defer release()
		workers.ServeHTTP(writer, request)
	})
}

// withTakenAnswers bounds how long a caller may take over each piece of an
// answer. It wraps every answer: a write deadline stays on its connection.
func withTakenAnswers(next http.Handler, idle time.Duration) http.Handler {
	return http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		taken := &takenWriter{ResponseWriter: writer, connection: http.NewResponseController(writer), idle: idle}
		// What the server writes after the handler returns gets the same time.
		defer taken.extend()
		next.ServeHTTP(taken, request)
	})
}

// takenWriter sets a write deadline before each piece of an answer.
type takenWriter struct {
	http.ResponseWriter
	connection *http.ResponseController
	idle       time.Duration
	hijacked   bool
}

func (w *takenWriter) extend() {
	if !w.hijacked {
		_ = w.connection.SetWriteDeadline(time.Now().Add(w.idle))
	}
}

func (w *takenWriter) Write(piece []byte) (int, error) {
	w.extend()
	return w.ResponseWriter.Write(piece)
}

func (w *takenWriter) FlushError() error {
	w.extend()
	return w.connection.Flush()
}

func (w *takenWriter) Flush() { _ = w.FlushError() }

// Hijack hands the connection over without a deadline.
func (w *takenWriter) Hijack() (net.Conn, *bufio.ReadWriter, error) {
	w.hijacked = true
	_ = w.connection.SetWriteDeadline(time.Time{})
	return w.connection.Hijack()
}

// Unwrap lets the server's other controls reach the connection.
func (w *takenWriter) Unwrap() http.ResponseWriter { return w.ResponseWriter }

type wholeBody struct {
	*bytes.Reader
	bytes []byte
}

func newWholeBody(body []byte) *wholeBody {
	return &wholeBody{Reader: bytes.NewReader(body), bytes: body}
}

func (*wholeBody) Close() error { return nil }

// bodyRefusal is why a request body was not taken, as the caller is told.
type bodyRefusal struct {
	status int
	reason string
}

func (r *bodyRefusal) Error() string { return r.reason }

var (
	errBodyTooLarge = &bodyRefusal{http.StatusRequestEntityTooLarge, "request body is too large"}
	errBodyStalled  = &bodyRefusal{http.StatusRequestTimeout, "request body stopped arriving"}
	errBodiesFull   = &bodyRefusal{http.StatusServiceUnavailable, "too many request bodies are waiting; try again"}
)

// unreadBody is what a caller is told about a body that could not be read.
func unreadBody(err error) *bodyRefusal {
	var refused *bodyRefusal
	if errors.As(err, &refused) {
		return refused
	}
	return &bodyRefusal{http.StatusBadRequest, "cannot read request body"}
}

// arrivingBody holds what it reads against a budget and bounds a read's wait.
type arrivingBody struct {
	io.ReadCloser
	// budget is nil when the body is not held against one.
	budget *memoryBudget
	held   int64
	// expected is what was taken of the budget for bytes still to come.
	expected int64
	// waiting runs before each read, arrived once the body has ended.
	waiting, arrived func()
	// stopped is why the body gave out, for every read after it did.
	stopped error
}

func (a *arrivingBody) Read(buffer []byte) (int, error) {
	if a.stopped != nil {
		return 0, a.stopped
	}
	a.waiting()
	count, err := a.ReadCloser.Read(buffer)
	foreseen := min(int64(count), a.expected)
	a.expected -= foreseen
	if fresh := int64(count) - foreseen; fresh > 0 && a.budget != nil {
		if !a.budget.tryTake(fresh) {
			a.stopped = errBodiesFull
			return 0, a.stopped
		}
		a.held += fresh
	}
	switch {
	case errors.Is(err, os.ErrDeadlineExceeded):
		a.stopped = errBodyStalled
		return count, a.stopped
	case err == io.EOF:
		a.arrived()
	}
	return count, err
}

// expect takes budget for announced bytes and reports whether there was room.
func (a *arrivingBody) expect(bytes int64) bool {
	if a.budget == nil || !a.budget.tryTake(bytes) {
		return a.budget == nil
	}
	a.held += bytes
	a.expected += bytes
	return true
}

// arriving bounds each request body before anything reads it.
func (w *requestWorkers) arriving(next http.Handler) http.Handler {
	return withArrivingBodies(next, w.bodies, w.bodyIdle)
}

// withArrivingBodies bounds a body's pauses and holds it against budget if set.
func withArrivingBodies(next http.Handler, budget *memoryBudget, idle time.Duration) http.Handler {
	return http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		if request.Body == nil || request.Body == http.NoBody {
			next.ServeHTTP(writer, request)
			return
		}
		connection := http.NewResponseController(writer)
		body := &arrivingBody{
			ReadCloser: request.Body,
			budget:     budget,
			waiting:    func() { _ = connection.SetReadDeadline(time.Now().Add(idle)) },
			arrived:    func() { _ = connection.SetReadDeadline(time.Time{}) },
		}
		if budget != nil {
			defer func() { budget.give(body.held) }()
		}
		request.Body = body
		next.ServeHTTP(writer, request)
	})
}

// whole reads a body of announced length, holding at most twice what arrived.
func (a *arrivingBody) whole(length int64) (*wholeBody, error) {
	room := min(length, bodyFirstBytes)
	if !a.expect(room) {
		return nil, errBodiesFull
	}
	body := make([]byte, 0, room)
	for {
		piece := body[len(body):cap(body)]
		if len(piece) == 0 {
			// All that was announced is here, and the next read says so.
			piece = make([]byte, 1)
		}
		count, err := a.Read(piece)
		switch {
		case count > 0 && len(body) == cap(body):
			return nil, &bodyRefusal{http.StatusBadRequest, "request body is longer than it announced"}
		case err == io.EOF:
			return newWholeBody(body[:len(body)+count]), nil
		case err != nil:
			return nil, err
		}
		body = body[:len(body)+count]
		if more := min(length, 2*int64(cap(body))) - int64(cap(body)); len(body) == cap(body) && more > 0 {
			if !a.expect(more) {
				return nil, errBodiesFull
			}
			body = append(make([]byte, 0, int64(cap(body))+more), body...)
		}
	}
}

// arrive reads request's body to its end and returns it.
func arrive(request *http.Request) (*wholeBody, error) {
	var buffer bytes.Buffer
	if length := request.ContentLength; length > 0 && length <= maxRequestBytes {
		// A body the request policy has started to read grows as it comes.
		switch body := request.Body.(type) {
		case *arrivingBody:
			return body.whole(length)
		case *requestBody:
		default:
			buffer.Grow(int(length) + bytes.MinRead)
		}
	}
	_, err := buffer.ReadFrom(io.LimitReader(request.Body, maxRequestBytes+1))
	switch {
	case err != nil:
		return nil, err
	case buffer.Len() > maxRequestBytes:
		return nil, errBodyTooLarge
	}
	return newWholeBody(buffer.Bytes()), nil
}
