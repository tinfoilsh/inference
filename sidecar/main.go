package main

import (
	"bufio"
	"bytes"
	"context"
	"crypto/rand"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"math/big"
	"mime"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"os"
	"os/exec"
	"os/signal"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"

	"github.com/tinfoilsh/inference/sidecar/policy"
)

const (
	usageRequestHeader  = "X-Tinfoil-Request-Usage-Metrics"
	usageResponseHeader = "X-Tinfoil-Usage-Metrics"
	upstreamHost        = "127.0.0.1"
	defaultUpstreamPort = "18001"
	defaultListenPort   = "8000"
	maxBufferBytes      = 8 << 20
	maxMemberBytes      = 64 << 10     // largest member read on its own from a whole body
	scalarEnd           = ",}] \t\n\r" // what ends a JSON number or literal
	streamOptionsField  = "stream_options"
	commandNameWords    = 3 // enough of a command line to tell the server from the supervisor
	priorityField       = "priority"
	maxRequestBytes     = 64 << 20 // largest body the quirks rewrite; larger ones pass through
	maxEventBytes       = 4 << 20
	initialEventBytes   = 64 << 10
	paddingCharset      = "abcdefghijklmnopqrstuvwxyz0123456789"
	minPaddingLength    = 4
)

var (
	eventSeparator = []byte("\n\n")
	newline        = []byte("\n")
	dataPrefix     = []byte("data:")
	dataLinePrefix = []byte("data: ")
)

func main() {
	log.SetFlags(0)
	log.SetPrefix("inference-sidecar: ")

	child := os.Args[1:]
	if backends := os.Getenv(backendsVariable); backends != "" {
		if len(child) != 0 {
			log.Fatalf("%s is set, so no upstream command may be given", backendsVariable)
		}
		if os.Getenv(workerIDsVariable) != "" {
			log.Fatalf("%s is set, and a routing sidecar has no request workers", workerIDsVariable)
		}
		route(env("SIDECAR_LISTEN", defaultListenPort), os.Getenv(routedPathsVariable))
	}
	if len(child) == 0 {
		log.Fatal("no upstream command given")
	}
	if err := policy.CheckLaunch(child, os.Environ()); err != nil {
		log.Fatalf("launch refused: %v", err)
	}

	upstreamPort := env("SIDECAR_UPSTREAM_PORT", defaultUpstreamPort)
	listenPort := env("SIDECAR_LISTEN", lastPortFlag(child, defaultListenPort))
	rules, err := selectQuirks(os.Getenv("SIDECAR_QUIRKS"))
	if err != nil {
		log.Fatalf("SIDECAR_QUIRKS: %v", err)
	}
	log.Printf("quirks enabled: %s", quirkNames(rules))
	singleUse, err := selectRequestWorkers(os.Getenv(requestWorkersVariable))
	if err != nil {
		log.Fatalf("%s: %v", requestWorkersVariable, err)
	}
	engineIDs, err := engineUser(os.Getenv(workerIDsVariable), singleUse, os.Geteuid(), os.Getenv(homeVariable))
	if err != nil {
		log.Fatalf("%s: %v", workerIDsVariable, err)
	}
	startLimit, err := startLimitFrom(os.Getenv(startLimitVariable))
	if err != nil {
		log.Fatal(err)
	}
	endPause, err := endPauseFrom(os.Getenv(endPauseVariable))
	if err != nil {
		log.Fatal(err)
	}
	server := modelServer{
		upstream:         upstreamURL(upstreamPort),
		model:            servedModelName(child),
		countsEveryChunk: policy.CountsEveryChunk(child),
		stops:            newStopRegistry(),
	}
	var workers *requestWorkers
	if singleUse {
		// workers is set further down, before anything is served.
		server.connect = func(ctx context.Context) (net.Conn, error) { return workers.connect(ctx) }
		server.issue = func(asked admission) (string, func()) { return workers.issued.issue(asked) }
	}
	policy, err := selectPolicy(policy.SettingsFrom(os.Getenv), server)
	if err != nil {
		log.Fatalf("request policy: %v", err)
	}
	log.Printf("request policy: %s", policy)
	containerStats = newContainerMetrics(cgroupRoot, server.model)
	go containerStats.watch(heldSampleInterval)

	commands := []*exec.Cmd{}
	if singleUse {
		log.Printf("request workers: %s", workersSingleUse)
		if slices.Contains(child, speechServerFlag) {
			log.Fatalf("the %s server cannot run behind request workers yet; set %s=%s",
				speechServerFlag, requestWorkersVariable, workersShared)
		}
		// The launch check has established that the command is `vllm serve`.
		serveArguments := append(child[2:], singleUseArguments...)
		child = engineCommand(serveArguments, upstreamPort)
		var supervisor *exec.Cmd
		if workers, supervisor, err = startRequestWorkers(serveArguments); err != nil {
			log.Fatalf("cannot start the request workers: %v", err)
		}
		commands = append(commands, supervisor)
	} else {
		log.Printf("request workers: %s", workersShared)
		child = upstreamCommand(child, upstreamPort)
	}

	cmd := runAs(exec.Command(child[0], child[1:]...), engineIDs)
	cmd.Stdin, cmd.Stdout, cmd.Stderr = os.Stdin, os.Stdout, os.Stderr
	if err := cmd.Start(); err != nil {
		log.Fatalf("cannot start %s: %v", child[0], err)
	}
	commands = append(commands, cmd)
	if engineIDs != nil {
		// Root was for starting the supervisor, which gives each worker its id,
		// and the engine under ids of its own.
		if err := kernelIDs.become(engineIDs); err != nil {
			log.Fatalf("%s: the sidecar cannot leave root: %v", workerIDsVariable, err)
		}
		log.Printf("request workers run under user ids of their own; the engine and the sidecar run as user %d and group %d", engineIDs.Uid, engineIDs.Gid)
	}

	var stopping atomic.Bool
	signals := make(chan os.Signal, 1)
	signal.Notify(signals, syscall.SIGINT, syscall.SIGTERM)
	go func() {
		for received := range signals {
			stopping.Store(true)
			log.Printf("received %s; passing it on", received)
			for _, command := range commands {
				if err := command.Process.Signal(received); err != nil {
					log.Printf("cannot relay %s: %v", received, err)
				}
			}
		}
	}()

	live, err := newLiveness(server, workers, policy, os.Getenv(livenessExitVariable))
	if err != nil {
		log.Fatal(err)
	}
	go serve(listenPort, server, rules, policy, workers, live)

	// The first of the model server and the supervisor to exit ends the container.
	exited := make(chan *exec.Cmd, len(commands))
	for _, command := range commands {
		go func() {
			if err := command.Wait(); command.ProcessState == nil {
				log.Fatalf("cannot wait for %s: %v", command.Path, err)
			}
			exited <- command
		}()
	}
	// A model server that has stopped without exiting ends it too, and so
	// does one that has not started within the limit a config sets.
	stopped := make(chan string, 2)
	go live.watch(context.Background(), stopped)
	if startLimit > 0 {
		go live.awaitStart(context.Background(), startLimit, startAskInterval, stopped)
	}
	var first *exec.Cmd
	select {
	case first = <-exited:
	case reason := <-stopped:
		log.Printf("%s; ending the container so that it is started again", reason)
		for _, command := range commands {
			_ = command.Process.Kill()
		}
		pauseAtEnd(endPause, &stopping)
		os.Exit(stoppedExitStatus)
	}
	log.Printf("%s ended: %s", strings.Join(first.Args[:min(len(first.Args), commandNameWords)], " "), first.ProcessState)
	for _, command := range commands {
		if command != first {
			_ = command.Process.Kill()
		}
	}
	pauseAtEnd(endPause, &stopping)
	os.Exit(endStatus(exitCode(first.ProcessState), stopping.Load()))
}

// endStatus turns a status of 0 into 1 unless the sidecar was told to stop.
func endStatus(status int, stopping bool) int {
	if status == 0 && !stopping {
		return 1
	}
	return status
}

// newServer bounds how long a request's head and an idle connection may take.
func newServer(address string, handler http.Handler) *http.Server {
	return &http.Server{
		Addr:              address,
		Handler:           handler,
		ReadHeaderTimeout: headerReadTimeout,
		IdleTimeout:       idleConnectionTimeout,
	}
}

func serve(listenPort string, server modelServer, rules []quirk, policy requestPolicy, workers *requestWorkers, live *liveness) {
	handler := newFrontEnd(server, rules, policy, workers, live)
	log.Fatalf("listener stopped: %v", newServer(net.JoinHostPort("", listenPort), handler).ListenAndServe())
}

// newFrontEnd is everything a request passes on its way to the model server.
func newFrontEnd(server modelServer, rules []quirk, policy requestPolicy, workers *requestWorkers, live *liveness) http.Handler {
	handler := live.health(newHandler(server, rules))
	if workers != nil {
		handler = workers.route(handler, newWorkersHandler(server, rules, workers.issued))
	}
	handler = withRequestPolicy(handler, policy)
	if workers != nil {
		workerStats = workers
		handler = workers.arriving(handler)
		handler = withTakenAnswers(handler, workers.answerIdle)
		if logsStageTimes() {
			handler = withStageTimes(handler)
		}
	} else {
		handler = withArrivingBodies(handler, nil, bodyIdleTimeout)
	}
	// A stop is answered before the request policy, which has no route for it.
	return server.stops.answer(handler)
}

func upstreamURL(port string) *url.URL {
	return &url.URL{Scheme: "http", Host: net.JoinHostPort(upstreamHost, port)}
}

func env(name, fallback string) string {
	if value := os.Getenv(name); value != "" {
		return value
	}
	return fallback
}

func lastPortFlag(args []string, fallback string) string {
	port := fallback
	for index, arg := range args {
		switch {
		case arg == "--port" && index+1 < len(args):
			port = args[index+1]
		case strings.HasPrefix(arg, "--port="):
			port = strings.TrimPrefix(arg, "--port=")
		}
	}
	return port
}

func upstreamCommand(args []string, upstreamPort string) []string {
	return append(args, "--host", upstreamHost, "--port", upstreamPort)
}

func exitCode(state *os.ProcessState) int {
	if status, ok := state.Sys().(syscall.WaitStatus); ok && status.Signaled() {
		return 128 + int(status.Signal())
	}
	return state.ExitCode()
}

func newHandler(server modelServer, rules []quirk) http.Handler {
	proxy := &httputil.ReverseProxy{
		Rewrite: func(request *httputil.ProxyRequest) {
			request.SetURL(server.upstream)
			request.Out.Host = request.In.Host
		},
		FlushInterval:  -1,
		ModifyResponse: server.modifyResponse,
	}
	return withRequestBody(proxy, rules)
}

type usageIntentKey struct{}

type requestBody struct {
	io.Reader
	io.Closer
}

// withRequestBody records what a POST body asks for, applies the quirks and
// has the stream of a request with an id counted on every chunk.
func withRequestBody(next http.Handler, rules []quirk) http.Handler {
	return http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		if request.Method != http.MethodPost {
			next.ServeHTTP(writer, request)
			return
		}

		id, counted := countedID(request)
		rewrite := (claimsPath(rules, request.URL.Path) || counted) && isJSONContentType(request.Header.Get("Content-Type"))
		var head []byte
		whole, arrived := request.Body.(*wholeBody)
		if arrived {
			head = whole.bytes
		} else {
			limit := int64(maxBufferBytes)
			if rewrite {
				// One byte past the cap, so an unset Content-Length is still caught.
				limit = maxRequestBytes + 1
			}
			var err error
			if head, err = io.ReadAll(io.LimitReader(request.Body, limit)); err != nil {
				refused := unreadBody(err)
				http.Error(writer, refused.reason, refused.status)
				return
			}
		}

		rewritten := 0
		body := head
		if rewrite && len(head) <= maxRequestBytes {
			if body, rewritten = rewriteRequestBody(request.URL.Path, head, rules); rewritten > 0 {
				request.Body = &requestBody{Reader: bytes.NewReader(body), Closer: request.Body}
				request.ContentLength = int64(len(body))
				// The inbound header would otherwise advertise the pre-rewrite length.
				request.Header.Del("Content-Length")
			}
		}
		switch {
		case rewritten > 0, arrived:
			// The body is the rewritten one, or the one in memory as it is.
		case !rewrite || len(head) > maxRequestBytes:
			request.Body = &requestBody{
				Reader: io.MultiReader(bytes.NewReader(head), request.Body),
				Closer: request.Body,
			}
		default:
			request.Body = &requestBody{Reader: bytes.NewReader(head), Closer: request.Body}
		}

		document := decode
		if arrived {
			// Only these members are read from a whole body.
			document = func(body []byte) map[string]any {
				return decodeMembers(body, streamOptionsField, cacheSaltField)
			}
		}
		read := document(head)
		intent := context.WithValue(request.Context(), usageIntentKey{}, askedForUsageChunk(read))
		intent = context.WithValue(intent, admissionKey{}, admissionOf(request.Header, read))
		if counted && rewrite && len(head) <= maxRequestBytes {
			if counting, asked, ok := withRunningCounts(request.URL.Path, body); ok {
				request.Body = &requestBody{Reader: bytes.NewReader(counting), Closer: request.Body}
				request.ContentLength = int64(len(counting))
				request.Header.Del("Content-Length")
				// A stop ends this context and with it the request to the
				// model server, while the caller's own request goes on to
				// its end.
				stoppable, end := context.WithCancelCause(intent)
				defer end(nil)
				named := &namedRequest{id: id, asked: asked, request: stoppable, end: end}
				intent = context.WithValue(stoppable, namedRequestKey{}, named)
			}
		}
		next.ServeHTTP(writer, request.WithContext(intent))
	})
}

// isJSONContentType treats a missing Content-Type as JSON, as vLLM does.
func isJSONContentType(contentType string) bool {
	if contentType == "" {
		return true
	}
	mediaType, _, err := mime.ParseMediaType(contentType)
	return err == nil && mediaType == "application/json"
}

func askedForUsageChunk(document map[string]any) bool {
	if document == nil {
		return true
	}
	options, ok := document[streamOptionsField].(map[string]any)
	if !ok {
		return false
	}
	include, _ := options["include_usage"].(bool)
	return include
}

func keepUsageChunk(request *http.Request) bool {
	keep, recorded := request.Context().Value(usageIntentKey{}).(bool)
	return !recorded || keep
}

func metered(request *http.Request) bool {
	return request != nil && strings.EqualFold(request.Header.Get(usageRequestHeader), "true")
}

func (s modelServer) modifyResponse(response *http.Response) error {
	if isMetricsPage(response) {
		containerStats.appendTo(response)
		workerStats.appendTo(response)
		return nil
	}
	if !isEventStreamContentType(response.Header.Get("Content-Type")) {
		if metered(response.Request) && holdsDocument(response) {
			return annotateUsage(response, s.model)
		}
		return nil
	}

	response.Header.Del("Content-Length")
	response.ContentLength = -1
	var trailer http.Header
	if metered(response.Request) {
		trailer = http.Header{usageResponseHeader: nil}
		response.Trailer = trailer
	}
	// Counts that the engine wrote on a chunk only because the sidecar asked
	// are not passed on.
	named := namedOf(response.Request)
	strip := named != nil && !named.asked && !s.countsEveryChunk
	// A stop can end the stream from here until its request has ended.
	if s.stops.add(named) {
		context.AfterFunc(response.Request.Context(), func() { s.stops.remove(named) })
		response.Header.Set(stoppableHeader, stoppableValue)
	}
	response.Body = newStreamFilter(response.Body, trailer, keepUsageChunk(response.Request), strip, s.model, named)
	return nil
}

// holdsDocument reports that a response is declared as JSON, the one kind of
// body that can hold a usage report and that is read whole to find it. Any
// other body, such as audio, is passed on as it comes.
func holdsDocument(response *http.Response) bool {
	contentType := response.Header.Get("Content-Type")
	return contentType != "" && isJSONContentType(contentType)
}

func annotateUsage(response *http.Response, model string) error {
	var body bytes.Buffer
	if _, err := body.ReadFrom(io.LimitReader(response.Body, maxBufferBytes+1)); err != nil {
		return err
	}

	if body.Len() > maxBufferBytes {
		response.Body = &requestBody{
			Reader: io.MultiReader(bytes.NewReader(body.Bytes()), response.Body),
			Closer: response.Body,
		}
		return nil
	}

	if err := response.Body.Close(); err != nil {
		return err
	}
	if usage := extractUsage(decode(body.Bytes())); len(usage) > 0 {
		response.Header.Set(usageResponseHeader, formatUsage(usage, model))
	}
	response.Body = io.NopCloser(bytes.NewReader(body.Bytes()))
	return nil
}

type closeOnceReadCloser struct {
	io.ReadCloser
	once sync.Once
	err  error
}

func (c *closeOnceReadCloser) Close() error {
	c.once.Do(func() {
		c.err = c.ReadCloser.Close()
	})
	return c.err
}

type streamResponseBody struct {
	*io.PipeReader
	upstream io.Closer
}

func (b *streamResponseBody) Close() error {
	return errors.Join(b.PipeReader.Close(), b.upstream.Close())
}

func newStreamFilter(body io.ReadCloser, trailer http.Header, keep, strip bool, model string, named *namedRequest) io.ReadCloser {
	upstream := &closeOnceReadCloser{ReadCloser: body}
	reader, writer := io.Pipe()

	go func() {
		defer upstream.Close()

		var usage map[string]any
		var event bytes.Buffer
		scanner := bufio.NewScanner(upstream)
		scanner.Buffer(make([]byte, 0, initialEventBytes), maxEventBytes)
		scanner.Split(splitEvents)

		for scanner.Scan() {
			// What the model server sent before it learned of a stop is not
			// passed on, nor is the piece of an event its ended request left.
			if named.stopped() {
				break
			}
			event.Reset()
			counts, dropped := rewriteEvent(scanner.Bytes(), keep, strip, &event)
			if len(counts) > 0 {
				if named != nil {
					carryPromptDetails(usage, counts)
				}
				usage = counts
			}
			if dropped {
				continue
			}
			if _, err := writer.Write(event.Bytes()); err != nil {
				writer.CloseWithError(err)
				return
			}
		}
		// A stopped stream ends as its own end would have, with the counts so far.
		if err := scanner.Err(); err != nil && !named.stopped() {
			writer.CloseWithError(err)
			return
		}

		if trailer != nil && len(usage) > 0 {
			trailer[usageResponseHeader] = []string{formatUsage(usage, model)}
		}
		writer.Close()
	}()

	return &streamResponseBody{PipeReader: reader, upstream: upstream}
}

func splitEvents(data []byte, atEOF bool) (int, []byte, error) {
	if index := bytes.Index(data, eventSeparator); index >= 0 {
		return index + len(eventSeparator), data[:index], nil
	}
	if atEOF && len(data) > 0 {
		return len(data), data, nil
	}
	return 0, nil, nil
}

func rewriteEvent(event []byte, keep, strip bool, out *bytes.Buffer) (map[string]any, bool) {
	lines := bytes.Split(event, newline)
	for index, line := range lines {
		if !bytes.HasPrefix(line, dataPrefix) {
			continue
		}

		document := decode(bytes.TrimSpace(line[len(dataPrefix):]))
		if document == nil {
			break
		}
		usage := extractUsage(document)
		countsOnly := isCountsOnly(document)
		if countsOnly && !keep {
			return usage, true
		}
		if strip && !countsOnly && len(usage) > 0 {
			delete(document, usageMember)
		}
		if err := addPadding(document); err != nil {
			log.Printf("cannot pad chunk: %v", err)
			break
		}
		encoded, err := json.Marshal(document)
		if err != nil {
			log.Printf("cannot re-encode chunk: %v", err)
			break
		}

		lines[index] = append(append([]byte{}, dataLinePrefix...), encoded...)
		out.Write(bytes.Join(lines, newline))
		out.Write(eventSeparator)
		return usage, false
	}

	out.Write(event)
	out.Write(eventSeparator)
	return nil, false
}

// decodeMembers decodes only the named top-level members of a JSON body.
func decodeMembers(body []byte, names ...string) map[string]any {
	position := skipSpace(body, 0)
	if position == len(body) || body[position] != '{' {
		return nil
	}
	document := map[string]any{}
	position = skipSpace(body, position+1)
	if position < len(body) && body[position] == '}' {
		return closed(document, body, position)
	}
	for {
		end := valueEnd(body, position)
		var name string
		if end < 0 || body[position] != '"' || json.Unmarshal(body[position:end], &name) != nil {
			return nil
		}
		position = skipSpace(body, end)
		if position == len(body) || body[position] != ':' {
			return nil
		}
		position = skipSpace(body, position+1)
		if end = valueEnd(body, position); end < 0 {
			return nil
		}
		if slices.Contains(names, name) {
			delete(document, name)
			var value any
			if end-position <= maxMemberBytes && json.Unmarshal(body[position:end], &value) == nil {
				document[name] = value
			}
		}
		position = skipSpace(body, end)
		switch {
		case position < len(body) && body[position] == ',':
			position = skipSpace(body, position+1)
		case position < len(body) && body[position] == '}':
			return closed(document, body, position)
		default:
			return nil
		}
	}
}

// closed returns document if nothing follows the brace at position.
func closed(document map[string]any, body []byte, position int) map[string]any {
	if skipSpace(body, position+1) != len(body) {
		return nil
	}
	return document
}

func skipSpace(body []byte, position int) int {
	for position < len(body) && (body[position] == ' ' || body[position] == '\t' || body[position] == '\n' || body[position] == '\r') {
		position++
	}
	return position
}

// valueEnd returns the end of the JSON value at position, unchecked, or -1.
func valueEnd(body []byte, position int) int {
	if position >= len(body) {
		return -1
	}
	switch body[position] {
	case '"':
		for position++; ; {
			quote := bytes.IndexByte(body[position:], '"')
			if quote < 0 {
				return -1
			}
			position += quote + 1
			// A quote after an odd number of backslashes belongs to the string.
			escapes := 0
			for body[position-2-escapes] == '\\' {
				escapes++
			}
			if escapes%2 == 0 {
				return position
			}
		}
	case '{', '[':
		depth := 0
		for position < len(body) {
			switch body[position] {
			case '"':
				end := valueEnd(body, position)
				if end < 0 {
					return -1
				}
				position = end
				continue
			case '{', '[':
				depth++
			case '}', ']':
				if depth--; depth == 0 {
					return position + 1
				}
			}
			position++
		}
		return -1
	}
	start := position
	for position < len(body) && strings.IndexByte(scalarEnd, body[position]) < 0 {
		position++
	}
	if position == start {
		return -1
	}
	return position
}

func decode(data []byte) map[string]any {
	var document map[string]any
	if json.Unmarshal(data, &document) != nil {
		return nil
	}
	return document
}

func isEventStreamContentType(contentType string) bool {
	mediaType, _, err := mime.ParseMediaType(contentType)
	if err != nil {
		return false
	}
	return mediaType == "text/event-stream"
}

func addPadding(document map[string]any) error {
	choices, ok := document["choices"].([]any)
	if !ok || len(choices) == 0 {
		return nil
	}
	first, ok := choices[0].(map[string]any)
	if !ok {
		return nil
	}
	delta, ok := first["delta"].(map[string]any)
	if !ok {
		return nil
	}

	span := big.NewInt(int64(len(paddingCharset) - minPaddingLength + 1))
	length, err := rand.Int(rand.Reader, span)
	if err != nil {
		return err
	}
	delta["p"] = paddingCharset[:minPaddingLength+int(length.Int64())]
	return nil
}

func isCountsOnly(document map[string]any) bool {
	choices, ok := document["choices"].([]any)
	if !ok || len(choices) != 0 {
		return false
	}
	_, ok = document["usage"].(map[string]any)
	return ok
}

func extractUsage(document map[string]any) map[string]any {
	if nested, ok := document["response"].(map[string]any); ok {
		if usage, ok := nested["usage"].(map[string]any); ok {
			return usage
		}
	}
	if usage, ok := document["usage"].(map[string]any); ok {
		return usage
	}
	return nil
}

func formatUsage(usage map[string]any, model string) string {
	prompt := count(usage, "prompt_tokens", "input_tokens")
	completion := count(usage, "completion_tokens", "output_tokens")
	total := count(usage, "total_tokens")
	if total == 0 {
		total = prompt + completion
	}

	fields := []string{
		fmt.Sprintf("prompt=%d", prompt),
		fmt.Sprintf("completion=%d", completion),
		fmt.Sprintf("total=%d", total),
	}

	details, ok := usage["prompt_tokens_details"].(map[string]any)
	if !ok {
		details, ok = usage["input_tokens_details"].(map[string]any)
	}
	if ok {
		cached := min(prompt, count(details, "cached_tokens"))
		fields = append(fields,
			fmt.Sprintf("cached_prompt_tokens=%d", cached),
			fmt.Sprintf("uncached_prompt_tokens=%d", prompt-cached),
		)
	}
	if validUsageModel(model) {
		fields = append(fields, "model="+model)
	}
	return strings.Join(fields, ",")
}

// The metrics header carries unquoted, comma-separated name=value pairs.
func validUsageModel(model string) bool {
	for _, c := range model {
		if c < '!' || c > '~' || c == ',' || c == '=' {
			return false
		}
	}
	return model != ""
}

func count(source map[string]any, names ...string) int {
	for _, name := range names {
		value, ok := source[name].(float64)
		if ok && value >= 0 && value == float64(int(value)) {
			return int(value)
		}
	}
	return 0
}
