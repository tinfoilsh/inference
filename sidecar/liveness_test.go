package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"io"
	"mime"
	"mime/multipart"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"slices"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/tinfoilsh/inference/sidecar/policy"
)

const (
	testProbeInterval = 2 * time.Millisecond
	// testProbeLimit leaves a slow machine time to serve the counters.
	testProbeLimit    = 200 * time.Millisecond
	testStoppedProbes = 3
	testStoppedTime   = 300 * time.Millisecond
	// testPatience is long enough to find a stopped server several times over.
	testPatience = 12 * (testProbeInterval + testProbeLimit)
)

func TestStoppedRule(t *testing.T) {
	const (
		answered = iota
		unanswered
		worked
	)
	type probe struct {
		after   time.Duration
		outcome int
		stopped bool
	}
	minute := time.Minute
	for name, probes := range map[string][]probe{
		"a server that never answered is not judged": {
			{minute, unanswered, false}, {minute, unanswered, false}, {minute, unanswered, false},
			{minute, unanswered, false}, {minute, unanswered, false}, {minute, unanswered, false},
		},
		"enough unanswered probes over enough time": {
			{minute, answered, false}, {minute, unanswered, false}, {minute, unanswered, false},
			{minute, unanswered, false}, {minute, unanswered, false}, {minute, unanswered, true},
		},
		"enough probes in too short a time": {
			{minute, answered, false}, {time.Second, unanswered, false}, {time.Second, unanswered, false},
			{time.Second, unanswered, false}, {time.Second, unanswered, false}, {time.Second, unanswered, false},
			{5 * minute, unanswered, true},
		},
		"enough time with too few probes": {
			{minute, answered, false}, {10 * minute, unanswered, false}, {10 * minute, unanswered, false},
		},
		"a busy engine that answers no probe": {
			{minute, answered, false}, {minute, worked, false}, {minute, worked, false}, {minute, worked, false},
			{minute, worked, false}, {minute, worked, false}, {minute, worked, false}, {minute, worked, false},
		},
		"work done starts the count again": {
			{minute, answered, false}, {minute, unanswered, false}, {minute, unanswered, false},
			{minute, unanswered, false}, {minute, unanswered, false}, {minute, worked, false},
			{minute, unanswered, false}, {minute, unanswered, false}, {minute, unanswered, false},
			{minute, unanswered, false}, {minute, unanswered, true},
		},
		"an answer starts the count again": {
			{minute, answered, false}, {minute, unanswered, false}, {minute, unanswered, false},
			{minute, unanswered, false}, {minute, unanswered, false}, {minute, answered, false},
			{minute, unanswered, false}, {minute, unanswered, false}, {minute, unanswered, false},
			{minute, unanswered, false},
		},
	} {
		rule := stoppedRule{probes: stoppedProbes, period: stoppedTime}
		now := time.Unix(0, 0)
		for index, probe := range probes {
			now = now.Add(probe.after)
			if stopped := rule.observe(now, probe.outcome == answered, probe.outcome == worked); stopped != probe.stopped {
				t.Errorf("%s: probe %d reported stopped=%v", name, index+1, stopped)
			}
		}
	}
}

// modelStandIn is a model server as the probes see it.
type modelStandIn struct {
	*httptest.Server
	answers atomic.Bool
	works   atomic.Bool
	// bare is set for a server whose metrics page has no engine counters.
	bare atomic.Bool
	// starting is set for a server whose own health check does not pass.
	starting atomic.Bool
	status   atomic.Int64
	steps    atomic.Int64
	probes   atomic.Int64
	// serves is the path of the one kind of probe the model has a route for.
	serves   atomic.Value
	requests chan probeSent
	released chan struct{}
}

type probeSent struct {
	method string
	header http.Header
	body   []byte
}

func newModelStandIn(t *testing.T) *modelStandIn {
	t.Helper()
	model := &modelStandIn{requests: make(chan probeSent, 1024), released: make(chan struct{})}
	model.answers.Store(true)
	model.status.Store(http.StatusOK)
	model.serves.Store(probeKinds[0].path)
	model.Server = httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		switch request.URL.Path {
		case metricsPath:
			if model.works.Load() {
				model.steps.Add(1)
			}
			if model.bare.Load() {
				_, _ = io.WriteString(writer, "http_requests_total{handler=\"/metrics\"} 99.0\n")
				return
			}
			_, _ = io.WriteString(writer, engineCounters(model.steps.Load()))
		case healthPath:
			body, _ := io.ReadAll(request.Body)
			select {
			case model.requests <- probeSent{request.Method, request.Header.Clone(), body}:
			default:
			}
			if model.starting.Load() {
				writer.WriteHeader(http.StatusServiceUnavailable)
			}
		case model.serves.Load():
			model.probes.Add(1)
			body, _ := io.ReadAll(request.Body)
			select {
			case model.requests <- probeSent{request.Method, request.Header.Clone(), body}:
			default:
			}
			if !model.answers.Load() {
				// A server that has stopped: the request stays open.
				select {
				case <-request.Context().Done():
				case <-model.released:
				}
				return
			}
			writer.WriteHeader(int(model.status.Load()))
			_, _ = io.WriteString(writer, `{"choices":[{"text":"a"}]}`)
		default:
			http.NotFound(writer, request)
		}
	}))
	t.Cleanup(func() {
		close(model.released)
		model.Close()
	})
	return model
}

func engineCounters(steps int64) string {
	page := `# HELP vllm:iteration_tokens_total Histogram of number of tokens per engine_step.
# TYPE vllm:iteration_tokens_total histogram
vllm:iteration_tokens_total_bucket{engine="0",le="1.0",model_name="lab"} 7.0
vllm:iteration_tokens_total_count{engine="0",model_name="lab"} STEPS
vllm:iteration_tokens_total_count{engine="1",model_name="lab"} 3.0
vllm:generation_tokens_total{engine="0",model_name="lab"} 12.0
vllm:generation_tokens_created{engine="0",model_name="lab"} 1.795e+09
vllm:num_requests_running{engine="0",model_name="lab"} 5.0
vllm:kv_cache_usage_perc{engine="0",model_name="lab"} 0.25
http_requests_total{handler="/metrics"} 99.0
`
	return strings.Replace(page, "STEPS", strconv.FormatInt(steps, 10)+".0", 1)
}

// watching runs live's watch for the test and returns where it reports a stop.
func watching(t *testing.T, live *liveness) chan string {
	t.Helper()
	ctx, cancel := context.WithCancel(context.Background())
	stopped := make(chan string, 1)
	done := make(chan struct{})
	go func() {
		live.watch(ctx, stopped)
		close(done)
	}()
	t.Cleanup(func() {
		cancel()
		<-done
	})
	return stopped
}

// probing returns the liveness of a model server with shortened times.
func probing(t *testing.T, model *modelStandIn, exit string) *liveness {
	t.Helper()
	upstream, err := url.Parse(model.URL)
	if err != nil {
		t.Fatal(err)
	}
	live, err := newLiveness(modelServer{upstream: upstream, model: "lab"}, nil, requestPolicy{}, exit)
	if err != nil {
		t.Fatal(err)
	}
	live.interval, live.first, live.limit, live.asks = testProbeInterval, testProbeInterval, testProbeLimit, testProbeLimit
	live.unprobed = testStoppedTime
	live.rule = stoppedRule{probes: testStoppedProbes, period: testStoppedTime}
	return live
}

func TestStartLimitSetting(t *testing.T) {
	for setting, limit := range map[string]time.Duration{"": 0, "1": time.Minute, "90": 90 * time.Minute, "1440": 24 * time.Hour} {
		if got, err := startLimitFrom(setting); err != nil || got != limit {
			t.Errorf("%q: %s (%v)", setting, got, err)
		}
	}
	for _, setting := range []string{"0", "-5", "1.5", "90m", "none", "1441", "9223372036854775807"} {
		if _, err := startLimitFrom(setting); err == nil {
			t.Errorf("%q was accepted", setting)
		}
	}
}

// awaiting runs live's awaitStart for the test and returns where it reports.
func awaiting(t *testing.T, live *liveness, limit time.Duration) (stopped chan string, done chan struct{}) {
	t.Helper()
	ctx, cancel := context.WithCancel(context.Background())
	stopped, done = make(chan string, 1), make(chan struct{})
	go func() {
		live.awaitStart(ctx, limit, testProbeInterval, stopped)
		close(done)
	}()
	t.Cleanup(func() {
		cancel()
		<-done
	})
	return stopped, done
}

func TestStartLimitEndsAServerThatDoesNotStart(t *testing.T) {
	const limit = 100 * time.Millisecond

	t.Run("a server that starts in time", func(t *testing.T) {
		model := newModelStandIn(t)
		model.starting.Store(true)
		stopped, done := awaiting(t, probing(t, model, ""), time.Minute)
		time.Sleep(limit)
		model.starting.Store(false)
		select {
		case <-done:
		case <-time.After(testPatience):
			t.Fatal("the wait went on after the server had started")
		}
		if len(stopped) != 0 {
			t.Errorf("a started server was ended: %s", <-stopped)
		}
	})

	t.Run("a server that starts", func(t *testing.T) {
		model := newModelStandIn(t)
		stopped, done := awaiting(t, probing(t, model, ""), limit)
		<-done
		time.Sleep(2 * limit)
		if len(stopped) != 0 {
			t.Errorf("a server that had started was ended later: %s", <-stopped)
		}
	})

	t.Run("a server that does not start", func(t *testing.T) {
		model := newModelStandIn(t)
		model.starting.Store(true)
		began := time.Now()
		stopped, _ := awaiting(t, probing(t, model, ""), limit)
		select {
		case reason := <-stopped:
			if !strings.Contains(reason, "has not started") || time.Since(began) < limit {
				t.Errorf("ended after %s: %s", time.Since(began), reason)
			}
		case <-time.After(testPatience):
			t.Fatal("a server that did not start was not ended")
		}
	})

	t.Run("a server that is not there", func(t *testing.T) {
		live := probing(t, newModelStandIn(t), "")
		gone, err := url.Parse("http://127.0.0.1:1")
		if err != nil {
			t.Fatal(err)
		}
		live.server.upstream = gone
		stopped, _ := awaiting(t, live, limit)
		select {
		case <-stopped:
		case <-time.After(testPatience):
			t.Fatal("a server that listens nowhere was not ended")
		}
	})

	t.Run("with the exit turned off", func(t *testing.T) {
		model := newModelStandIn(t)
		model.starting.Store(true)
		stopped, done := awaiting(t, probing(t, model, "0"), limit)
		select {
		case <-done:
		case <-time.After(testPatience):
			t.Fatal("the wait did not end at the limit")
		}
		if len(stopped) != 0 {
			t.Errorf("the container was ended: %s", <-stopped)
		}
	})
}

func TestLivenessExitSetting(t *testing.T) {
	for setting, exits := range map[string]bool{"": true, "1": true, "0": false} {
		live, err := newLiveness(modelServer{}, nil, requestPolicy{}, setting)
		if err != nil || live.exits != exits {
			t.Errorf("%q: exits=%v (%v)", setting, live != nil && live.exits, err)
		}
	}
	if _, err := newLiveness(modelServer{}, nil, requestPolicy{}, "off"); err == nil {
		t.Error("an unknown value was accepted")
	}
}

func TestProbeAsksForOneToken(t *testing.T) {
	model := newModelStandIn(t)
	live := probing(t, model, "")
	if result := live.ask(context.Background()); result != probeAnswered {
		t.Fatalf("probe result %d", result)
	}
	request := <-model.requests
	var asked map[string]any
	if err := json.Unmarshal(request.body, &asked); err != nil {
		t.Fatal(err)
	}
	if request.method != http.MethodPost || len(asked) != 2 || asked["max_tokens"] != float64(1) || asked["prompt"] != probeWord {
		t.Errorf("probe sent %s %v", request.method, asked)
	}
	if request.header.Get(handoffTokenHeader) != "" {
		t.Error("a probe that goes to the model server itself carried a token")
	}
}

func TestProbeIsOfTheKindTheModelServes(t *testing.T) {
	// A model that pools: the server has no route for text.
	model := newModelStandIn(t)
	model.serves.Store("/pooling")
	live := probing(t, model, "")
	if result := live.ask(context.Background()); result != probeAnswered {
		t.Fatalf("probe result %d", result)
	}
	request := <-model.requests
	var asked map[string]any
	if err := json.Unmarshal(request.body, &asked); err != nil {
		t.Fatal(err)
	}
	if len(asked) != 1 || asked["input"] != probeWord {
		t.Errorf("probe sent %v", asked)
	}

	// A model that transcribes is sent a clip of silence and asked for one token.
	model = newModelStandIn(t)
	model.serves.Store("/v1/audio/transcriptions")
	live = probing(t, model, "")
	if result := live.ask(context.Background()); result != probeAnswered {
		t.Fatalf("probe result %d", result)
	}
	request = <-model.requests
	_, parameters, err := mime.ParseMediaType(request.header.Get("Content-Type"))
	if err != nil {
		t.Fatal(err)
	}
	form, err := multipart.NewReader(bytes.NewReader(request.body), parameters["boundary"]).ReadForm(1 << 20)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(form.Value["max_completion_tokens"], []string{"1"}) || len(form.File["file"]) != 1 {
		t.Fatalf("probe sent %v with %d files", form.Value, len(form.File["file"]))
	}
	clip, err := form.File["file"][0].Open()
	if err != nil {
		t.Fatal(err)
	}
	wav, _ := io.ReadAll(clip)
	samples := silenceSeconds * silenceSampleRate
	if len(wav) != wavHeaderBytes+samples*silenceSampleSize || string(wav[:4]) != "RIFF" || string(wav[8:16]) != "WAVEfmt " ||
		binary.LittleEndian.Uint32(wav[24:]) != silenceSampleRate || binary.LittleEndian.Uint32(wav[40:]) != uint32(samples*silenceSampleSize) {
		t.Errorf("the clip is %d bytes and starts %q", len(wav), wav[:wavHeaderBytes])
	}

	// Once a kind was answered the server is asked no other.
	now := time.Now()
	live.record(now, now, probeAnswered, false)
	model.status.Store(http.StatusNotFound)
	if result := live.ask(context.Background()); result != probeRefused || probeKinds[live.kind].path != "/v1/audio/transcriptions" {
		t.Errorf("probe result %d of kind %q", result, probeKinds[live.kind].path)
	}
}

func TestProbeIsOfAKindTheCallersMayAskFor(t *testing.T) {
	const text, pooling, transcription = "/v1/completions", "/pooling", "/v1/audio/transcriptions"
	asked := func(kinds []probeKind) []string {
		paths := []string{}
		for _, kind := range kinds {
			paths = append(paths, kind.path)
		}
		return paths
	}
	if paths := asked(probesFor(requestPolicy{})); !slices.Equal(paths, []string{text, pooling, transcription, healthPath}) {
		t.Errorf("with the request policy off the probes are %v", paths)
	}
	for _, test := range []struct {
		routes []string
		probes []string
	}{
		{policy.DefaultRoutes, []string{text}},
		{[]string{policy.RouteChat, policy.RouteTranscription}, []string{text, transcription}},
		// A realtime model's route for text is not one its container opens.
		{[]string{policy.RouteTranscription, policy.RouteRealtime}, []string{transcription}},
		{[]string{policy.RouteTranscription}, []string{transcription}},
		{[]string{policy.RouteEmbeddings}, []string{pooling}},
		{[]string{policy.RouteDecisions}, []string{text, pooling}},
		{[]string{policy.RouteSpeech}, []string{}},
		{[]string{policy.RouteSpeechClone}, []string{}},
	} {
		// The server's own health answer is the last probe of every server.
		test.probes = append(test.probes, healthPath)
		admitted := newRequestPolicy(test.routes, modelServer{}, policy.Options{})
		if paths := asked(probesFor(admitted)); !slices.Equal(paths, test.probes) {
			t.Errorf("routes %v: the probes are %v, not %v", test.routes, paths, test.probes)
		}
	}
	counted := newRequestPolicy([]string{policy.RouteSpeech}, modelServer{}, policy.Options{CountOnly: true})
	if paths := asked(probesFor(counted)); !slices.Equal(paths, []string{healthPath}) {
		t.Errorf("a policy that only counts: the probes are %v", paths)
	}
}

func TestAServerWhoseCallersAskForNoProbeIsAskedForItsHealth(t *testing.T) {
	// A text-to-speech server has a route for text.
	speech := newRequestPolicy([]string{policy.RouteSpeech}, modelServer{}, policy.Options{})
	own := http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) { writer.WriteHeader(http.StatusTeapot) })

	t.Run("a healthy server", func(t *testing.T) {
		model := newModelStandIn(t)
		live := probing(t, model, "")
		live.kinds = probesFor(speech)
		// A worker is not taken to read the server's health.
		live.workers = &requestWorkers{}
		stopped := watching(t, live)
		answeredOnce(t, live)
		if request := <-model.requests; request.method != http.MethodGet || len(request.body) != 0 || request.header.Get(handoffTokenHeader) != "" {
			t.Errorf("the probe was %s with %d bytes and token %q", request.method, len(request.body), request.header.Get(handoffTokenHeader))
		}
		select {
		case reason := <-stopped:
			t.Errorf("a healthy server was ended: %s", reason)
		case <-time.After(testPatience):
		}
		if status, _ := healthOf(t, live.health(own)); status != http.StatusTeapot {
			t.Errorf("health said %d", status)
		}
	})

	t.Run("a server that says it is unhealthy", func(t *testing.T) {
		model := newModelStandIn(t)
		live := probing(t, model, "")
		live.kinds = probesFor(speech)
		stopped := watching(t, live)
		answeredOnce(t, live)
		began := time.Now()
		model.starting.Store(true)
		select {
		case reason := <-stopped:
			// The time runs from the last healthy answer, shortly before began.
			if !strings.Contains(reason, "answered none of") || time.Since(began) < testStoppedTime/2 {
				t.Errorf("ended after %s: %s", time.Since(began), reason)
			}
		case <-time.After(testPatience):
			t.Fatal("a server that stayed unhealthy was not ended")
		}
		// Its own answer is newer than the last probe.
		if status, _ := healthOf(t, live.health(own)); status != http.StatusTeapot {
			t.Errorf("health said %d", status)
		}
	})

	t.Run("an unhealthy server whose engine works", func(t *testing.T) {
		model := newModelStandIn(t)
		live := probing(t, model, "")
		live.kinds = probesFor(speech)
		stopped := watching(t, live)
		answeredOnce(t, live)
		model.works.Store(true)
		model.starting.Store(true)
		select {
		case reason := <-stopped:
			t.Errorf("a server whose engine works was ended: %s", reason)
		case <-time.After(testPatience):
		}
	})
}

func TestProbeThroughAWorkerCarriesAToken(t *testing.T) {
	model := newModelStandIn(t)
	live := probing(t, model, "")
	live.workers = newRequestWorkers(newAdmissions())
	live.workers.slots = make(chan struct{}, 1)
	// A connection to a worker holds the worker's place until it is closed.
	live.server.connect = func(ctx context.Context) (net.Conn, error) {
		release, err := live.workers.take(ctx)
		if err != nil {
			return nil, err
		}
		var dialer net.Dialer
		connection, err := dialer.DialContext(ctx, "tcp", model.Listener.Addr().String())
		if err != nil {
			release()
			return nil, err
		}
		return &heldConnection{Conn: connection, release: release}, nil
	}
	if result := live.ask(context.Background()); result != probeAnswered {
		t.Fatalf("probe result %d", result)
	}
	request := <-model.requests
	token := request.header.Get(handoffTokenHeader)
	if len(token) != 2*handoffTokenBytes {
		t.Fatalf("token %q", token)
	}
	// The token is forgotten with the probe, and the worker is given back.
	if _, known := live.workers.issued.claim(token); known {
		t.Error("the probe's token outlived it")
	}
	// The transport closes the connection just after the answer has ended.
	for deadline := time.Now().Add(testPatience); len(live.workers.slots) != 0; time.Sleep(time.Millisecond) {
		if time.Now().After(deadline) {
			t.Fatal("the probe kept its worker")
		}
	}

	// With every worker taken the probe waits its turn and asks nothing.
	live.workers.slots <- struct{}{}
	ctx, cancel := context.WithTimeout(context.Background(), testProbeLimit)
	defer cancel()
	if result := live.ask(ctx); result != probeUnanswered || model.probes.Load() != 1 {
		t.Errorf("with every worker taken: probe result %d after %d requests", result, model.probes.Load())
	}
}

func TestProbeOutcomes(t *testing.T) {
	model := newModelStandIn(t)
	live := probing(t, model, "")
	kind := probeKinds[0]
	for status, want := range map[int]probeResult{
		http.StatusOK:                  probeAnswered,
		http.StatusNotFound:            probeRefused,
		http.StatusMethodNotAllowed:    probeRefused,
		http.StatusBadRequest:          probeUnanswered,
		http.StatusUnauthorized:        probeUnanswered,
		http.StatusTooManyRequests:     probeUnanswered,
		http.StatusInternalServerError: probeUnanswered,
		http.StatusServiceUnavailable:  probeUnanswered,
	} {
		model.status.Store(int64(status))
		if result := live.probe(context.Background(), kind); result != want {
			t.Errorf("status %d: probe result %d", status, result)
		}
	}

	model.answers.Store(false)
	ctx, cancel := context.WithTimeout(context.Background(), testProbeLimit)
	defer cancel()
	began := time.Now()
	if result := live.probe(ctx, kind); result != probeUnanswered {
		t.Errorf("a request that was not answered in time: probe result %d", result)
	}
	if waited := time.Since(began); waited > 10*testProbeLimit {
		t.Errorf("the probe waited %s past its limit of %s", waited, testProbeLimit)
	}

	gone := probing(t, model, "")
	gone.server.upstream = &url.URL{Scheme: "http", Host: "127.0.0.1:1"}
	if result := gone.probe(context.Background(), kind); result != probeUnanswered {
		t.Errorf("a server that takes no connection: probe result %d", result)
	}
}

func TestWorkIsReadFromTheEngineCounters(t *testing.T) {
	work := parseWork(engineCounters(4))
	if len(work) != 3 || work["vllm:iteration_tokens_total_count"] != 7 || work["vllm:generation_tokens_total"] != 12 || work["vllm:kv_cache_usage_perc"] != 0.25 {
		t.Errorf("counters read as %v", work)
	}

	model := newModelStandIn(t)
	live := probing(t, model, "")
	if live.worked(live.readWork(context.Background())) {
		t.Error("the first reading showed work")
	}
	if live.worked(live.readWork(context.Background())) {
		t.Error("counters that stood still showed work")
	}
	model.works.Store(true)
	if !live.worked(live.readWork(context.Background())) {
		t.Error("a counter that moved showed no work")
	}
	live.server.upstream = &url.URL{Scheme: "http", Host: "127.0.0.1:1"}
	if live.worked(live.readWork(context.Background())) {
		t.Error("counters that could not be read showed work")
	}
}

func healthOf(t *testing.T, handler http.Handler) (int, string) {
	t.Helper()
	recorder := httptest.NewRecorder()
	handler.ServeHTTP(recorder, httptest.NewRequest(http.MethodGet, healthPath, nil))
	return recorder.Code, recorder.Body.String()
}

func TestHealthAnswersFromTheProbes(t *testing.T) {
	model := newModelStandIn(t)
	live := probing(t, model, "")
	asked := 0
	own := http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		asked++
		http.Error(writer, "the server's own answer", http.StatusTeapot)
	})
	health := live.health(own)

	if status, why := healthOf(t, health); status != http.StatusServiceUnavailable || why != healthFirst+"\n" || asked != 0 {
		t.Errorf("before any probe was answered health said %d %q and asked the server %d times", status, why, asked)
	}
	now := time.Now()
	live.record(now, now, probeUnanswered, false)
	if status, why := healthOf(t, health); status != http.StatusServiceUnavailable || why != healthFirst+"\n" {
		t.Errorf("after an unanswered first probe health said %d %q", status, why)
	}
	live.record(now, now, probeAnswered, false)
	if status, _ := healthOf(t, health); status != http.StatusOK || asked != 0 {
		t.Errorf("after an answered probe health said %d and asked the server %d times", status, asked)
	}
	live.record(now, now, probeUnanswered, true)
	if status, _ := healthOf(t, health); status != http.StatusOK {
		t.Errorf("with a busy engine health said %d", status)
	}
	live.record(now, now, probeUnanswered, false)
	if status, why := healthOf(t, health); status != http.StatusServiceUnavailable || !strings.Contains(why, "answered none of 1") {
		t.Errorf("with a silent server health said %d %q", status, why)
	}
	live.record(now, now, probeAnswered, false)
	if status, _ := healthOf(t, health); status != http.StatusOK {
		t.Errorf("after the server answered again health said %d", status)
	}

	recorder := httptest.NewRecorder()
	health.ServeHTTP(recorder, httptest.NewRequest(http.MethodGet, modelsPath, nil))
	if recorder.Code != http.StatusTeapot {
		t.Errorf("another path was answered %d", recorder.Code)
	}
}

func TestHealthOfTheServerItselfHasATimeLimit(t *testing.T) {
	// A server whose health is its own answer: it has no route for a probe.
	model := &modelStandIn{Server: httptest.NewServer(http.NotFoundHandler())}
	t.Cleanup(model.Close)
	live := probing(t, model, "")
	now := time.Now()
	live.record(now, now, live.ask(context.Background()), false)
	released := make(chan struct{})
	defer close(released)
	never := http.HandlerFunc(func(http.ResponseWriter, *http.Request) { <-released })
	began := time.Now()
	status, why := healthOf(t, live.health(never))
	if status != http.StatusServiceUnavailable || why != healthLate {
		t.Errorf("health said %d %q", status, why)
	}
	if waited := time.Since(began); waited > 10*testProbeLimit {
		t.Errorf("health waited %s past its limit of %s", waited, testProbeLimit)
	}
}

func TestAServerIsHealthyFromItsFirstAnsweredProbe(t *testing.T) {
	own := http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) { writer.WriteHeader(http.StatusTeapot) })

	t.Run("the first probe does not wait for the interval", func(t *testing.T) {
		model := newModelStandIn(t)
		live := probing(t, model, "")
		live.interval = time.Hour
		watching(t, live)
		answeredOnce(t, live)
		if status, _ := healthOf(t, live.health(own)); status != http.StatusOK {
			t.Errorf("health said %d", status)
		}
	})

	t.Run("a server that passes its own check and answers no probe yet", func(t *testing.T) {
		model := newModelStandIn(t)
		model.status.Store(http.StatusInternalServerError)
		live := probing(t, model, "")
		live.unprobed = time.Hour
		stopped := watching(t, live)
		select {
		case reason := <-stopped:
			t.Errorf("a server that never answered was ended: %s", reason)
		case <-time.After(testPatience):
		}
		if status, why := healthOf(t, live.health(own)); status != http.StatusServiceUnavailable || why != healthFirst+"\n" {
			t.Errorf("health said %d %q", status, why)
		}
		model.status.Store(http.StatusOK)
		answeredOnce(t, live)
		if status, _ := healthOf(t, live.health(own)); status != http.StatusOK {
			t.Errorf("after its first answer health said %d", status)
		}
	})

	t.Run("a server that passes its own check for long and answers no probe", func(t *testing.T) {
		model := newModelStandIn(t)
		model.status.Store(http.StatusInternalServerError)
		live := probing(t, model, "")
		watching(t, live)
		deadline := time.Now().Add(testPatience)
		for {
			status, _ := healthOf(t, live.health(own))
			if status == http.StatusTeapot {
				break
			}
			if time.Now().After(deadline) {
				t.Fatalf("health still said %d", status)
			}
			time.Sleep(testProbeInterval)
		}
		model.status.Store(http.StatusOK)
		answeredOnce(t, live)
		if status, _ := healthOf(t, live.health(own)); status != http.StatusOK {
			t.Errorf("after its first answer health said %d", status)
		}
	})

	t.Run("a server that does not pass its own check", func(t *testing.T) {
		model := newModelStandIn(t)
		model.status.Store(http.StatusInternalServerError)
		model.starting.Store(true)
		live := probing(t, model, "")
		watching(t, live)
		time.Sleep(testPatience)
		if status, why := healthOf(t, live.health(own)); status != http.StatusServiceUnavailable || why != healthFirst+"\n" {
			t.Errorf("health said %d %q", status, why)
		}
	})
}

func TestAModelThatRefusesEveryOtherProbeIsAskedForItsHealth(t *testing.T) {
	model := newModelStandIn(t)
	model.serves.Store("/v1/audio/speech")
	live := probing(t, model, "")
	stopped := watching(t, live)
	answeredOnce(t, live)
	if len(stopped) != 0 || live.kinds[live.kind].path != healthPath {
		t.Errorf("stopped=%d after probes up to kind %d", len(stopped), live.kind)
	}
	own := http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) { writer.WriteHeader(http.StatusTeapot) })
	if status, _ := healthOf(t, live.health(own)); status != http.StatusTeapot {
		t.Errorf("health said %d", status)
	}
}

func TestAServerWithNoRouteForAnyProbeIsNotProbed(t *testing.T) {
	model := &modelStandIn{Server: httptest.NewServer(http.NotFoundHandler())}
	t.Cleanup(model.Close)
	live := probing(t, model, "")
	stopped := make(chan string, 1)
	done := make(chan struct{})
	go func() {
		live.watch(context.Background(), stopped)
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(testPatience):
		t.Fatal("the watch went on probing")
	}
	if len(stopped) != 0 || live.kind != len(live.kinds)-1 {
		t.Errorf("stopped=%d after probes up to kind %d", len(stopped), live.kind)
	}
	own := http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) { writer.WriteHeader(http.StatusTeapot) })
	if status, _ := healthOf(t, live.health(own)); status != http.StatusTeapot {
		t.Errorf("health said %d", status)
	}
}

// answeredOnce waits until the watch has had an answer from the model.
func answeredOnce(t *testing.T, live *liveness) {
	t.Helper()
	deadline := time.Now().Add(testPatience)
	for time.Now().Before(deadline) {
		live.mutex.Lock()
		probed := live.probed
		live.mutex.Unlock()
		if probed {
			return
		}
		time.Sleep(testProbeInterval)
	}
	t.Fatal("no probe was answered")
}

func TestWatchEndsAStoppedServerOnly(t *testing.T) {
	own := http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) { writer.WriteHeader(http.StatusTeapot) })

	t.Run("a server that never answered", func(t *testing.T) {
		model := newModelStandIn(t)
		model.answers.Store(false)
		live := probing(t, model, "")
		stopped := watching(t, live)
		select {
		case reason := <-stopped:
			t.Errorf("a server that is still starting was ended: %s", reason)
		case <-time.After(testPatience):
		}
	})

	t.Run("a busy server", func(t *testing.T) {
		model := newModelStandIn(t)
		live := probing(t, model, "")
		stopped := watching(t, live)
		answeredOnce(t, live)
		model.works.Store(true)
		model.answers.Store(false)
		select {
		case reason := <-stopped:
			t.Errorf("a server whose engine works was ended: %s", reason)
		case <-time.After(testPatience):
		}
		if status, _ := healthOf(t, live.health(own)); status != http.StatusOK {
			t.Errorf("health said %d", status)
		}
	})

	t.Run("a stopped server", func(t *testing.T) {
		model := newModelStandIn(t)
		live := probing(t, model, "")
		stopped := watching(t, live)
		answeredOnce(t, live)
		model.answers.Store(false)
		began := time.Now()
		select {
		case reason := <-stopped:
			if !strings.Contains(reason, "answered none of") || time.Since(began) < testStoppedTime {
				t.Errorf("ended after %s: %s", time.Since(began), reason)
			}
		case <-time.After(testPatience):
			t.Fatal("a stopped server was not ended")
		}
		if status, _ := healthOf(t, live.health(own)); status != http.StatusServiceUnavailable {
			t.Errorf("health said %d", status)
		}
	})

	t.Run("a silent server that reports no counters", func(t *testing.T) {
		model := newModelStandIn(t)
		model.bare.Store(true)
		live := probing(t, model, "")
		stopped := watching(t, live)
		answeredOnce(t, live)
		model.answers.Store(false)
		select {
		case reason := <-stopped:
			t.Errorf("a server that cannot be told from a busy one was ended: %s", reason)
		case <-time.After(testPatience):
		}
		if status, _ := healthOf(t, live.health(own)); status != http.StatusServiceUnavailable {
			t.Errorf("health said %d", status)
		}
	})

	t.Run("a stopped server with the exit turned off", func(t *testing.T) {
		model := newModelStandIn(t)
		live := probing(t, model, "0")
		stopped := watching(t, live)
		answeredOnce(t, live)
		model.answers.Store(false)
		select {
		case reason := <-stopped:
			t.Errorf("the container was ended: %s", reason)
		case <-time.After(testPatience):
		}
		if status, _ := healthOf(t, live.health(own)); status != http.StatusServiceUnavailable {
			t.Errorf("health said %d", status)
		}
		model.answers.Store(true)
		deadline := time.Now().Add(testPatience)
		for {
			if status, _ := healthOf(t, live.health(own)); status == http.StatusOK {
				break
			}
			if time.Now().After(deadline) {
				t.Fatal("health did not recover with the server")
			}
			time.Sleep(testProbeInterval)
		}
	})
}
