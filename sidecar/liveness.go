package main

// Liveness: the sidecar probes the model at an interval, answers /health from
// the probes, from the first answered one on, and ends the container when
// probes and engine work both stop.

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"maps"
	"mime/multipart"
	"net"
	"net/http"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/tinfoilsh/inference/sidecar/policy"
)

const (
	// livenessExitVariable set to 0 keeps the sidecar from ending the container.
	livenessExitVariable = "SIDECAR_LIVENESS_EXIT"

	// probeWord is the text a probe sends; a speech probe sends silence.
	probeWord         = "."
	silenceSeconds    = 1
	silenceSampleRate = 16000
	silenceSampleSize = 2
	wavHeaderBytes    = 44
	wavFormatPCM      = 1
	// probeInterval runs from one probe's end to the next one's start.
	probeInterval  = 30 * time.Second
	probeTimeLimit = 30 * time.Second
	// firstProbeInterval is the interval until a probe was answered: the model
	// server is not healthy before, so that probe should not come late.
	firstProbeInterval = 2 * time.Second
	// A model server that has passed its own health check for unprobedTime
	// without answering a probe is healthy by its own answer after all.
	unprobedTime = 5 * time.Minute
	// healthTimeLimit bounds the model server's own answer to a health check.
	healthTimeLimit = 5 * time.Second

	// The model server has stopped when stoppedProbes probes in a row went
	// unanswered over at least stoppedTime, with no work done by the engine.
	stoppedProbes = 5
	stoppedTime   = 5 * time.Minute
	// stoppedExitStatus is the status the sidecar ends with then.
	stoppedExitStatus = 124

	// startLimitVariable is how many minutes the model server may take to
	// answer its own health check for the first time; unset, any time.
	startLimitVariable   = "SIDECAR_START_LIMIT_MINUTES"
	startLimitMaxMinutes = 24 * 60
	startAskInterval     = 10 * time.Second

	healthLate  = "the model server did not answer in time\n"
	healthFirst = "the model server has not answered a first probe yet"

	// chatCompletionsPath is where a container's callers ask its model for text.
	chatCompletionsPath = "/v1/chat/completions"
)

// workDone names the model server's metrics that move when the engine works.
var workDone = []string{
	"vllm:iteration_tokens_total_count",
	"vllm:prompt_tokens_total",
	"vllm:generation_tokens_total",
	"vllm:request_success_total",
	"vllm:kv_cache_usage_perc",
}

// probeKind is the smallest request of one kind; callers are the paths for it.
// A kind without a body is read from the server itself and takes no worker.
type probeKind struct {
	asks    string
	path    string
	callers []string
	body    func() ([]byte, string, error)
}

// probeKinds are tried in this order until the server has a route for one.
var probeKinds = []probeKind{
	{"one token of text", "/v1/completions", []string{chatCompletionsPath, policy.DecisionsPath},
		jsonProbe(map[string]any{"prompt": probeWord, "max_tokens": 1})},
	{"what the model makes of one word", "/pooling", []string{policy.EmbeddingsPath, policy.DecisionsPath},
		jsonProbe(map[string]any{"input": probeWord})},
	{"the first token for a second of silence", policy.TranscriptionsPath, []string{policy.TranscriptionsPath}, silenceProbe},
}

// ownHealth is the server's own health answer: the probe of a server that has
// a route for no other, or whose callers may ask for none of them.
var ownHealth = probeKind{asks: "its own health answer", path: healthPath}

// probesFor returns the probes for the work a policy admits, or all when off,
// and the server's own health answer last.
func probesFor(admitted requestPolicy) []probeKind {
	var kinds []probeKind
	for _, kind := range probeKinds {
		if !admitted.enabled || slices.ContainsFunc(kind.callers, func(path string) bool { return admitted.admit[path] != nil }) {
			kinds = append(kinds, kind)
		}
	}
	return append(kinds, ownHealth)
}

// jsonProbe is a probe whose body is a JSON object of fields.
func jsonProbe(fields map[string]any) func() ([]byte, string, error) {
	return func() ([]byte, string, error) {
		body, err := json.Marshal(fields)
		return body, jsonContentType, err
	}
}

// silenceProbe is a probe that uploads a clip of silence to transcribe.
func silenceProbe() ([]byte, string, error) {
	var body bytes.Buffer
	form := multipart.NewWriter(&body)
	if err := form.WriteField("max_completion_tokens", "1"); err != nil {
		return nil, "", err
	}
	clip, err := form.CreateFormFile("file", "silence.wav")
	if err != nil {
		return nil, "", err
	}
	if _, err := clip.Write(silence()); err != nil {
		return nil, "", err
	}
	if err := form.Close(); err != nil {
		return nil, "", err
	}
	return body.Bytes(), form.FormDataContentType(), nil
}

// silence is silenceSeconds of silence as a WAV file: one channel, 16-bit.
func silence() []byte {
	const (
		channels = 1
		data     = silenceSeconds * silenceSampleRate * silenceSampleSize * channels
	)
	clip := make([]byte, 0, wavHeaderBytes+data)
	clip = append(clip, "RIFF"...)
	clip = binary.LittleEndian.AppendUint32(clip, wavHeaderBytes-8+data)
	clip = append(clip, "WAVEfmt "...)
	clip = binary.LittleEndian.AppendUint32(clip, 16)
	clip = binary.LittleEndian.AppendUint16(clip, wavFormatPCM)
	clip = binary.LittleEndian.AppendUint16(clip, channels)
	clip = binary.LittleEndian.AppendUint32(clip, silenceSampleRate)
	clip = binary.LittleEndian.AppendUint32(clip, silenceSampleRate*silenceSampleSize*channels)
	clip = binary.LittleEndian.AppendUint16(clip, silenceSampleSize*channels)
	clip = binary.LittleEndian.AppendUint16(clip, 8*silenceSampleSize)
	clip = append(clip, "data"...)
	clip = binary.LittleEndian.AppendUint32(clip, data)
	return append(clip, make([]byte, data)...)
}

type probeResult int

const (
	probeAnswered probeResult = iota
	probeUnanswered
	// probeRefused is a server that answered that it has no such route.
	probeRefused
)

// stoppedRule decides when a model server that answers no probe has stopped.
type stoppedRule struct {
	probes int
	period time.Duration
	// answered is set by the first answered probe; no server is judged before.
	answered bool
	// unanswered counts probes in a row without answer or work since alive.
	unanswered int
	alive      time.Time
}

// observe takes one probe's outcome and reports whether the server has stopped.
func (r *stoppedRule) observe(now time.Time, answered, worked bool) bool {
	r.answered = r.answered || answered
	if answered || worked || !r.answered {
		r.unanswered, r.alive = 0, now
		return false
	}
	r.unanswered++
	return r.unanswered >= r.probes && now.Sub(r.alive) >= r.period
}

// liveness probes the model server and holds what the probes found.
type liveness struct {
	server modelServer
	// workers issues the token a probe needs; nil in shared mode.
	workers *requestWorkers
	// exits is set when a stopped server ends the container.
	exits    bool
	interval time.Duration
	first    time.Duration
	unprobed time.Duration
	limit    time.Duration
	asks     time.Duration

	// kinds are the probes this server may be asked, in order.
	kinds []probeKind

	mutex sync.Mutex
	rule  stoppedRule
	// kind indexes kinds for the probe the server is asked. Only watch moves it.
	kind int
	// probed is set once a probe was answered; /health fails before and then
	// answers from probes, unless own is set: the probe is then the server's own
	// health answer.
	probed bool
	own    bool
	// open is set when /health is the server's own answer with no probe
	// answered: no probe has a route, or the server has passed its own check
	// since passes for unprobed.
	open   bool
	passes time.Time
	// silent is why /health fails, if it does; told is set once a stop was logged.
	silent string
	told   bool
	// waits is set while probes go unanswered behind an engine that works.
	waits bool
	// work is the counters as last read; blind is set while the page has none.
	work  map[string]float64
	blind bool
}

func newLiveness(server modelServer, workers *requestWorkers, admitted requestPolicy, exit string) (*liveness, error) {
	live := &liveness{
		server:   server,
		workers:  workers,
		kinds:    probesFor(admitted),
		exits:    true,
		interval: probeInterval,
		first:    firstProbeInterval,
		unprobed: unprobedTime,
		limit:    probeTimeLimit,
		asks:     healthTimeLimit,
		rule:     stoppedRule{probes: stoppedProbes, period: stoppedTime},
	}
	switch exit {
	case "", "1":
	case "0":
		live.exits = false
	default:
		return nil, fmt.Errorf("%s must be 0 or 1", livenessExitVariable)
	}
	return live, nil
}

// startLimitFrom reads startLimitVariable's value; none means no limit.
func startLimitFrom(value string) (time.Duration, error) {
	if value == "" {
		return 0, nil
	}
	minutes, err := strconv.Atoi(value)
	if err != nil || minutes < 1 || minutes > startLimitMaxMinutes {
		return 0, fmt.Errorf("%s must be a number of minutes from 1 to %d", startLimitVariable, startLimitMaxMinutes)
	}
	return time.Duration(minutes) * time.Minute, nil
}

// awaitStart asks the model server's own health check at interval until it
// answers, and reports a server that has not answered when limit has passed.
func (l *liveness) awaitStart(ctx context.Context, limit, interval time.Duration, stopped chan<- string) {
	began := time.Now()
	for {
		select {
		case <-ctx.Done():
			return
		case <-time.After(interval):
		}
		if l.started(ctx) {
			log.Printf("liveness: the model server started in %s", time.Since(began).Round(time.Second))
			return
		}
		if time.Since(began) < limit {
			continue
		}
		reason := fmt.Sprintf("the model server has not started in %s (%s)", limit, startLimitVariable)
		if l.exits {
			stopped <- reason
		} else {
			log.Printf("liveness: %s; %s=0 keeps the container running", reason, livenessExitVariable)
		}
		return
	}
}

// started reports whether the model server answers its own health check.
func (l *liveness) started(ctx context.Context) bool {
	limited, cancel := context.WithTimeout(ctx, l.asks)
	defer cancel()
	request, err := http.NewRequestWithContext(limited, http.MethodGet, l.server.upstream.JoinPath(healthPath).String(), nil)
	if err != nil {
		return false
	}
	response, err := http.DefaultClient.Do(request)
	if err != nil {
		return false
	}
	_ = response.Body.Close()
	return response.StatusCode == http.StatusOK
}

// ask sends a probe, moving to the next kind while the server has no route.
func (l *liveness) ask(ctx context.Context) probeResult {
	for {
		result := l.probe(ctx, l.kinds[l.kind])
		l.mutex.Lock()
		settled := l.probed
		l.mutex.Unlock()
		if result != probeRefused || settled || l.kind == len(l.kinds)-1 {
			return result
		}
		l.kind++
	}
}

// probe sends one probe and reports how the request ended.
func (l *liveness) probe(ctx context.Context, kind probeKind) probeResult {
	method, body, contentType := http.MethodGet, []byte(nil), ""
	if kind.body != nil {
		var err error
		if body, contentType, err = kind.body(); err != nil {
			return probeUnanswered
		}
		method = http.MethodPost
	}
	request, err := http.NewRequestWithContext(ctx, method, l.server.upstream.JoinPath(kind.path).String(), bytes.NewReader(body))
	if err != nil {
		return probeUnanswered
	}
	if contentType != "" {
		request.Header.Set("Content-Type", contentType)
	}
	transport := &http.Transport{DisableKeepAlives: true}
	if l.workers != nil && kind.body != nil {
		// A probe takes a worker and a token as a caller's request does.
		transport.DialContext = func(ctx context.Context, _, _ string) (net.Conn, error) { return l.server.connect(ctx) }
		token, forget := l.workers.issued.issue(admission{})
		defer forget()
		request.Header.Set(handoffTokenHeader, token)
	}
	response, err := (&http.Client{Transport: transport}).Do(request)
	if err != nil {
		return probeUnanswered
	}
	defer response.Body.Close()
	// The answer is complete once its body has ended.
	if _, err := io.Copy(io.Discard, io.LimitReader(response.Body, maxBufferBytes)); err != nil {
		return probeUnanswered
	}
	switch response.StatusCode {
	case http.StatusOK:
		return probeAnswered
	case http.StatusNotFound, http.StatusMethodNotAllowed:
		return probeRefused
	}
	return probeUnanswered
}

// readWork reads the engine's work counters from the metrics page, or nil.
func (l *liveness) readWork(ctx context.Context) map[string]float64 {
	request, err := http.NewRequestWithContext(ctx, http.MethodGet, l.server.upstream.JoinPath(metricsPath).String(), nil)
	if err != nil {
		return nil
	}
	response, err := http.DefaultClient.Do(request)
	if err != nil {
		return nil
	}
	defer response.Body.Close()
	page, err := io.ReadAll(io.LimitReader(response.Body, maxBufferBytes))
	if err != nil || response.StatusCode != http.StatusOK {
		return nil
	}
	return parseWork(string(page))
}

// parseWork adds up each counter of workDone over a metrics page's series.
func parseWork(page string) map[string]float64 {
	work := map[string]float64{}
	for line := range strings.Lines(page) {
		line = strings.TrimSpace(line)
		name, _, _ := strings.Cut(line, "{")
		name, _, _ = strings.Cut(name, " ")
		for _, counter := range workDone {
			if name != counter {
				continue
			}
			sample := line[strings.LastIndexByte(line, ' ')+1:]
			if value, err := strconv.ParseFloat(sample, 64); err == nil {
				work[counter] += value
			}
		}
	}
	return work
}

// worked reports whether any counter moved since the last read; it sets blind.
func (l *liveness) worked(work map[string]float64) bool {
	l.mutex.Lock()
	defer l.mutex.Unlock()
	blind := work != nil && len(work) == 0
	if blind && !l.blind {
		log.Print("liveness: the model server's metrics page has none of the engine's counters; without them a busy server cannot be told from a stopped one, so the container is not ended")
	}
	l.blind = blind
	if work == nil {
		return false
	}
	moved := l.work != nil && !maps.Equal(work, l.work)
	l.work = work
	return moved
}

// watch probes the model server until ctx ends or it sends a reason on stopped.
func (l *liveness) watch(ctx context.Context, stopped chan<- string) {
	for {
		l.mutex.Lock()
		wait := l.interval
		if !l.probed && !l.open {
			wait = l.first
		}
		l.mutex.Unlock()
		select {
		case <-ctx.Done():
			return
		case <-time.After(wait):
		}
		began := time.Now()
		limited, cancel := context.WithTimeout(ctx, l.limit)
		// The counters are read beside the probe and get the same time.
		counters := make(chan map[string]float64, 1)
		go func() { counters <- l.readWork(limited) }()
		result := l.ask(limited)
		worked := l.worked(<-counters)
		cancel()
		reason, ended, refused := l.record(time.Now(), began, result, worked)
		if refused {
			log.Printf("liveness: the model server has no route for any probe, so it is not probed and %s stays its own answer", healthPath)
			return
		}
		if ended {
			stopped <- reason
			return
		}
		if result != probeAnswered {
			l.openUnprobed(ctx)
		}
	}
}

// openUnprobed makes /health the server's own answer once that answer has
// passed for l.unprobed and no probe was answered yet.
func (l *liveness) openUnprobed(ctx context.Context) {
	l.mutex.Lock()
	settled := l.probed || l.open
	l.mutex.Unlock()
	if settled {
		return
	}
	passes := l.started(ctx)
	l.mutex.Lock()
	defer l.mutex.Unlock()
	switch {
	case !passes:
		l.passes = time.Time{}
	case l.passes.IsZero():
		l.passes = time.Now()
	case time.Since(l.passes) >= l.unprobed:
		l.open = true
		log.Printf("liveness: the model server has passed its own health check for %s and answered no probe; %s is its own answer until it answers one", l.unprobed, healthPath)
	}
}

// record takes one probe's outcome and returns why the server counts as
// stopped, whether that ends the container, and whether no probe has a route.
func (l *liveness) record(now, began time.Time, result probeResult, worked bool) (reason string, ended, refused bool) {
	l.mutex.Lock()
	defer l.mutex.Unlock()
	if result == probeRefused && !l.probed {
		l.open = true
		return "", false, true
	}
	answered := result == probeAnswered
	if answered && !l.probed {
		l.probed, l.own = true, l.kinds[l.kind].body == nil
		answers := "now answers from such probes"
		if l.own {
			answers = "stays the server's own answer"
		}
		log.Printf("liveness: the model gave %s in %s; %s %s", l.kinds[l.kind].asks, now.Sub(began).Round(time.Millisecond), healthPath, answers)
	}
	stopped := l.rule.observe(now, answered, worked)
	if l.rule.unanswered == 0 {
		waits := l.probed && !answered
		switch {
		case l.silent != "":
			log.Print("liveness: the model server is alive again")
		case waits && !l.waits:
			log.Print("liveness: a probe was not answered while the engine works; the model server is busy, not stopped")
		}
		l.silent, l.told, l.waits = "", false, waits
		return "", false, false
	}
	reason = fmt.Sprintf("the model answered none of %d probes in %s and its engine did no work meanwhile",
		l.rule.unanswered, now.Sub(l.rule.alive).Round(time.Second))
	if l.silent == "" {
		log.Print("liveness: a probe was not answered and the engine has done no work since the one before")
	}
	l.silent = reason
	if stopped && !l.exits && !l.told {
		l.told = true
		log.Printf("liveness: %s; %s=0 keeps the container running", reason, livenessExitVariable)
	}
	return reason, stopped && l.exits && !l.blind, false
}

// health fails /health until a probe was answered and then answers from the
// probes; where the probe is the server's own health answer, with that answer.
func (l *liveness) health(next http.Handler) http.Handler {
	limited := http.TimeoutHandler(next, l.asks, healthLate)
	return http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		reads := request.Method == http.MethodGet || request.Method == http.MethodHead
		if !reads || request.URL.Path != healthPath {
			next.ServeHTTP(writer, request)
			return
		}
		l.mutex.Lock()
		probed, own, open, silent := l.probed, l.own, l.open, l.silent
		l.mutex.Unlock()
		switch {
		case probed && own, !probed && open:
			limited.ServeHTTP(writer, request)
		case !probed:
			http.Error(writer, healthFirst, http.StatusServiceUnavailable)
		case silent != "":
			http.Error(writer, silent, http.StatusServiceUnavailable)
		default:
			writer.WriteHeader(http.StatusOK)
		}
	})
}
