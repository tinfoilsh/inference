package main

import (
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/gorilla/websocket"

	"github.com/tinfoilsh/inference/sidecar/policy"
)

const (
	realtimeTestModel   = "voxtral-mini-4b-realtime"
	realtimeTestTimeout = 5 * time.Second
)

// fakeModelServer answers a final commit with the turn's count of audio bytes.
type fakeModelServer struct {
	*httptest.Server

	mu          sync.Mutex
	connections int
	headers     []http.Header
	events      []realtimeEvent
}

func newFakeModelServer(t *testing.T) *fakeModelServer {
	t.Helper()
	fake := &fakeModelServer{}
	upgrader := websocket.Upgrader{}
	fake.Server = httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		fake.mu.Lock()
		fake.connections++
		fake.headers = append(fake.headers, request.Header.Clone())
		fake.mu.Unlock()
		connection, err := upgrader.Upgrade(writer, request, nil)
		if err != nil {
			return
		}
		defer connection.Close()
		_ = connection.WriteJSON(realtimeEvent{"type": eventSessionCreated, "id": "sess-test", "created": 1})
		heard := 0
		for {
			var event realtimeEvent
			if err := connection.ReadJSON(&event); err != nil {
				return
			}
			fake.mu.Lock()
			fake.events = append(fake.events, event)
			fake.mu.Unlock()
			switch event["type"] {
			case eventSessionUpdate:
			case eventAudioAppend:
				encoded, _ := event["audio"].(string)
				audio, err := base64.StdEncoding.DecodeString(encoded)
				if err != nil || encoded == "bad" {
					_ = connection.WriteJSON(realtimeEvent{"type": eventError, "error": "Invalid audio data", "code": "invalid_audio"})
					continue
				}
				heard += len(audio)
				_ = connection.WriteJSON(realtimeEvent{"type": eventDelta, "delta": "word "})
			case eventAudioCommit:
				if final, _ := event["final"].(bool); final {
					_ = connection.WriteJSON(realtimeEvent{
						"type":  eventDone,
						"text":  fmt.Sprintf(" heard %d bytes ", heard),
						"usage": realtimeEvent{"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
					})
					heard = 0
				}
			default:
				_ = connection.WriteJSON(realtimeEvent{"type": eventError, "error": "Unknown event type", "code": "unknown_event"})
			}
		}
	}))
	t.Cleanup(fake.Close)
	return fake
}

func (fake *fakeModelServer) received(kind string) []realtimeEvent {
	fake.mu.Lock()
	defer fake.mu.Unlock()
	var matching []realtimeEvent
	for _, event := range fake.events {
		if event["type"] == kind {
			matching = append(matching, event)
		}
	}
	return matching
}

func testRealtimeLimits() realtimeLimits {
	limits := defaultRealtimeLimits
	limits.done = realtimeTestTimeout
	return limits
}

// realtimeClient opens a session through a strict policy that admits realtime.
func realtimeClient(t *testing.T, upstream string, limits realtimeLimits, query string, header http.Header) (*websocket.Conn, *http.Response) {
	t.Helper()
	target, err := url.Parse(upstream)
	if err != nil {
		t.Fatal(err)
	}
	guarded := requestPolicy{enabled: true, refusals: newRefusalCounters(), realtime: newRealtimeGateway(target, realtimeTestModel, limits)}
	unreachable := http.HandlerFunc(func(writer http.ResponseWriter, _ *http.Request) {
		t.Error("a realtime request was forwarded instead of served")
		writer.WriteHeader(http.StatusTeapot)
	})
	server := httptest.NewServer(withRequestPolicy(unreachable, guarded))
	t.Cleanup(server.Close)
	address := "ws" + strings.TrimPrefix(server.URL, "http") + policy.RealtimePath + query
	client, response, err := websocket.DefaultDialer.Dial(address, header)
	if err != nil {
		t.Fatalf("cannot open the session: %v", err)
	}
	t.Cleanup(func() { client.Close() })
	return client, response
}

func sendEvent(t *testing.T, client *websocket.Conn, event string) {
	t.Helper()
	if err := client.WriteMessage(websocket.TextMessage, []byte(event)); err != nil {
		t.Fatalf("cannot send %s: %v", event, err)
	}
}

func expect(t *testing.T, client *websocket.Conn, kind string) realtimeEvent {
	t.Helper()
	var event realtimeEvent
	_ = client.SetReadDeadline(time.Now().Add(realtimeTestTimeout))
	if err := client.ReadJSON(&event); err != nil {
		t.Fatalf("waiting for %s: %v", kind, err)
	}
	if event["type"] != kind {
		t.Fatalf("got %v, want an event of type %s", event, kind)
	}
	return event
}

func errorCode(event realtimeEvent) string {
	if details, ok := event["error"].(map[string]any); ok {
		code, _ := details["code"].(string)
		return code
	}
	code, _ := event["code"].(string)
	return code
}

func appendEvent(audio []byte) string {
	return `{"type":"input_audio_buffer.append","audio":"` + base64.StdEncoding.EncodeToString(audio) + `"}`
}

func sessionRate(t *testing.T, event realtimeEvent) float64 {
	t.Helper()
	var session struct {
		Session struct {
			Audio struct {
				Input struct {
					Format struct {
						Rate float64 `json:"rate"`
					} `json:"format"`
					Transcription struct {
						Model string `json:"model"`
					} `json:"transcription"`
				} `json:"input"`
			} `json:"audio"`
		} `json:"session"`
	}
	encoded, _ := json.Marshal(event)
	if err := json.Unmarshal(encoded, &session); err != nil {
		t.Fatal(err)
	}
	if model := session.Session.Audio.Input.Transcription.Model; model != realtimeTestModel {
		t.Errorf("the session names model %q, want %q", model, realtimeTestModel)
	}
	return session.Session.Audio.Input.Format.Rate
}

func TestRealtimeTranslatesTheOpenAIDialect(t *testing.T) {
	fake := newFakeModelServer(t)
	header := http.Header{
		"Authorization":   []string{"Bearer customer-key"},
		subprotocolHeader: []string{"openai-insecure-api-key.sk-secret, realtime"},
	}
	client, response := realtimeClient(t, fake.URL, testRealtimeLimits(), "?intent=transcription", header)
	if echoed := response.Header.Get(subprotocolHeader); echoed != realtimeSubprotocol {
		t.Errorf("echoed subprotocol %q, want %q", echoed, realtimeSubprotocol)
	}
	if rate := sessionRate(t, expect(t, client, eventSessionCreated)); rate != defaultClientRate {
		t.Errorf("a new session declares %v Hz, want %d", rate, defaultClientRate)
	}

	sendEvent(t, client, `{"type":"session.update","session":{"type":"transcription","audio":{"input":{"format":{"type":"audio/pcm","rate":48000},"turn_detection":{"type":"server_vad"}}}}}`)
	if rate := sessionRate(t, expect(t, client, eventSessionUpdated)); rate != 48000 {
		t.Errorf("the updated session declares %v Hz, want 48000", rate)
	}

	const samples = 4800
	for turn, item := range []string{"item_000", "item_001"} {
		sendEvent(t, client, appendEvent(ramp(samples)))
		if delta := expect(t, client, eventItemDelta); delta["item_id"] != item || delta["delta"] != "word " {
			t.Errorf("turn %d: unexpected delta %v", turn, delta)
		}
		sendEvent(t, client, `{"type":"input_audio_buffer.commit"}`)
		if committed := expect(t, client, eventAudioCommitted); committed["item_id"] != item {
			t.Errorf("turn %d: committed %v, want item %s", turn, committed, item)
		}
		completed := expect(t, client, eventItemCompleted)
		heard := 0
		if _, err := fmt.Sscanf(completed["transcript"].(string), "heard %d bytes", &heard); err != nil {
			t.Fatalf("turn %d: unexpected transcript %q", turn, completed["transcript"])
		}
		// 48 kHz down to the model server's 16 kHz.
		if want := samples / 3 * pcmSampleBytes; heard < want-pcmSampleBytes || heard > want+pcmSampleBytes {
			t.Errorf("turn %d: the model server heard %d bytes, want about %d", turn, heard, want)
		}
		if completed["item_id"] != item {
			t.Errorf("turn %d: completed %v, want item %s", turn, completed, item)
		}
	}

	fake.mu.Lock()
	defer fake.mu.Unlock()
	if fake.connections != 2 {
		t.Errorf("the model server saw %d connections, want one per turn", fake.connections)
	}
	for _, seen := range fake.headers {
		for _, name := range []string{"Authorization", subprotocolHeader} {
			if value := seen.Get(name); value != "" {
				t.Errorf("%s reached the model server: %q", name, value)
			}
		}
	}
	for _, event := range fake.events {
		if event["type"] == eventSessionUpdate && event["model"] != realtimeTestModel {
			t.Errorf("the model server was asked for model %v", event["model"])
		}
	}
}

func TestRealtimeAcceptsOnlyListedInputFormats(t *testing.T) {
	fake := newFakeModelServer(t)
	client, _ := realtimeClient(t, fake.URL, testRealtimeLimits(), "?intent=transcription", nil)
	expect(t, client, eventSessionCreated)

	format := func(settings string) string {
		return `{"type":"session.update","session":{"audio":{"input":{"format":` + settings + `}}}}`
	}
	refused := map[string]struct{ event, code string }{
		"fractional rate":   {format(`{"type":"audio/pcm","rate":0.5}`), "unsupported_sample_rate"},
		"rate of one":       {format(`{"type":"audio/pcm","rate":1}`), "unsupported_sample_rate"},
		"enormous rate":     {format(`{"type":"audio/pcm","rate":1e300}`), "unsupported_sample_rate"},
		"negative rate":     {format(`{"type":"audio/pcm","rate":-24000}`), "unsupported_sample_rate"},
		"rate as a string":  {format(`{"type":"audio/pcm","rate":"24000"}`), "unsupported_sample_rate"},
		"rate off the list": {format(`{"type":"audio/pcm","rate":24001}`), "unsupported_sample_rate"},
		"null rate":         {format(`{"type":"audio/pcm","rate":null}`), "unsupported_sample_rate"},
		"compressed audio":  {format(`{"type":"audio/pcmu"}`), "unsupported_audio_format"},
		"older format name": {`{"type":"session.update","session":{"input_audio_format":"g711_ulaw"}}`, "unsupported_audio_format"},
	}
	for name, test := range refused {
		sendEvent(t, client, test.event)
		if code := errorCode(expect(t, client, eventError)); code != test.code {
			t.Errorf("%s: error code %q, want %q", name, code, test.code)
		}
	}

	// The session still works, at the rate it had.
	sendEvent(t, client, `{"type":"session.update","session":{"input_audio_format":"pcm16"}}`)
	if rate := sessionRate(t, expect(t, client, eventSessionUpdated)); rate != defaultClientRate {
		t.Errorf("after refused updates the session declares %v Hz, want %d", rate, defaultClientRate)
	}
	sendEvent(t, client, appendEvent(ramp(2400)))
	expect(t, client, eventItemDelta)
}

func TestRealtimeReportsWhatItCannotDo(t *testing.T) {
	fake := newFakeModelServer(t)
	client, _ := realtimeClient(t, fake.URL, testRealtimeLimits(), "?intent=transcription", nil)
	expect(t, client, eventSessionCreated)

	sendEvent(t, client, `{"type":"input_audio_buffer.commit"}`)
	if code := errorCode(expect(t, client, eventError)); code != "input_audio_buffer_commit_empty" {
		t.Errorf("a commit without audio: error code %q", code)
	}
	sendEvent(t, client, `{"type":"input_audio_buffer.append","audio":"not base64!"}`)
	if code := errorCode(expect(t, client, eventError)); code != "invalid_audio" {
		t.Errorf("audio that is not base64: error code %q", code)
	}
	for name, message := range map[string]string{
		"not JSON":      `hello`,
		"repeated key":  `{"type":"input_audio_buffer.clear","type":"input_audio_buffer.commit"}`,
		"not an object": `["input_audio_buffer.commit"]`,
	} {
		sendEvent(t, client, message)
		if code := errorCode(expect(t, client, eventError)); code != "invalid_json" {
			t.Errorf("%s: error code %q", name, code)
		}
	}
	sendEvent(t, client, `{"type":"response.create"}`)
	sendEvent(t, client, appendEvent(ramp(2400)))
	expect(t, client, eventItemDelta)
	sendEvent(t, client, `{"type":"input_audio_buffer.clear"}`)
	expect(t, client, eventAudioCleared)
	sendEvent(t, client, `{"type":"input_audio_buffer.commit"}`)
	if code := errorCode(expect(t, client, eventError)); code != "input_audio_buffer_commit_empty" {
		t.Errorf("a commit after a clear: error code %q", code)
	}
	if len(fake.received(eventAudioAppend)) != 1 {
		t.Errorf("the model server saw %d audio events, want 1", len(fake.received(eventAudioAppend)))
	}
}

func TestRealtimeReportsAnUnreachableModelServer(t *testing.T) {
	closed := httptest.NewServer(http.NotFoundHandler())
	closed.Close()
	for _, query := range []string{"?intent=transcription", ""} {
		client, _ := realtimeClient(t, closed.URL, testRealtimeLimits(), query, nil)
		if query != "" {
			expect(t, client, eventSessionCreated)
			sendEvent(t, client, appendEvent(ramp(2400)))
		}
		if code := errorCode(expect(t, client, eventError)); code != "backend_unavailable" {
			t.Errorf("query %q: error code %q", query, code)
		}
	}
}

func TestRealtimeBoundsMessagesAndTurns(t *testing.T) {
	fake := newFakeModelServer(t)
	limits := testRealtimeLimits()
	limits.messageBytes = 8 << 10
	limits.turnBytes = 4000

	for _, query := range []string{"?intent=transcription", ""} {
		client, _ := realtimeClient(t, fake.URL, limits, query, nil)
		expect(t, client, eventSessionCreated)
		sendEvent(t, client, `{"type":"session.update","model":"`+realtimeTestModel+`","session":{"input_audio_format":"pcm16"}}`)
		if query != "" {
			expect(t, client, eventSessionUpdated)
		}
		before := len(fake.received(eventAudioAppend))
		// 3,000 bytes at 24 kHz become 2,000 at 16 kHz; relayed audio is
		// counted as sent.
		chunk := ramp(1500)
		if query == "" {
			chunk = ramp(1000)
		}
		delta := eventDelta
		if query != "" {
			delta = eventItemDelta
		}
		for range 2 {
			sendEvent(t, client, appendEvent(chunk))
			expect(t, client, delta)
		}
		sendEvent(t, client, appendEvent(chunk))
		if code := errorCode(expect(t, client, eventError)); code != "input_audio_buffer_full" && code != "invalid_event" {
			t.Errorf("query %q: audio past the turn limit: error code %q", query, code)
		}
		if passed := len(fake.received(eventAudioAppend)) - before; passed != 2 {
			t.Errorf("query %q: %d audio events reached the model server, want 2", query, passed)
		}

		sendEvent(t, client, appendEvent(make([]byte, limits.messageBytes)))
		_ = client.SetReadDeadline(time.Now().Add(realtimeTestTimeout))
		var closeError *websocket.CloseError
		if _, _, err := client.ReadMessage(); !errors.As(err, &closeError) || closeError.Code != websocket.CloseMessageTooBig {
			t.Errorf("query %q: an oversized message ended with %v, want a too-big close", query, err)
		}
	}
}

func TestRealtimeRelaysTheModelServerDialect(t *testing.T) {
	fake := newFakeModelServer(t)
	header := http.Header{
		"Authorization":   []string{"Bearer customer-key"},
		subprotocolHeader: []string{"realtime, openai-insecure-api-key.sk-secret"},
	}
	client, response := realtimeClient(t, fake.URL, testRealtimeLimits(), "?model="+realtimeTestModel, header)
	if echoed := response.Header.Get(subprotocolHeader); echoed != realtimeSubprotocol {
		t.Errorf("echoed subprotocol %q, want %q", echoed, realtimeSubprotocol)
	}
	if created := expect(t, client, eventSessionCreated); created["id"] != "sess-test" {
		t.Errorf("the model server's own session event must be relayed, got %v", created)
	}

	sendEvent(t, client, `{"type":"session.update","model":"`+realtimeTestModel+`","request_id":"chosen","extra":{"a":1}}`)
	sendEvent(t, client, `{"type":"input_audio_buffer.commit"}`)
	audio := ramp(1600)
	sendEvent(t, client, appendEvent(audio))
	if delta := expect(t, client, eventDelta); delta["delta"] != "word " {
		t.Errorf("unexpected delta %v", delta)
	}

	refused := map[string]string{
		"unknown event":         `{"type":"session.close"}`,
		"update without model":  `{"type":"session.update"}`,
		"audio of another type": `{"type":"input_audio_buffer.append","audio":["AAAA"]}`,
		"empty audio":           `{"type":"input_audio_buffer.append","audio":""}`,
		"final as a number":     `{"type":"input_audio_buffer.commit","final":1}`,
	}
	for name, event := range refused {
		sendEvent(t, client, event)
		if code := errorCode(expect(t, client, eventError)); code != "invalid_event" {
			t.Errorf("%s: error code %q", name, code)
		}
	}
	sendEvent(t, client, `{"type":"input_audio_buffer.append","audio":"bad"}`)
	if code := errorCode(expect(t, client, eventError)); code != "invalid_event" {
		t.Errorf("audio that is not base64: error code %q", code)
	}

	sendEvent(t, client, `{"type":"input_audio_buffer.commit","final":true}`)
	done := expect(t, client, eventDone)
	if want := fmt.Sprintf(" heard %d bytes ", len(audio)); done["text"] != want {
		t.Errorf("final text %q, want %q", done["text"], want)
	}
	if _, reported := done["usage"].(map[string]any); !reported {
		t.Errorf("the model server's usage must be relayed, got %v", done)
	}

	fake.mu.Lock()
	defer fake.mu.Unlock()
	if len(fake.events) != 4 {
		t.Fatalf("the model server saw %d events, want the 4 that were valid: %v", len(fake.events), fake.events)
	}
	if update := fake.events[0]; len(update) != 2 || update["model"] != realtimeTestModel {
		t.Errorf("a session update must carry only its model, got %v", update)
	}
	for _, name := range []string{"Authorization", subprotocolHeader} {
		if value := fake.headers[0].Get(name); value != "" {
			t.Errorf("%s reached the model server: %q", name, value)
		}
	}
}

func TestRealtimeEndsIdleSessions(t *testing.T) {
	fake := newFakeModelServer(t)
	limits := testRealtimeLimits()
	limits.idle = 2 * time.Second
	limits.turnIdle = 100 * time.Millisecond

	client, _ := realtimeClient(t, fake.URL, limits, "?intent=transcription", nil)
	expect(t, client, eventSessionCreated)
	sendEvent(t, client, appendEvent(ramp(2400)))
	expect(t, client, eventItemDelta)
	started := time.Now()
	_ = client.SetReadDeadline(started.Add(realtimeTestTimeout))
	if _, _, err := client.ReadMessage(); err == nil {
		t.Fatal("a session with an idle turn stayed open")
	}
	if waited := time.Since(started); waited >= limits.idle {
		t.Errorf("an idle turn was closed after %v, want about %v", waited, limits.turnIdle)
	}
	// The model server reads the last event after the client sees the session end.
	deadline := time.Now().Add(realtimeTestTimeout)
	for {
		commits := fake.received(eventAudioCommit)
		if len(commits) == 2 && commits[1]["final"] == true {
			return
		}
		if time.Now().After(deadline) {
			t.Fatalf("the model server must get a final commit when the session ends, got %v", commits)
		}
		time.Sleep(10 * time.Millisecond)
	}
}

func TestRealtimeLimitsOpenSessions(t *testing.T) {
	fake := newFakeModelServer(t)
	target, _ := url.Parse(fake.URL)
	gateway := newRealtimeGateway(target, realtimeTestModel, testRealtimeLimits())
	gateway.sessions = make(chan struct{}, 1)
	server := httptest.NewServer(gateway)
	defer server.Close()
	address := "ws" + strings.TrimPrefix(server.URL, "http") + policy.RealtimePath

	first, _, err := websocket.DefaultDialer.Dial(address, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer first.Close()
	expect(t, first, eventSessionCreated)
	if _, response, err := websocket.DefaultDialer.Dial(address, nil); err == nil || response == nil || response.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("a session past the limit: %v, %v; want a 503", response, err)
	}
	first.Close()
	deadline := time.Now().Add(realtimeTestTimeout)
	for {
		second, _, err := websocket.DefaultDialer.Dial(address, nil)
		if err == nil {
			second.Close()
			return
		}
		if time.Now().After(deadline) {
			t.Fatalf("a closed session did not free its place: %v", err)
		}
		time.Sleep(10 * time.Millisecond)
	}
}

func TestStrictPolicyServesRealtimeOnlyWithItsRoute(t *testing.T) {
	fake := newFakeModelServer(t)
	target, _ := url.Parse(fake.URL)
	server := modelServer{upstream: target, model: realtimeTestModel}
	backend := http.HandlerFunc(func(http.ResponseWriter, *http.Request) {
		t.Error("an upgrade was forwarded")
	})
	for _, test := range []struct {
		routes []string
		opens  bool
	}{
		{[]string{policy.RouteRealtime}, true},
		{[]string{policy.RouteChat}, false},
	} {
		guarded := httptest.NewServer(withRequestPolicy(backend, newRequestPolicy(test.routes, server, defaultTestOptions)))
		address := "ws" + strings.TrimPrefix(guarded.URL, "http") + policy.RealtimePath
		client, _, err := websocket.DefaultDialer.Dial(address, nil)
		if opened := err == nil; opened != test.opens {
			t.Errorf("routes %v: session opened = %v, want %v", test.routes, opened, test.opens)
		}
		if client != nil {
			client.Close()
		}
		guarded.Close()
	}
}

func TestRouterServesRealtimeForTheBackendItNames(t *testing.T) {
	fake := newFakeModelServer(t)
	backends := testBackends(t, realtimeTestModel+"="+fake.URL)
	guardBackends(backends, map[string][]string{realtimeTestModel: {policy.RouteRealtime}}, defaultTestOptions, nil)
	server := httptest.NewServer(newRouter(backends, nil, subdomainTestDomain))
	defer server.Close()

	address := "ws" + strings.TrimPrefix(server.URL, "http") + policy.RealtimePath + "?intent=transcription"
	header := http.Header{forwardedHostHeader: []string{realtimeTestModel + "." + subdomainTestDomain}}
	client, _, err := websocket.DefaultDialer.Dial(address, header)
	if err != nil {
		t.Fatal(err)
	}
	defer client.Close()
	sessionRate(t, expect(t, client, eventSessionCreated))
	sendEvent(t, client, appendEvent(ramp(2400)))
	expect(t, client, eventItemDelta)
	updates := fake.received(eventSessionUpdate)
	if len(updates) != 1 || updates[0]["model"] != realtimeTestModel {
		t.Errorf("the model server must be asked for the backend's model, got %v", updates)
	}
}

func TestRealtimeRouteNeedsAServedModelAtStart(t *testing.T) {
	settings := policy.Settings{Policy: policy.PolicyStrict, Routes: policy.RouteRealtime}
	if _, err := selectPolicy(settings, modelServer{}); err == nil {
		t.Error("a model container with no served model name started the realtime route")
	}
	if selected, err := selectPolicy(settings, modelServer{model: realtimeTestModel}); err != nil || selected.realtime == nil {
		t.Errorf("the realtime route did not start: %v", err)
	}
}
