package main

import (
	"bytes"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/gorilla/websocket"

	"github.com/tinfoilsh/inference/sidecar/policy"
)

const (
	diarizationTestModel = "nemotron-3-diarization"
	eventReady           = "ready"
	eventActivity        = "activity"
)

// fakeDiarizer stands in for the model server: it answers each piece of audio
// with one activity event and the end message with a last event.
type fakeDiarizer struct {
	*httptest.Server
	mu       sync.Mutex
	requests []*http.Request
	audio    [][]byte
	texts    []string
	// drops is set for a model server that ends a session without closing it.
	drops atomic.Bool
}

func newFakeDiarizer(t *testing.T) *fakeDiarizer {
	t.Helper()
	fake := &fakeDiarizer{}
	upgrader := websocket.Upgrader{}
	fake.Server = httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		if request.URL.Path != policy.DiarizationPath {
			http.NotFound(writer, request)
			return
		}
		fake.mu.Lock()
		fake.requests = append(fake.requests, request)
		fake.mu.Unlock()
		connection, err := upgrader.Upgrade(writer, request, nil)
		if err != nil {
			return
		}
		defer connection.Close()
		_ = connection.WriteJSON(realtimeEvent{"type": eventReady})
		for {
			kind, message, err := connection.ReadMessage()
			if err != nil {
				return
			}
			fake.mu.Lock()
			if kind == websocket.BinaryMessage {
				fake.audio = append(fake.audio, message)
			} else {
				fake.texts = append(fake.texts, string(message))
			}
			fake.mu.Unlock()
			if fake.drops.Load() {
				return
			}
			if kind == websocket.BinaryMessage {
				_ = connection.WriteJSON(realtimeEvent{"type": eventActivity, "bytes": len(message)})
				continue
			}
			_ = connection.WriteJSON(realtimeEvent{"type": eventDone})
			_ = connection.WriteControl(websocket.CloseMessage,
				websocket.FormatCloseMessage(websocket.CloseNormalClosure, ""), time.Now().Add(realtimeTestTimeout))
			return
		}
	}))
	t.Cleanup(fake.Close)
	return fake
}

func (fake *fakeDiarizer) heard() (audio [][]byte, texts []string) {
	fake.mu.Lock()
	defer fake.mu.Unlock()
	return append([][]byte{}, fake.audio...), append([]string{}, fake.texts...)
}

// diarizationServer puts a strict policy that admits routes in front of fake.
func diarizationServer(t *testing.T, fake *fakeDiarizer, routes ...string) string {
	t.Helper()
	target, err := url.Parse(fake.URL)
	if err != nil {
		t.Fatal(err)
	}
	unreachable := http.HandlerFunc(func(writer http.ResponseWriter, _ *http.Request) {
		t.Error("an upgrade was forwarded instead of served")
		writer.WriteHeader(http.StatusTeapot)
	})
	guarded := newRequestPolicy(routes, modelServer{upstream: target, model: diarizationTestModel}, defaultTestOptions)
	server := httptest.NewServer(withRequestPolicy(unreachable, guarded))
	t.Cleanup(server.Close)
	return "ws" + strings.TrimPrefix(server.URL, "http") + policy.DiarizationPath
}

func diarizationClient(t *testing.T, address string, header http.Header) *websocket.Conn {
	t.Helper()
	client, _, err := websocket.DefaultDialer.Dial(address, header)
	if err != nil {
		t.Fatalf("cannot open the session: %v", err)
	}
	t.Cleanup(func() { client.Close() })
	return client
}

func TestDiarizationPassesAudioUpAndActivityBack(t *testing.T) {
	fake := newFakeDiarizer(t)
	address := diarizationServer(t, fake, policy.RouteDiarization)
	header := http.Header{"Authorization": []string{"Bearer caller-key"}, "Cookie": []string{"session=caller"}}
	client := diarizationClient(t, address+"?latency=0.64s&model=other", header)

	expect(t, client, eventReady)
	audio := ramp(1600)
	if err := client.WriteMessage(websocket.BinaryMessage, audio); err != nil {
		t.Fatal(err)
	}
	if event := expect(t, client, eventActivity); event["bytes"] != float64(len(audio)) {
		t.Errorf("the model server's event came back as %v", event)
	}
	sendEvent(t, client, ` {"type": "end"} `)
	expect(t, client, eventDone)
	if _, _, err := client.ReadMessage(); !websocket.IsCloseError(err, websocket.CloseNormalClosure) {
		t.Errorf("after the model server's last event the session ended with %v, want a normal close", err)
	}

	heard, texts := fake.heard()
	if len(heard) != 1 || !bytes.Equal(heard[0], audio) {
		t.Errorf("the model server heard %d messages, want the client's audio unchanged", len(heard))
	}
	if len(texts) != 1 || texts[0] != `{"type":"end"}` {
		t.Errorf("the model server got the text messages %q, want the end message written again", texts)
	}
	request := fake.requests[0]
	if query := request.URL.RawQuery; query != "latency=0.64s" {
		t.Errorf("the model server was asked with %q, want only the latency", query)
	}
	for _, name := range []string{"Authorization", "Cookie"} {
		if request.Header.Get(name) != "" {
			t.Errorf("the model server received the caller's %s header", name)
		}
	}
}

func TestDiarizationDoesNotEndNormallyWhenTheModelServerDrops(t *testing.T) {
	fake := newFakeDiarizer(t)
	fake.drops.Store(true)
	client := diarizationClient(t, diarizationServer(t, fake, policy.RouteDiarization), nil)
	expect(t, client, eventReady)
	if err := client.WriteMessage(websocket.BinaryMessage, ramp(320)); err != nil {
		t.Fatal(err)
	}
	_ = client.SetReadDeadline(time.Now().Add(realtimeTestTimeout))
	if _, _, err := client.ReadMessage(); !websocket.IsCloseError(err, websocket.CloseInternalServerErr) {
		t.Errorf("after the model server dropped the session it ended with %v, want an error close", err)
	}
}

func TestDiarizationRefusesWhatIsNotAudioOrTheEndMessage(t *testing.T) {
	fake := newFakeDiarizer(t)
	client := diarizationClient(t, diarizationServer(t, fake, policy.RouteDiarization), nil)
	expect(t, client, eventReady)

	for _, refused := range []struct {
		kind    int
		message string
	}{
		{websocket.BinaryMessage, "odd"},
		{websocket.BinaryMessage, ""},
		{websocket.TextMessage, `{"type":"end","latency":"1.04s"}`},
		{websocket.TextMessage, `{"type":"session.update"}`},
		{websocket.TextMessage, `end`},
	} {
		if err := client.WriteMessage(refused.kind, []byte(refused.message)); err != nil {
			t.Fatal(err)
		}
		if code := errorCode(expect(t, client, eventError)); code != "invalid_event" {
			t.Errorf("%q was refused with code %q", refused.message, code)
		}
	}
	if err := client.WriteMessage(websocket.BinaryMessage, ramp(320)); err != nil {
		t.Fatal(err)
	}
	expect(t, client, eventActivity)
	if heard, texts := fake.heard(); len(heard) != 1 || len(texts) != 0 {
		t.Errorf("the model server got %d audio and %d text messages, want only the one accepted", len(heard), len(texts))
	}
}

func TestDiarizationRefusesALatencyTheModelDoesNotHave(t *testing.T) {
	fake := newFakeDiarizer(t)
	address := diarizationServer(t, fake, policy.RouteDiarization)
	_, response, err := websocket.DefaultDialer.Dial(address+"?latency=5s", nil)
	if err == nil || response == nil || response.StatusCode != http.StatusBadRequest {
		t.Fatalf("an unknown latency opened a session or got another answer: %v, %v", err, response)
	}
	if len(fake.requests) != 0 {
		t.Error("the model server was asked for a latency it does not have")
	}
}

func TestDiarizationTurnsAwaySessionsBeyondItsLimit(t *testing.T) {
	fake := newFakeDiarizer(t)
	address := diarizationServer(t, fake, policy.RouteDiarization)
	for range diarizationMaxSessions {
		expect(t, diarizationClient(t, address, nil), eventReady)
	}
	_, response, err := websocket.DefaultDialer.Dial(address, nil)
	if err == nil || response == nil || response.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("a session beyond the limit opened or got another answer: %v, %v", err, response)
	}
}

func TestStrictPolicyServesDiarizationOnlyWithItsRoute(t *testing.T) {
	fake := newFakeDiarizer(t)
	target, _ := url.Parse(fake.URL)
	backend := http.HandlerFunc(func(http.ResponseWriter, *http.Request) {
		t.Error("an upgrade was forwarded")
	})
	for _, test := range []struct {
		routes []string
		opens  bool
	}{
		{[]string{policy.RouteDiarization}, true},
		{[]string{policy.RouteTranscription}, false},
	} {
		guarded := httptest.NewServer(withRequestPolicy(backend, newRequestPolicy(test.routes, modelServer{upstream: target}, defaultTestOptions)))
		address := "ws" + strings.TrimPrefix(guarded.URL, "http") + policy.DiarizationPath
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

func TestRouterServesDiarizationForTheBackendItNames(t *testing.T) {
	fake := newFakeDiarizer(t)
	backends := testBackends(t, diarizationTestModel+"="+fake.URL)
	guardBackends(backends, map[string][]string{diarizationTestModel: {policy.RouteDiarization}}, defaultTestOptions, nil)
	server := httptest.NewServer(newRouter(backends, nil, subdomainTestDomain))
	defer server.Close()

	address := "ws" + strings.TrimPrefix(server.URL, "http") + policy.DiarizationPath
	for _, header := range []http.Header{
		{forwardedHostHeader: []string{diarizationTestModel + "." + subdomainTestDomain}},
		{modelHeader: []string{diarizationTestModel}},
	} {
		client := diarizationClient(t, address, header)
		expect(t, client, eventReady)
		if err := client.WriteMessage(websocket.BinaryMessage, ramp(320)); err != nil {
			t.Fatal(err)
		}
		expect(t, client, eventActivity)
	}
}
