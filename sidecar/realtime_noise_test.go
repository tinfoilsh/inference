package main

import (
	"bytes"
	"crypto/ecdh"
	"crypto/ed25519"
	"crypto/rand"
	"crypto/x509"
	"encoding/json"
	"encoding/pem"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/flynn/noise"
	"github.com/gorilla/websocket"

	"github.com/tinfoilsh/inference/sidecar/policy"
)

func newSessionKey(t *testing.T) (*noise.DHKey, *ecdh.PrivateKey) {
	t.Helper()
	private, err := ecdh.X25519().GenerateKey(rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	return &noise.DHKey{Private: private.Bytes(), Public: private.PublicKey().Bytes()}, private
}

func writeKeyFile(t *testing.T, private any) string {
	t.Helper()
	encoded, err := x509.MarshalPKCS8PrivateKey(private)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "private_key.pem")
	if err := os.WriteFile(path, pem.EncodeToMemory(&pem.Block{Type: "PRIVATE KEY", Bytes: encoded}), 0o400); err != nil {
		t.Fatal(err)
	}
	return path
}

// noiseGateway returns the address of a realtime gateway; key may be nil.
func noiseGateway(t *testing.T, upstream string, limits realtimeLimits, key *noise.DHKey) string {
	t.Helper()
	target, err := url.Parse(upstream)
	if err != nil {
		t.Fatal(err)
	}
	gateway := newRealtimeGateway(target, realtimeTestModel, limits)
	gateway.sessionKey = key
	guarded := requestPolicy{enabled: true, refusals: newRefusalCounters(), realtime: gateway}
	server := httptest.NewServer(withRequestPolicy(http.NotFoundHandler(), guarded))
	t.Cleanup(server.Close)
	return "ws" + strings.TrimPrefix(server.URL, "http") + policy.RealtimePath
}

func dialOffering(t *testing.T, address string, offered ...string) (*websocket.Conn, *http.Response) {
	t.Helper()
	dialer := websocket.Dialer{Subprotocols: offered}
	socket, response, err := dialer.Dial(address, nil)
	if err != nil {
		t.Fatalf("cannot open the session: %v", err)
	}
	t.Cleanup(func() { socket.Close() })
	return socket, response
}

type noiseClient struct {
	socket        *websocket.Conn
	send, receive *noise.CipherState
}

func shakeHands(t *testing.T, socket *websocket.Conn, serverKey []byte) (*noiseClient, error) {
	t.Helper()
	handshake, err := noise.NewHandshakeState(noise.Config{
		CipherSuite: noise.NewCipherSuite(noise.DH25519, noise.CipherChaChaPoly, noise.HashBLAKE2s),
		Pattern:     noise.HandshakeNK,
		Initiator:   true,
		Prologue:    []byte("tinfoil realtime session v1"),
		PeerStatic:  serverKey,
	})
	if err != nil {
		t.Fatal(err)
	}
	first, _, _, err := handshake.WriteMessage(nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if err := socket.WriteMessage(websocket.BinaryMessage, first); err != nil {
		t.Fatal(err)
	}
	_ = socket.SetReadDeadline(time.Now().Add(realtimeTestTimeout))
	_, second, err := socket.ReadMessage()
	if err != nil {
		return nil, err
	}
	_, send, receive, err := handshake.ReadMessage(nil, second)
	if err != nil {
		return nil, err
	}
	return &noiseClient{socket: socket, send: send, receive: receive}, nil
}

func (c *noiseClient) sendFrame(t *testing.T, flag byte, data []byte) {
	t.Helper()
	message, err := c.send.Encrypt(nil, nil, append([]byte{flag}, data...))
	if err != nil {
		t.Fatal(err)
	}
	if err := c.socket.WriteMessage(websocket.BinaryMessage, message); err != nil {
		t.Fatal(err)
	}
}

func (c *noiseClient) sendEvent(t *testing.T, event string) {
	t.Helper()
	data := []byte(event)
	for len(data) > noiseFrameBytes {
		c.sendFrame(t, 0, data[:noiseFrameBytes])
		data = data[noiseFrameBytes:]
	}
	c.sendFrame(t, 1, data)
}

// read returns the next event and the WebSocket messages that carried it.
func (c *noiseClient) read() (event []byte, wire [][]byte, err error) {
	for {
		_ = c.socket.SetReadDeadline(time.Now().Add(realtimeTestTimeout))
		kind, message, err := c.socket.ReadMessage()
		if err != nil {
			return nil, wire, err
		}
		if kind != websocket.BinaryMessage {
			return nil, wire, fmt.Errorf("a message of kind %d inside the channel", kind)
		}
		wire = append(wire, message)
		frame, err := c.receive.Decrypt(nil, nil, message)
		if err != nil {
			return nil, wire, err
		}
		if len(frame) == 0 || frame[0] > 1 {
			return nil, wire, errors.New("a frame without a flag")
		}
		event = append(event, frame[1:]...)
		if frame[0] == 1 {
			return event, wire, nil
		}
	}
}

func (c *noiseClient) expect(t *testing.T, kind string) realtimeEvent {
	t.Helper()
	encoded, wire, err := c.read()
	if err != nil {
		t.Fatalf("waiting for %s: %v", kind, err)
	}
	for _, message := range wire {
		if bytes.Contains(message, []byte(kind)) {
			t.Fatalf("the event %s crossed the wire in the clear", kind)
		}
	}
	var event realtimeEvent
	if err := json.Unmarshal(encoded, &event); err != nil || event["type"] != kind {
		t.Fatalf("got %s (%v), want an event of type %s", encoded, err, kind)
	}
	return event
}

func (c *noiseClient) expectEnd(t *testing.T, why string) {
	t.Helper()
	for {
		if _, _, err := c.read(); err != nil {
			var closed *websocket.CloseError
			var timeout interface{ Timeout() bool }
			if errors.As(err, &timeout) && timeout.Timeout() && !errors.As(err, &closed) {
				t.Fatalf("%s: the session stayed open", why)
			}
			return
		}
	}
}

func TestRealtimeSessionInsideANoiseChannel(t *testing.T) {
	fake := newFakeModelServer(t)
	key, _ := newSessionKey(t)
	address := noiseGateway(t, fake.URL, testRealtimeLimits(), key)
	socket, response := dialOffering(t, address+"?intent=transcription", "realtime", noiseSubprotocol, "openai-insecure-api-key.sk-secret")
	if echoed := response.Header.Get(subprotocolHeader); echoed != noiseSubprotocol {
		t.Fatalf("echoed subprotocol %q, want %q", echoed, noiseSubprotocol)
	}
	client, err := shakeHands(t, socket, key.Public)
	if err != nil {
		t.Fatalf("the handshake failed: %v", err)
	}
	if rate := sessionRate(t, client.expect(t, eventSessionCreated)); rate != defaultClientRate {
		t.Errorf("a new session declares %v Hz, want %d", rate, defaultClientRate)
	}

	const samples = 2400
	client.sendEvent(t, appendEvent(ramp(samples)))
	if delta := client.expect(t, eventItemDelta); delta["delta"] != "word " {
		t.Errorf("unexpected delta %v", delta)
	}
	client.sendEvent(t, `{"type":"input_audio_buffer.commit"}`)
	client.expect(t, eventAudioCommitted)
	completed := client.expect(t, eventItemCompleted)
	heard := 0
	if _, err := fmt.Sscanf(completed["transcript"].(string), "heard %d bytes", &heard); err != nil {
		t.Fatalf("unexpected transcript %q", completed["transcript"])
	}
	// 24 kHz down to the model server's 16 kHz.
	if want := samples * 2 / 3 * pcmSampleBytes; heard < want-pcmSampleBytes || heard > want+pcmSampleBytes {
		t.Errorf("the model server heard %d bytes, want about %d", heard, want)
	}

	client.sendEvent(t, "not json")
	if code := errorCode(client.expect(t, eventError)); code != "invalid_json" {
		t.Errorf("error code %q, want invalid_json", code)
	}
}

func TestNoiseChannelCarriesEventsLongerThanOneMessage(t *testing.T) {
	fake := newFakeModelServer(t)
	key, _ := newSessionKey(t)
	address := noiseGateway(t, fake.URL, testRealtimeLimits(), key)
	socket, _ := dialOffering(t, address+"?model="+realtimeTestModel, noiseSubprotocol)
	client, err := shakeHands(t, socket, key.Public)
	if err != nil {
		t.Fatalf("the handshake failed: %v", err)
	}
	client.expect(t, eventSessionCreated)

	audio := ramp(60000)
	event := appendEvent(audio)
	if len(event) <= 2*noiseFrameBytes {
		t.Fatalf("the event is %d bytes, too short for this test", len(event))
	}
	client.sendEvent(t, event)
	client.expect(t, eventDelta)
	sent := fake.received(eventAudioAppend)
	if len(sent) != 1 || sent[0]["audio"] != strings.TrimSuffix(strings.SplitN(event, `"audio":"`, 2)[1], `"}`) {
		t.Errorf("the model server got %d append events, or not the audio that was sent", len(sent))
	}

	// One byte more than three full transport messages, from the gateway's end.
	long := append(bytes.Repeat([]byte("e"), 3*noiseFrameBytes), 'e')
	upgrader := websocket.Upgrader{}
	server := httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		accepted, err := upgrader.Upgrade(writer, request, nil)
		if err != nil {
			return
		}
		defer accepted.Close()
		channel, err := acceptNoise(accepted, *key, testRealtimeLimits())
		if err != nil {
			t.Errorf("the handshake failed: %v", err)
			return
		}
		if err := channel.WriteMessage(websocket.TextMessage, long); err != nil {
			t.Errorf("cannot write a long event: %v", err)
		}
		if err := channel.WriteJSON(realtimeEvent{"type": eventDone}); err != nil {
			t.Errorf("cannot write an event: %v", err)
		}
	}))
	defer server.Close()
	direct, _ := dialOffering(t, "ws"+strings.TrimPrefix(server.URL, "http"))
	reader, err := shakeHands(t, direct, key.Public)
	if err != nil {
		t.Fatalf("the handshake failed: %v", err)
	}
	received, wire, err := reader.read()
	if err != nil || !bytes.Equal(received, long) || len(wire) != 4 {
		t.Errorf("got %d bytes in %d messages (%v), want %d bytes in 4", len(received), len(wire), err, len(long))
	}
	for _, message := range wire {
		if len(message) > noise.MaxMsgLen {
			t.Errorf("a transport message of %d bytes", len(message))
		}
	}
	reader.expect(t, eventDone)
}

func TestNoiseSessionNeedsTheGatewaysKey(t *testing.T) {
	fake := newFakeModelServer(t)
	key, _ := newSessionKey(t)
	other, _ := newSessionKey(t)
	address := noiseGateway(t, fake.URL, testRealtimeLimits(), key)

	socket, _ := dialOffering(t, address, noiseSubprotocol)
	if _, err := shakeHands(t, socket, other.Public); !websocket.IsCloseError(err, websocket.ClosePolicyViolation) {
		t.Errorf("a handshake to another key ended with %v, want a policy violation", err)
	}

	socket, _ = dialOffering(t, address, noiseSubprotocol)
	if err := socket.WriteMessage(websocket.TextMessage, []byte(`{"type":"session.update"}`)); err != nil {
		t.Fatal(err)
	}
	_ = socket.SetReadDeadline(time.Now().Add(realtimeTestTimeout))
	if _, _, err := socket.ReadMessage(); !websocket.IsCloseError(err, websocket.ClosePolicyViolation) {
		t.Errorf("an event in place of the handshake ended with %v, want a policy violation", err)
	}
	if connections := func() int { fake.mu.Lock(); defer fake.mu.Unlock(); return fake.connections }(); connections != 0 {
		t.Errorf("the model server saw %d connections before any handshake", connections)
	}
}

func TestNoiseHandshakeHasATimeLimit(t *testing.T) {
	fake := newFakeModelServer(t)
	key, _ := newSessionKey(t)
	limits := testRealtimeLimits()
	limits.handshake = 50 * time.Millisecond
	socket, _ := dialOffering(t, noiseGateway(t, fake.URL, limits, key), noiseSubprotocol)
	_ = socket.SetReadDeadline(time.Now().Add(realtimeTestTimeout))
	if _, _, err := socket.ReadMessage(); !websocket.IsCloseError(err, websocket.ClosePolicyViolation) {
		t.Errorf("a client that never shook hands got %v, want a policy violation", err)
	}
}

func TestNoiseIsSpokenOnlyWhenOfferedAndKeyed(t *testing.T) {
	fake := newFakeModelServer(t)
	key, _ := newSessionKey(t)
	for name, test := range map[string]struct {
		key     *noise.DHKey
		offered []string
		echoed  string
	}{
		"a key, and a client that does not ask":           {key, []string{"realtime"}, "realtime"},
		"a key, and a client that offers nothing":         {key, nil, ""},
		"no key, and a client that asks":                  {nil, []string{noiseSubprotocol, "realtime"}, "realtime"},
		"no key, and a client that asks for nothing else": {nil, []string{noiseSubprotocol}, ""},
	} {
		socket, response := dialOffering(t, noiseGateway(t, fake.URL, testRealtimeLimits(), test.key)+"?intent=transcription", test.offered...)
		if echoed := response.Header.Get(subprotocolHeader); echoed != test.echoed {
			t.Errorf("%s: echoed subprotocol %q, want %q", name, echoed, test.echoed)
		}
		expect(t, socket, eventSessionCreated)
	}
}

func TestNoiseChannelEndsOnAMessageItCannotRead(t *testing.T) {
	fake := newFakeModelServer(t)
	key, _ := newSessionKey(t)
	limits := testRealtimeLimits()
	limits.messageBytes = 4 << 10
	address := noiseGateway(t, fake.URL, limits, key) + "?intent=transcription"
	for name, misbehave := range map[string]func(*noiseClient){
		"an event outside the channel": func(client *noiseClient) {
			_ = client.socket.WriteMessage(websocket.TextMessage, []byte(`{"type":"input_audio_buffer.clear"}`))
		},
		"a message that is not from the channel": func(client *noiseClient) {
			_ = client.socket.WriteMessage(websocket.BinaryMessage, bytes.Repeat([]byte{7}, 64))
		},
		"an empty frame": func(client *noiseClient) {
			message, _ := client.send.Encrypt(nil, nil, nil)
			_ = client.socket.WriteMessage(websocket.BinaryMessage, message)
		},
		"an unknown flag": func(client *noiseClient) { client.sendFrame(t, 2, []byte(`{"type":"input_audio_buffer.clear"}`)) },
		"an event over the limit": func(client *noiseClient) {
			piece := bytes.Repeat([]byte("a"), 1<<10)
			for range 5 {
				client.sendFrame(t, 0, piece)
			}
		},
	} {
		socket, _ := dialOffering(t, address, noiseSubprotocol)
		client, err := shakeHands(t, socket, key.Public)
		if err != nil {
			t.Fatalf("%s: the handshake failed: %v", name, err)
		}
		client.expect(t, eventSessionCreated)
		misbehave(client)
		client.expectEnd(t, name)
	}

	socket, _ := dialOffering(t, address, noiseSubprotocol)
	client, err := shakeHands(t, socket, key.Public)
	if err != nil {
		t.Fatal(err)
	}
	client.expect(t, eventSessionCreated)
	client.sendEvent(t, `{"type":"input_audio_buffer.clear","pad":"`+strings.Repeat("a", int(limits.messageBytes)-len(`{"type":"input_audio_buffer.clear","pad":""}`))+`"}`)
	client.expect(t, eventAudioCleared)
}

func TestSessionKeyIsReadFromAnX25519KeyFile(t *testing.T) {
	key, private := newSessionKey(t)
	loaded, err := loadSessionKey(writeKeyFile(t, private))
	if err != nil || !bytes.Equal(loaded.Private, key.Private) || !bytes.Equal(loaded.Public, key.Public) {
		t.Fatalf("the key was not read back (%v)", err)
	}

	_, signing, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	notPEM := filepath.Join(t.TempDir(), "key")
	if err := os.WriteFile(notPEM, key.Private, 0o400); err != nil {
		t.Fatal(err)
	}
	for name, path := range map[string]string{
		"a key of another kind": writeKeyFile(t, signing),
		"a file that is no PEM": notPEM,
		"no file":               filepath.Join(t.TempDir(), "missing"),
	} {
		if _, err := loadSessionKey(path); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}

func TestPolicyGivesTheRealtimeRouteItsSessionKey(t *testing.T) {
	key, private := newSessionKey(t)
	path := writeKeyFile(t, private)
	upstream, _ := url.Parse("http://127.0.0.1:1")
	server := modelServer{upstream: upstream, model: realtimeTestModel}
	settings := policy.Settings{Policy: policy.PolicyStrict, Routes: "transcription,realtime", SessionKey: path}

	selected, err := selectPolicy(settings, server)
	if err != nil {
		t.Fatal(err)
	}
	gateway, _ := selected.realtime.(*realtimeGateway)
	if gateway == nil || gateway.sessionKey == nil || !bytes.Equal(gateway.sessionKey.Public, key.Public) {
		t.Errorf("the realtime route did not get the key")
	}

	settings.SessionKey = ""
	if selected, err = selectPolicy(settings, server); err != nil || selected.realtime.(*realtimeGateway).sessionKey != nil {
		t.Errorf("a route without a key file has a key (%v)", err)
	}
	settings.SessionKey = filepath.Join(t.TempDir(), "missing")
	if _, err := selectPolicy(settings, server); err == nil || !strings.Contains(err.Error(), policy.SessionKeyVariable) {
		t.Errorf("a key file that cannot be read: got %v, want an error that names %s", err, policy.SessionKeyVariable)
	}

	backends := newBackends([]policy.Backend{{Name: realtimeTestModel, URL: upstream}})
	guardBackends(backends, map[string][]string{realtimeTestModel: {policy.RouteRealtime}}, defaultTestOptions, key)
	routed := httptest.NewServer(backends[realtimeTestModel].handler)
	defer routed.Close()
	_, response := dialOffering(t, "ws"+strings.TrimPrefix(routed.URL, "http")+policy.RealtimePath, noiseSubprotocol)
	if echoed := response.Header.Get(subprotocolHeader); echoed != noiseSubprotocol {
		t.Errorf("a routing container with a key echoed %q, want %q", echoed, noiseSubprotocol)
	}
}
