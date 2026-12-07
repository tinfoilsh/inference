package main

// Realtime transcription. The sidecar ends each client WebSocket and opens its
// own to the model server; ?intent=transcription selects the OpenAI dialect.

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"log"
	"math"
	"net"
	"net/http"
	"net/url"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/flynn/noise"
	"github.com/gorilla/websocket"

	"github.com/tinfoilsh/inference/sidecar/policy"
)

const (
	intentParameter     = "intent"
	transcriptionIntent = "transcription"
	modelParameter      = "model"

	// The model server takes 16 kHz audio; OpenAI clients send 24 kHz by default.
	backendSampleRate = 16000
	defaultClientRate = 24000

	realtimeMaxSessions     = 64
	realtimeMaxMessageBytes = 1 << 20
	// Twenty minutes of audio at the model server's rate.
	realtimeMaxTurnBytes       = 20 * 60 * backendSampleRate * pcmSampleBytes
	realtimeMaxTranscriptBytes = 1 << 20
	realtimeMaxErrorBytes      = 512
	realtimeBufferBytes        = 16 << 10

	realtimeDialTimeout  = 10 * time.Second
	realtimeDoneTimeout  = 15 * time.Second
	realtimeWriteTimeout = 10 * time.Second
	// The idle time of a session without an open turn, and of one with.
	realtimeIdleTimeout     = 15 * time.Minute
	realtimeTurnIdleTimeout = 2 * time.Minute

	eventSessionCreated = "session.created"
	eventSessionUpdate  = "session.update"
	eventSessionUpdated = "session.updated"
	eventAudioAppend    = "input_audio_buffer.append"
	eventAudioCommit    = "input_audio_buffer.commit"
	eventAudioCommitted = "input_audio_buffer.committed"
	eventAudioClear     = "input_audio_buffer.clear"
	eventAudioCleared   = "input_audio_buffer.cleared"
	eventDelta          = "transcription.delta"
	eventDone           = "transcription.done"
	eventError          = "error"
	eventItemDelta      = "conversation.item.input_audio_transcription.delta"
	eventItemCompleted  = "conversation.item.input_audio_transcription.completed"

	pcmFormat       = "audio/pcm"
	legacyPCMFormat = "pcm16"

	invalidRequestError = "invalid_request_error"
	serverError         = "server_error"
)

// clientSampleRates are the rates a client may declare for its audio.
var clientSampleRates = []int{8000, 16000, 22050, 24000, 32000, 44100, 48000}

type realtimeEvent map[string]any

// realtimeLimits are the bounds of a session.
type realtimeLimits struct {
	messageBytes int64
	turnBytes    int
	handshake    time.Duration
	dial         time.Duration
	done         time.Duration
	write        time.Duration
	idle         time.Duration
	turnIdle     time.Duration
}

var defaultRealtimeLimits = realtimeLimits{
	messageBytes: realtimeMaxMessageBytes,
	turnBytes:    realtimeMaxTurnBytes,
	handshake:    realtimeHandshakeTimeout,
	dial:         realtimeDialTimeout,
	done:         realtimeDoneTimeout,
	write:        realtimeWriteTimeout,
	idle:         realtimeIdleTimeout,
	turnIdle:     realtimeTurnIdleTimeout,
}

// realtimeGateway serves the realtime sessions of one model server.
type realtimeGateway struct {
	upstream *url.URL
	// connect, when set, opens each connection to the model server.
	connect  func(ctx context.Context) (net.Conn, error)
	model    string
	limits   realtimeLimits
	sessions chan struct{}
	upgrader websocket.Upgrader
	// issue, set with connect, returns the token each such connection shows the gate.
	issue func(asked admission) (string, func())
	// sessionKey, when set, is the key of the Noise channels clients may ask for.
	sessionKey *noise.DHKey
}

func newRealtimeGateway(upstream *url.URL, model string, limits realtimeLimits) *realtimeGateway {
	return &realtimeGateway{
		upstream: upstream,
		model:    model,
		limits:   limits,
		sessions: make(chan struct{}, realtimeMaxSessions),
		upgrader: websocket.Upgrader{
			// Callers are identified by a key, not by browser credentials.
			CheckOrigin:     func(*http.Request) bool { return true },
			ReadBufferSize:  realtimeBufferBytes,
			WriteBufferSize: realtimeBufferBytes,
		},
	}
}

// isRealtimeUpgrade reports whether request opens a realtime WebSocket.
func isRealtimeUpgrade(request *http.Request) bool {
	return request.Method == http.MethodGet && request.URL.Path == policy.RealtimePath && websocket.IsWebSocketUpgrade(request)
}

func (g *realtimeGateway) ServeHTTP(writer http.ResponseWriter, request *http.Request) {
	select {
	case g.sessions <- struct{}{}:
		defer func() { <-g.sessions }()
	default:
		http.Error(writer, "too many realtime sessions", http.StatusServiceUnavailable)
		return
	}

	var header http.Header
	offered := splitList(strings.Join(request.Header.Values(subprotocolHeader), ","))
	encrypted := g.sessionKey != nil && slices.Contains(offered, noiseSubprotocol)
	if encrypted {
		header = http.Header{subprotocolHeader: []string{noiseSubprotocol}}
	} else if chosen := safeSubprotocol(offered); chosen != "" {
		header = http.Header{subprotocolHeader: []string{chosen}}
	}
	client, err := g.upgrader.Upgrade(writer, request, header)
	if err != nil {
		return
	}
	defer client.Close()
	client.SetReadLimit(g.limits.messageBytes)
	var events clientConn = client
	if encrypted {
		if events, err = acceptNoise(client, *g.sessionKey, g.limits); err != nil {
			log.Printf("realtime: no Noise session (%T)", err)
			_ = client.WriteControl(websocket.CloseMessage,
				websocket.FormatCloseMessage(websocket.ClosePolicyViolation, "the Noise handshake failed"), time.Now().Add(g.limits.write))
			return
		}
	}

	translated := request.URL.Query().Get(intentParameter) == transcriptionIntent
	session := &realtimeSession{gateway: g, client: events, translated: translated, clientRate: defaultClientRate}
	if translated {
		session.translate()
	} else {
		session.relay()
	}
}

// dial opens a connection to the model server with nothing from the client.
func (g *realtimeGateway) dial() (*websocket.Conn, error) {
	target := g.upstream.JoinPath(policy.RealtimePath)
	switch target.Scheme {
	case "http":
		target.Scheme = "ws"
	case "https":
		target.Scheme = "wss"
	}
	target.RawQuery = url.Values{modelParameter: []string{g.model}}.Encode()
	dialer := websocket.Dialer{
		HandshakeTimeout: g.limits.dial,
		ReadBufferSize:   realtimeBufferBytes,
		WriteBufferSize:  realtimeBufferBytes,
	}
	var header http.Header
	if g.connect != nil {
		// The gate may read the token after Dial returns: it is forgotten when the connection closes.
		token, forget := g.issue(admission{})
		header = http.Header{handoffTokenHeader: {token}}
		dialer.NetDialContext = func(ctx context.Context, _, _ string) (net.Conn, error) {
			connection, err := g.connect(ctx)
			if err != nil {
				forget()
				return nil, err
			}
			return &heldConnection{Conn: connection, release: forget}, nil
		}
	}
	backend, _, err := dialer.Dial(target.String(), header)
	if err != nil {
		return nil, err
	}
	backend.SetReadLimit(g.limits.messageBytes)
	return backend, nil
}

// realtimeSession is one client connection and its turn with the model server.
type realtimeSession struct {
	gateway *realtimeGateway
	client  clientConn
	// translated is set for a client of the OpenAI dialect.
	translated bool

	// mu guards writes to the client and every field below.
	mu      sync.Mutex
	backend *websocket.Conn
	// connection numbers the model server connections, to retire earlier readers.
	connection int
	resampler  *resampler
	clientRate int
	item       int
	event      int
	turnBytes  int
	turnOpen   bool
	transcript string
	// done is set while a commit waits for the turn's final text.
	done chan string
}

func (s *realtimeSession) limits() realtimeLimits { return s.gateway.limits }

// readClient returns the next client event, or false when the session is over.
func (s *realtimeSession) readClient() (realtimeEvent, bool) {
	for {
		s.mu.Lock()
		idle := s.limits().idle
		if s.turnOpen {
			idle = s.limits().turnIdle
		}
		s.mu.Unlock()
		_ = s.client.SetReadDeadline(time.Now().Add(idle))
		kind, message, err := s.client.ReadMessage()
		if err != nil {
			return nil, false
		}
		var event realtimeEvent
		if kind == websocket.TextMessage {
			event, _ = decodeObject(message)
		}
		if event != nil {
			return event, true
		}
		const code, problem = "invalid_json", "each message must be one JSON object"
		s.mu.Lock()
		if s.translated {
			s.failLocked(invalidRequestError, code, problem)
		} else {
			s.rejectLocked(code, problem)
		}
		s.mu.Unlock()
	}
}

// translate serves a client of the OpenAI dialect.
func (s *realtimeSession) translate() {
	s.mu.Lock()
	s.sendLocked(realtimeEvent{"type": eventSessionCreated, "session": s.sessionLocked()})
	s.mu.Unlock()

	for {
		event, open := s.readClient()
		if !open {
			break
		}
		switch event["type"] {
		case eventSessionUpdate:
			s.updateSession(event)
		case eventAudioAppend:
			s.appendAudio(event)
		case eventAudioCommit:
			s.commitTurn()
		case eventAudioClear:
			s.mu.Lock()
			s.closeTurnLocked()
			s.sendLocked(realtimeEvent{"type": eventAudioCleared})
			s.mu.Unlock()
		}
	}

	// A final commit lets the model server account for the turn and free it.
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.backend != nil {
		_ = s.writeBackendLocked(realtimeEvent{"type": eventAudioCommit, "final": true})
	}
	s.closeTurnLocked()
}

func (s *realtimeSession) updateSession(event realtimeEvent) {
	s.mu.Lock()
	defer s.mu.Unlock()

	format, rate, declared := declaredInputFormat(event)
	if declared {
		if format != "" && format != pcmFormat && format != legacyPCMFormat {
			s.failLocked(invalidRequestError, "unsupported_audio_format", "only 16-bit PCM input audio is supported")
			return
		}
		if !slices.Contains(clientSampleRates, rate) {
			s.failLocked(invalidRequestError, "unsupported_sample_rate",
				fmt.Sprintf("the input sample rate must be one of %v", clientSampleRates))
			return
		}
		if rate != s.clientRate {
			s.clientRate = rate
			s.resampler = newResampler(rate, backendSampleRate)
		}
	}
	s.sendLocked(realtimeEvent{"type": eventSessionUpdated, "session": s.sessionLocked()})
}

// declaredInputFormat reads the format from session.audio.input.format or the
// older session.input_audio_format. A rate that is not whole comes back as 0.
func declaredInputFormat(event realtimeEvent) (format string, rate int, declared bool) {
	session, _ := event["session"].(map[string]any)
	if audio, ok := session["audio"].(map[string]any); ok {
		if input, ok := audio["input"].(map[string]any); ok {
			if settings, ok := input["format"].(map[string]any); ok {
				format, _ = settings["type"].(string)
				value, present := settings["rate"]
				if !present {
					return format, defaultClientRate, true
				}
				number, ok := value.(float64)
				if !ok || number != math.Trunc(number) || number < 0 || number > math.MaxInt32 {
					return format, 0, true
				}
				return format, int(number), true
			}
		}
	}
	if format, ok := session["input_audio_format"].(string); ok {
		return format, defaultClientRate, true
	}
	return "", 0, false
}

func (s *realtimeSession) appendAudio(event realtimeEvent) {
	encoded, _ := event["audio"].(string)
	if encoded == "" {
		return
	}
	audio, err := base64.StdEncoding.DecodeString(encoded)

	s.mu.Lock()
	defer s.mu.Unlock()
	if err != nil {
		s.failLocked(invalidRequestError, "invalid_audio", "audio is not valid base64")
		return
	}
	// The model server is connected on the first audio of a turn.
	if s.backend == nil {
		if err := s.openTurnLocked(); err != nil {
			log.Printf("realtime: cannot reach the model server: %v", err)
			s.failLocked(serverError, "backend_unavailable", "the model is unavailable")
			return
		}
	}
	if s.clientRate != backendSampleRate {
		audio = s.resampler.process(audio)
	}
	if len(audio) == 0 {
		return
	}
	if s.turnBytes+len(audio) > s.limits().turnBytes {
		s.failLocked(invalidRequestError, "input_audio_buffer_full", "this turn holds too much audio; commit or clear it")
		return
	}
	s.turnBytes += len(audio)
	if err := s.writeBackendLocked(realtimeEvent{"type": eventAudioAppend, "audio": base64.StdEncoding.EncodeToString(audio)}); err != nil {
		s.failLocked(serverError, "backend_write_failed", "the audio could not be passed to the model")
	}
}

// commitTurn ends the open turn and reports its text.
func (s *realtimeSession) commitTurn() {
	s.mu.Lock()
	if s.backend == nil || !s.turnOpen {
		s.failLocked(invalidRequestError, "input_audio_buffer_commit_empty", "there is no audio to commit")
		s.mu.Unlock()
		return
	}
	done := make(chan string, 1)
	s.done = done
	if err := s.writeBackendLocked(realtimeEvent{"type": eventAudioCommit, "final": true}); err != nil {
		s.done = nil
		s.failLocked(serverError, "backend_write_failed", "the commit could not be passed to the model")
		s.mu.Unlock()
		return
	}
	s.mu.Unlock()

	// The pieces seen so far stand in for a final text that does not arrive.
	var text string
	var arrived bool
	select {
	case text, arrived = <-done:
	case <-time.After(s.limits().done):
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	s.done = nil
	if !arrived || text == "" {
		text = s.transcript
	}
	item := s.itemLocked()
	s.sendLocked(realtimeEvent{"type": eventAudioCommitted, "item_id": item})
	s.sendLocked(realtimeEvent{"type": eventItemCompleted, "item_id": item, "transcript": strings.TrimSpace(text)})
	s.closeTurnLocked()
	s.item++
}

// openTurnLocked connects to the model server and starts a turn.
func (s *realtimeSession) openTurnLocked() error {
	backend, err := s.gateway.dial()
	if err != nil {
		return err
	}
	var first struct {
		Type string `json:"type"`
	}
	_ = backend.SetReadDeadline(time.Now().Add(s.limits().dial))
	if err := backend.ReadJSON(&first); err != nil || first.Type != eventSessionCreated {
		backend.Close()
		return fmt.Errorf("unexpected first event %q from the model server: %v", first.Type, err)
	}
	s.backend = backend
	s.connection++
	s.resampler = newResampler(s.clientRate, backendSampleRate)
	s.turnOpen = true
	// The model server starts transcribing on a commit that is not final.
	for _, event := range []realtimeEvent{
		{"type": eventSessionUpdate, "model": s.gateway.model},
		{"type": eventAudioCommit},
	} {
		if err := s.writeBackendLocked(event); err != nil {
			s.closeTurnLocked()
			return err
		}
	}
	go s.translateBackend(backend, s.connection)
	return nil
}

// dropBackendLocked closes the model server connection and retires its reader.
func (s *realtimeSession) dropBackendLocked() {
	if s.backend != nil {
		_ = s.backend.Close()
		s.backend = nil
	}
	s.connection++
}

// closeTurnLocked drops the model server connection and the turn's state.
func (s *realtimeSession) closeTurnLocked() {
	s.dropBackendLocked()
	s.turnOpen = false
	s.turnBytes = 0
	s.transcript = ""
}

// translateBackend turns the model server's events into the client's.
func (s *realtimeSession) translateBackend(backend *websocket.Conn, connection int) {
	for {
		var event realtimeEvent
		_ = backend.SetReadDeadline(time.Now().Add(s.limits().idle))
		if err := backend.ReadJSON(&event); err != nil {
			s.mu.Lock()
			if s.connection == connection && s.backend != nil {
				if s.done != nil {
					// The waiting commit reports what was heard and closes the turn.
					s.dropBackendLocked()
					close(s.done)
					s.done = nil
				} else {
					s.closeTurnLocked()
					s.failLocked(serverError, "backend_closed", "the model closed the connection")
				}
			}
			s.mu.Unlock()
			return
		}

		s.mu.Lock()
		if s.connection != connection {
			s.mu.Unlock()
			return
		}
		switch event["type"] {
		case eventDelta:
			if delta, _ := event["delta"].(string); delta != "" {
				if len(s.transcript)+len(delta) <= realtimeMaxTranscriptBytes {
					s.transcript += delta
				}
				s.sendLocked(realtimeEvent{"type": eventItemDelta, "item_id": s.itemLocked(), "delta": delta})
			}
		case eventDone:
			if s.done != nil {
				text, _ := event["text"].(string)
				s.done <- text
				s.done = nil
			}
		case eventError:
			message, ok := event["error"].(string)
			if !ok || len(message) > realtimeMaxErrorBytes {
				message = "the model reported an error"
			}
			s.failLocked(serverError, "backend_error", message)
		}
		s.mu.Unlock()
	}
}

// relay serves a client of the model server's dialect, rebuilding each event.
func (s *realtimeSession) relay() {
	backend, err := s.gateway.dial()
	if err != nil {
		log.Printf("realtime: cannot reach the model server: %v", err)
		s.mu.Lock()
		s.rejectLocked("backend_unavailable", "the model is unavailable")
		s.mu.Unlock()
		return
	}
	defer backend.Close()
	s.mu.Lock()
	s.backend = backend
	s.mu.Unlock()
	go s.relayBackend(backend)

	for {
		event, open := s.readClient()
		if !open {
			return
		}
		s.mu.Lock()
		forwarded, problem := s.relayedEventLocked(event)
		if problem != "" {
			s.rejectLocked("invalid_event", problem)
		} else if err := s.writeBackendLocked(forwarded); err != nil {
			s.mu.Unlock()
			return
		}
		s.mu.Unlock()
	}
}

// relayedEventLocked returns the event to send upstream, or what is wrong.
func (s *realtimeSession) relayedEventLocked(event realtimeEvent) (realtimeEvent, string) {
	switch kind := event["type"]; kind {
	case eventSessionUpdate:
		model, ok := event["model"].(string)
		if !ok || len(model) > speechMaxNameBytes {
			return nil, "session.update needs a model name"
		}
		return realtimeEvent{"type": kind, "model": model}, ""
	case eventAudioAppend:
		encoded, _ := event["audio"].(string)
		audio, err := base64.StdEncoding.DecodeString(encoded)
		if err != nil || len(audio) == 0 {
			return nil, "audio must be base64 and not empty"
		}
		if s.turnBytes+len(audio) > s.limits().turnBytes {
			return nil, "this turn holds too much audio"
		}
		s.turnBytes += len(audio)
		return realtimeEvent{"type": kind, "audio": base64.StdEncoding.EncodeToString(audio)}, ""
	case eventAudioCommit:
		final, isBoolean := event["final"].(bool)
		if _, present := event["final"]; present && !isBoolean {
			return nil, "final must be true or false"
		}
		// A commit that is not final starts a turn.
		s.turnOpen = s.turnOpen || !final
		return realtimeEvent{"type": kind, "final": final}, ""
	default:
		return nil, "unknown event type"
	}
}

// relayBackend passes the model server's events to the client unchanged.
func (s *realtimeSession) relayBackend(backend *websocket.Conn) {
	defer s.client.Close()
	for {
		_ = backend.SetReadDeadline(time.Now().Add(s.limits().idle))
		kind, message, err := backend.ReadMessage()
		if err != nil {
			return
		}
		if kind != websocket.TextMessage {
			continue
		}
		var event struct {
			Type string `json:"type"`
		}
		_ = json.Unmarshal(message, &event)

		s.mu.Lock()
		if event.Type == eventDone {
			s.turnOpen = false
			s.turnBytes = 0
		}
		_ = s.client.SetWriteDeadline(time.Now().Add(s.limits().write))
		err = s.client.WriteMessage(websocket.TextMessage, message)
		s.mu.Unlock()
		if err != nil {
			return
		}
	}
}

func (s *realtimeSession) writeBackendLocked(event realtimeEvent) error {
	_ = s.backend.SetWriteDeadline(time.Now().Add(s.limits().write))
	return s.backend.WriteJSON(event)
}

func (s *realtimeSession) itemLocked() string {
	return fmt.Sprintf("item_%03d", s.item)
}

func (s *realtimeSession) sessionLocked() realtimeEvent {
	return realtimeEvent{
		"type": transcriptionIntent,
		"audio": realtimeEvent{
			"input": realtimeEvent{
				"format":        realtimeEvent{"type": pcmFormat, "rate": s.clientRate},
				"transcription": realtimeEvent{"model": s.gateway.model},
			},
		},
	}
}

// sendLocked writes one event of the OpenAI dialect to the client.
func (s *realtimeSession) sendLocked(event realtimeEvent) {
	s.event++
	event["event_id"] = fmt.Sprintf("event_%04d", s.event)
	s.writeClientLocked(event)
}

// failLocked reports an error in the OpenAI dialect.
func (s *realtimeSession) failLocked(kind, code, message string) {
	s.sendLocked(realtimeEvent{"type": eventError, "error": realtimeEvent{"type": kind, "code": code, "message": message}})
}

// rejectLocked reports an error in the model server's dialect.
func (s *realtimeSession) rejectLocked(code, message string) {
	s.writeClientLocked(realtimeEvent{"type": eventError, "error": message, "code": code})
}

func (s *realtimeSession) writeClientLocked(event realtimeEvent) {
	_ = s.client.SetWriteDeadline(time.Now().Add(s.limits().write))
	if err := s.client.WriteJSON(event); err != nil {
		log.Printf("realtime: cannot write to the client (%T)", err)
	}
}
