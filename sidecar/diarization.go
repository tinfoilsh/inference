package main

// Streaming speaker diarization. The sidecar ends each client WebSocket and
// opens its own to the model server: 16 kHz PCM goes up in binary messages and
// speaker activity comes back as events.

import (
	"fmt"
	"log"
	"net/http"
	"net/url"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/gorilla/websocket"

	"github.com/tinfoilsh/inference/sidecar/policy"
)

const (
	latencyParameter = "latency"
	eventEnd         = "end"

	// The model server runs the steps of all its sessions one after another.
	diarizationMaxSessions = 8
)

var (
	// diarizationLatencies are the streaming settings of the model a client may name.
	diarizationLatencies = []string{"0.32s", "0.64s", "1.04s"}

	endMessage = []byte(`{"type":"` + eventEnd + `"}`)
)

// diarizationGateway serves the diarization sessions of one model server.
type diarizationGateway struct {
	upstream *url.URL
	limits   realtimeLimits
	sessions chan struct{}
	upgrader websocket.Upgrader
}

func newDiarizationGateway(upstream *url.URL, limits realtimeLimits) *diarizationGateway {
	return &diarizationGateway{
		upstream: upstream,
		limits:   limits,
		sessions: make(chan struct{}, diarizationMaxSessions),
		upgrader: websocket.Upgrader{
			// Callers are identified by a key, not by browser credentials.
			CheckOrigin:     func(*http.Request) bool { return true },
			ReadBufferSize:  realtimeBufferBytes,
			WriteBufferSize: realtimeBufferBytes,
		},
	}
}

// isDiarizationUpgrade reports whether request opens a diarization WebSocket.
func isDiarizationUpgrade(request *http.Request) bool {
	return request.Method == http.MethodGet && request.URL.Path == policy.DiarizationPath && websocket.IsWebSocketUpgrade(request)
}

func (g *diarizationGateway) ServeHTTP(writer http.ResponseWriter, request *http.Request) {
	latency := request.URL.Query().Get(latencyParameter)
	if latency != "" && !slices.Contains(diarizationLatencies, latency) {
		message := fmt.Sprintf("%s must be one of %s", latencyParameter, strings.Join(diarizationLatencies, ", "))
		http.Error(writer, message, http.StatusBadRequest)
		return
	}
	select {
	case g.sessions <- struct{}{}:
		defer func() { <-g.sessions }()
	default:
		http.Error(writer, "too many diarization sessions", http.StatusServiceUnavailable)
		return
	}

	var header http.Header
	if chosen := safeSubprotocol(splitList(strings.Join(request.Header.Values(subprotocolHeader), ","))); chosen != "" {
		header = http.Header{subprotocolHeader: []string{chosen}}
	}
	client, err := g.upgrader.Upgrade(writer, request, header)
	if err != nil {
		return
	}
	defer client.Close()
	client.SetReadLimit(g.limits.messageBytes)

	session := &diarizationSession{limits: g.limits, client: client}
	backend, err := g.dial(latency)
	if err != nil {
		log.Printf("diarization: cannot reach the model server: %v", err)
		session.reject("backend_unavailable", "the model is unavailable")
		return
	}
	defer backend.Close()
	go session.relayBackend(backend)
	session.relayClient(backend)
}

// dial opens a connection to the model server with nothing from the client
// but its latency setting.
func (g *diarizationGateway) dial(latency string) (*websocket.Conn, error) {
	target := g.upstream.JoinPath(policy.DiarizationPath)
	switch target.Scheme {
	case "http":
		target.Scheme = "ws"
	case "https":
		target.Scheme = "wss"
	}
	if latency != "" {
		target.RawQuery = url.Values{latencyParameter: []string{latency}}.Encode()
	}
	dialer := websocket.Dialer{
		HandshakeTimeout: g.limits.dial,
		ReadBufferSize:   realtimeBufferBytes,
		WriteBufferSize:  realtimeBufferBytes,
	}
	backend, _, err := dialer.Dial(target.String(), nil)
	if err != nil {
		return nil, err
	}
	backend.SetReadLimit(g.limits.messageBytes)
	return backend, nil
}

// diarizationSession is one client connection and its own to the model server.
type diarizationSession struct {
	limits realtimeLimits
	// mu guards writes to the client.
	mu     sync.Mutex
	client *websocket.Conn
}

// relayClient passes the client's audio and its end message to the model server.
func (s *diarizationSession) relayClient(backend *websocket.Conn) {
	for {
		_ = s.client.SetReadDeadline(time.Now().Add(s.limits.idle))
		kind, message, err := s.client.ReadMessage()
		if err != nil {
			return
		}
		forwarded, problem := relayedDiarizationMessage(kind, message)
		if problem != "" {
			s.reject("invalid_event", problem)
			continue
		}
		_ = backend.SetWriteDeadline(time.Now().Add(s.limits.write))
		if err := backend.WriteMessage(kind, forwarded); err != nil {
			return
		}
	}
}

// relayedDiarizationMessage returns the message to send upstream, or what is wrong.
func relayedDiarizationMessage(kind int, message []byte) ([]byte, string) {
	if kind == websocket.BinaryMessage {
		if len(message) == 0 || len(message)%pcmSampleBytes != 0 {
			return nil, "a binary message must hold whole 16-bit samples"
		}
		return message, ""
	}
	event, _ := decodeObject(message)
	if len(event) != 1 || event["type"] != eventEnd {
		return nil, "a text message must be " + string(endMessage)
	}
	return endMessage, ""
}

// relayBackend passes the model server's events to the client unchanged and
// closes the session when the model server ends it, normally only when the
// model server closed it that way.
func (s *diarizationSession) relayBackend(backend *websocket.Conn) {
	defer s.client.Close()
	ending := websocket.CloseInternalServerErr
	for {
		_ = backend.SetReadDeadline(time.Now().Add(s.limits.idle))
		kind, message, err := backend.ReadMessage()
		if err != nil {
			if websocket.IsCloseError(err, websocket.CloseNormalClosure) {
				ending = websocket.CloseNormalClosure
			}
			break
		}
		if kind != websocket.TextMessage {
			continue
		}
		s.mu.Lock()
		_ = s.client.SetWriteDeadline(time.Now().Add(s.limits.write))
		err = s.client.WriteMessage(websocket.TextMessage, message)
		s.mu.Unlock()
		if err != nil {
			return
		}
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	_ = s.client.WriteControl(websocket.CloseMessage,
		websocket.FormatCloseMessage(ending, ""), time.Now().Add(s.limits.write))
}

// reject reports an error in the model server's dialect.
func (s *diarizationSession) reject(code, message string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	_ = s.client.SetWriteDeadline(time.Now().Add(s.limits.write))
	if err := s.client.WriteJSON(realtimeEvent{"type": eventError, "error": message, "code": code}); err != nil {
		log.Printf("diarization: cannot write to the client (%T)", err)
	}
}
