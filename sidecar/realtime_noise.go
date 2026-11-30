package main

// Realtime sessions in a Noise_NK_25519_ChaChaPoly_BLAKE2s channel. A transport
// message is a flag byte (0: more follows, 1: last) and a piece of one event.

import (
	"crypto/ecdh"
	"crypto/x509"
	"encoding/json"
	"encoding/pem"
	"errors"
	"os"
	"sync"
	"time"

	"github.com/flynn/noise"
	"github.com/gorilla/websocket"
)

const (
	noiseSubprotocol = "tinfoil-noise-v1"
	noisePrologue    = "tinfoil realtime session v1"

	noiseTagBytes   = 16
	noiseFrameBytes = noise.MaxMsgLen - 1 - noiseTagBytes
	noiseFrameMore  = 0
	noiseFrameLast  = 1

	realtimeHandshakeTimeout = 10 * time.Second
)

var (
	noiseSuite      = noise.NewCipherSuite(noise.DH25519, noise.CipherChaChaPoly, noise.HashBLAKE2s)
	errNoiseMessage = errors.New("malformed Noise message")
)

// clientConn is a session's client end: a WebSocket or a Noise channel in one.
type clientConn interface {
	ReadMessage() (kind int, message []byte, err error)
	WriteMessage(kind int, message []byte) error
	WriteJSON(value any) error
	SetReadDeadline(deadline time.Time) error
	SetWriteDeadline(deadline time.Time) error
	Close() error
}

// loadSessionKey reads an X25519 private key in PEM, the form of an attested key.
func loadSessionKey(path string) (*noise.DHKey, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	block, _ := pem.Decode(data)
	if block == nil || block.Type != "PRIVATE KEY" {
		return nil, errors.New("the session key is not a PEM private key")
	}
	parsed, err := x509.ParsePKCS8PrivateKey(block.Bytes)
	private, isECDH := parsed.(*ecdh.PrivateKey)
	if err != nil || !isECDH || private.Curve() != ecdh.X25519() {
		return nil, errors.New("the session key must be an X25519 private key")
	}
	return &noise.DHKey{Private: private.Bytes(), Public: private.PublicKey().Bytes()}, nil
}

// noiseConn carries a session's events as Noise transport messages.
type noiseConn struct {
	*websocket.Conn
	send, receive *noise.CipherState
	// limit bounds an event.
	limit   int64
	writing sync.Mutex
}

// acceptNoise answers the handshake of a client that was upgraded with noiseSubprotocol.
func acceptNoise(socket *websocket.Conn, key noise.DHKey, limits realtimeLimits) (clientConn, error) {
	handshake, err := noise.NewHandshakeState(noise.Config{
		CipherSuite:   noiseSuite,
		Pattern:       noise.HandshakeNK,
		Prologue:      []byte(noisePrologue),
		StaticKeypair: key,
	})
	if err != nil {
		return nil, err
	}
	socket.SetReadLimit(noise.MaxMsgLen)
	_ = socket.SetReadDeadline(time.Now().Add(limits.handshake))
	kind, message, err := socket.ReadMessage()
	if err != nil {
		return nil, err
	}
	if kind != websocket.BinaryMessage {
		return nil, errNoiseMessage
	}
	if _, _, _, err := handshake.ReadMessage(nil, message); err != nil {
		return nil, err
	}
	reply, receive, send, err := handshake.WriteMessage(nil, nil)
	if err != nil {
		return nil, err
	}
	_ = socket.SetWriteDeadline(time.Now().Add(limits.write))
	if err := socket.WriteMessage(websocket.BinaryMessage, reply); err != nil {
		return nil, err
	}
	return &noiseConn{Conn: socket, send: send, receive: receive, limit: limits.messageBytes}, nil
}

// ReadMessage returns the next event. A message that is no piece of one is an error.
func (c *noiseConn) ReadMessage() (int, []byte, error) {
	var event []byte
	for {
		kind, message, err := c.Conn.ReadMessage()
		if err != nil {
			return 0, nil, err
		}
		if kind != websocket.BinaryMessage {
			return 0, nil, errNoiseMessage
		}
		frame, err := c.receive.Decrypt(nil, nil, message)
		if err != nil || len(frame) == 0 || frame[0] > noiseFrameLast {
			return 0, nil, errNoiseMessage
		}
		if int64(len(event)+len(frame)-1) > c.limit {
			return 0, nil, errNoiseMessage
		}
		event = append(event, frame[1:]...)
		if frame[0] == noiseFrameLast {
			return websocket.TextMessage, event, nil
		}
	}
}

// WriteMessage sends one event in as many transport messages as it needs.
func (c *noiseConn) WriteMessage(_ int, event []byte) error {
	c.writing.Lock()
	defer c.writing.Unlock()
	for {
		size := min(len(event), noiseFrameBytes)
		flag := byte(noiseFrameMore)
		if size == len(event) {
			flag = noiseFrameLast
		}
		frame := make([]byte, 1, 1+size)
		frame[0] = flag
		message, err := c.send.Encrypt(nil, nil, append(frame, event[:size]...))
		if err != nil {
			return err
		}
		if err := c.Conn.WriteMessage(websocket.BinaryMessage, message); err != nil {
			return err
		}
		if flag == noiseFrameLast {
			return nil
		}
		event = event[size:]
	}
}

func (c *noiseConn) WriteJSON(value any) error {
	event, err := json.Marshal(value)
	if err != nil {
		return err
	}
	return c.WriteMessage(websocket.TextMessage, event)
}
