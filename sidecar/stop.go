package main

// Stop. A gateway that cannot read the response learns the tokens of a stream
// from the trailer at its end. So that it need not let a request run to that
// end after its caller has gone, it gives a metered chat request an id and
// asks the sidecar to stop it: a POST to stopPath with the id and the
// credential the request came with. The sidecar ends its request to the
// model server, where the engine gives up a generation whose caller went
// away, and ends the stream as the stream's own end would have, with the
// latest counts in the trailer. Those are the counts of the whole request so
// far only on an engine that counts on every chunk, and for one choice: the
// stream of such a request says in stoppableHeader that a stop can end it,
// and every other answer to a request with an id says that none can.

import (
	"context"
	"crypto/subtle"
	"encoding/hex"
	"errors"
	"net/http"
	"strings"
	"sync"
)

const (
	// requestIDHeader carries the id a gateway gives a request: requestIDBytes
	// random bytes in lowercase hexadecimal.
	requestIDHeader = "X-Tinfoil-Request-Id"
	requestIDBytes  = 16
	requestIDDigits = "0123456789abcdef"

	stopPath = "/tinfoil/stop"
	// stoppableHeader says on every answer to a metered request with an id
	// whether a stop can end that request: stoppableValue, else
	// unstoppableValue.
	stoppableHeader  = "X-Tinfoil-Stoppable"
	stoppableValue   = "true"
	unstoppableValue = "false"
	// stopAnswerHeader is stopAnswered on every answer the sidecar gives to a
	// stop, which tells it from an answer of anything in front of the sidecar.
	stopAnswerHeader = "X-Tinfoil-Stop"
	stopAnswered     = "answered"
	// maxStoppableRequests bounds the requests in flight that a stop can end:
	// several times the request workers that may be alive at once.
	maxStoppableRequests = 4096

	promptDetailsMember = "prompt_tokens_details"
)

// errStopped is why the request to the model server ended when a stop ended it.
var errStopped = errors.New("the request was stopped")

// namedRequest is a metered request that a gateway gave an id.
type namedRequest struct {
	id string
	// caller is a digest of the credential the request came with.
	caller string
	// chat is set for a request to the path of chat completions, the one
	// kind of request a stop ends.
	chat bool
	// oneChoice is set when the body that was posted asks for one choice.
	oneChoice bool
	// stoppable is set once a stop can end the request.
	stoppable bool
	// request is the context the request is served in, and end ends it for
	// the reason it is given.
	request context.Context
	end     context.CancelCauseFunc
}

type namedRequestKey struct{}

// namedOf returns what the sidecar keeps of a request with an id, or nil for
// a request that is handled without one.
func namedOf(request *http.Request) *namedRequest {
	named, _ := request.Context().Value(namedRequestKey{}).(*namedRequest)
	return named
}

// requestID returns the id a request carries, and whether it carries one of
// the form a gateway gives.
func requestID(header http.Header) (string, bool) {
	ids := header.Values(requestIDHeader)
	if len(ids) != 1 || len(ids[0]) != hex.EncodedLen(requestIDBytes) {
		return "", false
	}
	if strings.ContainsFunc(ids[0], func(digit rune) bool { return !strings.ContainsRune(requestIDDigits, digit) }) {
		return "", false
	}
	return ids[0], true
}

// namedID returns the id a gateway gave a request: the one a metered request
// carries.
func namedID(request *http.Request) (string, bool) {
	if !metered(request) {
		return "", false
	}
	return requestID(request.Header)
}

// asksForOneChoice reports whether a body, as far as it was read, asks for
// one choice. The engine counts each choice of a stream on that choice's own
// chunks, so the latest counts are those of the whole request for one choice
// alone.
func asksForOneChoice(document map[string]any) bool {
	if document == nil {
		return false
	}
	switch choices := document[choicesField].(type) {
	case nil:
		return true
	case float64:
		return choices == 1
	}
	return false
}

// stopRegistry holds the requests in flight that a stop can end, by their ids.
type stopRegistry struct {
	// limit is the most requests it holds.
	limit int
	// callers digests a credential under a key of the registry's own, so that
	// the registry holds no credential.
	callers  *cacheSalter
	mutex    sync.Mutex
	inFlight map[string]*namedRequest
}

func newStopRegistry() *stopRegistry {
	return &stopRegistry{limit: maxStoppableRequests, callers: newCacheSalter(), inFlight: map[string]*namedRequest{}}
}

// callerOf returns the digest of the credential a request came with.
func (r *stopRegistry) callerOf(header http.Header) string {
	return r.callers.salt(header.Get(authorizationHeader))
}

// add makes named a request that a stop can end and reports whether it did:
// not without a registry, beyond its limit, or under an id that is taken.
func (r *stopRegistry) add(named *namedRequest) bool {
	if r == nil || named == nil {
		return false
	}
	r.mutex.Lock()
	defer r.mutex.Unlock()
	if _, taken := r.inFlight[named.id]; taken || len(r.inFlight) >= r.limit {
		return false
	}
	r.inFlight[named.id] = named
	return true
}

// remove forgets named, unless a stop freed its id and another request took it.
func (r *stopRegistry) remove(named *namedRequest) {
	r.mutex.Lock()
	defer r.mutex.Unlock()
	if r.inFlight[named.id] == named {
		delete(r.inFlight, named.id)
	}
}

// stop ends the request in flight under id and reports whether there was one
// that came with the credential the stop's header holds: never without a
// registry. An id is stopped once.
func (r *stopRegistry) stop(id string, header http.Header) bool {
	if r == nil {
		return false
	}
	caller := r.callerOf(header)
	r.mutex.Lock()
	named, known := r.inFlight[id]
	if known = known && subtle.ConstantTimeCompare([]byte(named.caller), []byte(caller)) == 1; known {
		delete(r.inFlight, id)
	}
	r.mutex.Unlock()
	if known {
		named.end(errStopped)
	}
	return known
}

// watch answers a stop itself and passes every other request on to next,
// having named the ones that came with an id.
func (r *stopRegistry) watch(next http.Handler) http.Handler {
	return http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		if request.URL.Path == stopPath {
			r.answer(writer, request)
			return
		}
		id, named := namedID(request)
		// The id is for the sidecar alone: no worker and no engine is sent it.
		request.Header.Del(requestIDHeader)
		if !named {
			next.ServeHTTP(writer, request)
			return
		}
		// A stop ends this context, and with it the request to the model
		// server, as the going of the caller does.
		served, end := context.WithCancelCause(request.Context())
		defer end(nil)
		name := &namedRequest{id: id, chat: request.URL.Path == chatCompletionsPath, request: served, end: end}
		if r != nil {
			// The credential is read here: the request policy takes it off
			// the request.
			name.caller = r.callerOf(request.Header)
		}
		// Whatever answers the request, the answer says whether a stop can end it.
		answer := &namedWriter{ResponseWriter: writer, named: name}
		next.ServeHTTP(answer, request.WithContext(context.WithValue(served, namedRequestKey{}, name)))
	})
}

// namedWriter writes the answer to a named request. The final answer says in
// stoppableHeader, once, whether a stop can end the request. An interim
// response says nothing of it: the proxy forgets what the answer's header
// held before an interim response, so the word is given only as the final
// answer begins.
type namedWriter struct {
	http.ResponseWriter
	named *namedRequest
	// began is set once the final answer has begun.
	began bool
}

func (w *namedWriter) WriteHeader(status int) {
	switch {
	case status < http.StatusOK && status != http.StatusSwitchingProtocols:
		w.Header().Del(stoppableHeader)
	case !w.began:
		w.began = true
		said := unstoppableValue
		if w.named.stoppable {
			said = stoppableValue
		}
		w.Header().Set(stoppableHeader, said)
	}
	w.ResponseWriter.WriteHeader(status)
}

// Write begins an answer that was given no status, as the server does.
func (w *namedWriter) Write(piece []byte) (int, error) {
	if !w.began {
		w.WriteHeader(http.StatusOK)
	}
	return w.ResponseWriter.Write(piece)
}

// FlushError begins an answer that was given no status, as the server does.
func (w *namedWriter) FlushError() error {
	if !w.began {
		w.WriteHeader(http.StatusOK)
	}
	return http.NewResponseController(w.ResponseWriter).Flush()
}

func (w *namedWriter) Flush() { _ = w.FlushError() }

// Unwrap lets the server's other controls reach the connection.
func (w *namedWriter) Unwrap() http.ResponseWriter { return w.ResponseWriter }

// answer answers a stop: a POST that names a request by its id.
func (r *stopRegistry) answer(writer http.ResponseWriter, request *http.Request) {
	writer.Header().Set(stopAnswerHeader, stopAnswered)
	if request.Method != http.MethodPost {
		writer.Header().Set("Allow", http.MethodPost)
		http.Error(writer, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	id, valid := requestID(request.Header)
	switch {
	case !valid:
		http.Error(writer, requestIDHeader+" must hold the id of the request to stop", http.StatusBadRequest)
	case !r.stop(id, request.Header):
		http.Error(writer, "no request of this caller is in flight under this id", http.StatusNotFound)
	default:
		writer.WriteHeader(http.StatusNoContent)
	}
}

// stopped reports whether a stop ended the request.
func (n *namedRequest) stopped() bool {
	return n != nil && context.Cause(n.request) == errStopped
}

// carryPromptDetails gives counts the prompt token details of the counts
// before them when they have none of their own: the engine splits a prompt
// into cached and other tokens on the first chunk of a stream and on its
// last, and a stopped stream has no last chunk.
func carryPromptDetails(before, counts map[string]any) {
	if _, own := counts[promptDetailsMember].(map[string]any); own {
		return
	}
	if details, known := before[promptDetailsMember].(map[string]any); known {
		counts[promptDetailsMember] = details
	}
}
