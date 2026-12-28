package main

// Stop. A gateway that cannot read the response learns the tokens of a stream
// from the trailer at its end. So that it need not let a request run to that
// end after its caller has gone, it gives a metered chat request an id and
// asks the sidecar to stop it: a POST to stopPath with the id. The sidecar
// ends its request to the model server, where the engine gives up a
// generation whose caller went away, and ends the stream as the stream's own
// end would have, with the latest counts in the trailer. Those are the counts
// so far only on an engine that counts on every chunk, for a request with one
// choice: a response to such a request says in stoppableHeader that it can be
// stopped, and no other is.

import (
	"context"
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
	// stoppableHeader is stoppableValue on a response that a stop can end.
	stoppableHeader = "X-Tinfoil-Stoppable"
	stoppableValue  = "true"
	// maxStoppableRequests bounds the requests in flight that a stop can end:
	// several times the request workers that may be alive at once.
	maxStoppableRequests = 4096

	promptDetailsMember = "prompt_tokens_details"
)

// errStopped is why the request to the model server ended when a stop ended it.
var errStopped = errors.New("the request was stopped")

// namedRequest is a request for one choice that a gateway gave an id.
type namedRequest struct {
	id string
	// request is the context of the request to the model server, and end
	// ends that request for the reason it is given.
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

// stoppableID returns the id of a request that a stop may come to name: a
// metered chat request with an id.
func stoppableID(request *http.Request) (string, bool) {
	if !metered(request) || request.URL.Path != chatCompletionsPath {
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
	limit    int
	mutex    sync.Mutex
	inFlight map[string]*namedRequest
}

func newStopRegistry() *stopRegistry {
	return &stopRegistry{limit: maxStoppableRequests, inFlight: map[string]*namedRequest{}}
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

// stop ends the request in flight under id and reports whether there was one:
// never without a registry. An id is stopped once.
func (r *stopRegistry) stop(id string) bool {
	if r == nil {
		return false
	}
	r.mutex.Lock()
	named, known := r.inFlight[id]
	delete(r.inFlight, id)
	r.mutex.Unlock()
	if known {
		named.end(errStopped)
	}
	return known
}

// answer serves stopPath itself and passes every other path on to next.
func (r *stopRegistry) answer(next http.Handler) http.Handler {
	return http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		if request.URL.Path != stopPath {
			next.ServeHTTP(writer, request)
			return
		}
		if request.Method != http.MethodPost {
			writer.Header().Set("Allow", http.MethodPost)
			http.Error(writer, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		id, valid := requestID(request.Header)
		switch {
		case !valid:
			http.Error(writer, requestIDHeader+" must hold the id of the request to stop", http.StatusBadRequest)
		case !r.stop(id):
			http.Error(writer, "no request in flight has this id", http.StatusNotFound)
		default:
			writer.WriteHeader(http.StatusNoContent)
		}
	})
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
