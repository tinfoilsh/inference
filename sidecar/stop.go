package main

// Stop. A gateway whose caller has gone asks the sidecar to stop the caller's
// request: a POST to stopPath with the id it gave that request. The sidecar
// ends its request to the model server, where the engine gives up a
// generation whose caller went away, and ends the stream as the stream's own
// end would have, with the latest counts in the trailer. A response says in
// stoppableHeader that it can be stopped.

import (
	"context"
	"errors"
	"net/http"
	"sync"
)

const (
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

// stop ends the request in flight under id and reports whether there was one.
// An id is stopped once.
func (r *stopRegistry) stop(id string) bool {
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
