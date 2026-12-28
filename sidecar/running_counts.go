package main

// Running counts. A gateway that cannot read the response learns the tokens
// of a stream from the trailer at its end. When it gives a metered request an
// id, the sidecar asks the engine to count on every chunk, so that the counts
// so far are known at any point of the stream, and takes out of each chunk
// the counts its caller would not have been sent otherwise.

import (
	"context"
	"encoding/hex"
	"net/http"
	"slices"
	"strings"
)

const (
	// requestIDHeader carries the id a gateway gives a request: requestIDBytes
	// random bytes in lowercase hexadecimal.
	requestIDHeader = "X-Tinfoil-Request-Id"
	requestIDBytes  = 16
	requestIDDigits = "0123456789abcdef"

	completionsPath = "/v1/completions"
	promptField     = "prompt"
	usageMember     = "usage"

	includeUsageOption  = "include_usage"
	runningCountsOption = "continuous_usage_stats"
	// runningCountsOptions are the stream options that make the engine count
	// on every chunk.
	runningCountsOptions = `{"` + includeUsageOption + `":true,"` + runningCountsOption + `":true}`
)

// countedPaths are the paths whose streams can count on every chunk.
var countedPaths = []string{chatCompletionsPath, completionsPath}

// namedRequest is a request for one stream that a gateway gave an id.
type namedRequest struct {
	id string
	// asked is set when the body asked for the counts on every chunk itself.
	asked bool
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

// countedID returns the id of a request whose stream may be counted on every
// chunk: a metered request with an id, on one of countedPaths.
func countedID(request *http.Request) (string, bool) {
	if !metered(request) || !slices.Contains(countedPaths, request.URL.Path) {
		return "", false
	}
	return requestID(request.Header)
}

// withRunningCounts returns the body of a request for one stream of one
// choice with the stream options that make the engine count on every chunk,
// and whether the body asked for those counts itself. ok is false for every
// other body, which is forwarded as it came: one that asks for no stream, one
// that asks for several choices or prompts, whose chunks each count one of
// them alone, and one whose stream options hold more than the two switches.
func withRunningCounts(path string, body []byte) (counted []byte, asked, ok bool) {
	document := decodeMembers(body, streamField, choicesField, promptField, streamOptionsField)
	if stream, _ := document[streamField].(bool); !stream || !asksForOneChoice(path, document) {
		return nil, false, false
	}
	if asked, ok = asksForRunningCounts(document[streamOptionsField]); !ok {
		return nil, false, false
	}
	counted, err := editMembers(body, map[string]string{streamOptionsField: runningCountsOptions})
	if err != nil || len(counted) > maxRequestBytes {
		return nil, false, false
	}
	return counted, asked, true
}

// asksForOneChoice reports whether a body asks for one choice from one
// prompt. Every chunk of its stream then counts the whole request.
func asksForOneChoice(path string, document map[string]any) bool {
	switch choices := document[choicesField].(type) {
	case nil:
	case float64:
		if choices != 1 {
			return false
		}
	default:
		return false
	}
	if path != completionsPath {
		return true
	}
	// One prompt is a text or a list of token numbers. A list of anything
	// else holds a prompt in each entry, and a prompt over maxMemberBytes is
	// not read, so it counts as several.
	switch prompt := document[promptField].(type) {
	case string:
		return true
	case []any:
		if len(prompt) == 0 {
			return false
		}
		_, isToken := prompt[0].(float64)
		return isToken
	}
	return false
}

// asksForRunningCounts reads the stream options a body came with: whether
// they ask for the counts on every chunk, as the engine reads them, and
// whether they hold nothing but the two switches the sidecar sets.
func asksForRunningCounts(value any) (asked, known bool) {
	options, isObject := value.(map[string]any)
	if value != nil && !isObject {
		return false, false
	}
	switches := map[string]bool{}
	for name, option := range options {
		set, isSwitch := option.(bool)
		if name != includeUsageOption && name != runningCountsOption || option != nil && !isSwitch {
			return false, false
		}
		switches[name] = set
	}
	return switches[includeUsageOption] && switches[runningCountsOption], true
}
