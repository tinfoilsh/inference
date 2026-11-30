package main

// Priority and limits a request carries in headers, set by the gateway or
// the router in front of the enclave.

import (
	"bytes"
	"encoding/json"
	"errors"
	"math"
	"net/http"
	"slices"
	"strconv"
	"strings"
)

const (
	priorityHeader        = "X-Tinfoil-Priority"
	completionCountHeader = "X-Tinfoil-Completion-Count"
	outputLimitHeader     = "X-Tinfoil-Max-Output-Tokens"
	modelHeader           = "X-Tinfoil-Model"

	responsesPath = "/v1/responses"

	ruleHeaderValue = "header_value"
	ruleModelHeader = "model_header"
)

// outputLimitFields are the fields a path reads as its output token limit.
// The header's value is written to the first.
var outputLimitFields = map[string][]string{
	chatCompletionsPath: {"max_completion_tokens", "max_tokens"},
	responsesPath:       {"max_output_tokens"},
}

// integerHeader reads a header that holds one integer from least to most.
// present is false when the request does not carry the header.
func integerHeader(header http.Header, name string, least, most int64) (value int64, present bool, err error) {
	values := header.Values(name)
	if len(values) == 0 {
		return 0, false, nil
	}
	if len(values) == 1 {
		value, err := strconv.ParseInt(strings.TrimSpace(values[0]), 10, 64)
		if err == nil && value >= least && value <= most {
			return value, true, nil
		}
	}
	return 0, true, refuse(ruleHeaderValue, "header %s must be one integer from %d to %d", name, least, most)
}

// priorityOf is the queue priority a request's header sets, 0 without one.
func priorityOf(header http.Header) (int64, error) {
	priority, _, err := integerHeader(header, priorityHeader, math.MinInt32, math.MaxInt32)
	return priority, err
}

// namedModel is the model a request's header names, "" without one.
func namedModel(header http.Header) (string, error) {
	named := header.Values(modelHeader)
	if len(named) > 1 {
		return "", refuse(ruleModelHeader, "header %s must have one value", modelHeader)
	}
	if len(named) == 0 {
		return "", nil
	}
	return strings.TrimSpace(named[0]), nil
}

// headerEdits returns the members the request's headers set and those they
// drop: the completion count, the output limit, and a priority of the body's
// own. document is changed to match.
func headerEdits(request *http.Request, document map[string]any) (set map[string]string, drop []string, err error) {
	set = map[string]string{}
	write := func(field string, value int64) {
		set[field] = strconv.FormatInt(value, 10)
		document[field] = float64(value)
	}
	remove := func(field string) {
		if _, written := document[field]; written {
			drop = append(drop, field)
			delete(document, field)
		}
	}
	remove(priorityField)
	if request.URL.Path == chatCompletionsPath {
		count, present, err := integerHeader(request.Header, completionCountHeader, 1, maxConnectionRequests)
		if err != nil {
			return nil, nil, err
		}
		if present {
			write(choicesField, count)
		}
	}
	if fields := outputLimitFields[request.URL.Path]; fields != nil {
		limit, present, err := integerHeader(request.Header, outputLimitHeader, 1, math.MaxInt64)
		if err != nil {
			return nil, nil, err
		}
		if present {
			write(fields[0], limit)
			for _, field := range fields[1:] {
				remove(field)
			}
		}
	}
	return set, drop, nil
}

// editMembers returns the JSON object in body with each top-level member in
// set holding the JSON value given, and without the members in drop.
// body is one object without repeated keys.
func editMembers(body []byte, set map[string]string, drop ...string) ([]byte, error) {
	malformed := errors.New("the body is not a JSON object")
	decoder := json.NewDecoder(bytes.NewReader(body))
	if token, err := decoder.Token(); err != nil || token != json.Delim('{') {
		return nil, malformed
	}
	opening := int(decoder.InputOffset())
	// kept holds the members that stay, each from the end of the one before it.
	kept := make([]byte, 0, len(body))
	replaced := map[string]bool{}
	position := opening
	for decoder.More() {
		key, err := decoder.Token()
		if err != nil {
			return nil, malformed
		}
		var raw json.RawMessage
		if err := decoder.Decode(&raw); err != nil {
			return nil, malformed
		}
		end := int(decoder.InputOffset())
		member := body[position:end]
		position = end
		name, _ := key.(string)
		if slices.Contains(drop, name) {
			continue
		}
		if len(kept) == 0 {
			// The first member that stays loses the comma of one dropped before it.
			if rest := bytes.TrimLeft(member, " \t\r\n"); len(rest) > 0 && rest[0] == ',' {
				member = rest[1:]
			}
		}
		if value, ok := set[name]; ok {
			kept = append(kept, member[:len(member)-len(raw)]...)
			kept = append(kept, value...)
			replaced[name] = true
			continue
		}
		kept = append(kept, member...)
	}
	var added []string
	for name, value := range set {
		if !replaced[name] {
			added = append(added, `"`+name+`":`+value)
		}
	}
	slices.Sort(added)
	result := make([]byte, 0, len(body)+len(strings.Join(added, ","))+1)
	result = append(result, body[:opening]...)
	result = append(result, strings.Join(added, ",")...)
	if len(added) > 0 && len(kept) > 0 {
		result = append(result, ',')
	}
	result = append(result, kept...)
	return append(result, body[position:]...), nil
}
