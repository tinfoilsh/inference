package main

import (
	"math"
	"net/http"
	"slices"
)

const (
	embeddingsMaxBodyBytes = 2_000_000
	// The most inputs one request may carry. Each input is one engine request,
	// and a single-use worker may add at most this many (MAX_CONNECTION_REQUESTS
	// in vllm/single_use/relay.py): beyond it the engine fails the whole request.
	embeddingsMaxInputs = 256
	// The most token ids of one input, and the largest dimension to ask for.
	embeddingsMaxSize      = 1 << 16
	embeddingsMaxUserBytes = 256
	maxTokenID             = math.MaxUint32
)

// embeddingFields are the fields of an OpenAI embedding request.
var embeddingFields = map[string]func(value any) bool{
	"dimensions":      countWithin(embeddingsMaxSize),
	"encoding_format": textWithin(speechMaxNameBytes),
	"input":           isEmbeddingInput,
	"model":           textWithin(speechMaxNameBytes),
	"user":            textWithin(embeddingsMaxUserBytes),
}

func admitEmbedding(request *http.Request) ([]byte, error) {
	body, document, err := readJSONObject(request, embeddingsMaxBodyBytes)
	if err != nil {
		return nil, err
	}
	if err := inspectFields(document, embeddingFields); err != nil {
		return nil, err
	}
	if document["input"] == nil {
		return nil, refuse(ruleFieldValue, "field %q is required", "input")
	}
	return body, nil
}

// isEmbeddingInput accepts one text, a list of texts, one list of token ids or
// a list of such lists. Lists are bounded, not empty and of one form.
func isEmbeddingInput(value any) bool {
	if isText(value) {
		return true
	}
	inputs, ok := value.([]any)
	if !ok || len(inputs) == 0 {
		return false
	}
	switch inputs[0].(type) {
	case string:
		return len(inputs) <= embeddingsMaxInputs && !slices.ContainsFunc(inputs, func(input any) bool { return !isText(input) })
	case []any:
		return len(inputs) <= embeddingsMaxInputs && !slices.ContainsFunc(inputs, func(input any) bool { return !isTokenList(input) })
	default:
		return isTokenList(value)
	}
}

// isTokenList accepts a bounded, non-empty list of token ids.
func isTokenList(value any) bool {
	tokens, ok := value.([]any)
	if !ok || len(tokens) == 0 || len(tokens) > embeddingsMaxSize {
		return false
	}
	for _, token := range tokens {
		number, ok := token.(float64)
		if !ok || number < 0 || number > maxTokenID || number != math.Trunc(number) {
			return false
		}
	}
	return true
}
