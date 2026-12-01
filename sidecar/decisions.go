package main

import (
	"net/http"
)

// decisionsMaxBodyBytes bounds the whole request body.
const decisionsMaxBodyBytes = 16 << 20

// decisionFields are the top-level fields of a decision request.
var decisionFields = map[string]func(value any) bool{
	"cache_salt":        textWithin(maxCallerSaltBytes),
	"input":             isTextOrList,
	"model":             textWithin(speechMaxNameBytes),
	"questions":         isList,
	"safety_identifier": textWithin(speechMaxNameBytes),
}

func admitDecision(request *http.Request) ([]byte, error) {
	body, document, err := readJSONObject(request, decisionsMaxBodyBytes)
	if err != nil {
		return nil, err
	}
	if err := inspectFields(document, decisionFields); err != nil {
		return nil, err
	}
	return body, nil
}

func isList(value any) bool {
	_, ok := value.([]any)
	return ok
}

func isTextOrList(value any) bool {
	return isText(value) || isList(value)
}
