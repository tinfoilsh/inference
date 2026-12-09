package main

import (
	"net/http"

	"github.com/tinfoilsh/inference/sidecar/policy"
)

// decisionsMaxBodyBytes bounds the whole request body.
const decisionsMaxBodyBytes = 16 << 20

// decisionFields are the top-level fields of a decision request.
var decisionFields = map[string]func(value any) bool{
	"cache_salt":        textWithin(maxCallerSaltBytes),
	"input":             isTextOrList,
	"model":             textWithin(speechMaxNameBytes),
	"questions":         isList,
	"read_twice":        isBoolean,
	"safety_identifier": textWithin(speechMaxNameBytes),
}

// decisionRule is the rule for the decisions path.
type decisionRule struct {
	// salter, when set, sets each request's cache salt from its caller.
	salter *cacheSalter
}

func newDecisionRule(options policy.Options) decisionRule {
	rule := decisionRule{}
	if options.CallerSalt {
		rule.salter = newCacheSalter()
	}
	return rule
}

func (rule decisionRule) admit(request *http.Request) ([]byte, error) {
	limit := decisionsMaxBodyBytes
	if rule.salter != nil {
		limit -= cacheSaltGrowth
	}
	body, document, err := readJSONObject(request, limit)
	if err != nil {
		return nil, err
	}
	if err := inspectFields(document, decisionFields); err != nil {
		return nil, err
	}
	// Omission selects the default; an explicit null is not a boolean.
	if value, present := document["read_twice"]; present && value == nil {
		return nil, refuse(ruleFieldValue, "field %q must be a boolean", "read_twice")
	}
	if rule.salter != nil {
		return rule.salter.apply(request, body, document)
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
