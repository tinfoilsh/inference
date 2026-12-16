package main

import "net/http"

// decisionsMaxBodyBytes bounds the whole request body.
const decisionsMaxBodyBytes = 16 << 20

// decisionFields are the top-level fields of a decision request.
var decisionFields = map[string]func(value any) bool{
	"cache_salt":        textWithin(maxCallerSaltBytes),
	"input":             isTextOrList,
	"model":             textWithin(speechMaxNameBytes),
	"questions":         isList,
	"safety_identifier": textWithin(speechMaxNameBytes),
	"user_cache_secret": textWithin(maxCallerSaltBytes),
}

// decisionRule is the rule for the decisions path.
type decisionRule struct {
	// salter sets each request's cache salt from its caller.
	salter *cacheSalter
}

func newDecisionRule() decisionRule {
	return decisionRule{salter: newCacheSalter()}
}

func (rule decisionRule) admit(request *http.Request) ([]byte, error) {
	limit := decisionsMaxBodyBytes - cacheSaltGrowth
	body, document, err := readJSONObject(request, limit)
	if err != nil {
		return nil, err
	}
	if err := inspectFields(document, decisionFields); err != nil {
		return nil, err
	}
	return rule.salter.apply(request, body, document)
}

func isList(value any) bool {
	_, ok := value.([]any)
	return ok
}

func isTextOrList(value any) bool {
	return isText(value) || isList(value)
}
