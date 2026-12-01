package main

// Route rules: the function that admits or refuses the requests of each route.

import (
	"net/http"

	"github.com/tinfoilsh/inference/sidecar/policy"
)

type admitter func(request *http.Request) ([]byte, error)

// rules builds the rule of each route from the options of its policy.
var rules = map[string]func(options policy.Options) admitter{
	policy.RouteChat:          func(options policy.Options) admitter { return newChatRule(options).admit },
	policy.RouteDecisions:     func(options policy.Options) admitter { return newDecisionRule(options).admit },
	policy.RouteEmbeddings:    func(policy.Options) admitter { return admitEmbedding },
	policy.RouteSpeech:        func(policy.Options) admitter { return presetSpeech.admit },
	policy.RouteSpeechClone:   func(policy.Options) admitter { return clonedSpeech.admit },
	policy.RouteTranscription: func(policy.Options) admitter { return admitTranscription },
}

// inspectFields requires each field to be listed and non-null values to pass.
func inspectFields(document map[string]any, fields map[string]func(value any) bool) error {
	for name, value := range document {
		check, accepted := fields[name]
		if !accepted {
			return refuse(ruleField, "field %q is not accepted", name)
		}
		if value != nil && !check(value) {
			return refuse(ruleFieldValue, "field %q has a value that is not accepted", name)
		}
	}
	return nil
}
