package main

import (
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/tinfoilsh/inference/sidecar/policy"
)

// postJSON sends one JSON body through a strict policy with one route.
func postJSON(t *testing.T, route, path, body string, options policy.Options) (int, []string) {
	t.Helper()
	var received []string
	backend := http.HandlerFunc(func(_ http.ResponseWriter, request *http.Request) {
		forwarded, _ := io.ReadAll(request.Body)
		received = append(received, string(forwarded))
	})
	handler := withRequestPolicy(backend, newRequestPolicy([]string{route}, modelServer{}, options))
	request := httptest.NewRequest(http.MethodPost, path, strings.NewReader(body))
	request.Header.Set("Content-Type", "application/json")
	recorder := httptest.NewRecorder()
	handler.ServeHTTP(recorder, request)
	return recorder.Code, received
}

func TestDecisionsAdmitsTheDocumentedShape(t *testing.T) {
	admitted := map[string]string{
		"read twice on":     `{"model":"decision","input":"x","questions":[{"type":"predicate","instructions":"y"}],"read_twice":true}`,
		"read twice off":    `{"model":"decision","input":"x","questions":[{"type":"predicate","instructions":"y"}],"read_twice":false}`,
		"text input":        `{"model":"decision-large","input":"Is this spam?","questions":[{"type":"predicate","instructions":"Is it spam?"}]}`,
		"message input":     `{"model":"decision-small","input":[{"role":"user","content":[{"type":"input_text","text":"hi"}]}],"questions":[{"type":"choice","instructions":"Pick","choices":[{"value":"a"},{"value":true}]}],"safety_identifier":"user-1"}`,
		"with a cache salt": `{"model":"decision-medium","input":"x","questions":[{"type":"predicate","instructions":"y"}],"cache_salt":"k3VbGm0nQ2xYtR8uJ5sLwZ1aPq4dHf7eCi9oNb6vXyA"}`,
	}
	for name, body := range admitted {
		status, received := postJSON(t, policy.RouteDecisions, policy.DecisionsPath, body, defaultTestOptions)
		if status != http.StatusOK || len(received) != 1 || received[0] != body {
			t.Errorf("%s: status %d, forwarded %q", name, status, received)
		}
	}
	refused := map[string]string{
		"read twice string":        `{"model":"decision","input":"x","questions":[],"read_twice":"true"}`,
		"read twice number":        `{"model":"decision","input":"x","questions":[],"read_twice":1}`,
		"read twice null":          `{"model":"decision","input":"x","questions":[],"read_twice":null}`,
		"cache salt of other type": `{"model":"m","input":"x","questions":[],"cache_salt":7}`,
		"joint reads":              `{"model":"m","input":"x","questions":[],"joint":true}`,
		"request identifier":       `{"model":"m","input":"x","questions":[],"request_id":"chosen"}`,
		"priority":                 `{"model":"m","input":"x","questions":[],"priority":-100}`,
		"model of other type":      `{"model":["m"],"input":"x","questions":[]}`,
		"input of other type":      `{"model":"m","input":{"role":"user"},"questions":[]}`,
		"questions as a map":       `{"model":"m","input":"x","questions":{"q":{}}}`,
		"repeated key":             `{"model":"decision-small","model":"decision-large","input":"x","questions":[]}`,
		"non-finite number":        `{"model":"m","input":"x","questions":[],"zz":NaN}`,
		"byte order mark":          "\xef\xbb\xbf" + `{"model":"m","input":"x","questions":[]}`,
		"second document":          `{"model":"m","input":"x","questions":[]}{"joint":true}`,
		"chat request instead":     `{"model":"m","messages":[{"role":"user","content":"hi"}]}`,
	}
	for name, body := range refused {
		if status, received := postJSON(t, policy.RouteDecisions, policy.DecisionsPath, body, defaultTestOptions); status != http.StatusBadRequest || len(received) != 0 {
			t.Errorf("%s: status %d, forwarded %q", name, status, received)
		}
	}
	oversized := `{"model":"m","input":"` + strings.Repeat("a", decisionsMaxBodyBytes) + `","questions":[]}`
	if status, _ := postJSON(t, policy.RouteDecisions, policy.DecisionsPath, oversized, defaultTestOptions); status != http.StatusRequestEntityTooLarge {
		t.Errorf("oversized body: status %d", status)
	}
	if status, _ := postJSON(t, policy.RouteDecisions, "/v1/chat/completions", admitted["text input"], defaultTestOptions); status != http.StatusNotFound {
		t.Errorf("a path outside the route: status %d", status)
	}
}

func TestEmbeddingsAdmitsTheOpenAIFields(t *testing.T) {
	texts := strings.TrimSuffix(strings.Repeat(`"a",`, embeddingsMaxInputs), ",")
	admitted := map[string]string{
		"one text":             `{"model":"nomic-embed-text","input":"hello"}`,
		"several texts":        `{"model":"nomic-embed-text","input":["a","b"],"encoding_format":"base64","dimensions":256,"user":"u-1"}`,
		"the most texts":       `{"input":[` + texts + `]}`,
		"token ids":            `{"input":[101,7592,102]}`,
		"lists of token ids":   `{"input":[[101,7592,102],[4294967295]]}`,
		"null optionals":       `{"input":"hello","model":null,"dimensions":null}`,
		"dimension as 256.0":   `{"input":"hello","dimensions":256.0}`,
		"empty text is a text": `{"input":""}`,
	}
	for name, body := range admitted {
		status, received := postJSON(t, policy.RouteEmbeddings, policy.EmbeddingsPath, body, defaultTestOptions)
		if status != http.StatusOK || len(received) != 1 || received[0] != body {
			t.Errorf("%s: status %d, forwarded %q", name, status, received)
		}
	}
	refused := map[string]string{
		"texts and token ids":   `{"input":["a",[1,2]]}`,
		"token ids and texts":   `{"input":[[1,2],"a"]}`,
		"token ids and a list":  `{"input":[1,[2]]}`,
		"negative token id":     `{"input":[-1]}`,
		"fractional token id":   `{"input":[1.5]}`,
		"token id out of range": `{"input":[4294967296]}`,
		"token id as a string":  `{"input":[["101"]]}`,
		"empty list":            `{"input":[]}`,
		"empty token list":      `{"input":[[]]}`,
		"nested too deep":       `{"input":[[[1]]]}`,
		"too many texts":        `{"input":[` + texts + `,"a"]}`,
		"too many token lists":  `{"input":[` + strings.TrimSuffix(strings.Repeat(`[1],`, embeddingsMaxInputs+1), ",") + `]}`,
		"too many token ids":    `{"input":[` + strings.TrimSuffix(strings.Repeat(`1,`, embeddingsMaxSize+1), ",") + `]}`,
		"input as an object":    `{"input":{"text":"a"}}`,
		"no input":              `{"model":"nomic-embed-text"}`,
		"null input":            `{"input":null}`,
		"long model name":       `{"input":"a","model":"` + strings.Repeat("m", speechMaxNameBytes+1) + `"}`,
		"fractional dimension":  `{"input":"a","dimensions":0.5}`,
		"dimension of zero":     `{"input":"a","dimensions":0}`,
		"truncation":            `{"input":"a","truncate_prompt_tokens":-1}`,
		"priority":              `{"input":"a","priority":-1}`,
		"request identifier":    `{"input":"a","request_id":"chosen"}`,
		"chat messages":         `{"messages":[{"role":"user","content":"a"}]}`,
		"unknown field":         `{"input":"a","normalize":false}`,
		"repeated key":          `{"input":"a","input":[1]}`,
		"second document":       `{"input":"a"}{"input":[1]}`,
		"non-finite number":     `{"input":"a","dimensions":Infinity}`,
	}
	for name, body := range refused {
		if status, received := postJSON(t, policy.RouteEmbeddings, policy.EmbeddingsPath, body, defaultTestOptions); status != http.StatusBadRequest || len(received) != 0 {
			t.Errorf("%s: status %d, forwarded %q", name, status, received)
		}
	}
	oversized := `{"input":"` + strings.Repeat("a", embeddingsMaxBodyBytes) + `"}`
	if status, _ := postJSON(t, policy.RouteEmbeddings, policy.EmbeddingsPath, oversized, defaultTestOptions); status != http.StatusRequestEntityTooLarge {
		t.Errorf("oversized body: status %d", status)
	}
}

func TestChatRequiresABooleanStream(t *testing.T) {
	for body, status := range map[string]int{
		chatBody(`,"stream":true`):    http.StatusOK,
		chatBody(`,"stream":false`):   http.StatusOK,
		chatBody(`,"stream":null`):    http.StatusOK,
		chatBody(`,"stream":1`):       http.StatusBadRequest,
		chatBody(`,"stream":0`):       http.StatusBadRequest,
		chatBody(`,"stream":"false"`): http.StatusOK,
		chatBody(`,"stream":"True"`):  http.StatusOK,
		chatBody(`,"stream":"yes"`):   http.StatusBadRequest,
		chatBody(`,"stream":""`):      http.StatusBadRequest,
		chatBody(`,"stream":[true]`):  http.StatusBadRequest,
	} {
		if got, _ := postJSON(t, policy.RouteChat, "/v1/chat/completions", body, defaultTestOptions); got != status {
			t.Errorf("%s: status %d, want %d", body, got, status)
		}
	}
}

func TestChatAcceptsOnlyTheMediaItsPolicyLists(t *testing.T) {
	const (
		inputAudio = `{"type":"input_audio","input_audio":{"data":"UklGRiQAAABXQVZF","format":"wav"}}`
		audioURL   = `{"type":"audio_url","audio_url":{"url":"data:audio/wav;base64,UklGRiQAAABXQVZF"}}`
		text       = `{"type":"text","text":"what is this"}`
	)
	none := policy.Options{Media: []string{}}
	audio := policy.Options{Media: []string{policy.MediaAudio}}
	both := policy.Options{Media: []string{policy.MediaImage, policy.MediaAudio}}
	cases := []struct {
		name    string
		options policy.Options
		part    string
		status  int
	}{
		{"text with no media", none, text, http.StatusOK},
		{"image by default", defaultTestOptions, inlineImage, http.StatusOK},
		{"image with no media", none, inlineImage, http.StatusBadRequest},
		{"image on an audio model", audio, inlineImage, http.StatusBadRequest},
		{"audio by default", defaultTestOptions, inputAudio, http.StatusBadRequest},
		{"audio URL by default", defaultTestOptions, audioURL, http.StatusBadRequest},
		{"audio on an audio model", audio, inputAudio, http.StatusOK},
		{"audio URL on an audio model", audio, audioURL, http.StatusOK},
		{"audio with both", both, inputAudio, http.StatusOK},
		{"image with both", both, inlineImage, http.StatusOK},
		{"audio as a bare string", audio, `{"type":"input_audio","input_audio":"UklGRiQAAABXQVZF"}`, http.StatusBadRequest},
		{"audio data that is a path", audio, `{"type":"input_audio","input_audio":{"data":"/etc/hostname","format":"wav"}}`, http.StatusBadRequest},
		{"audio data that is a location", audio, `{"type":"input_audio","input_audio":{"data":"http://127.0.0.1:8001/health","format":"wav"}}`, http.StatusBadRequest},
		{"audio without a format", audio, `{"type":"input_audio","input_audio":{"data":"UklGRiQAAABXQVZF"}}`, http.StatusBadRequest},
		{"audio format with separators", audio, `{"type":"input_audio","input_audio":{"data":"UklGRiQAAABXQVZF","format":"wav;base64,AAAA"}}`, http.StatusBadRequest},
		{"audio with another field", audio, `{"type":"input_audio","input_audio":{"data":"UklGRiQAAABXQVZF","format":"wav","url":"http://127.0.0.1"}}`, http.StatusBadRequest},
		{"remote audio URL", audio, `{"type":"audio_url","audio_url":{"url":"http://127.0.0.1:8001/health"}}`, http.StatusBadRequest},
		{"local audio URL", audio, `{"type":"audio_url","audio_url":{"url":"file:///dev/zero"}}`, http.StatusBadRequest},
		{"audio URL that is a path", audio, `{"type":"audio_url","audio_url":"/dev/zero"}`, http.StatusBadRequest},
		{"audio URL with a parameter", audio, `{"type":"audio_url","audio_url":{"url":"data:audio/wav;x=1;base64,UklGRg=="}}`, http.StatusBadRequest},
		{"audio URL that is not base64", audio, `{"type":"audio_url","audio_url":{"url":"data:audio/wav;base64,/etc/hostname"}}`, http.StatusBadRequest},
		{"audio with an identifier", audio, `{"type":"input_audio","input_audio":{"data":"UklGRiQAAABXQVZF","format":"wav"},"uuid":"clip-1"}`, http.StatusBadRequest},
	}
	for _, test := range cases {
		if status, _ := postJSON(t, policy.RouteChat, "/v1/chat/completions", chatBody("", test.part), test.options); status != test.status {
			t.Errorf("%s: status %d, want %d", test.name, status, test.status)
		}
	}
}

func TestChatBoundsTheMediaOfARequest(t *testing.T) {
	turns := func(images int) string {
		messages := make([]string, images)
		for i := range messages {
			messages[i] = `{"role":"user","content":[` + inlineImage + `]}`
		}
		return `{"model":"gpt-oss-120b","messages":[` + strings.Join(messages, ",") + `]}`
	}
	one := make([]string, maxFeatureItems+1)
	for i := range one {
		one[i] = inlineImage
	}
	cases := []struct {
		name   string
		body   string
		status int
	}{
		{"as many as the gate takes, in one message", chatBody("", one[1:]...), http.StatusOK},
		{"one more, in one message", chatBody("", one...), http.StatusBadRequest},
		{"as many as the gate takes, one a turn", turns(maxFeatureItems), http.StatusOK},
		{"one more, one a turn", turns(maxFeatureItems + 1), http.StatusBadRequest},
	}
	for _, test := range cases {
		if status, _ := postJSON(t, policy.RouteChat, "/v1/chat/completions", test.body, defaultTestOptions); status != test.status {
			t.Errorf("%s: status %d, want %d", test.name, status, test.status)
		}
	}
}

func TestStrictPolicyDropsServerHeaders(t *testing.T) {
	var seen http.Header
	backend := http.HandlerFunc(func(_ http.ResponseWriter, request *http.Request) { seen = request.Header.Clone() })
	handler := withRequestPolicy(backend, newRequestPolicy(policy.DefaultRoutes, modelServer{}, defaultTestOptions))
	request := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(chatBody("")))
	request.Header.Set("Content-Type", "application/json")
	request.Header.Set("x-vllm-priority", "-1000")
	request.Header.Set("X-Session-ID", "someone-else")
	request.Header.Set("X-data-parallel-rank", "3")
	request.Header.Set("endpoint-load-metrics-format", "json")
	request.Header.Set(usageRequestHeader, "true")
	recorder := httptest.NewRecorder()
	handler.ServeHTTP(recorder, request)
	if recorder.Code != http.StatusOK {
		t.Fatalf("status %d", recorder.Code)
	}
	for _, header := range serverHeaders {
		if value := seen.Get(header); value != "" {
			t.Errorf("%s reached the model server: %q", header, value)
		}
	}
	if seen.Get(usageRequestHeader) != "true" || seen.Get("Content-Type") != "application/json" {
		t.Errorf("headers the model server path needs were dropped: %v", seen)
	}
}

func TestChatRefusesRegexConstraintsWhenAskedTo(t *testing.T) {
	refusing := policy.Options{Media: policy.DefaultMedia, RefuseRegex: true}
	schema := `,"response_format":{"type":"json_schema","json_schema":{"name":"x","schema":{"type":"string","pattern":"^[a-z]+$"}}}`
	cases := []struct {
		name, extra string
		options     policy.Options
		status      int
	}{
		{"regex constraint by default", `,"structured_outputs":{"regex":"[a-z]+"}`, defaultTestOptions, http.StatusOK},
		{"regex constraint", `,"structured_outputs":{"regex":"[a-z]+"}`, refusing, http.StatusBadRequest},
		{"empty regex constraint", `,"structured_outputs":{"regex":""}`, refusing, http.StatusBadRequest},
		{"whitespace pattern", `,"structured_outputs":{"json":{"type":"object"},"whitespace_pattern":"[ ]?"}`, refusing, http.StatusBadRequest},
		{"null regex constraint", `,"structured_outputs":{"regex":null,"choice":["a","b"]}`, refusing, http.StatusOK},
		{"choice constraint", `,"structured_outputs":{"choice":["yes","no"]}`, refusing, http.StatusOK},
		{"grammar constraint", `,"structured_outputs":{"grammar":"root ::= \"ok\""}`, refusing, http.StatusOK},
		{"schema with a pattern", schema, refusing, http.StatusOK},
		{"no constraints", "", refusing, http.StatusOK},
	}
	for _, test := range cases {
		body := chatBody(test.extra)
		status, received := postJSON(t, policy.RouteChat, "/v1/chat/completions", body, test.options)
		if status != test.status {
			t.Errorf("%s: status %d, want %d", test.name, status, test.status)
		}
		if forwarded := len(received) == 1 && received[0] == body; forwarded != (test.status == http.StatusOK) {
			t.Errorf("%s: the model server received %q", test.name, received)
		}
	}
}

// The production router adds fields of its own to the requests it forwards.
func TestRoutesAdmitWhatTheRouterAdds(t *testing.T) {
	const salt = `"cache_salt":"k3VbGm0nQ2xYtR8uJ5sLwZ1aPq4dHf7eCi9oNb6vXyA"`
	cases := map[string]struct{ route, path, body string }{
		"chat":       {policy.RouteChat, "/v1/chat/completions", chatBody(`,"stream":true,"stream_options":{"include_usage":true,"continuous_usage_stats":true},` + salt)},
		"responses":  {policy.RouteChat, "/v1/responses", `{"model":"m","input":"hi","stream":true,"stream_options":{"include_usage":true,"continuous_usage_stats":true},` + salt + `}`},
		"decisions":  {policy.RouteDecisions, policy.DecisionsPath, `{"model":"decision-small","input":"x","questions":[{"type":"predicate","instructions":"y"}],` + salt + `}`},
		"embeddings": {policy.RouteEmbeddings, policy.EmbeddingsPath, `{"model":"nomic-embed-text","input":"x"}`},
	}
	for name, test := range cases {
		if status, received := postJSON(t, test.route, test.path, test.body, defaultTestOptions); status != http.StatusOK || len(received) != 1 {
			t.Errorf("%s: status %d, forwarded %d requests", name, status, len(received))
		}
	}
}

func TestDecisionsDeriveTheCacheSaltWhenTheConfigAsksForIt(t *testing.T) {
	options := policy.Options{Media: policy.DefaultMedia, CallerSalt: true}
	var forwarded []string
	backend := http.HandlerFunc(func(_ http.ResponseWriter, request *http.Request) {
		body, _ := io.ReadAll(request.Body)
		forwarded = append(forwarded, string(body))
	})
	handler := withRequestPolicy(backend, newRequestPolicy([]string{policy.RouteDecisions}, modelServer{}, options))
	send := func(credential string) int {
		request := httptest.NewRequest(http.MethodPost, policy.DecisionsPath, strings.NewReader(`{"model":"decision-small","input":"x","questions":[],"cache_salt":"callers-own"}`))
		request.Header.Set("Content-Type", "application/json")
		if credential != "" {
			request.Header.Set(authorizationHeader, credential)
		}
		recorder := httptest.NewRecorder()
		handler.ServeHTTP(recorder, request)
		return recorder.Code
	}
	if send(vectorCredential) != http.StatusOK || send(otherCallerHeader) != http.StatusOK || len(forwarded) != 2 {
		t.Fatalf("forwarded %d requests", len(forwarded))
	}
	first, _ := decode([]byte(forwarded[0]))[cacheSaltField].(string)
	second, _ := decode([]byte(forwarded[1]))[cacheSaltField].(string)
	if !saltShape.MatchString(first) || !saltShape.MatchString(second) || first == second || strings.Contains(forwarded[0], "callers-own") {
		t.Errorf("salts %q and %q, body %q", first, second, forwarded[0])
	}
}
