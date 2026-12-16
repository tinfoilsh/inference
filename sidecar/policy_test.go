package main

import (
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"testing"

	"github.com/tinfoilsh/inference/sidecar/policy"
)

const inlineImage = `{"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgo="}}`

var defaultTestOptions = policy.Options{Media: policy.DefaultMedia}

// inspectBody applies the chat rule of a default policy to one body.
func inspectBody(body []byte) error {
	return inspectBodyWith(defaultTestOptions, body)
}

// inspectBodyWith applies the chat rule of a policy with options to one body.
func inspectBodyWith(options policy.Options, body []byte) error {
	document, err := decodeObject(body)
	if err != nil {
		return err
	}
	_, _, err = newChatRule(options).inspect(body, document, nil)
	return err
}

func chatBody(extra string, parts ...string) string {
	content := `"hi"`
	if len(parts) > 0 {
		content = "[" + strings.Join(parts, ",") + "]"
	}
	return `{"model":"gpt-oss-120b","messages":[{"role":"user","content":` + content + `}]` + extra + `}`
}

// unsalted returns a body the policy forwarded without its cache salt.
func unsalted(t *testing.T, forwarded []byte) string {
	t.Helper()
	body, err := editMembers(forwarded, nil, cacheSaltField)
	if err != nil {
		t.Errorf("the forwarded body %q is not a JSON object", forwarded)
	}
	return string(body)
}

func TestStrictPolicyAdmitsOrdinaryRequests(t *testing.T) {
	bodies := map[string]string{
		"text chat":           chatBody(""),
		"inline image":        chatBody("", `{"type":"text","text":"what is this"}`, inlineImage),
		"thinking switch":     chatBody(`,"chat_template_kwargs":{"enable_thinking":false,"reasoning_effort":"high"}`),
		"schema with pattern": chatBody(`,"response_format":{"type":"json_schema","json_schema":{"name":"x","schema":{"type":"string","pattern":"^[a-z]{1,8}(-[0-9]+)?$"}}}`),
		"tool named pattern":  chatBody(`,"tools":[{"type":"function","function":{"name":"grep","parameters":{"type":"object","properties":{"pattern":{"type":"string"}}}}}]`),
		"text mentions uuid":  chatBody("", `{"type":"text","text":"\"uuid\": \"mm_processor_kwargs\" http://example.com"}`),
		"responses input":     `{"model":"gpt-oss-120b","input":[{"role":"user","content":[{"type":"input_text","text":"hi"}]}]}`,
		"thinking part":       chatBody("", `{"type":"thinking","thinking":"the user greets me","closed":true}`, `{"type":"text","text":"hi"}`),
		"text as a bare part": chatBody("", `"hi"`, `{"type":"text","text":"there"}`),
		"tool reference part": chatBody("", `{"type":"text","text":"hi"}`, `{"type":"tool_reference","name":"get_weather"}`),
		"untyped picture":     chatBody("", `{"type":"text","text":"what is this"}`, `{"image_url":"data:image/png;base64,iVBORw0KGgo="}`),
		"untyped picture url": chatBody("", `{"type":"text","text":"what is this"}`, `{"image_url":{"url":"data:image/png;base64,iVBORw0KGgo="}}`),
	}
	for name, body := range bodies {
		t.Run(name, func(t *testing.T) {
			if err := inspectBody([]byte(body)); err != nil {
				t.Fatalf("refused: %v", err)
			}
		})
	}
}

func TestStrictPolicyRefusesTrustedCallerFields(t *testing.T) {
	nested := strings.Repeat("(", maxPatternNesting+1) + "a" + strings.Repeat(")", maxPatternNesting+1)
	bodies := map[string]string{
		"loader arguments":         chatBody(`,"mm_processor_kwargs":{"subfolder":"../../../tmp/x"}`),
		"escaped field name":       chatBody(`,"mm_processor_\u006bwargs":{"x":1}`),
		"media loader arguments":   chatBody(`,"media_io_kwargs":{"image":{"image_mode":"L"}}`),
		"request template":         chatBody(`,"chat_template":"{{ 7*7 }}"`),
		"template in an argument":  chatBody(`,"chat_template_kwargs":{"chat_template":"{{ 7*7 }}"}`),
		"tokenize switch":          chatBody(`,"chat_template_kwargs":{"enable_thinking":true,"tokenize":false}`),
		"template arguments list":  chatBody(`,"chat_template_kwargs":["enable_thinking"]`),
		"remote image":             chatBody("", `{"type":"image_url","image_url":{"url":"http://127.0.0.1:8001/metrics"}}`),
		"remote image as string":   chatBody("", `{"type":"image_url","image_url":"https://example.com/a.png"}`),
		"local file":               chatBody("", `{"type":"image_url","image_url":{"url":"file:///etc/passwd"}}`),
		"processor fetched image":  chatBody("", `{"type":"image_pil","image_pil":"http://127.0.0.1:8001/version"}`),
		"shared cache identifier":  chatBody("", `{"type":"image_url","image_url":null,"uuid":"invoice-scan-0001"}`),
		"identifier beside data":   chatBody("", strings.Replace(inlineImage, "}}", `},"uuid":"x"}`, 1)),
		"nested schema pattern":    chatBody(`,"response_format":{"type":"json_schema","json_schema":{"name":"x","schema":{"type":"string","pattern":"` + nested + `"}}}`),
		"nested pattern key":       chatBody(`,"structured_outputs":{"json":{"type":"object","patternProperties":{"` + nested + `":{"type":"string"}}}}`),
		"nested tool pattern":      chatBody(`,"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"a":{"type":"string","pattern":"` + nested + `"}}}}}]`),
		"long regex":               chatBody(`,"structured_outputs":{"regex":"` + strings.Repeat("a", maxPatternBytes+1) + `"}`),
		"duplicate key":            `{"model":"m","messages":[],"messages":[{"role":"user","content":"hi"}]}`,
		"duplicate nested key":     chatBody(`,"chat_template_kwargs":{"thinking":true,"thinking":false}`),
		"trailing document":        chatBody("") + `{"mm_processor_kwargs":{}}`,
		"byte order mark":          "\xef\xbb\xbf" + chatBody(""),
		"not an object":            `[{"model":"m"}]`,
		"non-finite number":        chatBody(`,"temperature":NaN`),
		"invalid utf-8":            chatBody("", "{\"type\":\"text\",\"text\":\"\xff\"}"),
		"part that is a number":    chatBody("", `7`),
		"part without a type":      chatBody("", `{"text":"hi"}`),
		"remote image, bare text":  chatBody("", `"look"`, `{"type":"image_url","image_url":{"url":"http://127.0.0.1:8001/metrics"}}`),
		"untyped remote picture":   chatBody("", `{"image_url":"https://example.com/a.png"}`),
		"untyped picture and more": chatBody("", `{"image_url":"data:image/png;base64,iVBORw0KGgo=","image_embeds":"AAAA"}`),
		"untyped embeddings":       chatBody("", `{"image_embeds":"AAAA"}`),
		"untyped audio":            chatBody("", `{"audio_url":"data:audio/wav;base64,UklGRg=="}`),
		"untyped video":            chatBody("", `{"video_url":"data:video/mp4;base64,AAAA"}`),
	}
	for name, body := range bodies {
		t.Run(name, func(t *testing.T) {
			if err := inspectBody([]byte(body)); err == nil {
				t.Fatal("admitted")
			}
		})
	}
}

func TestPatternNestingCountsGroupsOnly(t *testing.T) {
	deep := func(levels int) string {
		return strings.Repeat("(", levels) + "a" + strings.Repeat(")", levels)
	}
	balanced := `[^()]*`
	for range 8 {
		balanced = `(?:[^()]|\(` + balanced + `\))*`
	}
	admitted := map[string]string{
		"groups at the limit":            deep(maxPatternNesting),
		"escaped brackets":               strings.Repeat(`\(\[\{`, 20) + "a",
		"classes of opening brackets":    strings.Repeat(`[(\[{]\w+ `, 20),
		"repetition counts":              strings.Repeat(`a{1,3}`, 40),
		"brackets matched to 8 levels":   "^" + balanced + "$",
		"groups in a row":                strings.Repeat("(a)", 60),
		"an unclosed class to the end":   `[\]` + deep(maxPatternNesting+1),
		"a closing bracket without open": strings.Repeat(")", 40) + deep(maxPatternNesting),
	}
	for name, pattern := range admitted {
		if err := boundPattern(pattern); err != nil {
			t.Errorf("%s: refused: %v", name, err)
		}
	}
	refused := map[string]string{
		"groups past the limit":          deep(maxPatternNesting + 1),
		"non-capturing groups":           strings.Repeat("(?:", maxPatternNesting+1) + "a" + strings.Repeat(")", maxPatternNesting+1),
		"after an empty class":           "[]" + deep(maxPatternNesting+1),
		"after a class holding a group":  "[(]" + deep(maxPatternNesting+1),
		"after a class closed early":     "[]a]" + deep(maxPatternNesting+1),
		"after an escaped backslash":     `\\` + deep(maxPatternNesting+1),
		"after a backslash in a class":   `[\\]` + deep(maxPatternNesting+1),
		"between escaped brackets":       `\(` + deep(maxPatternNesting+1) + `\)`,
		"with classes between the opens": strings.Repeat("([a])?(", maxPatternNesting+1) + "a",
	}
	for name, pattern := range refused {
		var refusal *refusal
		if err := boundPattern(pattern); !errors.As(err, &refusal) || refusal.rule != rulePatternNesting {
			t.Errorf("%s: got %v, want a refusal by %s", name, err, rulePatternNesting)
		}
	}
}

func TestStrictPolicyAtTheProxy(t *testing.T) {
	type seen struct {
		path, body string
		header     http.Header
	}
	var upstream []seen
	backend := http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		body, _ := io.ReadAll(request.Body)
		upstream = append(upstream, seen{request.URL.Path, string(body), request.Header.Clone()})
	})
	guarded := httptest.NewServer(withRequestPolicy(backend, newRequestPolicy(policy.DefaultRoutes, modelServer{}, defaultTestOptions)))
	defer guarded.Close()

	post := func(path, contentType, body string) int {
		t.Helper()
		request, _ := http.NewRequest(http.MethodPost, guarded.URL+path, strings.NewReader(body))
		request.Header.Set("Content-Type", contentType)
		request.Header.Set("Authorization", "Bearer customer-key")
		request.Header.Set("X-Request-Id", "chosen-by-the-caller")
		response, err := http.DefaultClient.Do(request)
		if err != nil {
			t.Fatal(err)
		}
		response.Body.Close()
		return response.StatusCode
	}

	body := chatBody("", inlineImage)
	if status := post("/v1/chat/completions", "application/json", body); status != http.StatusOK {
		t.Fatalf("ordinary request: status %d", status)
	}
	if len(upstream) != 1 || unsalted(t, []byte(upstream[0].body)) != body {
		t.Fatalf("the admitted body must reach the model server unchanged but for its cache salt, got %+v", upstream)
	}
	for _, header := range credentialHeaders {
		if value := upstream[0].header.Get(header); value != "" {
			t.Errorf("%s reached the model server: %q", header, value)
		}
	}

	refused := []struct {
		name, path, contentType, body string
		status                        int
	}{
		{"trusted-caller field", "/v1/chat/completions", "application/json", chatBody(`,"mm_processor_kwargs":{}`), http.StatusBadRequest},
		{"json subtype the model server would parse", "/tokenize", "application/vnd.x+json", chatBody(`,"mm_processor_kwargs":{}`), http.StatusUnsupportedMediaType},
		{"route outside the policy", "/v1/load_lora_adapter", "application/json", `{}`, http.StatusNotFound},
		{"trailing slash", "/v1/chat/completions/", "application/json", chatBody(""), http.StatusNotFound},
	}
	for _, test := range refused {
		if status := post(test.path, test.contentType, test.body); status != test.status {
			t.Errorf("%s: status %d, want %d", test.name, status, test.status)
		}
	}
	if len(upstream) != 1 {
		t.Fatalf("refused requests reached the model server: %+v", upstream[1:])
	}

	response, err := http.Get(guarded.URL + "/health")
	if err != nil {
		t.Fatal(err)
	}
	response.Body.Close()
	if len(upstream) != 2 || upstream[1].path != "/health" {
		t.Fatalf("GET /health must pass through, got %+v", upstream)
	}
}

func TestPolicyOffChangesNothing(t *testing.T) {
	backend := http.HandlerFunc(func(http.ResponseWriter, *http.Request) {})
	if handler := withRequestPolicy(backend, requestPolicy{}); handler == nil {
		t.Fatal("no handler")
	}
	selected, err := selectPolicy(policy.Settings{}, modelServer{})
	if err != nil || selected.enabled {
		t.Fatalf("default policy = %v, %v; want off", selected, err)
	}
	if _, err := selectPolicy(policy.Settings{Policy: "strcit"}, modelServer{}); err == nil {
		t.Fatal("a misspelled policy name must fail startup")
	}
	if _, err := selectPolicy(policy.Settings{Routes: policy.RouteChat}, modelServer{}); err == nil {
		t.Fatal("routes without a policy must fail startup")
	}
}

func TestStrictPolicyAdmitsOnlyItsRoutes(t *testing.T) {
	selected, err := selectPolicy(policy.Settings{Policy: policy.PolicyStrict}, modelServer{})
	if err != nil {
		t.Fatal(err)
	}
	for _, path := range policy.RoutePaths(policy.RouteChat) {
		if selected.admit[path] == nil {
			t.Errorf("the default routes must admit %s", path)
		}
	}
	if selected.admit[policy.SpeechPath] != nil {
		t.Error("the default routes must not admit speech")
	}
	selected, err = selectPolicy(policy.Settings{Policy: policy.PolicyStrict, Routes: policy.RouteSpeech}, modelServer{})
	if err != nil {
		t.Fatal(err)
	}
	if len(selected.admit) != 1 || selected.admit[policy.SpeechPath] == nil {
		t.Errorf("a speech policy admits %d paths, want only %s", len(selected.admit), policy.SpeechPath)
	}
	if _, err := selectPolicy(policy.Settings{Policy: policy.PolicyStrict, Routes: "speech,speech-clone"}, modelServer{}); err == nil {
		t.Error("two rules for one path must fail startup")
	}
	for _, name := range policy.RouteNames() {
		if rules[name] == nil && name != policy.RouteRealtime && name != policy.RouteDiarization {
			t.Errorf("route %q has no rule", name)
		}
	}
}

func TestStrictPolicyClosesOtherMethodsAndPaths(t *testing.T) {
	reached := 0
	backend := http.HandlerFunc(func(http.ResponseWriter, *http.Request) { reached++ })
	guarded := withRequestPolicy(backend, newRequestPolicy(policy.DefaultRoutes, modelServer{}, defaultTestOptions))
	cases := []struct {
		method, path, upgrade string
		status                int
	}{
		{http.MethodGet, healthPath, "", http.StatusOK},
		{http.MethodHead, healthPath, "", http.StatusOK},
		{http.MethodGet, modelsPath, "", http.StatusOK},
		{http.MethodGet, metricsPath, "", http.StatusOK},
		{http.MethodGet, "/docs", "", http.StatusNotFound},
		{http.MethodGet, "/v1/chat/completions", "", http.StatusNotFound},
		{http.MethodGet, healthPath + "?body", "", http.StatusBadRequest},
		{http.MethodGet, healthPath, "websocket", http.StatusBadRequest},
		{http.MethodPost, "/v1/chat/completions", "h2c", http.StatusBadRequest},
		{http.MethodDelete, modelsPath, "", http.StatusMethodNotAllowed},
		{http.MethodPut, "/v1/chat/completions", "", http.StatusMethodNotAllowed},
	}
	want := 0
	for _, test := range cases {
		var body io.Reader
		if strings.HasSuffix(test.path, "?body") {
			body = strings.NewReader("a read with a body")
		}
		request := httptest.NewRequest(test.method, test.path, body)
		if test.upgrade != "" {
			request.Header.Set(upgradeHeader, test.upgrade)
		}
		recorder := httptest.NewRecorder()
		guarded.ServeHTTP(recorder, request)
		if recorder.Code != test.status {
			t.Errorf("%s %s: status %d, want %d", test.method, test.path, recorder.Code, test.status)
		}
		if test.status == http.StatusOK {
			want++
		}
	}
	if reached != want {
		t.Errorf("%d requests reached the model server, want %d", reached, want)
	}
}

// numbered returns count token ids as a JSON list, or as the keys of an object.
func numbered(count int, asObject bool) string {
	entries := make([]string, count)
	for index := range entries {
		entries[index] = strconv.Itoa(index + 10)
		if asObject {
			entries[index] = `"` + entries[index] + `":1`
		}
	}
	if asObject {
		return "{" + strings.Join(entries, ",") + "}"
	}
	return "[" + strings.Join(entries, ",") + "]"
}

func TestStrictPolicyBoundsTokenLists(t *testing.T) {
	words := func(count, length int) string {
		entries := make([]string, count)
		for index := range entries {
			entries[index] = `"` + strings.Repeat("w", length) + `"`
		}
		return "[" + strings.Join(entries, ",") + "]"
	}
	admitted := map[string]string{
		"allowed tokens at the limit": `,"allowed_token_ids":` + numbered(maxAllowedTokens, false),
		"biased tokens at the limit":  `,"logit_bias":` + numbered(maxBiasedTokens, true),
		"stop tokens at the limit":    `,"min_tokens":1,"stop_token_ids":` + numbered(maxStopTokens, false),
		"scored tokens at the limit":  `,"logprobs":true,"logprob_token_ids":` + numbered(maxScoredTokens, false),
		"banned words at the limit":   `,"bad_words":` + words(maxBannedWords, maxBannedBytes),
		"lists left out":              `,"allowed_token_ids":null,"logit_bias":null`,
	}
	for name, extra := range admitted {
		if err := inspectBody([]byte(chatBody(extra))); err != nil {
			t.Errorf("%s was refused: %v", name, err)
		}
	}
	refused := map[string]string{
		"too many allowed tokens": `,"allowed_token_ids":` + numbered(maxAllowedTokens+1, false),
		"too many biased tokens":  `,"logit_bias":` + numbered(maxBiasedTokens+1, true),
		"too many stop tokens":    `,"min_tokens":1,"stop_token_ids":` + numbered(maxStopTokens+1, false),
		"too many scored tokens":  `,"logprob_token_ids":` + numbered(maxScoredTokens+1, false),
		"too many banned words":   `,"bad_words":` + words(maxBannedWords+1, 1),
		"a long banned word":      `,"bad_words":` + words(1, maxBannedBytes+1),
	}
	for name, extra := range refused {
		if err := inspectBody([]byte(chatBody(extra))); err == nil {
			t.Errorf("%s was admitted", name)
		}
	}
	responses := `{"model":"gpt-oss-120b","input":"hi","logit_bias":` + numbered(maxBiasedTokens+1, true) + `}`
	if err := inspectBody([]byte(responses)); err == nil {
		t.Error("too many biased tokens were admitted on a responses request")
	}
}

func TestStrictPolicyBoundsRepetitionDetection(t *testing.T) {
	detection := func(longest, shortest, count int) string {
		return fmt.Sprintf(`,"repetition_detection":{"max_pattern_size":%d,"min_pattern_size":%d,"min_count":%d}`, longest, shortest, count)
	}
	for name, extra := range map[string]string{
		"at the bounds": detection(maxRepetitionPattern, maxRepetitionPattern, maxRepetitionCount),
		"switched off":  detection(0, 0, 0),
		"left out":      `,"repetition_detection":null`,
	} {
		if err := inspectBody([]byte(chatBody(extra))); err != nil {
			t.Errorf("repetition detection %s was refused: %v", name, err)
		}
	}
	for extra, rule := range map[string]string{
		detection(maxRepetitionPattern+1, 1, 2): ruleRepetition + ".max_pattern_size",
		detection(8, maxRepetitionPattern+1, 2): ruleRepetition + ".min_pattern_size",
		detection(8, 1, maxRepetitionCount+1):   ruleRepetition + ".min_count",
		// vLLM would read a number out of these.
		`,"repetition_detection":{"max_pattern_size":"4096","min_count":2}`: ruleRepetition + ".max_pattern_size",
		`,"repetition_detection":{"max_pattern_size":8,"min_count":true}`:   ruleRepetition + ".min_count",
		`,"repetition_detection":"{}"`:                                      ruleRepetition,
	} {
		refused, ok := inspectBody([]byte(chatBody(extra))).(*refusal)
		if !ok || refused.rule != rule || refused.status != http.StatusBadRequest {
			t.Errorf("want a refusal under rule %q, got %+v", rule, refused)
		}
	}
}

func TestStrictPolicyBoundsTheCharactersOfPatterns(t *testing.T) {
	constraint := func(field, pattern string) string {
		return chatBody(`,"structured_outputs":{"` + field + `":"` + pattern + `"}`)
	}
	schema := func(pattern string) string {
		return chatBody(`,"response_format":{"type":"json_schema","json_schema":{"name":"x","schema":{"type":"string","pattern":"` + pattern + `"}}}`)
	}
	for name, body := range map[string]string{
		"white space":             constraint("regex", `\n\t `),
		"an escaped control":      constraint("regex", `a\\x00b`),
		"a white space pattern":   constraint("whitespace_pattern", `[ \n]*`),
		"a schema of white space": schema(`^\n$`),
	} {
		if err := inspectBody([]byte(body)); err != nil {
			t.Errorf("a pattern of %s was refused: %v", name, err)
		}
	}
	for name, body := range map[string]string{
		"a NUL":                           constraint("regex", `a\u0000b`),
		"another control character":       constraint("regex", `a\u001bb`),
		"a NUL in a white space pattern":  constraint("whitespace_pattern", `\u0000`),
		"a NUL in a schema":               schema(`a\u0000b`),
		"a long white space pattern":      constraint("whitespace_pattern", strings.Repeat(" ", maxPatternBytes+1)),
		"a NUL in a pattern property key": chatBody(`,"structured_outputs":{"json":{"type":"object","patternProperties":{"a\u0000":{"type":"string"}}}}`),
	} {
		if err := inspectBody([]byte(body)); err == nil {
			t.Errorf("a pattern with %s was admitted", name)
		}
	}
}

func TestTokenListRefusalsNameTheirField(t *testing.T) {
	long := `,"bad_words":["` + strings.Repeat("w", maxBannedBytes+1) + `"]`
	many := `,"stop_token_ids":[` + strings.TrimSuffix(strings.Repeat("1,", maxStopTokens+1), ",") + `]`
	for body, rule := range map[string]string{
		chatBody(long): ruleTokenList + "." + bannedWordsField,
		chatBody(many): ruleTokenList + ".stop_token_ids",
	} {
		refused, ok := inspectBody([]byte(body)).(*refusal)
		if !ok || refused.rule != rule || refused.status != http.StatusBadRequest {
			t.Errorf("want a refusal under rule %q, got %+v", rule, refused)
		}
	}
}

func TestARequestAsksForNoMoreAnswersThanAWorkerMayAskTheEngineFor(t *testing.T) {
	asking := func(answers string) error { return inspectBody([]byte(chatBody(`,"n":` + answers))) }
	for _, answers := range []string{"1", "2", strconv.Itoa(maxConnectionRequests), "null"} {
		if err := asking(answers); err != nil {
			t.Errorf("n of %s was refused: %v", answers, err)
		}
	}
	for _, answers := range []string{strconv.Itoa(maxConnectionRequests + 1), "300", "1e9", `"257"`, `"2"`, "true", "[1]"} {
		refused, ok := asking(answers).(*refusal)
		if !ok || refused.rule != ruleChoices || refused.status != http.StatusBadRequest {
			t.Errorf("n of %s: want a refusal under rule %q, got %+v", answers, ruleChoices, refused)
		}
	}
}

// softTokenOptions lists one processor argument, as a config would.
var softTokenOptions = policy.Options{
	Media:              policy.DefaultMedia,
	ProcessorArguments: map[string][]int64{"max_soft_tokens": {70, 140, 280, 560, 1120}},
}

func TestStrictPolicyAdmitsTheProcessorArgumentsItsConfigLists(t *testing.T) {
	withArguments := func(arguments string) []byte {
		return []byte(chatBody(`,"` + processorArgumentsField + `":` + arguments))
	}
	for name, arguments := range map[string]string{
		"a listed number":         `{"max_soft_tokens":560}`,
		"the smallest":            `{"max_soft_tokens":70}`,
		"the largest":             `{"max_soft_tokens":1120}`,
		"white space around it":   "{ \"max_soft_tokens\" :\n\t560 }",
		"an escaped name":         `{"max_soft_\u0074okens":560}`,
		"no arguments":            `{}`,
		"null in place of a list": `null`,
	} {
		if err := inspectBodyWith(softTokenOptions, withArguments(arguments)); err != nil {
			t.Errorf("%s: refused: %v", name, err)
		}
		// Without a list the field is refused whatever it holds.
		refused, ok := inspectBody(withArguments(arguments)).(*refusal)
		if !ok || refused.rule != ruleTrustedField+"."+processorArgumentsField {
			t.Errorf("%s: a policy that lists no argument gave %+v", name, refused)
		}
	}
	unlisted, value := ruleArgument, ruleArgument+".max_soft_tokens"
	for arguments, rule := range map[string]string{
		`{"max_soft_tokens":300}`:                                          value,
		`{"max_soft_tokens":0}`:                                            value,
		`{"max_soft_tokens":-560}`:                                         value,
		`{"max_soft_tokens":5600}`:                                         value,
		`{"max_soft_tokens":560.0}`:                                        value,
		`{"max_soft_tokens":5.6e2}`:                                        value,
		`{"max_soft_tokens":"560"}`:                                        value,
		`{"max_soft_tokens":true}`:                                         value,
		`{"max_soft_tokens":null}`:                                         value,
		`{"max_soft_tokens":[560]}`:                                        value,
		`{"max_soft_tokens":{"max_soft_tokens":560}}`:                      value,
		`{"images_kwargs":{"max_soft_tokens":300}}`:                        value,
		`{"max_soft_tokens":560,"images_kwargs":{"max_soft_tokens":"70"}}`: value,
		`[560]`:                 unlisted,
		`"max_soft_tokens=560"`: unlisted,
		`560`:                   unlisted,
		`false`:                 unlisted,
	} {
		refused, ok := inspectBodyWith(softTokenOptions, withArguments(arguments)).(*refusal)
		if !ok || refused.rule != rule || refused.status != http.StatusBadRequest {
			t.Errorf("%s: want a refusal under rule %q, got %+v", arguments, rule, refused)
		}
	}
	// The other fields for trusted callers stay refused beside a list.
	for _, field := range refusedFields {
		body := []byte(chatBody(`,"` + field + `":{},"` + processorArgumentsField + `":{"max_soft_tokens":560}`))
		if err := inspectBodyWith(softTokenOptions, body); err == nil {
			t.Errorf("field %q was admitted beside a listed argument", field)
		}
	}
}

func TestUnlistedArgumentsAreLeftOutOfTheForwardedRequest(t *testing.T) {
	var forwarded []string
	backend := http.HandlerFunc(func(_ http.ResponseWriter, request *http.Request) {
		body, _ := io.ReadAll(request.Body)
		forwarded = append(forwarded, string(body))
	})
	guarded := httptest.NewServer(withRequestPolicy(backend, newRequestPolicy(policy.DefaultRoutes, modelServer{}, softTokenOptions)))
	defer guarded.Close()
	processor := func(arguments string) string { return `,"` + processorArgumentsField + `":` + arguments }
	template := func(arguments string) string { return `,"` + templateArgumentsField + `":` + arguments }
	tools := `[{"type":"function","function":{"name":"f"}}]`
	for name, test := range map[string]struct{ sent, forwarded string }{
		"an unlisted processor argument":     {processor(`{"a":1}`), ""},
		"one beside a listed argument":       {processor(`{"patch_size":8,"max_soft_tokens":560,"do_resize":false}`), processor(`{"max_soft_tokens":560}`)},
		"a name in another case":             {processor(`{"Max_soft_tokens":560}`), ""},
		"a name a caller chose":              {processor(`{"` + secretMarker + `":560}`), ""},
		"the image argument group":           {processor(`{"images_kwargs":{"max_soft_tokens":560}}`), processor(`{"max_soft_tokens":560}`)},
		"the group beside the argument":      {processor(`{"max_soft_tokens":70,"images_kwargs":{"max_soft_tokens":560,"size":{"height":9}}}`), processor(`{"max_soft_tokens":70}`)},
		"other argument groups":              {processor(`{"text_kwargs":{"padding":"max_length"},"images_kwargs":[560]}`), ""},
		"loader arguments":                   {processor(`{"subfolder":"../../../tmp/x","cache_dir":"/tmp/x"}`), ""},
		"tokenizer arguments":                {template(`{"padding":"max_length","max_length":20000000}`), ""},
		"an unlisted template argument":      {template(`{"custom_flag":1,"enable_thinking":false}`), template(`{"enable_thinking":false}`)},
		"arguments the top level has":        {template(`{"add_generation_prompt":false,"continue_final_message":true,"documents":[{"text":"x"}]}`), ""},
		"switches of the templates":          {template(`{"preserve_thinking":true,"clear_thinking":false}`), template(`{"preserve_thinking":true,"clear_thinking":false}`)},
		"a switch that is not a boolean":     {template(`{"preserve_thinking":"yes","thinking":true}`), template(`{"thinking":true}`)},
		"tools for the template":             {template(`{"tools":` + tools + `}`), template(`{"tools":` + tools + `}`)},
		"tools that are not a list":          {template(`{"tools":"f"}`), ""},
		"a long pattern in what is left out": {processor(`{"a":{"pattern":"`+strings.Repeat("a", maxPatternBytes+1)+`"},"max_soft_tokens":70}`) + template(`{"b":{"regex":"`+strings.Repeat("(", maxPatternNesting+1)+`"}}`), processor(`{"max_soft_tokens":70}`)},
		"a request identifier":               {`,"request_id":"chosen"`, ""},
		"a null request identifier":          {`,"request_id":null`, ""},
		"stream as a word":                   {`,"stream":"TRUE"`, `,"stream":true`},
		"stream as the other word":           {`,"stream":"false"`, `,"stream":false`},
		"several at once":                    {`,"request_id":"x","stream":"true"` + processor(`{"a":1}`) + template(`{"b":2,"thinking":false}`), `,"stream":true` + template(`{"thinking":false}`)},
		"listed arguments, nothing to do":    {processor(`{ "max_soft_tokens" : 560 }`) + template(`{ "enable_thinking" : true }`), processor(`{ "max_soft_tokens" : 560 }`) + template(`{ "enable_thinking" : true }`)},
	} {
		forwarded = nil
		status := send(t, guarded, http.MethodPost, "/v1/chat/completions", jsonContentType, chatBody(test.sent))
		if status != http.StatusOK || len(forwarded) != 1 || unsalted(t, []byte(forwarded[0])) != chatBody(test.forwarded) {
			t.Errorf("%s: status %d, forwarded %q, want %q", name, status, forwarded, chatBody(test.forwarded))
		}
	}
}

func TestListedProcessorArgumentsReachTheModelServerOnEveryChatPath(t *testing.T) {
	var forwarded []string
	backend := http.HandlerFunc(func(_ http.ResponseWriter, request *http.Request) {
		body, _ := io.ReadAll(request.Body)
		forwarded = append(forwarded, request.URL.Path+" "+unsalted(t, body))
	})
	guarded := httptest.NewServer(withRequestPolicy(backend, newRequestPolicy(policy.DefaultRoutes, modelServer{}, softTokenOptions)))
	defer guarded.Close()
	post := func(path, body string) int {
		t.Helper()
		return send(t, guarded, http.MethodPost, path, jsonContentType, body)
	}
	with := func(path, arguments string) string {
		extra := `,"` + processorArgumentsField + `":` + arguments
		if path == "/v1/responses" {
			return `{"model":"m","input":"hi"` + extra + `}`
		}
		return chatBody(extra)
	}
	paths := policy.RoutePaths(policy.RouteChat)
	for _, path := range paths {
		admitted := with(path, `{"max_soft_tokens": 560}`)
		if status := post(path, admitted); status != http.StatusOK {
			t.Errorf("%s: a listed argument got status %d", path, status)
		}
		if len(forwarded) == 0 || forwarded[len(forwarded)-1] != path+" "+admitted {
			t.Errorf("%s: the admitted body did not reach the model server unchanged", path)
		}
		for _, arguments := range []string{`{"max_soft_tokens":300}`, `{"max_soft_tokens":560.0}`} {
			if status := post(path, with(path, arguments)); status != http.StatusBadRequest {
				t.Errorf("%s: %s got status %d", path, arguments, status)
			}
		}
	}
	if len(forwarded) != len(paths) {
		t.Errorf("%d requests reached the model server, want one for each of %v", len(forwarded), paths)
	}
}

// The limits stay at half of what the model server sizes its lists for.
func TestTokenListLimitsStayUnderTheirCeilings(t *testing.T) {
	ceilings := map[string]int{
		"allowed_token_ids": 512,
		"logit_bias":        512,
		"stop_token_ids":    64,
		"logprob_token_ids": 64,
		"bad_words":         16,
	}
	for field, limit := range tokenListLimits {
		if ceiling, known := ceilings[field]; !known || limit > ceiling {
			t.Errorf("%s admits %d entries", field, limit)
		}
	}
	if len(tokenListLimits) != len(ceilings) || maxBannedBytes > 16 {
		t.Error("the token list limits and their ceilings differ")
	}
}
