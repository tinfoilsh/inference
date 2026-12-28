package main

// Request policy. SIDECAR_REQUEST_POLICY=strict admits a list of routes, each
// with one rule for its requests; count counts what strict would refuse.

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"mime"
	"net"
	"net/http"
	"net/url"
	"slices"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/flynn/noise"

	"github.com/tinfoilsh/inference/sidecar/policy"
)

const (
	// Longest regular expression a request may carry, and how deeply its
	// groups may nest.
	maxPatternBytes   = 1024
	maxPatternNesting = 64

	inlineMediaScheme = "data:"

	// Most entries of a request's token lists: half of the model server's buffers.
	maxAllowedTokens = 512
	maxBiasedTokens  = 512
	maxStopTokens    = 64
	maxScoredTokens  = 64
	maxBannedWords   = 16
	maxBannedBytes   = 16
	bannedWordsField = "bad_words"

	// Bounds on what a request may ask of repetition detection.
	maxRepetitionPattern = 64
	maxRepetitionCount   = 64
	minRepetitionCount   = 2
	repetitionField      = "repetition_detection"

	jsonContentType = "application/json"
	tokenizePath    = "/tokenize"
	streamField     = "stream"
	choicesField    = "n"

	constraintsField        = "structured_outputs"
	processorArgumentsField = "mm_processor_kwargs"
	imageArgumentsField     = "images_kwargs"
	templateArgumentsField  = "chat_template_kwargs"
	requestNameField        = "request_id"

	audioURLPart        = "audio_url"
	inputAudioPart      = "input_audio"
	audioDataField      = "data"
	audioFormatField    = "format"
	maxAudioFormatBytes = 16
	upgradeHeader       = "Upgrade"
)

// Rule names. A refusal for a field from a fixed list also names it, after a
// dot; a name never holds anything a caller chose.
const (
	ruleBodyRead         = "unreadable_body"
	ruleBodySize         = "body_size"
	ruleContentType      = "content_type"
	ruleDuplicateKey     = "duplicate_key"
	ruleEncoding         = "body_encoding"
	ruleField            = "field"
	ruleFieldValue       = "field_value"
	ruleForm             = "form"
	ruleFormFile         = "form_file"
	ruleInlineAudio      = "inline_audio"
	ruleChoices          = "choices"
	ruleJSON             = "json"
	ruleMediaCount       = "media_count"
	ruleMediaReference   = "media_reference"
	ruleMethod           = "method"
	rulePartIdentifier   = "content_part_identifier"
	rulePartShape        = "content_part"
	rulePartType         = "content_part_type"
	rulePatternCharacter = "pattern_character"
	rulePatternLength    = "pattern_length"
	rulePatternNesting   = "pattern_nesting"
	ruleArgument         = "processor_argument"
	ruleRegexConstraint  = "regex_constraint"
	ruleRepetition       = "repetition_detection"
	ruleReadBody         = "read_with_body"
	ruleRoute            = "route"
	ruleSpeechLength     = "speech_input_length"
	ruleSpeechTask       = "speech_task"
	ruleStreamType       = "stream_type"
	ruleTemplateArgument = "template_argument"
	ruleTokenList        = "token_list"
	ruleTrustedField     = "trusted_field"
	ruleUpgrade          = "protocol_upgrade"
)

// readOnlyPaths are the paths a strict policy lets GET and HEAD read.
var readOnlyPaths = []string{healthPath, metricsPath, modelsPath}

// refusedFields are top-level request fields meant for trusted callers.
var refusedFields = []string{
	"chat_template",
	"kv_transfer_params",
	"media_io_kwargs",
	"prompt_embeds",
	"vllm_xargs",
}

// templateArguments are the chat_template_kwargs keys that reach the template,
// each with the values it may hold. Any other key is left out of the request:
// the model server drops the ones no template reads.
var templateArguments = map[string]func(value any) bool{
	"clear_thinking":    isBoolean,
	"enable_thinking":   anyValue,
	"preserve_thinking": isBoolean,
	"reasoning_effort":  anyValue,
	"thinking":          anyValue,
	"tools":             isObjectList,
}

// refusedTemplateArguments are refused by the model server as well.
var refusedTemplateArguments = []string{"chat_template", "tokenize"}

// textPartTypes are the message part types every chat route accepts.
var textPartTypes = []string{
	"input_text", "output_text", "reasoning_text", "refusal", "summary_text", "text", "thinking", "tool_reference",
}

// mediaPartTypes are the message part types for each kind of media.
var mediaPartTypes = map[string][]string{
	policy.MediaImage: {"image_url", "input_image"},
	policy.MediaAudio: {audioURLPart, inputAudioPart},
}

// mediaReferences are the part fields that name media, which must be inline.
var mediaReferences = []string{"audio_url", "image_url", "video_url"}

// patternFields carry regular expressions wherever they appear in a body.
var patternFields = []string{"pattern", "regex", "whitespace_pattern"}

// regexConstraints are the constraint fields that hold a regular expression.
var regexConstraints = []string{"regex", "whitespace_pattern"}

// credentialHeaders identify the caller to the layers in front of vLLM.
var credentialHeaders = []string{"Authorization", "Cookie", "Proxy-Authorization", "X-Api-Key", "X-Request-Id"}

// serverHeaders are read by vLLM to place, order or report on a request.
var serverHeaders = []string{"Endpoint-Load-Metrics-Format", "X-Data-Parallel-Rank", "X-Session-Id", "X-Vllm-Priority"}

type requestPolicy struct {
	enabled bool
	// countOnly is set when it counts refusals instead of refusing.
	countOnly bool
	// admit holds the rule for each path a POST may reach.
	admit map[string]admitter
	// realtime serves realtime WebSocket sessions when the policy admits them.
	realtime http.Handler
	// diarization serves diarization WebSocket sessions when the policy admits them.
	diarization http.Handler
	refusals    *refusalCounters
	media       *mediaCounters
}

// modelServer is the server a policy stands in front of.
type modelServer struct {
	upstream *url.URL
	// model is the name the server serves its model under.
	model string
	// countsEveryChunk is set when the server counts tokens on every chunk of
	// every stream without being asked to.
	countsEveryChunk bool
	// stops, when set, holds the requests in flight that a stop can end.
	stops *stopRegistry
	// connect, when set, opens the sidecar's own connections to the server.
	connect func(ctx context.Context) (net.Conn, error)
	// issue, set with connect, returns the token such a connection shows the gate.
	issue func(asked admission) (string, func())
	// sessionKey, when set, is the key of the Noise channels its realtime route accepts.
	sessionKey *noise.DHKey
}

// selectPolicy returns the policy of a container that runs server.
func selectPolicy(settings policy.Settings, server modelServer) (requestPolicy, error) {
	routes, err := settings.ModelServerRoutes()
	if err != nil || routes == nil {
		return requestPolicy{}, err
	}
	if err := policy.CheckServedModel(routes, server.model); err != nil {
		return requestPolicy{}, err
	}
	options, err := settings.Options()
	if err != nil {
		return requestPolicy{}, err
	}
	if server.sessionKey, err = sessionKeyOf(options); err != nil {
		return requestPolicy{}, err
	}
	return newRequestPolicy(routes, server, options), nil
}

// sessionKeyOf reads the key file the options name, if any.
func sessionKeyOf(options policy.Options) (*noise.DHKey, error) {
	if options.RealtimeSessionKey == "" {
		return nil, nil
	}
	key, err := loadSessionKey(options.RealtimeSessionKey)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", policy.SessionKeyVariable, err)
	}
	return key, nil
}

// newRequestPolicy admits exactly the given routes to server. The routes
// must be known and must not share a path.
func newRequestPolicy(routes []string, server modelServer, options policy.Options) requestPolicy {
	selected := requestPolicy{
		enabled:   true,
		countOnly: options.CountOnly,
		admit:     map[string]admitter{},
		refusals:  newRefusalCounters(),
	}
	if slices.Contains(routes, policy.RouteChat) {
		selected.media = newMediaCounters(options.Media)
	}
	for _, route := range routes {
		if route == policy.RouteRealtime {
			gateway := newRealtimeGateway(server.upstream, server.model, defaultRealtimeLimits)
			gateway.connect = server.connect
			gateway.issue = server.issue
			gateway.sessionKey = server.sessionKey
			selected.realtime = gateway
			continue
		}
		if route == policy.RouteDiarization {
			selected.diarization = newDiarizationGateway(server.upstream, defaultRealtimeLimits)
			continue
		}
		rule := rules[route](options)
		for _, path := range policy.RoutePaths(route) {
			selected.admit[path] = rule
		}
	}
	return selected
}

func (p requestPolicy) String() string {
	switch {
	case !p.enabled:
		return policy.PolicyOff
	case p.countOnly:
		return policy.PolicyCount
	default:
		return policy.PolicyStrict
	}
}

// refusal names the rule that refused a request and the reason for the caller.
type refusal struct {
	rule   string
	status int
	reason string
	// code and param replace the general error code where one is documented.
	code, param string
}

func (r *refusal) Error() string { return r.reason }

func refuse(rule, format string, arguments ...any) *refusal {
	return refuseWith(rule, http.StatusBadRequest, fmt.Sprintf(format, arguments...))
}

func refuseWith(rule string, status int, reason string) *refusal {
	return &refusal{rule: rule, status: status, reason: reason}
}

// withRequestPolicy enforces the policy in front of next. Off, it is next.
func withRequestPolicy(next http.Handler, policy requestPolicy) http.Handler {
	if !policy.enabled {
		return next
	}
	return http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		if policy.realtime != nil && isRealtimeUpgrade(request) {
			policy.realtime.ServeHTTP(writer, request)
			return
		}
		if policy.diarization != nil && isDiarizationUpgrade(request) {
			policy.diarization.ServeHTTP(writer, request)
			return
		}
		tally := &mediaTally{}
		request = request.WithContext(withMediaTally(request.Context(), tally))
		if policy.countOnly {
			if policy.observe(request) {
				policy.media.add(tally)
			}
		} else if err := policy.enforce(request); err != nil {
			policy.refusals.add(err)
			writeRefusal(writer, err)
			return
		} else {
			policy.media.add(tally)
		}
		if request.Method == http.MethodGet && request.URL.Path == metricsPath {
			policy.serveMetrics(next, writer, request)
			return
		}
		next.ServeHTTP(writer, request)
	})
}

// enforce makes request what the model server may receive, or returns why not.
func (p requestPolicy) enforce(request *http.Request) error {
	// The rules run first: one of them reads the caller's credential.
	body, err := p.admitRequest(request)
	if err != nil {
		return err
	}
	for _, header := range credentialHeaders {
		request.Header.Del(header)
	}
	for _, header := range serverHeaders {
		request.Header.Del(header)
	}
	if request.Method == http.MethodPost {
		request.Body = io.NopCloser(bytes.NewReader(body))
		request.ContentLength = int64(len(body))
	}
	return nil
}

// observe counts request if the policy would refuse it and leaves it
// unchanged. It reports whether the policy would admit it.
func (p requestPolicy) observe(request *http.Request) bool {
	var read bytes.Buffer
	copied := request.Clone(request.Context())
	copied.Body = io.NopCloser(io.TeeReader(request.Body, &read))
	_, err := p.admitRequest(copied)
	if err != nil {
		p.refusals.add(err)
	}
	request.Body = &requestBody{Reader: io.MultiReader(&read, request.Body), Closer: request.Body}
	return err == nil
}

// admitRequest returns the body to forward for a POST, and nil for a read.
func (p requestPolicy) admitRequest(request *http.Request) ([]byte, error) {
	if request.Header.Get(upgradeHeader) != "" {
		return nil, refuse(ruleUpgrade, "protocol upgrades are not accepted")
	}
	path := request.URL.Path
	switch request.Method {
	case http.MethodGet, http.MethodHead:
		if !slices.Contains(readOnlyPaths, path) {
			return nil, refuseWith(ruleRoute, http.StatusNotFound, "unknown route")
		}
		if request.ContentLength != 0 {
			return nil, refuse(ruleReadBody, "a read must not carry a body")
		}
		return nil, nil
	case http.MethodPost:
		admit, known := p.admit[path]
		if !known {
			return nil, refuseWith(ruleRoute, http.StatusNotFound, "unknown route")
		}
		if _, err := priorityOf(request.Header); err != nil {
			return nil, err
		}
		return admit(request)
	default:
		return nil, refuseWith(ruleMethod, http.StatusMethodNotAllowed, "method not allowed")
	}
}

// chatRule is the rule for the chat, responses and tokenize paths.
type chatRule struct {
	partTypes []string
	// salter sets the cache salt of each request that generates.
	salter *cacheSalter
	// refuseRegex is set when the route refuses regular expression constraints.
	refuseRegex bool
	// processorArguments lists each argument's numbers as a request writes them.
	processorArguments map[string][]string
}

func newChatRule(options policy.Options) chatRule {
	rule := chatRule{partTypes: slices.Clone(textPartTypes), salter: newCacheSalter(), refuseRegex: options.RefuseRegex}
	for _, kind := range options.Media {
		rule.partTypes = append(rule.partTypes, mediaPartTypes[kind]...)
	}
	for name, numbers := range options.ProcessorArguments {
		if rule.processorArguments == nil {
			rule.processorArguments = map[string][]string{}
		}
		for _, number := range numbers {
			rule.processorArguments[name] = append(rule.processorArguments[name], strconv.FormatInt(number, 10))
		}
	}
	return rule
}

func (rule chatRule) admit(request *http.Request) ([]byte, error) {
	// A body still fits maxRequestBytes once its salt is set.
	limit := maxRequestBytes
	if request.URL.Path != tokenizePath {
		limit -= cacheSaltGrowth
	}
	body, document, err := readJSONObject(request, limit)
	if err != nil {
		return nil, err
	}
	// The headers' values replace the body's before the rules read them.
	set, drop, err := headerEdits(request, document)
	if err != nil {
		return nil, err
	}
	// A tokenize request reaches no model, so its media is not counted.
	var tally *mediaTally
	if request.URL.Path != tokenizePath {
		tally = mediaTallyOf(request.Context())
	}
	rewritten, unlisted, err := rule.inspect(body, document, tally)
	if err != nil {
		return nil, err
	}
	for name, value := range rewritten {
		if set == nil {
			set = map[string]string{}
		}
		set[name] = value
	}
	drop = append(drop, unlisted...)
	if len(set) > 0 || len(drop) > 0 {
		if body, err = editMembers(body, set, drop...); err != nil {
			return nil, refuse(ruleJSON, "request body must be a JSON object")
		}
		if len(body) > limit {
			return nil, refuseWith(ruleBodySize, http.StatusRequestEntityTooLarge, "request body is too large")
		}
	}
	if request.URL.Path != tokenizePath {
		return rule.salter.apply(request, body, document)
	}
	return body, nil
}

// readJSONObject returns a JSON body of at most limit bytes and its object.
func readJSONObject(request *http.Request, limit int) ([]byte, map[string]any, error) {
	mediaType, _, err := mime.ParseMediaType(request.Header.Get("Content-Type"))
	if err != nil || mediaType != jsonContentType {
		return nil, nil, refuseWith(ruleContentType, http.StatusUnsupportedMediaType, "Content-Type must be application/json")
	}
	body, err := io.ReadAll(io.LimitReader(request.Body, int64(limit)+1))
	if err != nil {
		var stopped *bodyRefusal
		if errors.As(err, &stopped) {
			return nil, nil, refuseWith(ruleBodyRead, stopped.status, stopped.reason)
		}
		return nil, nil, refuse(ruleBodyRead, "cannot read request body")
	}
	if len(body) > limit {
		return nil, nil, refuseWith(ruleBodySize, http.StatusRequestEntityTooLarge, "request body is too large")
	}
	document, err := decodeObject(body)
	if err != nil {
		return nil, nil, err
	}
	return body, document, nil
}

// decodeObject reads body as one UTF-8 JSON object without repeated keys.
func decodeObject(body []byte) (map[string]any, error) {
	if !utf8.Valid(body) {
		return nil, refuse(ruleEncoding, "request body must be UTF-8")
	}
	if err := rejectDuplicateKeys(body); err != nil {
		return nil, err
	}
	var document map[string]any
	if err := json.Unmarshal(body, &document); err != nil || document == nil {
		return nil, refuse(ruleJSON, "request body must be a JSON object")
	}
	return document, nil
}

// inspect applies the chat field rules to a body and its decoded document. It
// returns the members to write anew and the members to leave out, so that an
// argument the rules do not list never reaches the model server, and takes
// them out of document, so that the rules that follow read what is forwarded.
func (rule chatRule) inspect(body []byte, document map[string]any, tally *mediaTally) (set map[string]string, drop []string, err error) {
	for _, field := range refusedFields {
		if _, present := document[field]; present {
			return nil, nil, refuse(ruleTrustedField+"."+field, "field %q is not accepted", field)
		}
	}
	set = map[string]string{}
	if _, present := document[requestNameField]; present {
		drop = append(drop, requestNameField)
		delete(document, requestNameField)
	}
	arguments, err := rule.listedProcessorArguments(body, document)
	if err != nil {
		return nil, nil, err
	}
	template, err := listedTemplateArguments(body, document)
	if err != nil {
		return nil, nil, err
	}
	for field, listed := range map[string]*listedMembers{processorArgumentsField: arguments, templateArgumentsField: template} {
		switch {
		case listed == nil || listed.whole:
		case len(listed.members) == 0:
			drop = append(drop, field)
			delete(document, field)
		default:
			set[field] = listed.object()
			var kept any
			_ = json.Unmarshal([]byte(set[field]), &kept)
			document[field] = kept
		}
	}
	if constraints, ok := document[constraintsField].(map[string]any); ok && rule.refuseRegex {
		for _, field := range regexConstraints {
			if constraints[field] != nil {
				return nil, nil, refuse(ruleRegexConstraint, "%s.%s is not accepted", constraintsField, field)
			}
		}
	}
	if stream, present := document[streamField]; present && stream != nil {
		switch written := stream.(type) {
		case bool:
		case string:
			// The model server reads these two words as the booleans.
			word := strings.ToLower(written)
			if word != "true" && word != "false" {
				return nil, nil, refuse(ruleStreamType, "field %q must be true or false", streamField)
			}
			set[streamField] = word
		default:
			return nil, nil, refuse(ruleStreamType, "field %q must be true or false", streamField)
		}
	}
	for _, list := range []string{"messages", "input"} {
		if err := rule.inspectMessages(document[list], tally); err != nil {
			return nil, nil, err
		}
	}
	if err := boundTokenLists(document); err != nil {
		return nil, nil, err
	}
	if err := boundChoices(document[choicesField]); err != nil {
		return nil, nil, err
	}
	if err := boundRepetitionDetection(document[repetitionField]); err != nil {
		return nil, nil, err
	}
	return set, drop, inspectPatterns(document)
}

// listedMembers are the members of an argument object that reach the model
// server, as the body writes them.
type listedMembers struct {
	members map[string]json.RawMessage
	// whole is set when the request's object holds nothing else.
	whole bool
}

// object returns the members as a JSON object, in name order.
func (listed listedMembers) object() string {
	var object strings.Builder
	object.WriteByte('{')
	for index, name := range slices.Sorted(maps.Keys(listed.members)) {
		if index > 0 {
			object.WriteByte(',')
		}
		quoted, _ := json.Marshal(name)
		object.Write(quoted)
		object.WriteByte(':')
		object.Write(listed.members[name])
	}
	object.WriteByte('}')
	return object.String()
}

// writtenMembers returns the members of the object a top-level field holds,
// as the body writes them; nil when the field does not hold an object.
func writtenMembers(body []byte, field string) map[string]json.RawMessage {
	var fields, members map[string]json.RawMessage
	_ = json.Unmarshal(body, &fields)
	if json.Unmarshal(fields[field], &members) != nil {
		return nil
	}
	return members
}

// listedProcessorArguments returns the processor arguments the config lists
// and refuses a listed one whose value is not listed. A value is compared as
// written: vLLM reads 560.0 and "560" as other values than 560. An argument
// under images_kwargs moves to the top, where vLLM reads it first: the model
// server has a processor ready for each listed set written that way.
func (rule chatRule) listedProcessorArguments(body []byte, document map[string]any) (*listedMembers, error) {
	value, present := document[processorArgumentsField]
	if !present {
		return nil, nil
	}
	if rule.processorArguments == nil {
		return nil, refuse(ruleTrustedField+"."+processorArgumentsField, "field %q is not accepted", processorArgumentsField)
	}
	// vLLM reads null as an absent field.
	if value == nil {
		return nil, nil
	}
	arguments := writtenMembers(body, processorArgumentsField)
	if arguments == nil {
		return nil, refuse(ruleArgument, "%s must be an object", processorArgumentsField)
	}
	listed := &listedMembers{members: map[string]json.RawMessage{}, whole: true}
	var nested map[string]json.RawMessage
	if json.Unmarshal(arguments[imageArgumentsField], &nested) != nil {
		nested = nil
	}
	for _, group := range []map[string]json.RawMessage{nested, arguments} {
		for name, written := range group {
			numbers, known := rule.processorArguments[name]
			if !known {
				listed.whole = false
				continue
			}
			if !slices.Contains(numbers, string(written)) {
				return nil, refuse(ruleArgument+"."+name, "%s.%s must be one of %s", processorArgumentsField, name, strings.Join(numbers, ", "))
			}
			listed.members[name] = written
		}
	}
	return listed, nil
}

// listedTemplateArguments returns the chat template arguments that reach the
// template.
func listedTemplateArguments(body []byte, document map[string]any) (*listedMembers, error) {
	value, present := document[templateArgumentsField]
	if !present || value == nil {
		return nil, nil
	}
	object, ok := value.(map[string]any)
	if !ok {
		return nil, refuse(ruleTemplateArgument, "%s must be an object", templateArgumentsField)
	}
	written := writtenMembers(body, templateArgumentsField)
	listed := &listedMembers{members: map[string]json.RawMessage{}, whole: true}
	for name, argument := range object {
		if slices.Contains(refusedTemplateArguments, name) {
			return nil, refuse(ruleTemplateArgument, "%s.%s is not accepted", templateArgumentsField, name)
		}
		if accepts, known := templateArguments[name]; known && accepts(argument) {
			listed.members[name] = written[name]
		} else {
			listed.whole = false
		}
	}
	return listed, nil
}

// anyValue accepts every value.
func anyValue(any) bool { return true }

// isObjectList accepts a list of objects.
func isObjectList(value any) bool {
	list, ok := value.([]any)
	return ok && !slices.ContainsFunc(list, func(element any) bool {
		_, isObject := element.(map[string]any)
		return !isObject
	})
}

// boundChoices bounds the number of answers a request may ask for.
func boundChoices(value any) error {
	switch number := value.(type) {
	case nil:
	case float64:
		if number > maxConnectionRequests {
			return refuse(ruleChoices, "field %q is more than %d", choicesField, maxConnectionRequests)
		}
	default:
		return refuse(ruleChoices, "field %q must be a number", choicesField)
	}
	return nil
}

// boundRepetitionDetection bounds what a request asks of repetition detection.
func boundRepetitionDetection(value any) error {
	if value == nil {
		return nil
	}
	settings, ok := value.(map[string]any)
	if !ok {
		return refuse(ruleRepetition, "%s must be an object", repetitionField)
	}
	for name, limit := range map[string]float64{
		"max_pattern_size": maxRepetitionPattern,
		"min_pattern_size": maxRepetitionPattern,
		"min_count":        maxRepetitionCount,
	} {
		switch number := settings[name].(type) {
		case nil:
		case float64:
			if number > limit {
				return refuse(ruleRepetition+"."+name, "%s.%s is more than %d", repetitionField, name, int(limit))
			}
		default:
			return refuse(ruleRepetition+"."+name, "%s.%s must be a number", repetitionField, name)
		}
	}
	return nil
}

// tokenListLimits are the fields that list tokens and the most entries of each.
var tokenListLimits = map[string]int{
	"allowed_token_ids": maxAllowedTokens,
	"logit_bias":        maxBiasedTokens,
	"stop_token_ids":    maxStopTokens,
	"logprob_token_ids": maxScoredTokens,
	bannedWordsField:    maxBannedWords,
}

// boundTokenLists refuses a request whose token lists are too long.
func boundTokenLists(document map[string]any) error {
	for field, limit := range tokenListLimits {
		entries := 0
		switch value := document[field].(type) {
		case []any:
			entries = len(value)
		case map[string]any:
			entries = len(value)
		}
		if entries > limit {
			return refuse(ruleTokenList+"."+field, "field %q has more than %d entries", field, limit)
		}
	}
	words, _ := document[bannedWordsField].([]any)
	for _, word := range words {
		if text, _ := word.(string); len(text) > maxBannedBytes {
			return refuse(ruleTokenList+"."+bannedWordsField, "an entry of %q is longer than %d bytes", bannedWordsField, maxBannedBytes)
		}
	}
	return nil
}

// rejectDuplicateKeys refuses a body in which an object repeats a key.
func rejectDuplicateKeys(body []byte) error {
	decoder := json.NewDecoder(bytes.NewReader(body))
	decoder.UseNumber()
	var objects []map[string]bool
	expectKey := []bool{}
	for {
		token, err := decoder.Token()
		if errors.Is(err, io.EOF) {
			return nil
		}
		if err != nil {
			return refuse(ruleJSON, "request body is not valid JSON")
		}
		depth := len(expectKey)
		switch value := token.(type) {
		case json.Delim:
			switch value {
			case '{':
				objects = append(objects, map[string]bool{})
				expectKey = append(expectKey, true)
				continue
			case '[':
				objects = append(objects, nil)
				expectKey = append(expectKey, false)
				continue
			default:
				objects = objects[:depth-1]
				expectKey = expectKey[:depth-1]
				depth--
			}
		case string:
			if depth > 0 && objects[depth-1] != nil && expectKey[depth-1] {
				if objects[depth-1][value] {
					return refuse(ruleDuplicateKey, "duplicate key %q", value)
				}
				objects[depth-1][value] = true
				expectKey[depth-1] = false
				continue
			}
		}
		if depth > 0 && objects[depth-1] != nil {
			expectKey[depth-1] = true
		}
	}
}

func (rule chatRule) inspectMessages(value any, tally *mediaTally) error {
	messages, ok := value.([]any)
	if !ok {
		return nil
	}
	media := 0
	for _, entry := range messages {
		message, ok := entry.(map[string]any)
		if !ok {
			continue
		}
		parts, ok := message["content"].([]any)
		if !ok {
			continue
		}
		for _, entry := range parts {
			if _, text := entry.(string); text {
				continue
			}
			part, ok := entry.(map[string]any)
			if !ok {
				return refuse(rulePartShape, "message content parts must be objects or text")
			}
			if err := rule.inspectContentPart(part, tally); err != nil {
				return err
			}
			if carriesMedia(part) {
				media++
			}
		}
	}
	// The hand-off gate lets no more through, and a worker it cuts off answers 500.
	if media > maxFeatureItems {
		return refuse(ruleMediaCount, "a request may carry at most %d images, audio clips and videos", maxFeatureItems)
	}
	return nil
}

// carriesMedia reports whether a content part is an image, an audio clip or a video.
func carriesMedia(part map[string]any) bool {
	kind, _ := part["type"].(string)
	for _, kinds := range mediaPartTypes {
		if slices.Contains(kinds, kind) {
			return true
		}
	}
	return slices.ContainsFunc(mediaReferences, func(field string) bool {
		_, present := part[field]
		return present
	})
}

func (rule chatRule) inspectContentPart(part map[string]any, tally *mediaTally) error {
	kind, _ := part["type"].(string)
	// The engine reads a part that is one media field and nothing else as that media.
	if _, typed := part["type"]; !typed && len(part) == 1 {
		for _, field := range mediaReferences {
			if _, present := part[field]; present {
				kind = field
			}
		}
	}
	if !slices.Contains(rule.partTypes, kind) {
		return refuse(rulePartType, "content part type %q is not accepted", kind)
	}
	if _, present := part["uuid"]; present {
		return refuse(rulePartIdentifier, "content part field \"uuid\" is not accepted")
	}
	for _, field := range mediaReferences {
		reference, present := part[field]
		if !present {
			continue
		}
		if object, ok := reference.(map[string]any); ok {
			reference = object["url"]
		}
		location, ok := reference.(string)
		if !ok || !strings.HasPrefix(location, inlineMediaScheme) {
			return refuse(ruleMediaReference+"."+field, "%s must be inline data", field)
		}
		if field == audioURLPart && !isInlineAudio(location) {
			return refuse(ruleMediaReference+"."+field, "%s must be a base64 data:audio/ URL", field)
		}
	}
	if kind == inputAudioPart && !isInputAudio(part[inputAudioPart]) {
		return refuse(ruleInlineAudio, "%s must hold base64 data and a format name", inputAudioPart)
	}
	if media, ok := partKinds[kind]; ok {
		if size, present := partSize(part, kind); present {
			tally.add(media, size)
		}
	}
	return nil
}

// partSize returns the decoded size of the payload a media part of the given
// type carries, and whether it carries one.
func partSize(part map[string]any, kind string) (int64, bool) {
	if kind == inputAudioPart {
		audio, _ := part[inputAudioPart].(map[string]any)
		data, ok := audio[audioDataField].(string)
		return base64Size(data), ok
	}
	field := kind
	if kind == "input_image" {
		field = "image_url"
	}
	reference := part[field]
	if object, ok := reference.(map[string]any); ok {
		reference = object["url"]
	}
	location, ok := reference.(string)
	if !ok {
		return 0, false
	}
	return inlineSize(location), true
}

// isInputAudio accepts an object of base64 data and a format name.
func isInputAudio(value any) bool {
	audio, ok := value.(map[string]any)
	if !ok {
		return false
	}
	for name := range audio {
		if name != audioDataField && name != audioFormatField {
			return false
		}
	}
	data, ok := audio[audioDataField].(string)
	if !ok || data == "" {
		return false
	}
	if _, err := base64.StdEncoding.Strict().DecodeString(data); err != nil {
		return false
	}
	format, ok := audio[audioFormatField].(string)
	return ok && format != "" && len(format) <= maxAudioFormatBytes && !strings.ContainsFunc(format, func(character rune) bool {
		return !unicode.IsLetter(character) && !unicode.IsDigit(character) || character > unicode.MaxASCII
	})
}

// inspectPatterns bounds every pattern in a body, patternProperties keys too.
func inspectPatterns(value any) error {
	switch node := value.(type) {
	case []any:
		for _, element := range node {
			if err := inspectPatterns(element); err != nil {
				return err
			}
		}
	case map[string]any:
		for key, child := range node {
			if text, ok := child.(string); ok && slices.Contains(patternFields, key) {
				if err := boundPattern(text); err != nil {
					return err
				}
			}
			if properties, ok := child.(map[string]any); ok && key == "patternProperties" {
				for pattern := range properties {
					if err := boundPattern(pattern); err != nil {
						return err
					}
				}
			}
			if err := inspectPatterns(child); err != nil {
				return err
			}
		}
	}
	return nil
}

func boundPattern(pattern string) error {
	if len(pattern) > maxPatternBytes {
		return refuse(rulePatternLength, "pattern is longer than %d bytes", maxPatternBytes)
	}
	if strings.ContainsFunc(pattern, func(character rune) bool {
		return unicode.IsControl(character) && !unicode.IsSpace(character)
	}) {
		return refuse(rulePatternCharacter, "pattern has a control character")
	}
	return boundGroups(pattern)
}

// boundGroups bounds how deep a regular expression's groups nest. A bracket
// that is escaped or inside a character class opens nothing. A class ends at
// its first unescaped "]", the shortest any dialect reads it, so no group can
// hide in one.
func boundGroups(pattern string) error {
	depth, escaped, inClass := 0, false, false
	for _, character := range pattern {
		switch {
		case escaped:
			escaped = false
		case character == '\\':
			escaped = true
		case inClass:
			inClass = character != ']'
		case character == '[':
			inClass = true
		case character == '(':
			depth++
			if depth > maxPatternNesting {
				return refuse(rulePatternNesting, "pattern nests deeper than %d levels", maxPatternNesting)
			}
		case character == ')' && depth > 0:
			depth--
		}
	}
	return nil
}

// boundNesting bounds the brackets of a grammar, whatever they stand for.
func boundNesting(pattern string) error {
	depth := 0
	for _, character := range pattern {
		switch character {
		case '(', '[', '{':
			depth++
			if depth > maxGrammarNesting {
				return refuse(rulePatternNesting, "pattern nests deeper than %d levels", maxGrammarNesting)
			}
		case ')', ']', '}':
			if depth > 0 {
				depth--
			}
		}
	}
	return nil
}

func writeRefusal(writer http.ResponseWriter, err error) {
	status, reason, code := http.StatusBadRequest, "request refused", "request_policy"
	var param any
	var refused *refusal
	if errors.As(err, &refused) {
		status, reason = refused.status, refused.reason
		if refused.code != "" {
			code, param = refused.code, refused.param
		}
	}
	writer.Header().Set("Content-Type", "application/json")
	writer.WriteHeader(status)
	_ = json.NewEncoder(writer).Encode(map[string]any{
		"error": map[string]any{
			"message": reason,
			"type":    "invalid_request_error",
			"param":   param,
			"code":    code,
		},
	})
}
