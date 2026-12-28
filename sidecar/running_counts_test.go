package main

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"reflect"
	"regexp"
	"strings"
	"sync"
	"testing"

	"github.com/tinfoilsh/inference/sidecar/policy"
)

const (
	testRequestID = "0123456789abcdef0123456789abcdef"
	// enginePrompt is the prompt tokens the stand-in engine counts, cached of them.
	enginePrompt = 11
	engineCached = 5
)

// padding is what the sidecar adds to a chat chunk, of a length it draws.
var padding = regexp.MustCompile(`"p":"[a-z0-9]+"`)

func unpadded(payload string) string {
	return padding.ReplaceAllString(payload, `"p":""`)
}

// countingEngine streams texts as the engine does. It counts on every chunk
// when its command forces usage or a request's stream options ask for both
// switches, and ends with a chunk of counts alone when the command forces
// usage or the options ask for it.
type countingEngine struct {
	forced bool
	texts  []string

	mutex sync.Mutex
	// bodies are the request bodies received, in order.
	bodies []string
}

func (e *countingEngine) received() []string {
	e.mutex.Lock()
	defer e.mutex.Unlock()
	return append([]string{}, e.bodies...)
}

func (e *countingEngine) ServeHTTP(writer http.ResponseWriter, request *http.Request) {
	body, _ := io.ReadAll(request.Body)
	e.mutex.Lock()
	e.bodies = append(e.bodies, string(body))
	e.mutex.Unlock()
	var asked struct {
		Options struct {
			Include bool `json:"include_usage"`
			Running bool `json:"continuous_usage_stats"`
		} `json:"stream_options"`
	}
	_ = json.Unmarshal(body, &asked)
	include := e.forced || asked.Options.Include
	running := e.forced || asked.Options.Include && asked.Options.Running

	writer.Header().Set("Content-Type", "text/event-stream; charset=utf-8")
	for index, text := range e.texts {
		choice := fmt.Sprintf(`{"index":0,"text":%q}`, text)
		if request.URL.Path == chatCompletionsPath {
			choice = fmt.Sprintf(`{"index":0,"delta":{"content":%q}}`, text)
		}
		counts := ""
		if running {
			counts = fmt.Sprintf(`,"usage":{"prompt_tokens":%d,"completion_tokens":%d,"total_tokens":%d}`, enginePrompt, index+1, enginePrompt+index+1)
		}
		fmt.Fprintf(writer, "data: {\"id\":\"chunk\",\"choices\":[%s]%s}\n\n", choice, counts)
		writer.(http.Flusher).Flush()
	}
	if include {
		fmt.Fprintf(writer, "data: {\"id\":\"chunk\",\"choices\":[],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d,\"prompt_tokens_details\":{\"cached_tokens\":%d}}}\n\n",
			enginePrompt, len(e.texts), enginePrompt+len(e.texts), engineCached)
	}
	io.WriteString(writer, doneEvent+"\n\n")
}

// startProxyOf runs the proxy of server in front of upstream.
func startProxyOf(t *testing.T, upstream http.Handler, server modelServer) *httptest.Server {
	t.Helper()
	origin := httptest.NewServer(upstream)
	t.Cleanup(origin.Close)
	target, err := url.Parse(origin.URL)
	if err != nil {
		t.Fatalf("cannot parse upstream URL: %v", err)
	}
	server.upstream, server.model = target, "lab"
	proxy := httptest.NewServer(newHandler(server, nil))
	t.Cleanup(proxy.Close)
	return proxy
}

// gatewayHeaders are what a gateway sets on a metered request it names.
func gatewayHeaders(id string) http.Header {
	return http.Header{usageRequestHeader: {"true"}, requestIDHeader: {id}}
}

// postTo sends body to path with headers and returns the response, read to
// its end, and its payload.
func postTo(t *testing.T, address, path, body string, headers http.Header) (*http.Response, string) {
	t.Helper()
	request, err := http.NewRequest(http.MethodPost, address+path, strings.NewReader(body))
	if err != nil {
		t.Fatalf("cannot build request: %v", err)
	}
	for name, values := range headers {
		request.Header[name] = values
	}
	response, err := http.DefaultClient.Do(request)
	if err != nil {
		t.Fatalf("request failed: %v", err)
	}
	defer response.Body.Close()
	payload, err := io.ReadAll(response.Body)
	if err != nil {
		t.Fatalf("cannot read response: %v", err)
	}
	return response, string(payload)
}

func TestARequestIDIsSixteenBytesInLowercaseHexadecimal(t *testing.T) {
	for name, test := range map[string]struct {
		values []string
		valid  bool
	}{
		"an id":             {[]string{testRequestID}, true},
		"no header":         {nil, false},
		"an empty value":    {[]string{""}, false},
		"uppercase digits":  {[]string{strings.ToUpper(testRequestID)}, false},
		"one digit short":   {[]string{testRequestID[1:]}, false},
		"one digit long":    {[]string{testRequestID + "0"}, false},
		"another character": {[]string{testRequestID[:31] + "g"}, false},
		"a space inside":    {[]string{testRequestID[:15] + " " + testRequestID[16:]}, false},
		"a non-ASCII digit": {[]string{testRequestID[:30] + "١"}, false},
		"two ids":           {[]string{testRequestID, testRequestID}, false},
	} {
		header := http.Header{}
		for _, value := range test.values {
			header.Add(requestIDHeader, value)
		}
		id, valid := requestID(header)
		if valid != test.valid || valid && id != testRequestID {
			t.Errorf("%s: id %q, valid=%t, want valid=%t", name, id, valid, test.valid)
		}
	}
}

func TestTheEngineCountsEveryChunkOnlyForANamedStreamOfOneChoice(t *testing.T) {
	const (
		chat        = `"model":"lab","messages":[{"role":"user","content":"Hi"}]`
		completion  = `"model":"lab","prompt":"Hi"`
		contentType = "Content-Type"
	)
	named := gatewayHeaders(testRequestID)
	with := func(headers http.Header, name, value string) http.Header {
		changed := headers.Clone()
		changed.Set(name, value)
		return changed
	}
	cases := map[string]struct {
		path    string
		headers http.Header
		body    string
		counted bool
	}{
		"a chat stream":                           {chatCompletionsPath, named, `{` + chat + `,"stream":true}`, true},
		"a completion stream":                     {completionsPath, named, `{` + completion + `,"stream":true}`, true},
		"a completion of token numbers":           {completionsPath, named, `{"model":"lab","prompt":[1,2,3],"stream":true}`, true},
		"one choice asked for by number":          {chatCompletionsPath, named, `{` + chat + `,"stream":true,"n":1}`, true},
		"a choice count of null":                  {chatCompletionsPath, named, `{` + chat + `,"stream":true,"n":null}`, true},
		"stream options of null":                  {chatCompletionsPath, named, `{` + chat + `,"stream":true,"stream_options":null}`, true},
		"stream options that ask for less":        {chatCompletionsPath, named, `{` + chat + `,"stream_options":{"include_usage":false},"stream":true}`, true},
		"stream options that ask for the same":    {chatCompletionsPath, named, `{` + chat + `,"stream":true,"stream_options":{"include_usage":true,"continuous_usage_stats":true}}`, true},
		"a JSON type with a parameter":            {chatCompletionsPath, with(named, contentType, "application/json; charset=utf-8"), `{` + chat + `,"stream":true}`, true},
		"no id":                                   {chatCompletionsPath, http.Header{usageRequestHeader: {"true"}}, `{` + chat + `,"stream":true}`, false},
		"an id on a request that is not metered":  {chatCompletionsPath, http.Header{requestIDHeader: {testRequestID}}, `{` + chat + `,"stream":true}`, false},
		"an id of another form":                   {chatCompletionsPath, gatewayHeaders(strings.ToUpper(testRequestID)), `{` + chat + `,"stream":true}`, false},
		"a responses stream":                      {responsesPath, named, `{"model":"lab","input":"Hi","stream":true}`, false},
		"a tokenize request":                      {tokenizePath, named, `{` + chat + `,"stream":true}`, false},
		"no stream":                               {chatCompletionsPath, named, `{` + chat + `}`, false},
		"a stream turned off":                     {chatCompletionsPath, named, `{` + chat + `,"stream":false}`, false},
		"a stream asked for in a word":            {chatCompletionsPath, named, `{` + chat + `,"stream":"true"}`, false},
		"two choices":                             {chatCompletionsPath, named, `{` + chat + `,"stream":true,"n":2}`, false},
		"a choice count that is no number":        {chatCompletionsPath, named, `{` + chat + `,"stream":true,"n":"1"}`, false},
		"two prompts":                             {completionsPath, named, `{"model":"lab","prompt":["Hi","Ho"],"stream":true}`, false},
		"two prompts of token numbers":            {completionsPath, named, `{"model":"lab","prompt":[[1,2],[3]],"stream":true}`, false},
		"a completion without a prompt":           {completionsPath, named, `{"model":"lab","stream":true}`, false},
		"a prompt too long to be read on its own": {completionsPath, named, `{"model":"lab","prompt":"` + strings.Repeat("a", maxMemberBytes) + `","stream":true}`, false},
		"stream options with another member":      {chatCompletionsPath, named, `{` + chat + `,"stream":true,"stream_options":{"include_usage":true,"other":true}}`, false},
		"stream options with a switch in a word":  {chatCompletionsPath, named, `{` + chat + `,"stream":true,"stream_options":{"include_usage":"yes"}}`, false},
		"stream options that are no object":       {chatCompletionsPath, named, `{` + chat + `,"stream":true,"stream_options":"all"}`, false},
		"a body that is no object":                {chatCompletionsPath, named, `[{` + chat + `,"stream":true}]`, false},
		"a body that is not JSON":                 {chatCompletionsPath, with(named, contentType, "text/plain"), `{` + chat + `,"stream":true}`, false},
	}
	for name, test := range cases {
		var received []byte
		var declared int64
		proxy := startProxy(t, http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
			declared = request.ContentLength
			received, _ = io.ReadAll(request.Body)
			writer.Header().Set("Content-Type", "application/json")
			io.WriteString(writer, `{}`)
		}))
		postTo(t, proxy.URL, test.path, test.body, test.headers)
		if declared != int64(len(received)) {
			t.Errorf("%s: the engine was told of %d bytes and got %d", name, declared, len(received))
		}
		if !test.counted {
			if string(received) != test.body {
				t.Errorf("%s: the engine got %q, not the body as it came", name, received)
			}
			continue
		}
		want := decode([]byte(test.body))
		want[streamOptionsField] = decode([]byte(runningCountsOptions))
		if got := decode(received); !reflect.DeepEqual(got, want) {
			t.Errorf("%s: the engine got %q", name, received)
		}
	}
}

func TestABodyIsNotAskedForRunningCountsPastTheRewriteBound(t *testing.T) {
	filled := func(length int, body string) string {
		return fmt.Sprintf(body, strings.Repeat("a", length-len(body)+len("%s")))
	}
	// Stream options with room in them, which the sidecar's own are shorter than.
	roomy := `,"stream_options":{"include_usage":false` + strings.Repeat(" ", 2*len(runningCountsOptions)) + `}}`
	for name, body := range map[string]string{
		"a body that would grow over the bound":   filled(maxRequestBytes, `{"stream":true,"messages":[{"role":"user","content":"%s"}]}`),
		"a body over the bound that would shrink": filled(maxRequestBytes+1, `{"stream":true,"messages":[{"role":"user","content":"%s"}]`+roomy),
	} {
		var received int
		var counted bool
		proxy := startProxy(t, http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
			forwarded, err := io.ReadAll(request.Body)
			if err != nil {
				t.Errorf("upstream read failed: %v", err)
			}
			received, counted = len(forwarded), strings.Contains(string(forwarded), runningCountsOption)
			writer.Header().Set("Content-Type", "application/json")
			io.WriteString(writer, `{}`)
		}))
		postTo(t, proxy.URL, chatCompletionsPath, body, gatewayHeaders(testRequestID))
		if received != len(body) || counted {
			t.Errorf("%s: the engine got %d of %d bytes, with the stream options set: %t", name, received, len(body), counted)
		}
	}
}

func TestRunningCountsAreAskedForInTheBodyThePolicyForwards(t *testing.T) {
	var received []byte
	backend := withRequestBody(http.HandlerFunc(func(_ http.ResponseWriter, request *http.Request) {
		received, _ = io.ReadAll(request.Body)
	}), nil)
	guarded := withRequestPolicy(backend, newRequestPolicy(policy.DefaultRoutes, modelServer{}, defaultTestOptions))
	// The policy turns the word into the value the engine reads it as.
	request := httptest.NewRequest(http.MethodPost, chatCompletionsPath, strings.NewReader(chatBody(`,"stream":"true"`)))
	request.Header = gatewayHeaders(testRequestID)
	request.Header.Set("Content-Type", "application/json")
	request.Header.Set(authorizationHeader, vectorCredential)
	recorder := httptest.NewRecorder()
	guarded.ServeHTTP(recorder, request)

	forwarded := decode(received)
	if recorder.Code != http.StatusOK || !reflect.DeepEqual(forwarded[streamOptionsField], decode([]byte(runningCountsOptions))) {
		t.Errorf("status %d, the engine got %q", recorder.Code, received)
	}
	if salt, _ := forwarded[cacheSaltField].(string); !saltShape.MatchString(salt) || forwarded[streamField] != true {
		t.Errorf("the policy's own changes were lost: %q", received)
	}
}

func TestRunningCountsAreAskedForInABodyHeldForAWorker(t *testing.T) {
	body := `{"messages":[{"role":"user","content":"Hi"}],"stream":true}`
	request := httptest.NewRequest(http.MethodPost, chatCompletionsPath, strings.NewReader(body))
	request.Header = gatewayHeaders(testRequestID)
	_, forwarded := asked(t, func(next http.Handler) http.Handler { return next }, request)
	if want := `{"stream_options":` + runningCountsOptions + `,` + body[1:]; forwarded != want {
		t.Errorf("the worker got %q, want %q", forwarded, want)
	}
}

func TestACallerSeesTheSameStreamWhetherOrNotItsRequestHasAnID(t *testing.T) {
	bodies := map[string]string{
		chatCompletionsPath: `{"model":"lab","messages":[{"role":"user","content":"Hi"}],"stream":true%s}`,
		completionsPath:     `{"model":"lab","prompt":"Hi","stream":true%s}`,
	}
	// The counts of the first chunk, as the sidecar writes a chunk again.
	const usageOnAChunk = `"usage":{"completion_tokens":1,"prompt_tokens":11,"total_tokens":12}`
	for _, forced := range []bool{false, true} {
		for path, body := range bodies {
			for _, test := range []struct {
				options string
				// running is set when the caller is sent the counts on every chunk.
				running bool
				// last is set when the caller is sent the chunk of counts alone.
				last bool
			}{
				{``, forced, false},
				{`,"stream_options":null`, forced, false},
				{`,"stream_options":{"include_usage":false}`, forced, false},
				{`,"stream_options":{"include_usage":true}`, forced, true},
				{`,"stream_options":{"continuous_usage_stats":true}`, forced, false},
				{`,"stream_options":{"include_usage":true,"continuous_usage_stats":false}`, forced, true},
				{`,"stream_options":{"include_usage":true,"continuous_usage_stats":true}`, true, true},
			} {
				name := fmt.Sprintf("%s, usage forced: %t, options %q", path, forced, test.options)
				engine := &countingEngine{forced: forced, texts: []string{"one", " two", " three"}}
				proxy := startProxyOf(t, engine, modelServer{countsEveryChunk: forced})
				sent := fmt.Sprintf(body, test.options)
				plain, plainPayload := postTo(t, proxy.URL, path, sent, http.Header{usageRequestHeader: {"true"}})
				named, namedPayload := postTo(t, proxy.URL, path, sent, gatewayHeaders(testRequestID))

				received := engine.received()
				if len(received) != 2 || received[0] != sent || !strings.Contains(received[1], `"stream_options":`+runningCountsOptions) {
					t.Fatalf("%s: the engine got %q", name, received)
				}
				// A completion chunk gets no padding, so its bytes are compared as they are.
				if path == chatCompletionsPath {
					plainPayload, namedPayload = unpadded(plainPayload), unpadded(namedPayload)
				}
				if namedPayload != plainPayload {
					t.Errorf("%s: with an id the caller was sent\n%s\nand without one\n%s", name, namedPayload, plainPayload)
				}
				if running := strings.Contains(namedPayload, usageOnAChunk); running != test.running {
					t.Errorf("%s: counts on every chunk: %t, want %t in\n%s", name, running, test.running, namedPayload)
				}
				if last := strings.Contains(namedPayload, `"choices":[]`); last != test.last {
					t.Errorf("%s: a chunk of counts alone: %t, want %t in\n%s", name, last, test.last, namedPayload)
				}
				want := fmt.Sprintf("prompt=%d,completion=3,total=%d,cached_prompt_tokens=%d,uncached_prompt_tokens=%d,model=lab",
					enginePrompt, enginePrompt+3, engineCached, enginePrompt-engineCached)
				if got := named.Trailer.Get(usageResponseHeader); got != want {
					t.Errorf("%s: trailer %q with an id, want %q", name, got, want)
				}
				// Without an id the engine counts only when it is made to.
				counted := forced || test.last
				if got := plain.Trailer.Get(usageResponseHeader); got != want && counted || got != "" && !counted {
					t.Errorf("%s: trailer %q without an id, where the engine counted: %t", name, got, counted)
				}
			}
		}
	}
}
