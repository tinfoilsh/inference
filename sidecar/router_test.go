package main

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/tinfoilsh/inference/sidecar/policy"
)

const routedTestPath = "/v1/decisions"

var routedTestModels = []string{"decision-large", "decision-medium", "decision-small"}

// newTestRouter routes to one stub per model, which answers with its name.
func newTestRouter(t *testing.T, lastBody *string) http.Handler {
	t.Helper()
	var pairs []string
	for _, name := range routedTestModels {
		server := httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
			switch request.URL.Path {
			case modelsPath:
				_ = json.NewEncoder(writer).Encode(map[string]any{
					"object": "list",
					"data":   []map[string]any{{"id": name, "object": "model"}},
				})
			case metricsPath:
				_, _ = io.WriteString(writer, "# HELP vllm_fake fake\n# TYPE vllm_fake counter\nvllm_fake{model_name=\""+name+"\"} 1\n")
			default:
				body, _ := io.ReadAll(request.Body)
				if lastBody != nil {
					*lastBody = string(body)
				}
				_, _ = io.WriteString(writer, name)
			}
		}))
		t.Cleanup(server.Close)
		pairs = append(pairs, name+"="+server.URL)
	}
	backends := testBackends(t, strings.Join(pairs, ","))
	return newRouter(backends, []string{routedTestPath}, "")
}

func routedRequest(handler http.Handler, method, path, body string) *httptest.ResponseRecorder {
	recorder := httptest.NewRecorder()
	handler.ServeHTTP(recorder, httptest.NewRequest(method, path, strings.NewReader(body)))
	return recorder
}

func TestRouterForwardsOnTheModelField(t *testing.T) {
	var lastBody string
	handler := newTestRouter(t, &lastBody)
	for _, model := range routedTestModels {
		body := `{"model":"` + model + `","state":"s","questions":{"q":{"type":"noul","instructions":"x?"}}}`
		response := routedRequest(handler, http.MethodPost, routedTestPath, body)
		if response.Code != http.StatusOK || response.Body.String() != model {
			t.Fatalf("%s: got %d from %q", model, response.Code, response.Body.String())
		}
		if lastBody != body {
			t.Fatalf("%s: body changed on the way: %q", model, lastBody)
		}
	}
}

func TestRouterForwardsOnTheModelHeaderFirst(t *testing.T) {
	forwarded := ""
	handler := newTestRouter(t, &forwarded)
	large, small := routedTestModels[0], routedTestModels[2]
	named := `{"model":"` + small + `"}`
	oversized := `{"state":"` + strings.Repeat("x", maxRoutedBytes) + `"}`
	for _, test := range []struct {
		header []string
		body   string
		status int
		server string
	}{
		{nil, named, http.StatusOK, small},
		{[]string{""}, named, http.StatusOK, small},
		{[]string{small}, named, http.StatusOK, small},
		{[]string{" " + large + " "}, named, http.StatusOK, large},
		{[]string{large}, `not json`, http.StatusOK, large},
		{[]string{large}, oversized, http.StatusOK, large},
		{[]string{"no-such-model"}, named, http.StatusNotFound, ""},
		{[]string{small, large}, named, http.StatusBadRequest, ""},
		{[]string{small, small}, named, http.StatusBadRequest, ""},
	} {
		forwarded = ""
		request := httptest.NewRequest(http.MethodPost, routedTestPath, strings.NewReader(test.body))
		for _, value := range test.header {
			request.Header.Add(modelHeader, value)
		}
		recorder := httptest.NewRecorder()
		handler.ServeHTTP(recorder, request)
		if recorder.Code != test.status {
			t.Errorf("header %q: status %d: %s", test.header, recorder.Code, recorder.Body)
			continue
		}
		if test.server == "" {
			if forwarded != "" {
				t.Errorf("header %q: forwarded %d bytes", test.header, len(forwarded))
			}
		} else if recorder.Body.String() != test.server || forwarded != test.body {
			t.Errorf("header %q: answered by %q with a body of %d bytes", test.header, recorder.Body, len(forwarded))
		}
	}
}

func TestRouterRefusesBodiesItCannotReadExactly(t *testing.T) {
	handler := newTestRouter(t, nil)
	cases := map[string]struct {
		body   string
		status int
	}{
		"unknown model":           {`{"model":"gpt-oss-120b"}`, http.StatusNotFound},
		"not JSON":                {`not json`, http.StatusBadRequest},
		"repeated model key":      {`{"model":"decision-large","model":"decision-small"}`, http.StatusBadRequest},
		"model key in other case": {`{"Model":"decision-small"}`, http.StatusBadRequest},
		"model is not a string":   {`{"model":["decision-small"]}`, http.StatusBadRequest},
		"array body":              {`[{"model":"decision-small"}]`, http.StatusBadRequest},
		"second document":         {`{"model":"decision-small"}{"model":"decision-large"}`, http.StatusBadRequest},
		"invalid UTF-8":           {"{\"model\":\"decision-small\",\"state\":\"\xff\"}", http.StatusBadRequest},
		"oversized":               {`{"model":"decision-small","state":"` + strings.Repeat("x", maxRoutedBytes) + `"}`, http.StatusRequestEntityTooLarge},
	}
	for name, test := range cases {
		if response := routedRequest(handler, http.MethodPost, routedTestPath, test.body); response.Code != test.status {
			t.Errorf("%s: status %d, want %d", name, response.Code, test.status)
		}
	}
	unknown := routedRequest(handler, http.MethodPost, routedTestPath, `{"model":"gpt-oss-120b"}`)
	if !strings.Contains(unknown.Body.String(), "decision-small") {
		t.Errorf("an unknown model should list the available ones: %q", unknown.Body.String())
	}
}

func TestRouterServesOnlyItsRoutes(t *testing.T) {
	handler := newTestRouter(t, nil)
	cases := []struct {
		method, path string
		status       int
	}{
		{http.MethodGet, healthPath, http.StatusOK},
		{http.MethodPost, healthPath, http.StatusMethodNotAllowed},
		{http.MethodGet, routedTestPath, http.StatusMethodNotAllowed},
		{http.MethodPost, "/v1/chat/completions", http.StatusNotFound},
		{http.MethodGet, routedTestPath + "/", http.StatusNotFound},
	}
	for _, test := range cases {
		if response := routedRequest(handler, test.method, test.path, `{"model":"decision-small"}`); response.Code != test.status {
			t.Errorf("%s %s: status %d, want %d", test.method, test.path, response.Code, test.status)
		}
	}
	if body := routedRequest(handler, http.MethodGet, healthPath, "").Body.String(); body != "ok" {
		t.Errorf("health answered %q", body)
	}
}

func TestRouterMergesModelLists(t *testing.T) {
	response := routedRequest(newTestRouter(t, nil), http.MethodGet, modelsPath, "")
	var list struct {
		Data []map[string]any `json:"data"`
	}
	if err := json.Unmarshal(response.Body.Bytes(), &list); err != nil {
		t.Fatal(err)
	}
	if response.Code != http.StatusOK || len(list.Data) != len(routedTestModels) {
		t.Fatalf("status %d with %d models", response.Code, len(list.Data))
	}
}

func TestRouterMergesMetricsWithoutComments(t *testing.T) {
	response := routedRequest(newTestRouter(t, nil), http.MethodGet, metricsPath, "")
	body := response.Body.String()
	if response.Code != http.StatusOK || strings.Contains(body, "#") {
		t.Fatalf("status %d, body %q", response.Code, body)
	}
	for _, name := range routedTestModels {
		if !strings.Contains(body, `model_name="`+name+`"`) {
			t.Errorf("no series for %s: %q", name, body)
		}
	}
}

// testBackends builds the backends of a "name=url" list.
func testBackends(t *testing.T, list string) map[string]*backend {
	t.Helper()
	entries, err := policy.ParseBackends(list)
	if err != nil {
		t.Fatal(err)
	}
	return newBackends(entries)
}

const (
	subdomainTestDomain = "small-models.example.com"

	// Not JSON and not UTF-8, like an audio upload.
	subdomainTestBody = "RIFF\x00\xff\xfe--boundary\r\n"
)

// newSubdomainRouter routes to stubs that answer with their name and request.
func newSubdomainRouter(t *testing.T, names ...string) http.Handler {
	t.Helper()
	var pairs []string
	for _, name := range names {
		server := httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
			body, _ := io.ReadAll(request.Body)
			_, _ = io.WriteString(writer, name+" "+request.Method+" "+request.URL.RequestURI()+" "+string(body))
		}))
		t.Cleanup(server.Close)
		pairs = append(pairs, name+"="+server.URL)
	}
	backends := testBackends(t, strings.Join(pairs, ","))
	return newRouter(backends, nil, subdomainTestDomain)
}

func subdomainRequest(handler http.Handler, method, host, target string) *httptest.ResponseRecorder {
	request := httptest.NewRequest(method, target, strings.NewReader(subdomainTestBody))
	if host != "" {
		request.Header.Set(forwardedHostHeader, host)
	}
	recorder := httptest.NewRecorder()
	handler.ServeHTTP(recorder, request)
	return recorder
}

func TestRouterForwardsOnTheSubdomain(t *testing.T) {
	handler := newSubdomainRouter(t, "whisper-large-v3-turbo", "nomic-embed-text")
	cases := []struct {
		method, host, target string
		status               int
		body                 string
	}{
		{http.MethodPost, "whisper-large-v3-turbo." + subdomainTestDomain, "/v1/audio/transcriptions?language=en", http.StatusOK,
			"whisper-large-v3-turbo POST /v1/audio/transcriptions?language=en " + subdomainTestBody},
		{http.MethodPost, "NOMIC-EMBED-TEXT." + subdomainTestDomain + ":443", "/v1/embeddings", http.StatusOK,
			"nomic-embed-text POST /v1/embeddings " + subdomainTestBody},
		{http.MethodGet, "whisper-large-v3-turbo.inf7." + subdomainTestDomain, "/health", http.StatusOK,
			"whisper-large-v3-turbo GET /health " + subdomainTestBody},
		{http.MethodGet, subdomainTestDomain, "/health", http.StatusOK, "ok"},
		{http.MethodGet, subdomainTestDomain, "/v1/models", http.StatusNotFound, ""},
		{http.MethodPost, subdomainTestDomain, "/health", http.StatusMethodNotAllowed, ""},
		{http.MethodGet, "", "/v1/embeddings", http.StatusNotFound, ""},
		{http.MethodGet, "", "/health", http.StatusOK, "ok"},
		{http.MethodPost, "whisper-large-v3-turbo.other.example.com", "/v1/audio/transcriptions", http.StatusNotFound, ""},
		{http.MethodPost, "evil" + subdomainTestDomain, "/v1/embeddings", http.StatusNotFound, ""},
		{http.MethodPost, "unknown." + subdomainTestDomain, "/v1/embeddings", http.StatusNotFound, ""},
	}
	for _, test := range cases {
		response := subdomainRequest(handler, test.method, test.host, test.target)
		if response.Code != test.status || (test.body != "" && response.Body.String() != test.body) {
			t.Errorf("%s %s to %q: got %d %q, want %d %q", test.method, test.target, test.host,
				response.Code, response.Body.String(), test.status, test.body)
		}
	}
}

func TestSubdomainRouterForwardsOnTheModelHeaderFirst(t *testing.T) {
	handler := newSubdomainRouter(t, "whisper", "tts")
	const target = "/v1/audio/transcriptions"
	for _, test := range []struct {
		host   string
		header []string
		status int
		server string
	}{
		{"whisper." + subdomainTestDomain, nil, http.StatusOK, "whisper"},
		{"whisper." + subdomainTestDomain, []string{""}, http.StatusOK, "whisper"},
		{subdomainTestDomain, []string{"tts"}, http.StatusOK, "tts"},
		{"", []string{" tts "}, http.StatusOK, "tts"},
		{"whisper." + subdomainTestDomain, []string{"tts"}, http.StatusOK, "tts"},
		{"whisper." + subdomainTestDomain, []string{"no-such-model"}, http.StatusNotFound, ""},
		{"whisper." + subdomainTestDomain, []string{"whisper", "tts"}, http.StatusBadRequest, ""},
		{subdomainTestDomain, nil, http.StatusNotFound, ""},
	} {
		request := httptest.NewRequest(http.MethodPost, target, strings.NewReader(subdomainTestBody))
		if test.host != "" {
			request.Header.Set(forwardedHostHeader, test.host)
		}
		for _, value := range test.header {
			request.Header.Add(modelHeader, value)
		}
		recorder := httptest.NewRecorder()
		handler.ServeHTTP(recorder, request)
		want := test.server + " POST " + target + " " + subdomainTestBody
		if recorder.Code != test.status || (test.server != "" && recorder.Body.String() != want) {
			t.Errorf("host %q, header %q: status %d, body %q", test.host, test.header, recorder.Code, recorder.Body)
		}
	}
}

func TestSafeSubprotocolNeverEchoesACredential(t *testing.T) {
	cases := []struct {
		offered []string
		want    string
	}{
		{[]string{"realtime", "openai-insecure-api-key.tk_x"}, "realtime"},
		{[]string{"openai-insecure-api-key.tk_x"}, ""},
		{[]string{"OpenAI-Insecure-API-Key.tk_x", "foo"}, "foo"},
		{nil, ""},
		{[]string{"foo", "realtime"}, "realtime"},
		{[]string{"foo", "bar"}, "foo"},
		{[]string{"realtime", "openai-insecure-api-key.tk_x", "openai-organization.org_y", "openai-project.proj_z"}, "realtime"},
		{[]string{noiseSubprotocol, "foo"}, "foo"},
		{[]string{noiseSubprotocol}, ""},
	}
	for _, test := range cases {
		if got := safeSubprotocol(test.offered); got != test.want {
			t.Errorf("%v: echoed %q, want %q", test.offered, got, test.want)
		}
	}
}

func TestUpgradeResponseEchoesOnlyASafeSubprotocol(t *testing.T) {
	request := httptest.NewRequest(http.MethodGet, "/v1/realtime", nil)
	request.Header.Add(subprotocolHeader, "realtime, openai-insecure-api-key.tk_x")
	response := &http.Response{StatusCode: http.StatusSwitchingProtocols, Header: http.Header{}, Request: request}
	response.Header.Set(subprotocolHeader, "openai-insecure-api-key.tk_x")
	if err := echoSafeSubprotocol(response); err != nil || response.Header.Get(subprotocolHeader) != "realtime" {
		t.Fatalf("echoed %q (%v)", response.Header.Get(subprotocolHeader), err)
	}
	request.Header.Set(subprotocolHeader, "foo, realtime")
	response.Header.Set(subprotocolHeader, "foo")
	if err := echoSafeSubprotocol(response); err != nil || response.Header.Get(subprotocolHeader) != "foo" {
		t.Fatalf("the backend's own safe choice was replaced by %q (%v)", response.Header.Get(subprotocolHeader), err)
	}
	response.Header.Add(subprotocolHeader, "openai-insecure-api-key.tk_x")
	if err := echoSafeSubprotocol(response); err != nil || !slices.Equal(response.Header.Values(subprotocolHeader), []string{"foo"}) {
		t.Fatalf("echoed %q, want only the backend's safe choice (%v)", response.Header.Values(subprotocolHeader), err)
	}
	request.Header.Set(subprotocolHeader, "openai-insecure-api-key.tk_x")
	response.Header.Set(subprotocolHeader, "openai-insecure-api-key.tk_x")
	if err := echoSafeSubprotocol(response); err != nil || response.Header.Values(subprotocolHeader) != nil {
		t.Fatalf("a credential was echoed: %q (%v)", response.Header.Values(subprotocolHeader), err)
	}
	// Only the backend that answers the handshake echoes the Noise subprotocol.
	request.Header.Set(subprotocolHeader, "realtime, "+noiseSubprotocol)
	response.Header.Set(subprotocolHeader, noiseSubprotocol)
	if err := echoSafeSubprotocol(response); err != nil || response.Header.Get(subprotocolHeader) != noiseSubprotocol {
		t.Fatalf("the backend's Noise channel was announced as %q (%v)", response.Header.Get(subprotocolHeader), err)
	}
	response.Header.Del(subprotocolHeader)
	if err := echoSafeSubprotocol(response); err != nil || response.Header.Get(subprotocolHeader) != "realtime" {
		t.Fatalf("a backend that chose nothing was answered with %q (%v)", response.Header.Get(subprotocolHeader), err)
	}
	request.Header.Set(subprotocolHeader, noiseSubprotocol)
	if err := echoSafeSubprotocol(response); err != nil || response.Header.Values(subprotocolHeader) != nil {
		t.Fatalf("a Noise channel the backend did not choose was announced: %q (%v)", response.Header.Values(subprotocolHeader), err)
	}
}

func TestRouterGuardsBackendsWithTheirRoutes(t *testing.T) {
	var guard sync.Mutex
	var credentials []string
	var pairs []string
	for _, name := range []string{"qwen3-tts", "qwen3-tts-base"} {
		server := httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
			guard.Lock()
			credentials = append(credentials, request.Header.Get("Authorization"))
			guard.Unlock()
			body, _ := io.ReadAll(request.Body)
			_, _ = io.WriteString(writer, name+" "+string(body))
		}))
		t.Cleanup(server.Close)
		pairs = append(pairs, name+"="+server.URL)
	}
	backends := testBackends(t, strings.Join(pairs, ","))
	routes, err := policy.Settings{
		Policy:        policy.PolicyStrict,
		RouteBy:       policy.RouteBySubdomain,
		Backends:      strings.Join(pairs, ","),
		BackendRoutes: "qwen3-tts=speech,qwen3-tts-base=speech-clone",
	}.RoutingRoutes()
	if err != nil {
		t.Fatal(err)
	}
	guardBackends(backends, routes, defaultTestOptions, nil)
	handler := newRouter(backends, nil, subdomainTestDomain)

	cloning := cloneSpeechBody("")
	cases := []struct {
		name, method, model, path, body string
		status                          int
		answer                          string
	}{
		{"preset voice", http.MethodPost, "qwen3-tts", policy.SpeechPath, presetSpeechBody, http.StatusOK, "qwen3-tts " + presetSpeechBody},
		{"cloning on the cloning backend", http.MethodPost, "qwen3-tts-base", policy.SpeechPath, cloning, http.StatusOK, "qwen3-tts-base " + cloning},
		{"cloning on the preset backend", http.MethodPost, "qwen3-tts", policy.SpeechPath, cloning, http.StatusBadRequest, ""},
		{"path outside the routes", http.MethodPost, "qwen3-tts", "/v1/audio/speech/batch", presetSpeechBody, http.StatusNotFound, ""},
		{"read outside the routes", http.MethodGet, "qwen3-tts", "/v1/audio/voices", "", http.StatusNotFound, ""},
		{"other method", http.MethodDelete, "qwen3-tts", "/v1/audio/voices/vivian", "", http.StatusMethodNotAllowed, ""},
		{"health", http.MethodGet, "qwen3-tts", healthPath, "", http.StatusOK, "qwen3-tts "},
	}
	for _, test := range cases {
		request := httptest.NewRequest(test.method, test.path, strings.NewReader(test.body))
		request.Header.Set(forwardedHostHeader, test.model+"."+subdomainTestDomain)
		request.Header.Set("Content-Type", "application/json")
		request.Header.Set("Authorization", "Bearer customer-key")
		recorder := httptest.NewRecorder()
		handler.ServeHTTP(recorder, request)
		if recorder.Code != test.status {
			t.Errorf("%s: status %d, want %d", test.name, recorder.Code, test.status)
		}
		if test.status == http.StatusOK && recorder.Body.String() != test.answer {
			t.Errorf("%s: got %q, want %q", test.name, recorder.Body.String(), test.answer)
		}
	}
	guard.Lock()
	defer guard.Unlock()
	if len(credentials) != 3 {
		t.Fatalf("%d requests reached a backend, want 3", len(credentials))
	}
	for _, credential := range credentials {
		if credential != "" {
			t.Errorf("a credential reached a backend: %q", credential)
		}
	}
}

func TestBackendsStayUnguardedWithoutRoutes(t *testing.T) {
	backends := testBackends(t, "a=http://127.0.0.1:1,b=http://127.0.0.1:2")
	guardBackends(backends, nil, defaultTestOptions, nil)
	for name, target := range backends {
		if target.handler != http.Handler(target.proxy) {
			t.Errorf("backend %s is guarded without a policy", name)
		}
	}
}
