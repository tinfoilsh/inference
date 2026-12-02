package main

import (
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"

	"github.com/tinfoilsh/inference/sidecar/policy"
)

const (
	upstreamMetrics = "# HELP vllm_fake fake\n# TYPE vllm_fake counter\nvllm_fake 1"
	testCredential  = "Bearer customer-key"
	secretMarker    = "customer-secret-marker"
)

type observedRequest struct {
	method, path, body, contentType, authorization string
}

// countingServer puts a policy in front of a stub that records its requests.
func countingServer(t *testing.T, routes []string, options policy.Options) (*httptest.Server, func() []observedRequest) {
	t.Helper()
	var guard sync.Mutex
	var observed []observedRequest
	backend := http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		if request.Method == http.MethodGet && request.URL.Path == metricsPath {
			if encoding := request.Header.Get("Accept-Encoding"); encoding != "" {
				t.Errorf("the model server was asked for an encoded metrics page: %q", encoding)
			}
			writer.Header().Set("Content-Type", metricsContentType)
			_, _ = io.WriteString(writer, upstreamMetrics)
			return
		}
		body, _ := io.ReadAll(request.Body)
		guard.Lock()
		defer guard.Unlock()
		observed = append(observed, observedRequest{
			request.Method, request.URL.Path, string(body),
			request.Header.Get("Content-Type"), request.Header.Get("Authorization"),
		})
	})
	server := httptest.NewServer(withRequestPolicy(backend, newRequestPolicy(routes, modelServer{}, options)))
	t.Cleanup(server.Close)
	return server, func() []observedRequest {
		guard.Lock()
		defer guard.Unlock()
		return slices.Clone(observed)
	}
}

func send(t *testing.T, server *httptest.Server, method, path, contentType, body string) int {
	t.Helper()
	request, err := http.NewRequest(method, server.URL+path, strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	if contentType != "" {
		request.Header.Set("Content-Type", contentType)
	}
	request.Header.Set("Authorization", testCredential)
	response, err := http.DefaultClient.Do(request)
	if err != nil {
		t.Fatal(err)
	}
	response.Body.Close()
	return response.StatusCode
}

func metricsPage(t *testing.T, server *httptest.Server) string {
	t.Helper()
	response, err := http.Get(server.URL + metricsPath)
	if err != nil {
		t.Fatal(err)
	}
	defer response.Body.Close()
	page, _ := io.ReadAll(response.Body)
	if length := response.Header.Get("Content-Length"); length != strconv.Itoa(len(page)) {
		t.Errorf("the metrics page declares %s bytes and has %d", length, len(page))
	}
	if response.StatusCode != http.StatusOK || response.Header.Get("Content-Type") != metricsContentType {
		t.Errorf("metrics: status %d, type %q", response.StatusCode, response.Header.Get("Content-Type"))
	}
	return string(page)
}

func TestCountOnlyForwardsEverythingAndCountsWhatItWouldRefuse(t *testing.T) {
	counting := policy.Options{CountOnly: true, Media: policy.DefaultMedia}
	server, observed := countingServer(t, []string{policy.RouteChat, policy.RouteSpeech, policy.RouteTranscription}, counting)

	formType, form := buildForm(t,
		formPart{name: "file", filename: "a.wav", value: testClip},
		formPart{name: "vllm_xargs", value: secretMarker},
	)
	oversized := `{"input":"hi","voice":"` + strings.Repeat("v", speechMaxBodyBytes) + `"}`
	requests := []struct {
		method, path, contentType, body string
	}{
		{http.MethodPost, "/v1/chat/completions", "application/json", chatBody("")},
		{http.MethodPost, "/v1/chat/completions", "application/json", chatBody(`,"chat_template":"` + secretMarker + `"`)},
		{http.MethodPost, "/v1/chat/completions", "application/json", chatBody(`,"mm_processor_kwargs":{"` + secretMarker + `":1}`)},
		{http.MethodPost, "/v1/chat/completions", "application/json", chatBody(`,"mm_processor_kwargs":{}`)},
		{http.MethodPost, "/v1/chat/completions", "application/json", chatBody("", `{"type":"`+secretMarker+`"}`)},
		{http.MethodPost, "/v1/chat/completions", "application/json", chatBody("", `{"type":"image_url","image_url":{"url":"http://`+secretMarker+`/a.png"}}`)},
		{http.MethodPost, "/v1/chat/completions", "application/vnd.x+json", chatBody("")},
		{http.MethodPost, "/v1/chat/completions", "application/json", "\xef\xbb\xbf" + chatBody("")},
		{http.MethodPost, policy.SpeechPath, "application/json", `{"input":"hi","ref_audio":"` + secretMarker + `"}`},
		{http.MethodPost, policy.SpeechPath, "application/json", oversized},
		{http.MethodPost, policy.TranscriptionsPath, formType, form},
		{http.MethodPost, "/v1/" + secretMarker, "application/json", `{}`},
		{http.MethodGet, "/docs", "", ""},
		{http.MethodDelete, modelsPath, "", ""},
	}
	for _, request := range requests {
		if status := send(t, server, request.method, request.path, request.contentType, request.body); status != http.StatusOK {
			t.Errorf("%s %s: status %d; nothing may be refused", request.method, request.path, status)
		}
	}
	received := observed()
	if len(received) != len(requests) {
		t.Fatalf("%d of %d requests reached the model server", len(received), len(requests))
	}
	for index, request := range requests {
		seen := received[index]
		if seen.method != request.method || seen.path != request.path || seen.body != request.body || seen.contentType != request.contentType {
			t.Errorf("request %d changed on the way: %s %s, %d body bytes, type %q", index, seen.method, seen.path, len(seen.body), seen.contentType)
		}
		if seen.authorization != testCredential {
			t.Errorf("request %d arrived with credential %q, which a policy that only counts must not touch", index, seen.authorization)
		}
	}

	page := metricsPage(t, server)
	if !strings.HasPrefix(page, upstreamMetrics+"\n") {
		t.Errorf("the model server's own metrics must come first, got %q", page)
	}
	for rule, count := range map[string]int{
		ruleTrustedField + ".chat_template":       1,
		ruleTrustedField + ".mm_processor_kwargs": 2,
		rulePartType:                      1,
		ruleMediaReference + ".image_url": 1,
		ruleContentType:                   1,
		ruleJSON:                          1,
		ruleField:                         2,
		ruleBodySize:                      1,
		ruleRoute:                         2,
		ruleMethod:                        1,
	} {
		line := refusalsMetric + `{rule="` + rule + `",enforced="false"} ` + strconv.Itoa(count) + "\n"
		if !strings.Contains(page, line) {
			t.Errorf("the metrics page lacks %q", strings.TrimSpace(line))
		}
	}
	if strings.Contains(page, secretMarker) {
		t.Error("something a caller sent appears on the metrics page")
	}
}

func TestStrictPolicyCountsWhatItRefuses(t *testing.T) {
	server, observed := countingServer(t, policy.DefaultRoutes, defaultTestOptions)
	if status := send(t, server, http.MethodPost, "/v1/chat/completions", "application/json", chatBody(`,"vllm_xargs":{"a":1}`)); status != http.StatusBadRequest {
		t.Fatalf("status %d", status)
	}
	if status := send(t, server, http.MethodPost, "/v1/chat/completions", "application/json", chatBody("")); status != http.StatusOK {
		t.Fatalf("status %d", status)
	}
	if received := observed(); len(received) != 1 {
		t.Fatalf("%d requests reached the model server, want 1", len(received))
	}
	page := metricsPage(t, server)
	if want := refusalsMetric + `{rule="` + ruleTrustedField + `.vllm_xargs",enforced="true"} 1` + "\n"; !strings.Contains(page, want) {
		t.Errorf("the metrics page lacks %q: %q", strings.TrimSpace(want), page)
	}
}

func TestMetricsPageIsOnlyExtendedWhenItIsPlainText(t *testing.T) {
	for name, test := range map[string]struct {
		status   int
		encoding string
	}{
		"failed fetch":  {http.StatusServiceUnavailable, ""},
		"encoded page":  {http.StatusOK, "gzip"},
		"ordinary page": {http.StatusOK, ""},
	} {
		backend := http.HandlerFunc(func(writer http.ResponseWriter, _ *http.Request) {
			if test.encoding != "" {
				writer.Header().Set("Content-Encoding", test.encoding)
			}
			writer.WriteHeader(test.status)
			_, _ = io.WriteString(writer, upstreamMetrics)
		})
		recorder := httptest.NewRecorder()
		guarded := withRequestPolicy(backend, newRequestPolicy(policy.DefaultRoutes, modelServer{}, defaultTestOptions))
		guarded.ServeHTTP(recorder, httptest.NewRequest(http.MethodGet, metricsPath, nil))
		extended := strings.Contains(recorder.Body.String(), refusalsMetric)
		if want := name == "ordinary page"; extended != want || recorder.Code != test.status {
			t.Errorf("%s: status %d, extended = %v, want %v", name, recorder.Code, extended, want)
		}
	}
}

func TestPolicyNamesItsMode(t *testing.T) {
	for mode, settings := range map[string]policy.Settings{
		policy.PolicyOff:    {},
		policy.PolicyStrict: {Policy: policy.PolicyStrict},
		policy.PolicyCount:  {Policy: policy.PolicyCount, Routes: policy.RouteChat},
	} {
		selected, err := selectPolicy(settings, modelServer{})
		if err != nil || selected.String() != mode {
			t.Errorf("policy %q is reported as %q (%v)", mode, selected, err)
		}
	}
}
