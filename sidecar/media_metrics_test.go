package main

import (
	"encoding/base64"
	"net/http"
	"strconv"
	"strings"
	"testing"

	"github.com/tinfoilsh/inference/sidecar/policy"
)

func inlinePart(partType, field, mime string, size int) string {
	data := base64.StdEncoding.EncodeToString(make([]byte, size))
	return `{"type":"` + partType + `","` + field + `":{"url":"data:` + mime + `;base64,` + data + `"}}`
}

func TestMediaMetricsCountTheMediaOfForwardedChatRequests(t *testing.T) {
	options := policy.Options{Media: []string{policy.MediaImage, policy.MediaAudio}}
	server, observed := countingServer(t, policy.DefaultRoutes, options)

	small := inlinePart("image_url", "image_url", "image/png", 1000)
	large := inlinePart("image_url", "image_url", "image/jpeg", 2<<20)
	audio := `{"type":"input_audio","input_audio":{"data":"` + base64.StdEncoding.EncodeToString(make([]byte, 100<<10)) + `","format":"wav"}}`
	responsesImage := `{"model":"m","input":[{"role":"user","content":[{"type":"input_image","image_url":"data:image/png;base64,` +
		base64.StdEncoding.EncodeToString(make([]byte, 30<<10)) + `"}]}]}`
	requests := []struct {
		path, body string
		status     int
	}{
		{"/v1/chat/completions", chatBody("", `{"type":"text","text":"compare"}`, small, large), http.StatusOK},
		{"/v1/chat/completions", chatBody("", audio), http.StatusOK},
		{"/v1/chat/completions", chatBody(""), http.StatusOK},
		{"/v1/responses", responsesImage, http.StatusOK},
		{"/tokenize", chatBody("", small), http.StatusOK},
		{"/v1/chat/completions", chatBody(`,"vllm_xargs":{"a":1}`, small), http.StatusBadRequest},
	}
	for _, request := range requests {
		if status := send(t, server, http.MethodPost, request.path, "application/json", request.body); status != request.status {
			t.Fatalf("%s: status %d, want %d", request.path, status, request.status)
		}
	}
	if received := observed(); len(received) != 5 {
		t.Fatalf("%d requests reached the model server, want 5", len(received))
	}

	page := metricsPage(t, server)
	for _, line := range []string{
		mediaPartsMetric + `{kind="image"} 3`,
		mediaPartsMetric + `{kind="audio"} 1`,
		mediaRequestsMetric + `{kind="image"} 2`,
		mediaRequestsMetric + `{kind="audio"} 1`,
		mediaBytesMetric + `_bucket{kind="image",le="16384"} 1`,
		mediaBytesMetric + `_bucket{kind="image",le="65536"} 2`,
		mediaBytesMetric + `_bucket{kind="image",le="1048576"} 2`,
		mediaBytesMetric + `_bucket{kind="image",le="4194304"} 3`,
		mediaBytesMetric + `_bucket{kind="image",le="+Inf"} 3`,
		mediaBytesMetric + `_sum{kind="image"} ` + strconv.Itoa(1000+2<<20+30<<10),
		mediaBytesMetric + `_count{kind="image"} 3`,
		mediaBytesMetric + `_bucket{kind="audio",le="262144"} 1`,
		mediaBytesMetric + `_sum{kind="audio"} ` + strconv.Itoa(100<<10),
	} {
		if !strings.Contains(page, line+"\n") {
			t.Errorf("the metrics page lacks %q", line)
		}
	}
}

func TestMediaMetricsReportZeroBeforeAnyMedia(t *testing.T) {
	server, _ := countingServer(t, policy.DefaultRoutes, defaultTestOptions)
	page := metricsPage(t, server)
	for _, line := range []string{
		mediaPartsMetric + `{kind="image"} 0`,
		mediaRequestsMetric + `{kind="image"} 0`,
		mediaBytesMetric + `_count{kind="image"} 0`,
	} {
		if !strings.Contains(page, line+"\n") {
			t.Errorf("the metrics page lacks %q", line)
		}
	}
	if strings.Contains(page, `kind="audio"`) {
		t.Error("a kind the policy does not accept appears on the metrics page")
	}
}

func TestMediaMetricsAreAbsentWithoutAChatRoute(t *testing.T) {
	server, _ := countingServer(t, []string{policy.RouteEmbeddings}, defaultTestOptions)
	if page := metricsPage(t, server); strings.Contains(page, "tinfoil_request_media_") {
		t.Errorf("a server without a chat route reports media: %q", page)
	}
}

func TestInlineSize(t *testing.T) {
	for location, want := range map[string]int64{
		"data:image/png;base64,AAAA":                3,
		"data:image/png;base64,AAA=":                2,
		"data:image/png;base64,AA==":                1,
		"data:image/png;base64,AA":                  1,
		"data:image/svg+xml,%3Csvg%3E":              5,
		"data:text/plain,100%":                      4,
		"data:text/plain,hello":                     5,
		"data:image/png;base64":                     0,
		"data:;base64," + strings.Repeat("A", 4000): 3000,
		"data:image/png;BASE64,AAAA":                3,
		"data:image/png;base64,AAAA\r\nAAAA\r\n":    6,
		"data:image/png;name=a.png;base64,AAAA":     3,
	} {
		if got := inlineSize(location); got != want {
			t.Errorf("inlineSize(%.40q) = %d, want %d", location, got, want)
		}
	}
}

func TestMediaMetricsMeasureThePayloadOfThePartsType(t *testing.T) {
	server, _ := countingServer(t, policy.DefaultRoutes, defaultTestOptions)
	image := base64.StdEncoding.EncodeToString(make([]byte, 3000))
	mixed := `{"type":"image_url","image_url":{"url":"data:image/png;base64,` + image + `"},"audio_url":"data:audio/wav;base64,AAAA"}`
	bare := `{"image_url":"data:image/png;BASE64,` + image + `"}`
	empty := `{"type":"image_url"}`
	for _, body := range []string{chatBody("", mixed), chatBody("", bare), chatBody("", empty)} {
		send(t, server, http.MethodPost, "/v1/chat/completions", "application/json", body)
	}
	page := metricsPage(t, server)
	for _, line := range []string{
		mediaPartsMetric + `{kind="image"} 2`,
		mediaBytesMetric + `_sum{kind="image"} 6000`,
	} {
		if !strings.Contains(page, line+"\n") {
			t.Errorf("the metrics page lacks %q", line)
		}
	}
}

func TestCountOnlyMediaMetricsCountOnlyWhatThePolicyWouldAdmit(t *testing.T) {
	server, observed := countingServer(t, policy.DefaultRoutes, policy.Options{CountOnly: true, Media: policy.DefaultMedia})
	small := inlinePart("image_url", "image_url", "image/png", 1000)
	remote := `{"type":"image_url","image_url":{"url":"https://example.com/a.png"}}`
	send(t, server, http.MethodPost, "/v1/chat/completions", "application/json", chatBody("", small, small, remote))
	send(t, server, http.MethodPost, "/v1/chat/completions", "application/json", chatBody("", small))
	if received := observed(); len(received) != 2 {
		t.Fatalf("%d requests reached the model server, want 2", len(received))
	}
	if page := metricsPage(t, server); !strings.Contains(page, mediaPartsMetric+`{kind="image"} 1`+"\n") {
		t.Errorf("a request the policy would refuse was counted: %q", page)
	}
}
