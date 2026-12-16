package main

import (
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strconv"
	"strings"
	"testing"

	"github.com/tinfoilsh/inference/sidecar/policy"
)

// postChat sends a chat-route body with headers through a strict policy.
func postChat(t *testing.T, path, body string, headers http.Header) (int, string) {
	t.Helper()
	forwarded := ""
	backend := http.HandlerFunc(func(_ http.ResponseWriter, request *http.Request) {
		read, _ := io.ReadAll(request.Body)
		if int64(len(read)) != request.ContentLength {
			t.Errorf("a body of %d bytes was announced as %d", len(read), request.ContentLength)
		}
		forwarded = unsalted(t, read)
	})
	handler := withRequestPolicy(backend, newRequestPolicy([]string{policy.RouteChat}, modelServer{}, defaultTestOptions))
	request := httptest.NewRequest(http.MethodPost, path, strings.NewReader(body))
	request.Header = headers.Clone()
	if request.Header == nil {
		request.Header = http.Header{}
	}
	request.Header.Set("Content-Type", "application/json")
	request.Header.Set(authorizationHeader, testCredential)
	recorder := httptest.NewRecorder()
	handler.ServeHTTP(recorder, request)
	return recorder.Code, forwarded
}

func TestHeadersSetTheLimitsOfAChatRequest(t *testing.T) {
	cases := map[string]struct {
		path    string
		headers http.Header
		body    string
		want    string
	}{
		"nothing to change": {chatPath, nil, chatBody(`,"n":2,"max_tokens":5`), chatBody(`,"n":2,"max_tokens":5`)},
		"count replaces n": {chatPath, http.Header{completionCountHeader: {"1"}},
			chatBody(`,"n":4`), chatBody(`,"n":1`)},
		"count replaces an n the rules refuse": {chatPath, http.Header{completionCountHeader: {"2"}},
			chatBody(`,"n":"many"`), chatBody(`,"n":2`)},
		"count added": {chatPath, http.Header{completionCountHeader: {"3"}},
			chatBody(``), `{"n":3,` + chatBody(``)[1:]},
		"limit replaces both fields": {chatPath, http.Header{outputLimitHeader: {"64"}},
			chatBody(`,"max_tokens":9000,"max_completion_tokens":8000`), chatBody(`,"max_completion_tokens":64`)},
		"limit replaces the older field": {chatPath, http.Header{outputLimitHeader: {"64"}},
			chatBody(`,"max_tokens":9000`), `{"max_completion_tokens":64,` + chatBody(``)[1:]},
		"limit above the body's": {chatPath, http.Header{outputLimitHeader: {"64"}},
			chatBody(`,"max_completion_tokens":8`), chatBody(`,"max_completion_tokens":64`)},
		"both headers": {chatPath, http.Header{completionCountHeader: {"2"}, outputLimitHeader: {"7"}},
			chatBody(``), `{"max_completion_tokens":7,"n":2,` + chatBody(``)[1:]},
		"limit of a response": {responsesPath, http.Header{outputLimitHeader: {"32"}, completionCountHeader: {"2"}},
			`{"model":"m","input":"hi","max_output_tokens":4096}`, `{"model":"m","input":"hi","max_output_tokens":32}`},
		"tokenize has no limits": {tokenizePath, http.Header{outputLimitHeader: {"32"}, completionCountHeader: {"x"}},
			chatBody(``), chatBody(``)},
		"priority of the body dropped":    {chatPath, nil, chatBody(`,"priority":-5,"n":1`), chatBody(`,"n":1`)},
		"priority header leaves the body": {chatPath, http.Header{priorityHeader: {"-5"}}, chatBody(`,"n":1`), chatBody(`,"n":1`)},
	}
	for name, test := range cases {
		status, forwarded := postChat(t, test.path, test.body, test.headers)
		if status != http.StatusOK || forwarded != test.want {
			t.Errorf("%s: status %d, forwarded %q, want %q", name, status, forwarded, test.want)
		}
	}
}

func TestHeadersThatAreNotOneIntegerInRangeAreRefused(t *testing.T) {
	tooMany := strconv.Itoa(maxConnectionRequests + 1)
	cases := map[string]http.Header{
		"count of zero":         {completionCountHeader: {"0"}},
		"count above the bound": {completionCountHeader: {tooMany}},
		"count with a fraction": {completionCountHeader: {"1.0"}},
		"two counts":            {completionCountHeader: {"1", "1"}},
		"empty count":           {completionCountHeader: {""}},
		"limit of zero":         {outputLimitHeader: {"0"}},
		"negative limit":        {outputLimitHeader: {"-1"}},
		"limit in words":        {outputLimitHeader: {"many"}},
		"limit past int64":      {outputLimitHeader: {"9223372036854775808"}},
		"priority in words":     {priorityHeader: {"high"}},
		"priority past int32":   {priorityHeader: {"2147483648"}},
		"two priorities":        {priorityHeader: {"1", "2"}},
	}
	for name, headers := range cases {
		if status, forwarded := postChat(t, chatPath, chatBody(``), headers); status != http.StatusBadRequest || forwarded != "" {
			t.Errorf("%s: status %d, forwarded %q", name, status, forwarded)
		}
	}
	// The priority header is read on every route.
	backend := http.HandlerFunc(func(http.ResponseWriter, *http.Request) { t.Error("the request was forwarded") })
	handler := withRequestPolicy(backend, newRequestPolicy([]string{policy.RouteEmbeddings}, modelServer{}, defaultTestOptions))
	request := httptest.NewRequest(http.MethodPost, policy.EmbeddingsPath, strings.NewReader(`{"model":"m","input":"x"}`))
	request.Header.Set("Content-Type", "application/json")
	request.Header.Set(priorityHeader, "soon")
	recorder := httptest.NewRecorder()
	handler.ServeHTTP(recorder, request)
	if recorder.Code != http.StatusBadRequest {
		t.Errorf("an embeddings request with a priority in words answered %d", recorder.Code)
	}
}

func TestEditMembersChangesOnlyThoseMembers(t *testing.T) {
	set := map[string]string{"n": "2", "limit": "9"}
	cases := map[string]struct{ body, want string }{
		"empty object":          {`{}`, `{"limit":9,"n":2}`},
		"only member dropped":   {`{"priority":3}`, `{"limit":9,"n":2}`},
		"first member dropped":  {`{"priority":3,"n":1,"limit":1}`, `{"n":2,"limit":9}`},
		"middle member dropped": {`{"n":1,"priority":3,"limit":1}`, `{"n":2,"limit":9}`},
		"last member dropped":   {`{"n":1,"limit":1,"priority":3}`, `{"n":2,"limit":9}`},
		"two dropped in a row":  {`{"priority":3,"old":1,"a":"b"}`, `{"limit":9,"n":2,"a":"b"}`},
		"layout kept":           {"{\n  \"priority\" : 3 ,\n  \"n\" : 1 ,\n  \"a\": [1, 2]\n}\n", "{\"limit\":9,\n  \"n\" : 2 ,\n  \"a\": [1, 2]\n}\n"},
		"nested members stay":   {`{"a":{"priority":3,"n":1},"b":["old"]}`, `{"limit":9,"n":2,"a":{"priority":3,"n":1},"b":["old"]}`},
		"names inside a string": {`{"text":"\"priority\":3,\"n\":1","n":1}`, `{"limit":9,"text":"\"priority\":3,\"n\":1","n":2}`},
		"value of another type": {`{"n":{"n":[1,2]},"limit":null}`, `{"n":2,"limit":9}`},
		"escaped name":          {`{"priorit\` + "u0079" + `":3,"a":1}`, `{"limit":9,"n":2,"a":1}`},
	}
	for name, test := range cases {
		got, err := editMembers([]byte(test.body), set, "priority", "old")
		if err != nil || string(got) != test.want {
			t.Errorf("%s: got %q, %v; want %q", name, got, err, test.want)
			continue
		}
		before, err := decodeObject([]byte(test.body))
		if err != nil {
			t.Fatalf("%s: the test body is not a strict object: %v", name, err)
		}
		after, err := decodeObject(got)
		if err != nil {
			t.Errorf("%s: the result is not a strict object: %v", name, err)
			continue
		}
		for _, changed := range []string{"n", "limit", "priority", "old"} {
			delete(before, changed)
		}
		if after["n"] != 2.0 || after["limit"] != 9.0 || after["priority"] != nil || after["old"] != nil {
			t.Errorf("%s: the members are %v", name, after)
		}
		delete(after, "n")
		delete(after, "limit")
		if !reflect.DeepEqual(before, after) {
			t.Errorf("%s: other members changed: %v became %v", name, before, after)
		}
	}
	for _, body := range []string{``, `[]`, `"x"`, `{"a":`, `{"a" 1}`} {
		if got, err := editMembers([]byte(body), set, "priority"); err == nil {
			t.Errorf("%q was rewritten to %q", body, got)
		}
	}
}
