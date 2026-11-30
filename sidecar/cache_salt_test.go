package main

import (
	"encoding/json"
	"io"
	"maps"
	"net/http"
	"net/http/httptest"
	"os"
	"reflect"
	"regexp"
	"strings"
	"testing"

	"github.com/tinfoilsh/inference/sidecar/policy"
)

const (
	// The vectors are also read by a test that runs inside the vLLM image.
	cacheSaltVectors  = "../tests/vllm/cache_salt_vectors.json"
	vectorCredential  = "Bearer vector-key"
	vectorKeyByte     = 0x2a
	chatPath          = "/v1/chat/completions"
	responsesPath     = "/v1/responses"
	otherCallerHeader = "Bearer another-key"
)

// JSON escapes for "_" and "é", assembled so that the source holds the escape.
const (
	escapedUnderscore = `\` + "u005f"
	escapedLetter     = `\` + "u00e9"
)

var saltShape = regexp.MustCompile(`^[A-Za-z0-9_-]{43}$`)

type saltVector struct {
	Name   string `json:"name"`
	Path   string `json:"path"`
	Input  string `json:"input"`
	Salt   string `json:"salt"`
	Output string `json:"output"`
}

func vectorSalter() *cacheSalter {
	key := make([]byte, cacheSaltKeyBytes)
	for index := range key {
		key[index] = vectorKeyByte
	}
	return &cacheSalter{key: key}
}

func TestSetMemberChangesOnlyThatMember(t *testing.T) {
	const value = "derived"
	cases := map[string]struct{ body, want string }{
		"empty object":            {`{}`, `{"cache_salt":"derived"}`},
		"empty with space":        {" {\n} ", " {\"cache_salt\":\"derived\"\n} "},
		"member added first":      {`{"model":"m","n":1}`, `{"cache_salt":"derived","model":"m","n":1}`},
		"layout kept":             {"{\n  \"model\": \"m\",\n  \"n\": 1e2\n}\n", "{\"cache_salt\":\"derived\",\n  \"model\": \"m\",\n  \"n\": 1e2\n}\n"},
		"value replaced":          {`{"model":"m","cache_salt":"mine","n":1}`, `{"model":"m","cache_salt":"derived","n":1}`},
		"null replaced":           {`{"cache_salt" : null ,"n":1}`, `{"cache_salt" : "derived" ,"n":1}`},
		"last member replaced":    {`{"n":1,"cache_salt":"mine"}`, `{"n":1,"cache_salt":"derived"}`},
		"escaped name replaced":   {`{"cache` + escapedUnderscore + `salt":"mine","n":1}`, `{"cache` + escapedUnderscore + `salt":"derived","n":1}`},
		"object value replaced":   {`{"cache_salt":{"cache_salt":"deep"},"n":1}`, `{"cache_salt":"derived","n":1}`},
		"nested member untouched": {`{"a":{"cache_salt":"deep"},"b":["cache_salt"]}`, `{"cache_salt":"derived","a":{"cache_salt":"deep"},"b":["cache_salt"]}`},
		"name inside a string":    {`{"text":"\"cache_salt\":\"x\"","n":1}`, `{"cache_salt":"derived","text":"\"cache_salt\":\"x\"","n":1}`},
		"other bytes kept":        {`{"text":"é` + escapedLetter + ` \\ \/","big":12345678901234567890.5,"cache_salt":"x"}`, `{"text":"é` + escapedLetter + ` \\ \/","big":12345678901234567890.5,"cache_salt":"derived"}`},
	}
	for name, test := range cases {
		got, err := setMember([]byte(test.body), cacheSaltField, value)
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
		if after[cacheSaltField] != value {
			t.Errorf("%s: the member is %v", name, after[cacheSaltField])
		}
		delete(before, cacheSaltField)
		delete(after, cacheSaltField)
		if !reflect.DeepEqual(before, after) {
			t.Errorf("%s: other members changed: %v became %v", name, before, after)
		}
	}
	for _, body := range []string{``, `[]`, `"x"`, `{"a":`, `{"a" 1}`} {
		if got, err := setMember([]byte(body), cacheSaltField, value); err == nil {
			t.Errorf("%q was rewritten to %q", body, got)
		}
	}
}

func TestCacheSaltSeparatesCallersAndTheirOwnSalts(t *testing.T) {
	salter := vectorSalter()
	base := salter.salt("", "Bearer a", "")
	if !saltShape.MatchString(base) {
		t.Fatalf("salt %q is not 43 URL-safe characters", base)
	}
	if again := salter.salt("", "Bearer a", ""); again != base {
		t.Error("one caller got two salts")
	}
	different := map[string]string{
		"another credential":                      salter.salt("", "Bearer b", ""),
		"a caller salt":                           salter.salt("s", "Bearer a", ""),
		"another caller salt":                     salter.salt("t", "Bearer a", ""),
		"credential in another place":             salter.salt("", "", "Bearer a"),
		"credential that ends as the salt starts": salter.salt("a", "Bearer ", ""),
		"a salt equal to a derived salt":          salter.salt(base, "Bearer b", ""),
		"another key":                             newCacheSalter().salt("", "Bearer a", ""),
	}
	seen := map[string]string{base: "the first caller"}
	for name, salt := range different {
		if other, clash := seen[salt]; clash {
			t.Errorf("%s got the salt of %s", name, other)
		}
		seen[salt] = name
	}
	if first, second := newCacheSalter(), newCacheSalter(); string(first.key) == string(second.key) || len(first.key) != cacheSaltKeyBytes {
		t.Error("two salters share a key")
	}
}

// saltedServer puts a salting chat policy in front of a stub that echoes.
func saltedServer(t *testing.T) func(path, credential, body string) (status int, forwarded map[string]any, raw string) {
	t.Helper()
	backend := http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		for _, header := range []string{authorizationHeader, alternateCredentials} {
			if credential := request.Header.Get(header); credential != "" {
				t.Errorf("a credential reached the model server in %s: %q", header, credential)
			}
		}
		_, _ = io.Copy(writer, request.Body)
	})
	options := policy.Options{Media: policy.DefaultMedia, CallerSalt: true}
	handler := withRequestPolicy(backend, newRequestPolicy(policy.DefaultRoutes, modelServer{}, options))
	return func(path, credential, body string) (int, map[string]any, string) {
		request := httptest.NewRequest(http.MethodPost, path, strings.NewReader(body))
		request.Header.Set("Content-Type", "application/json")
		// A credential written as "Header: value" is sent in that header.
		if header, value, named := strings.Cut(credential, ": "); named {
			request.Header.Set(header, value)
		} else if credential != "" {
			request.Header.Set(authorizationHeader, credential)
		}
		recorder := httptest.NewRecorder()
		handler.ServeHTTP(recorder, request)
		forwarded, _ := decodeObject(recorder.Body.Bytes())
		return recorder.Code, forwarded, recorder.Body.String()
	}
}

func TestPolicySetsTheCacheSaltFromTheCaller(t *testing.T) {
	post := saltedServer(t)
	salt := func(path, credential, body string) string {
		t.Helper()
		status, forwarded, raw := post(path, credential, body)
		derived, _ := forwarded[cacheSaltField].(string)
		if status != http.StatusOK || !saltShape.MatchString(derived) {
			t.Fatalf("status %d, forwarded %q", status, raw)
		}
		if length := strings.Count(raw, cacheSaltField); length != 1 {
			t.Fatalf("the forwarded body names the salt %d times: %q", length, raw)
		}
		return derived
	}
	plain := chatBody("")
	mine := salt(chatPath, vectorCredential, plain)
	if again := salt(chatPath, vectorCredential, chatBody(`,"temperature":0`)); again != mine {
		t.Error("one caller's requests must share a salt")
	}
	if responses := salt(responsesPath, vectorCredential, `{"model":"gpt-oss-120b","input":"hi"}`); responses != mine {
		t.Error("one caller's chat and responses requests must share a salt")
	}
	if other := salt(chatPath, otherCallerHeader, plain); other == mine {
		t.Error("two callers share a salt")
	}
	keyed := salt(chatPath, alternateCredentials+": key-one", plain)
	if keyed == mine || keyed == salt(chatPath, alternateCredentials+": key-two", plain) {
		t.Error("callers known by an API key header must each get their own salt")
	}
	if again := salt(chatPath, alternateCredentials+": key-one", plain); again != keyed {
		t.Error("one API key got two salts")
	}
	if status, _, raw := post(chatPath, "", plain); status != http.StatusUnauthorized {
		t.Errorf("a request with no credential and no salt: status %d, body %q", status, raw)
	}
	if unnamed := salt(chatPath, "", chatBody(`,"cache_salt":"from-the-router"`)); unnamed == mine {
		t.Error("a request without a credential got a caller's salt")
	}
	chosen := salt(chatPath, vectorCredential, chatBody(`,"cache_salt":"project-a"`))
	if chosen == mine || chosen == salt(chatPath, vectorCredential, chatBody(`,"cache_salt":"project-b"`)) {
		t.Error("a caller's own salts must give separate cache spaces")
	}
	if stolen := salt(chatPath, otherCallerHeader, chatBody(`,"cache_salt":"`+mine+`"`)); stolen == mine || stolen == chosen {
		t.Error("a caller reached another caller's cache space by sending its salt")
	}
	if null := salt(chatPath, vectorCredential, chatBody(`,"cache_salt":null`)); null != mine {
		t.Error("a null salt must count as no salt")
	}

	for name, extra := range map[string]string{
		"salt as a number": `,"cache_salt":7`,
		"salt as a list":   `,"cache_salt":["a"]`,
		"empty salt":       `,"cache_salt":""`,
		"oversized salt":   `,"cache_salt":"` + strings.Repeat("s", maxCallerSaltBytes+1) + `"`,
	} {
		if status, _, raw := post(chatPath, vectorCredential, chatBody(extra)); status != http.StatusBadRequest {
			t.Errorf("%s: status %d, body %q", name, status, raw)
		}
	}

	tokenize := `{"model":"gpt-oss-120b","prompt":"hi"}`
	if status, _, raw := post(tokenizePath, vectorCredential, tokenize); status != http.StatusOK || raw != tokenize {
		t.Errorf("a tokenize request must pass unchanged: status %d, %q", status, raw)
	}
}

func TestPolicyWithoutCallerSaltLeavesBodiesAlone(t *testing.T) {
	body := chatBody(`,"cache_salt":"mine"`)
	if status, received := postJSON(t, policy.RouteChat, chatPath, body, defaultTestOptions); status != http.StatusOK || len(received) != 1 || received[0] != body {
		t.Errorf("status %d, forwarded %q", status, received)
	}
}

// TestCacheSaltVectors keeps the vectors file equal to what the sidecar writes.
func TestCacheSaltVectors(t *testing.T) {
	data, err := os.ReadFile(cacheSaltVectors)
	if err != nil {
		t.Fatal(err)
	}
	var vectors []saltVector
	if err := json.Unmarshal(data, &vectors); err != nil || len(vectors) == 0 {
		t.Fatalf("no vectors in %s (%v)", cacheSaltVectors, err)
	}
	salter := vectorSalter()
	for _, vector := range vectors {
		document, err := decodeObject([]byte(vector.Input))
		if err != nil {
			t.Fatalf("%s: %v", vector.Name, err)
		}
		request := httptest.NewRequest(http.MethodPost, vector.Path, nil)
		request.Header.Set(authorizationHeader, vectorCredential)
		output, err := salter.apply(request, []byte(vector.Input), maps.Clone(document))
		if err != nil || string(output) != vector.Output {
			t.Errorf("%s: the sidecar writes %q (%v), the vector says %q", vector.Name, output, err, vector.Output)
		}
		forwarded, err := decodeObject(output)
		if err != nil || forwarded[cacheSaltField] != vector.Salt {
			t.Errorf("%s: the output carries salt %v, the vector says %q", vector.Name, forwarded[cacheSaltField], vector.Salt)
		}
	}
}

func TestSaltedBodiesStayWithinTheBodyLimit(t *testing.T) {
	post := saltedServer(t)
	padding := func(size int) string {
		frame := chatBody(`,"user":""`)
		return chatBody(`,"user":"` + strings.Repeat("u", size-len(frame)) + `"`)
	}
	largest := padding(maxRequestBytes - cacheSaltGrowth)
	status, _, raw := post(chatPath, vectorCredential, largest)
	if status != http.StatusOK || len(raw) > maxRequestBytes || len(raw) != len(largest)+cacheSaltGrowth {
		t.Errorf("the largest body: status %d, %d bytes forwarded for %d sent, limit %d", status, len(raw), len(largest), maxRequestBytes)
	}
	if status, _, _ := post(chatPath, vectorCredential, padding(maxRequestBytes-cacheSaltGrowth+1)); status != http.StatusRequestEntityTooLarge {
		t.Errorf("a body that would pass the limit once salted: status %d", status)
	}
}
