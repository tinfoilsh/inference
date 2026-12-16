package main

import (
	"encoding/base64"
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

func TestCacheSaltSeparatesItsParts(t *testing.T) {
	salter := vectorSalter()
	base := salter.salt("a", "b")
	if !saltShape.MatchString(base) {
		t.Fatalf("salt %q is not 43 URL-safe characters", base)
	}
	if again := salter.salt("a", "b"); again != base {
		t.Error("the same parts got two salts")
	}
	different := map[string]string{
		"another part":                        salter.salt("a", "c"),
		"parts in another order":              salter.salt("b", "a"),
		"an empty part more":                  salter.salt("a", "b", ""),
		"a part that ends as the next starts": salter.salt("ab", ""),
		"a part equal to a derived salt":      salter.salt("a", base),
		"another key":                         newCacheSalter().salt("a", "b"),
	}
	seen := map[string]string{base: "the first parts"}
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

// saltedPost sends one body of a caller and returns what the model server got.
type saltedPost func(path, credential, body string) (status int, forwarded map[string]any, raw string)

// saltedServer puts a strict policy with the JSON routes in front of a stub
// that echoes.
func saltedServer(t *testing.T) saltedPost {
	t.Helper()
	backend := http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		for _, header := range []string{authorizationHeader, alternateCredentials} {
			if credential := request.Header.Get(header); credential != "" {
				t.Errorf("a credential reached the model server in %s: %q", header, credential)
			}
		}
		body, _ := io.ReadAll(request.Body)
		forwarded, _ := decodeObject(body)
		if _, present := forwarded[cacheSecretField]; present && request.URL.Path != tokenizePath {
			t.Errorf("a cache secret reached the model server: %q", body)
		}
		_, _ = writer.Write(body)
	})
	routes := []string{policy.RouteChat, policy.RouteDecisions, policy.RouteEmbeddings}
	handler := withRequestPolicy(backend, newRequestPolicy(routes, modelServer{}, defaultTestOptions))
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

// salt returns the salt a request is forwarded with.
func (post saltedPost) salt(t *testing.T, path, credential, body string) string {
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

// accessToken returns a bearer credential in the form of a compact JWS.
func accessToken(header, claims, signature string) string {
	encode := base64.RawURLEncoding.EncodeToString
	return "Bearer " + encode([]byte(header)) + "." + encode([]byte(claims)) + "." + signature
}

func TestPolicySetsTheCacheSaltFromTheCaller(t *testing.T) {
	post := saltedServer(t)
	plain := chatBody("")
	mine := post.salt(t, chatPath, vectorCredential, plain)
	if again := post.salt(t, chatPath, vectorCredential, chatBody(`,"temperature":0`)); again != mine {
		t.Error("one caller's requests must share a salt")
	}
	if responses := post.salt(t, responsesPath, vectorCredential, `{"model":"gpt-oss-120b","input":"hi"}`); responses != mine {
		t.Error("one caller's chat and responses requests must share a salt")
	}
	if other := post.salt(t, chatPath, otherCallerHeader, plain); other == mine {
		t.Error("two callers share a salt")
	}
	keyed := post.salt(t, chatPath, alternateCredentials+": key-one", plain)
	if keyed == mine || keyed == post.salt(t, chatPath, alternateCredentials+": key-two", plain) {
		t.Error("callers known by an API key header must each get their own salt")
	}
	if again := post.salt(t, chatPath, alternateCredentials+": key-one", plain); again != keyed {
		t.Error("one API key got two salts")
	}
	if status, _, raw := post(chatPath, "", plain); status != http.StatusUnauthorized {
		t.Errorf("a request with no credential and no salt: status %d, body %q", status, raw)
	}
	if unnamed := post.salt(t, chatPath, "", chatBody(`,"cache_salt":"from-the-router"`)); unnamed == mine {
		t.Error("a request without a credential got a caller's salt")
	}
	chosen := post.salt(t, chatPath, vectorCredential, chatBody(`,"cache_salt":"project-a"`))
	if chosen == mine || chosen == post.salt(t, chatPath, vectorCredential, chatBody(`,"cache_salt":"project-b"`)) {
		t.Error("a caller's own salts must give separate cache spaces")
	}
	if shared := post.salt(t, chatPath, otherCallerHeader, chatBody(`,"cache_salt":"project-a"`)); shared == chosen {
		t.Error("two callers that chose one salt were given one cache space")
	}
	if stolen := post.salt(t, chatPath, otherCallerHeader, chatBody(`,"cache_salt":"`+mine+`"`)); stolen == mine || stolen == chosen {
		t.Error("a caller reached another caller's cache space by sending its salt")
	}
	if null := post.salt(t, chatPath, vectorCredential, chatBody(`,"cache_salt":null`)); null != mine {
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
}

func TestACacheSecretSetsTheSaltAndStaysInTheSidecar(t *testing.T) {
	post := saltedServer(t)
	const chosen = "project-a"
	secret := func(value string) string { return `,"` + cacheSecretField + `":"` + value + `"` }
	salt := func(value string) string { return `,"` + cacheSaltField + `":"` + value + `"` }

	byCaller := post.salt(t, chatPath, vectorCredential, chatBody(""))
	bySalt := post.salt(t, chatPath, vectorCredential, chatBody(salt(chosen)))
	bySecret := post.salt(t, chatPath, vectorCredential, chatBody(secret(chosen)))
	if byCaller == bySalt || byCaller == bySecret || bySalt == bySecret {
		t.Error("a caller with a secret, with a salt of the same text and with neither got one cache space")
	}
	if again := post.salt(t, chatPath, vectorCredential, chatBody(`,"temperature":0`+secret(chosen))); again != bySecret {
		t.Error("one caller's requests with one secret must share a salt")
	}
	if responses := post.salt(t, responsesPath, vectorCredential, `{"model":"gpt-oss-120b","input":"hi"`+secret(chosen)+`}`); responses != bySecret {
		t.Error("one caller's chat and responses requests with one secret must share a salt")
	}
	if other := post.salt(t, chatPath, vectorCredential, chatBody(secret("project-b"))); other == bySecret {
		t.Error("a caller's own secrets must give separate cache spaces")
	}
	for name, extra := range map[string]string{
		"a salt before the secret": salt("from-the-router") + secret(chosen),
		"a salt after the secret":  secret(chosen) + salt(chosen),
		"a null salt":              secret(chosen) + `,"cache_salt":null`,
	} {
		if both := post.salt(t, chatPath, vectorCredential, chatBody(extra)); both != bySecret {
			t.Errorf("%s changed the salt a secret gives", name)
		}
	}
	if null := post.salt(t, chatPath, vectorCredential, chatBody(`,"`+cacheSecretField+`":null`+salt(chosen))); null != bySalt {
		t.Error("a null secret must count as no secret")
	}

	if shared := post.salt(t, chatPath, otherCallerHeader, chatBody(secret(chosen))); shared == bySecret {
		t.Error("two callers that chose one secret were given one cache space")
	}
	for name, extra := range map[string]string{"salt": salt(bySecret), "secret": secret(bySecret)} {
		if stolen := post.salt(t, chatPath, otherCallerHeader, chatBody(extra)); stolen == bySecret {
			t.Errorf("a caller reached another caller's cache space by sending its salt as a %s", name)
		}
	}
	if unnamed := post.salt(t, chatPath, "", chatBody(secret(chosen))); unnamed == bySecret {
		t.Error("a request without a credential got a caller's salt")
	}

	sent := chatBody(`,"temperature":0` + secret(chosen) + `,"seed":7`)
	if status, _, raw := post(chatPath, vectorCredential, sent); status != http.StatusOK || unsalted(t, []byte(raw)) != chatBody(`,"temperature":0,"seed":7`) || strings.Contains(raw, chosen) {
		t.Errorf("a body with a secret was forwarded as %q (status %d)", raw, status)
	}
	escaped := chatBody(`,"user` + escapedUnderscore + `cache_secret":"` + chosen + `"`)
	if status, forwarded, raw := post(chatPath, vectorCredential, escaped); status != http.StatusOK || forwarded[cacheSaltField] != bySecret || unsalted(t, []byte(raw)) != chatBody("") {
		t.Errorf("a body with a secret under an escaped name was forwarded as %q (status %d)", raw, status)
	}

	decision := func(extra string) string {
		return `{"model":"decision-small","input":"x","questions":[]` + extra + `}`
	}
	decided := post.salt(t, policy.DecisionsPath, vectorCredential, decision(secret(chosen)))
	if decided != post.salt(t, policy.DecisionsPath, vectorCredential, decision(salt("from-the-router")+secret(chosen))) {
		t.Error("a salt changed the salt a decision request's secret gives")
	}
	for name, other := range map[string]string{
		"another secret": post.salt(t, policy.DecisionsPath, vectorCredential, decision(secret("project-b"))),
		"another caller": post.salt(t, policy.DecisionsPath, otherCallerHeader, decision(secret(chosen))),
		"a salt":         post.salt(t, policy.DecisionsPath, vectorCredential, decision(salt(chosen))),
		"no secret":      post.salt(t, policy.DecisionsPath, vectorCredential, decision("")),
	} {
		if other == decided {
			t.Errorf("a decision request with %s got the salt of the first", name)
		}
	}

	for name, extra := range map[string]string{
		"secret as a number": `,"user_cache_secret":7`,
		"secret as a list":   `,"user_cache_secret":["a"]`,
		"empty secret":       `,"user_cache_secret":""`,
		"oversized secret":   secret(strings.Repeat("s", maxCallerSaltBytes+1)),
	} {
		for path, body := range map[string]string{chatPath: chatBody(extra), policy.DecisionsPath: decision(extra)} {
			if status, _, raw := post(path, vectorCredential, body); status != http.StatusBadRequest {
				t.Errorf("%s on %s: status %d, body %q", name, path, status, raw)
			}
		}
	}
}

func TestACallerIsTheSubjectOfItsAccessToken(t *testing.T) {
	post := saltedServer(t)
	const (
		header  = `{"alg":"EdDSA","kid":"k1","typ":"at+jwt"}`
		subject = "user_1"
	)
	claims := func(subject string) string { return `{"iss":"https://issuer.example","sub":"` + subject + `","exp":1}` }
	plain := chatBody("")
	of := func(credential string) string {
		t.Helper()
		return post.salt(t, chatPath, credential, plain)
	}

	mine := of(accessToken(header, claims(subject), "first-signature"))
	same := map[string]string{
		"another signature":           accessToken(header, claims(subject), "second-signature"),
		"other claims":                accessToken(header, `{"jti":"b","exp":2,"sub":"`+subject+`"}`, "third-signature"),
		"another key and algorithm":   accessToken(`{"typ":"at+jwt","alg":"ML-DSA-44","kid":"k2"}`, claims(subject), "fourth-signature"),
		"the type as a media type":    accessToken(`{"alg":"EdDSA","typ":"application/at+jwt"}`, claims(subject), "fifth-signature"),
		"the type in capitals":        accessToken(`{"alg":"EdDSA","typ":"AT+JWT"}`, claims(subject), "sixth-signature"),
		"the scheme in another case":  "bearer" + strings.TrimPrefix(accessToken(header, claims(subject), "seventh-signature"), "Bearer"),
		"a space more after the name": "Bearer " + strings.TrimPrefix(accessToken(header, claims(subject), "eighth-signature"), "Bearer"),
	}
	for name, credential := range same {
		if of(credential) != mine {
			t.Errorf("a token of the same subject with %s got another salt", name)
		}
	}
	if other := of(accessToken(header, claims("user_2"), "first-signature")); other == mine {
		t.Error("the tokens of two subjects share a salt")
	}

	// Anything else is a credential: it is its own caller, whatever it holds.
	token := func(header, claims string) func(string) string {
		return func(signature string) string { return accessToken(header, claims, signature) }
	}
	padded := base64.URLEncoding.EncodeToString
	credentials := map[string]func(signature string) string{
		"a token of another type":      token(`{"alg":"EdDSA","typ":"JWT"}`, claims(subject)),
		"a token without a type":       token(`{"alg":"EdDSA"}`, claims(subject)),
		"a type that is not text":      token(`{"alg":"EdDSA","typ":["at+jwt"]}`, claims(subject)),
		"a type under another name":    token(`{"alg":"EdDSA","Typ":"at+jwt"}`, claims(subject)),
		"a type given twice":           token(`{"typ":"at+jwt","typ":"at+jwt"}`, claims(subject)),
		"a header that is not JSON":    token(`at+jwt`, claims(subject)),
		"a subject under another name": token(header, `{"Sub":"`+subject+`"}`),
		"a subject given twice":        token(header, `{"sub":"`+subject+`","sub":"`+subject+`"}`),
		"a subject that is not text":   token(header, `{"sub":7}`),
		"an empty subject":             token(header, `{"sub":""}`),
		"no subject":                   token(header, `{"exp":1}`),
		"claims that are not JSON":     token(header, subject),
		"a token of four parts": func(signature string) string {
			return accessToken(header, claims(subject), signature+".more")
		},
		"padded parts": func(signature string) string {
			return "Bearer " + padded([]byte(header)) + "." + padded([]byte(claims(subject))) + "." + signature
		},
		"another scheme": func(signature string) string {
			return "Digest" + strings.TrimPrefix(accessToken(header, claims(subject), signature), "Bearer")
		},
		"an API key": func(signature string) string { return "Bearer tk_" + signature },
	}
	for name, credential := range credentials {
		first, second := of(credential("first-signature")), of(credential("second-signature"))
		if first == second || first == mine || second == mine {
			t.Errorf("%s was taken for the subject it names", name)
		}
	}
	unsigned := strings.TrimSuffix(accessToken(header, claims(subject), ""), ".")
	if of(unsigned+".") == mine || of(unsigned) == mine {
		t.Error("a token without a signature was taken for the subject it names")
	}

	// A subject and a credential of the same text are two callers.
	if bare := of(subject); bare == mine {
		t.Error("a credential got the salt of the subject it spells")
	}
	if keyed := of(alternateCredentials + ": " + subject); keyed == mine || keyed == of(subject) {
		t.Error("an API key header got the salt of the subject or the credential it spells")
	}

	secret := `,"` + cacheSecretField + `":"project-a"`
	first := post.salt(t, chatPath, accessToken(header, claims(subject), "first-signature"), chatBody(secret))
	if again := post.salt(t, chatPath, accessToken(header, claims(subject), "second-signature"), chatBody(secret)); again != first {
		t.Error("two tokens of one subject with one secret got two salts")
	}
	if other := post.salt(t, chatPath, accessToken(header, claims("user_2"), "first-signature"), chatBody(secret)); other == first {
		t.Error("two subjects that chose one secret were given one cache space")
	}
}

func TestRoutesThatTakeNoSaltAreLeftAsTheyAre(t *testing.T) {
	post := saltedServer(t)
	bodies := map[string]string{
		tokenizePath:          `{"model":"gpt-oss-120b","prompt":"hi","cache_salt":"mine","user_cache_secret":"project-a"}`,
		policy.EmbeddingsPath: `{"model":"nomic-embed-text","input":"hi"}`,
	}
	for path, body := range bodies {
		for _, credential := range []string{"", vectorCredential} {
			if status, _, raw := post(path, credential, body); status != http.StatusOK || raw != body {
				t.Errorf("%s with credential %q: status %d, forwarded %q", path, credential, status, raw)
			}
		}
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
	whole := padding(maxRequestBytes)
	if status, _, raw := post(tokenizePath, vectorCredential, whole); status != http.StatusOK || raw != whole {
		t.Errorf("a tokenize body at the limit: status %d, %d bytes forwarded for %d sent", status, len(raw), len(whole))
	}
}
