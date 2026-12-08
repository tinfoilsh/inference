package main

import (
	"encoding/base64"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/tinfoilsh/inference/sidecar/policy"
)

// accessToken returns a compact JWS with the given type and claims. Its
// signature is not valid: the sidecar never checks one.
func accessToken(tokenType, claims string) string {
	encode := base64.RawURLEncoding.EncodeToString
	return encode([]byte(`{"alg":"EdDSA","typ":"`+tokenType+`"}`)) + "." + encode([]byte(claims)) + ".c2lnbmF0dXJl"
}

const decisionBody = `{"model":"decision-large","input":"x","questions":[{"type":"predicate","instructions":"y"}]}`

// postDecision sends decisionBody with credential through a decisions policy
// that refuses the given products, and returns the status and forwarded count.
func postDecision(t *testing.T, products []string, countOnly bool, credential string) (int, int) {
	t.Helper()
	forwarded := 0
	backend := http.HandlerFunc(func(_ http.ResponseWriter, request *http.Request) {
		_, _ = io.ReadAll(request.Body)
		forwarded++
	})
	options := policy.Options{Media: policy.DefaultMedia, CountOnly: countOnly, RefusedTokenProducts: products}
	handler := withRequestPolicy(backend, newRequestPolicy([]string{policy.RouteDecisions}, modelServer{}, options))
	request := httptest.NewRequest(http.MethodPost, policy.DecisionsPath, strings.NewReader(decisionBody))
	request.Header.Set("Content-Type", "application/json")
	if credential != "" {
		request.Header.Set(authorizationHeader, credential)
	}
	recorder := httptest.NewRecorder()
	handler.ServeHTTP(recorder, request)
	return recorder.Code, forwarded
}

func TestAccessTokensOfARefusedProductAreRefused(t *testing.T) {
	chat := accessToken("at+jwt", `{"sub":"user_1","client_id":"tinfoil-chat","product":"chat","scope":"inference:api"}`)
	for name, credential := range map[string]string{
		"bearer":                 "Bearer " + chat,
		"lowercase scheme":       "bearer " + chat,
		"media type":             "Bearer " + accessToken("application/at+JWT", `{"product":"chat"}`),
		"surrounding whitespace": "Bearer  " + chat + " ",
	} {
		if status, forwarded := postDecision(t, []string{"chat"}, false, credential); status != http.StatusForbidden || forwarded != 0 {
			t.Errorf("%s: status %d, forwarded %d", name, status, forwarded)
		}
	}
}

func TestOtherCredentialsPassTheTokenProductRule(t *testing.T) {
	for name, credential := range map[string]string{
		"another product":         "Bearer " + accessToken("at+jwt", `{"product":"thunderbolt"}`),
		"no product":              "Bearer " + accessToken("at+jwt", `{"sub":"user_1"}`),
		"not an access token":     "Bearer " + accessToken("JWT", `{"product":"chat"}`),
		"product of another type": "Bearer " + accessToken("at+jwt", `{"product":["chat"]}`),
		"API key":                 "Bearer tk_0123456789abcdef",
		"malformed token":         "Bearer a.b.c",
		"no credential":           "",
	} {
		if status, forwarded := postDecision(t, []string{"chat"}, false, credential); status != http.StatusOK || forwarded != 1 {
			t.Errorf("%s: status %d, forwarded %d", name, status, forwarded)
		}
	}
	chat := "Bearer " + accessToken("at+jwt", `{"product":"chat"}`)
	if status, forwarded := postDecision(t, nil, false, chat); status != http.StatusOK || forwarded != 1 {
		t.Errorf("without refused products: status %d, forwarded %d", status, forwarded)
	}
	if status, forwarded := postDecision(t, []string{"chat"}, true, chat); status != http.StatusOK || forwarded != 1 {
		t.Errorf("counting policy: status %d, forwarded %d", status, forwarded)
	}
}
