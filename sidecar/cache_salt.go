package main

// Per-caller cache salt. With SIDECAR_CACHE_SALT=caller the sidecar sets each
// request's cache_salt to a keyed hash of its caller's credential and salt.

import (
	"bytes"
	"crypto/hmac"
	"crypto/rand"
	"crypto/sha256"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"net/http"
)

const (
	cacheSaltField       = "cache_salt"
	cacheSaltKeyBytes    = 32
	maxCallerSaltBytes   = 1024
	authorizationHeader  = "Authorization"
	alternateCredentials = "X-Api-Key"

	// The most bytes setting the salt adds to a body, for a salt of 43 characters.
	cacheSaltGrowth = len(`"`+cacheSaltField+`":"",`) + sha256.Size*4/3 + 1

	ruleCallerIdentity = "caller_identity"
)

// cacheSalter derives cache salts under one key.
type cacheSalter struct {
	key []byte
}

func newCacheSalter() *cacheSalter {
	key := make([]byte, cacheSaltKeyBytes)
	// Read fills the key or ends the program; it does not fail.
	_, _ = rand.Read(key)
	return &cacheSalter{key: key}
}

// salt hashes credentials and callerSalt, each with its length, under the key.
func (s *cacheSalter) salt(callerSalt string, credentials ...string) string {
	digest := hmac.New(sha256.New, s.key)
	for _, input := range append(credentials, callerSalt) {
		_ = binary.Write(digest, binary.BigEndian, uint64(len(input)))
		digest.Write([]byte(input))
	}
	return base64.RawURLEncoding.EncodeToString(digest.Sum(nil))
}

// apply returns body with the cache salt derived for the request's caller.
func (s *cacheSalter) apply(request *http.Request, body []byte, document map[string]any) ([]byte, error) {
	callerSalt := ""
	if value, present := document[cacheSaltField]; present && value != nil {
		text, ok := value.(string)
		if !ok || text == "" || len(text) > maxCallerSaltBytes {
			return nil, refuse(ruleFieldValue, "field %q must be a non-empty string of at most %d bytes", cacheSaltField, maxCallerSaltBytes)
		}
		callerSalt = text
	}
	authorization, key := request.Header.Get(authorizationHeader), request.Header.Get(alternateCredentials)
	if authorization == "" && key == "" && callerSalt == "" {
		return nil, refuseWith(ruleCallerIdentity, http.StatusUnauthorized, "the request carries no credential to give it a cache space")
	}
	return setMember(body, cacheSaltField, s.salt(callerSalt, authorization, key))
}

// setMember sets a top-level member of the JSON object in body to a string
// value that needs no escaping. body is one object without repeated keys.
func setMember(body []byte, name, value string) ([]byte, error) {
	malformed := errors.New("the body is not a JSON object")
	decoder := json.NewDecoder(bytes.NewReader(body))
	if token, err := decoder.Token(); err != nil || token != json.Delim('{') {
		return nil, malformed
	}
	opening := int(decoder.InputOffset())
	member := `"` + name + `":"` + value + `"`
	if !decoder.More() {
		return replaceRange(body, opening, opening, member), nil
	}
	for decoder.More() {
		key, err := decoder.Token()
		if err != nil {
			return nil, malformed
		}
		var raw json.RawMessage
		if err := decoder.Decode(&raw); err != nil {
			return nil, malformed
		}
		if key == name {
			end := int(decoder.InputOffset())
			return replaceRange(body, end-len(raw), end, `"`+value+`"`), nil
		}
	}
	return replaceRange(body, opening, opening, member+","), nil
}

func replaceRange(body []byte, start, end int, replacement string) []byte {
	result := make([]byte, 0, len(body)-(end-start)+len(replacement))
	result = append(result, body[:start]...)
	result = append(result, replacement...)
	return append(result, body[end:]...)
}
