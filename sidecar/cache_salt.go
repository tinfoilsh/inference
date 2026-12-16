package main

// Cache partitions. The sidecar sets the cache_salt of each request on a route
// that takes one to a keyed hash of its caller and of one input: the cache
// secret in its body, else the salt it arrived with, else nothing.

import (
	"crypto/hmac"
	"crypto/rand"
	"crypto/sha256"
	"encoding/base64"
	"encoding/binary"
	"net/http"
	"strings"
)

const (
	cacheSaltField       = "cache_salt"
	cacheSecretField     = "user_cache_secret"
	cacheSaltKeyBytes    = 32
	maxCallerSaltBytes   = 1024
	authorizationHeader  = "Authorization"
	alternateCredentials = "X-Api-Key"

	// The most bytes setting the salt adds to a body, for a salt of 43 characters.
	cacheSaltGrowth = len(`"`+cacheSaltField+`":"",`) + sha256.Size*4/3 + 1

	ruleCallerIdentity = "caller_identity"

	// What a salt is derived from besides its caller. A salt of one mode never
	// equals a salt of another.
	partitionBySecret = "secret"
	partitionBySalt   = "salt"
	partitionByCaller = "caller"

	// What names a caller. A subject never equals a credential.
	identitySubject    = "subject"
	identityCredential = "credential"

	// An access token is a bearer credential of three parts, the header and
	// the claims first, whose header gives this type.
	bearerScheme       = "bearer "
	tokenSeparator     = "."
	tokenParts         = 3
	tokenTypeMember    = "typ"
	tokenSubjectMember = "sub"
	accessTokenType    = "at+jwt"
	mediaTypePrefix    = "application/"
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

// salt hashes parts, each with its length, under the key.
func (s *cacheSalter) salt(parts ...string) string {
	digest := hmac.New(sha256.New, s.key)
	for _, part := range parts {
		_ = binary.Write(digest, binary.BigEndian, uint64(len(part)))
		digest.Write([]byte(part))
	}
	return base64.RawURLEncoding.EncodeToString(digest.Sum(nil))
}

// apply returns body with the cache salt derived for the request's caller and
// without its cache secret.
func (s *cacheSalter) apply(request *http.Request, body []byte, document map[string]any) ([]byte, error) {
	secret, err := partitionInput(document, cacheSecretField)
	if err != nil {
		return nil, err
	}
	callerSalt, err := partitionInput(document, cacheSaltField)
	if err != nil {
		return nil, err
	}
	mode, input := partitionByCaller, ""
	switch {
	case secret != "":
		mode, input = partitionBySecret, secret
	case callerSalt != "":
		mode, input = partitionBySalt, callerSalt
	}
	authorization, key := request.Header.Get(authorizationHeader), request.Header.Get(alternateCredentials)
	if authorization == "" && key == "" && input == "" {
		return nil, refuseWith(ruleCallerIdentity, http.StatusUnauthorized, "the request carries no credential to give it a cache space")
	}
	kind, identity := callerIdentity(authorization)
	return setMember(body, cacheSaltField, s.salt(mode, kind, identity, key, input), cacheSecretField)
}

// partitionInput returns the text a body gives the member name, "" for none.
func partitionInput(document map[string]any, name string) (string, error) {
	value, present := document[name]
	if !present || value == nil {
		return "", nil
	}
	text, ok := value.(string)
	if !ok || text == "" || len(text) > maxCallerSaltBytes {
		return "", refuse(ruleFieldValue, "field %q must be a non-empty string of at most %d bytes", name, maxCallerSaltBytes)
	}
	return text, nil
}

// callerIdentity returns what names the caller that sent authorization, and
// which kind of name it is: the subject of an access token, else the
// credential itself.
func callerIdentity(authorization string) (kind, identity string) {
	if subject := accessTokenSubject(authorization); subject != "" {
		return identitySubject, subject
	}
	return identityCredential, authorization
}

// accessTokenSubject returns the subject of the access token authorization
// holds, "" when it holds none: a bearer credential that is a compact JWS
// whose header gives the access token type and whose claims name a subject.
//
// Nothing in the token is verified here, its signature included: the
// enclave's shim has verified it before the request reaches the sidecar.
func accessTokenSubject(authorization string) string {
	if len(authorization) < len(bearerScheme) || !strings.EqualFold(authorization[:len(bearerScheme)], bearerScheme) {
		return ""
	}
	parts := strings.SplitN(strings.TrimSpace(authorization[len(bearerScheme):]), tokenSeparator, tokenParts+1)
	if len(parts) != tokenParts {
		return ""
	}
	header, claims, signature := parts[0], parts[1], parts[2]
	kind := strings.TrimPrefix(strings.ToLower(tokenMember(header, tokenTypeMember)), mediaTypePrefix)
	if kind != accessTokenType || signature == "" {
		return ""
	}
	return tokenMember(claims, tokenSubjectMember)
}

// tokenMember returns the text that the JSON object in part, a part of a
// compact JWS, gives the member name; "" when it gives none.
func tokenMember(part, name string) string {
	decoded, err := base64.RawURLEncoding.DecodeString(part)
	if err != nil {
		return ""
	}
	document, err := decodeObject(decoded)
	if err != nil {
		return ""
	}
	text, _ := document[name].(string)
	return text
}

// setMember sets a top-level member of the JSON object in body to a string
// value that needs no escaping, and leaves out the members in drop.
func setMember(body []byte, name, value string, drop ...string) ([]byte, error) {
	return editMembers(body, map[string]string{name: `"` + value + `"`}, drop...)
}
