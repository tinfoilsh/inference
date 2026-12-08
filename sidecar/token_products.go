package main

// Access tokens by product. A config can refuse the access tokens issued for
// some products, such as the tokens a chat app holds for its own models.

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/http"
	"slices"
	"strings"
)

const (
	ruleTokenProduct = "token_product"

	bearerScheme      = "bearer "
	accessTokenType   = "at+jwt"
	mediaTypePrefix   = "application/"
	accessTokenParts  = 3
	maxAccessTokenLen = 8 << 10
)

// refuseTokenProducts refuses a request whose bearer is an access token issued
// for one of products. The enclave's front end verifies a token's signature
// before the request reaches the sidecar, and a token whose claims were
// changed fails there, so the claims are read here without verifying them
// again: they can only refuse a token, never admit one.
func refuseTokenProducts(header http.Header, products []string) error {
	if len(products) == 0 {
		return nil
	}
	product := accessTokenProduct(header.Get(authorizationHeader))
	if product == "" || !slices.Contains(products, product) {
		return nil
	}
	return refuseWith(ruleTokenProduct, http.StatusForbidden, fmt.Sprintf("access tokens issued for %s cannot call this model; use an API key", product))
}

// accessTokenProduct returns the product claim of the access token in an
// Authorization header, or "" when the header holds no access token.
func accessTokenProduct(authorization string) string {
	if len(authorization) < len(bearerScheme) || !strings.EqualFold(authorization[:len(bearerScheme)], bearerScheme) {
		return ""
	}
	token := strings.TrimSpace(authorization[len(bearerScheme):])
	if len(token) > maxAccessTokenLen {
		return ""
	}
	parts := strings.Split(token, ".")
	if len(parts) != accessTokenParts {
		return ""
	}
	var header struct {
		Type string `json:"typ"`
	}
	if !decodeSegment(parts[0], &header) || strings.TrimPrefix(strings.ToLower(header.Type), mediaTypePrefix) != accessTokenType {
		return ""
	}
	var claims struct {
		Product string `json:"product"`
	}
	if !decodeSegment(parts[1], &claims) {
		return ""
	}
	return claims.Product
}

// decodeSegment decodes one base64url segment of a compact JWS into value.
func decodeSegment(segment string, value any) bool {
	data, err := base64.RawURLEncoding.DecodeString(segment)
	return err == nil && json.Unmarshal(data, value) == nil
}
