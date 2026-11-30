package main

// Request-side compatibility rules ("quirks"): lossless rewrites of string
// values, spliced into the original bytes. A model opts in with SIDECAR_QUIRKS.

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"slices"
	"strings"
)

type quirk struct {
	name string
	// paths the rule applies to, without a trailing slash.
	paths []string
	// marker is a literal a body must contain to be parsed at all.
	marker []byte
	// rewrite is offered every string value with its location; true replaces it.
	rewrite func(path string, at jsonPath, value string) (string, bool)
}

// jsonPath is the object keys leading to a value, with "[]" for array elements.
type jsonPath []string

func (p jsonPath) is(want ...string) bool {
	return slices.Equal(p, want)
}

// quirks is every rule the sidecar knows, in the order they are applied.
var quirks = []quirk{
	developerRole,
}

// selectQuirks parses SIDECAR_QUIRKS: "", "none" or a list of rule names.
func selectQuirks(spec string) ([]quirk, error) {
	spec = strings.TrimSpace(spec)
	if spec == "" || spec == "none" {
		return nil, nil
	}

	enabled := map[string]bool{}
	for name := range strings.SplitSeq(spec, ",") {
		name = strings.TrimSpace(name)
		if !slices.ContainsFunc(quirks, func(rule quirk) bool { return rule.name == name }) {
			return nil, fmt.Errorf("unknown quirk %q", name)
		}
		enabled[name] = true
	}

	var selected []quirk
	for _, rule := range quirks {
		if enabled[rule.name] {
			selected = append(selected, rule)
		}
	}
	return selected, nil
}

func quirkNames(rules []quirk) string {
	if len(rules) == 0 {
		return "none"
	}
	names := make([]string, 0, len(rules))
	for _, rule := range rules {
		names = append(names, rule.name)
	}
	return strings.Join(names, ",")
}

// claimsPath reports whether any rule applies to path.
func claimsPath(rules []quirk, path string) bool {
	path = strings.TrimSuffix(path, "/")
	return slices.ContainsFunc(rules, func(rule quirk) bool { return slices.Contains(rule.paths, path) })
}

type splice struct {
	start, end  int
	replacement []byte
}

// rewriteRequestBody applies the rules for path and counts the values changed.
func rewriteRequestBody(path string, body []byte, rules []quirk) ([]byte, int) {
	path = strings.TrimSuffix(path, "/")
	var applicable []quirk
	for _, rule := range rules {
		if slices.Contains(rule.paths, path) && bytes.Contains(body, rule.marker) {
			applicable = append(applicable, rule)
		}
	}
	// Valid also refuses trailing content, so body is exactly one JSON value.
	if len(applicable) == 0 || !json.Valid(body) {
		return body, 0
	}

	var splices []splice
	err := walkStrings(body, func(at jsonPath, start, end int, value string) {
		original := value
		for _, rule := range applicable {
			if replacement, ok := rule.rewrite(path, at, value); ok {
				value = replacement
			}
		}
		if value != original {
			splices = append(splices, splice{start, end, encodeString(value)})
		}
	})
	if err != nil || len(splices) == 0 {
		return body, 0
	}

	out := make([]byte, 0, len(body))
	last := 0
	for _, edit := range splices {
		out = append(out, body[last:edit.start]...)
		out = append(out, edit.replacement...)
		last = edit.end
	}
	return append(out, body[last:]...), len(splices)
}

// walkStrings calls visit with each string value, its location and byte range.
func walkStrings(body []byte, visit func(at jsonPath, start, end int, value string)) error {
	type frame struct {
		object    bool
		expectKey bool
		element   string
	}
	var stack []*frame
	location := func() jsonPath {
		at := make(jsonPath, len(stack))
		for index, f := range stack {
			at[index] = f.element
		}
		return at
	}
	// valueDone makes an enclosing object read its next string as a key.
	valueDone := func() {
		if len(stack) > 0 && stack[len(stack)-1].object {
			stack[len(stack)-1].expectKey = true
		}
	}

	decoder := json.NewDecoder(bytes.NewReader(body))
	decoder.UseNumber()
	for {
		before := int(decoder.InputOffset())
		token, err := decoder.Token()
		if err == io.EOF {
			return nil
		}
		if err != nil {
			return err
		}

		if len(stack) > 0 {
			if top := stack[len(stack)-1]; top.object && top.expectKey {
				if key, ok := token.(string); ok {
					top.element, top.expectKey = key, false
					continue
				}
			}
		}

		switch value := token.(type) {
		case json.Delim:
			switch value {
			case '{':
				stack = append(stack, &frame{object: true, expectKey: true})
			case '[':
				stack = append(stack, &frame{element: "[]"})
			default:
				stack = stack[:len(stack)-1]
				valueDone()
			}
		case string:
			end := int(decoder.InputOffset())
			// The literal starts at the first quote after the separators Token skipped.
			start := before + bytes.IndexByte(body[before:end], '"')
			visit(location(), start, end, value)
			valueDone()
		default:
			valueDone()
		}
	}
}

// encodeString quotes value as a JSON string, leaving <, > and & as themselves.
func encodeString(value string) []byte {
	var out bytes.Buffer
	encoder := json.NewEncoder(&out)
	encoder.SetEscapeHTML(false)
	encoder.Encode(value)
	return bytes.TrimRight(out.Bytes(), "\n")
}

// messageListKey reports which top-level field holds role-bearing items.
func messageListKey(path string) string {
	if path == "/v1/responses" {
		// Only input items have roles; `instructions` is roleless.
		return "input"
	}
	return "messages"
}
