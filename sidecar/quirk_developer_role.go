package main

// developerRole renames the `developer` role to `system`, for models that
// refuse or ignore `developer`. Only the role value changes.
var developerRole = quirk{
	name:   "developer-role",
	paths:  []string{"/v1/chat/completions", "/v1/responses", "/tokenize"},
	marker: []byte(`"developer"`),
	rewrite: func(path string, at jsonPath, value string) (string, bool) {
		// On /v1/responses `input` may be a bare string; that has no role.
		if value == "developer" && at.is(messageListKey(path), "[]", "role") {
			return "system", true
		}
		return value, false
	},
}
