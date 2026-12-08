package policy

// Request routes: named groups of request paths that share one request shape.
// The sidecar and the config checks both read a container's variables here.

import (
	"fmt"
	"net/url"
	"path"
	"slices"
	"strconv"
	"strings"
)

const (
	RouteChat          = "chat"
	RouteDecisions     = "decisions"
	RouteDiarization   = "diarization"
	RouteEmbeddings    = "embeddings"
	RouteRealtime      = "realtime"
	RouteSpeech        = "speech"
	RouteSpeechClone   = "speech-clone"
	RouteTranscription = "transcription"

	DecisionsPath      = "/v1/decisions"
	DiarizationPath    = "/v1/audio/diarization"
	EmbeddingsPath     = "/v1/embeddings"
	RealtimePath       = "/v1/realtime"
	SpeechPath         = "/v1/audio/speech"
	TranscriptionsPath = "/v1/audio/transcriptions"
	TranslationsPath   = "/v1/audio/translations"

	MediaNone  = "none"
	MediaImage = "image"
	MediaAudio = "audio"

	CacheSaltCaller = "caller"
	RegexRefuse     = "refuse"

	RequestPolicyVariable = "SIDECAR_REQUEST_POLICY"
	RequestRoutesVariable = "SIDECAR_REQUEST_ROUTES"
	RequestMediaVariable  = "SIDECAR_REQUEST_MEDIA"
	CacheSaltVariable     = "SIDECAR_CACHE_SALT"
	RegexVariable         = "SIDECAR_REGEX_CONSTRAINTS"
	ArgumentsVariable     = "SIDECAR_PROCESSOR_ARGUMENTS"
	BackendsVariable      = "SIDECAR_BACKENDS"
	BackendRoutesVariable = "SIDECAR_BACKEND_ROUTES"
	RouteByVariable       = "SIDECAR_ROUTE_BY"
	SessionKeyVariable    = "SIDECAR_REALTIME_SESSION_KEY"
	TokenProductsVariable = "SIDECAR_REFUSED_TOKEN_PRODUCTS"

	PolicyOff    = "off"
	PolicyStrict = "strict"
	PolicyCount  = "count"

	RouteByModel     = "model"
	RouteBySubdomain = "subdomain"

	// ServedModelFlag is the vLLM flag that names the served model.
	ServedModelFlag = "served-model-name"

	listSeparator  = ","
	routeSeparator = "+"
	pairSeparator  = "="

	maxHostLabelBytes = 63
)

// Settings are the variables that shape a container's request policy.
type Settings struct {
	Policy        string
	Routes        string
	Media         string
	CacheSalt     string
	Regex         string
	Arguments     string
	Backends      string
	BackendRoutes string
	RouteBy       string
	SessionKey    string
	TokenProducts string
}

// Options are the parts of a policy that hold for every route.
type Options struct {
	// CountOnly counts the requests the policy would refuse and forwards them all.
	CountOnly bool
	// Media lists the kinds of media a chat message may carry.
	Media []string
	// CallerSalt sets the cache salt of each chat or decision request from its caller's credential.
	CallerSalt bool
	// RefuseRegex refuses chat requests with a regular expression constraint.
	RefuseRegex bool
	// ProcessorArguments maps each argument a chat request may set to its numbers.
	ProcessorArguments map[string][]int64
	// RealtimeSessionKey is the X25519 key file of the realtime Noise channels.
	RealtimeSessionKey string
	// RefusedTokenProducts lists the products whose access tokens the policy refuses.
	RefusedTokenProducts []string
}

// DefaultMedia is accepted in chat messages when a config does not say.
var DefaultMedia = []string{MediaImage}

var mediaKinds = []string{MediaAudio, MediaImage}

// SettingsFrom reads the settings with lookup, which returns "" for unset.
func SettingsFrom(lookup func(name string) string) Settings {
	return Settings{
		Policy:        lookup(RequestPolicyVariable),
		Routes:        lookup(RequestRoutesVariable),
		Media:         lookup(RequestMediaVariable),
		CacheSalt:     lookup(CacheSaltVariable),
		Regex:         lookup(RegexVariable),
		Arguments:     lookup(ArgumentsVariable),
		Backends:      lookup(BackendsVariable),
		BackendRoutes: lookup(BackendRoutesVariable),
		RouteBy:       lookup(RouteByVariable),
		SessionKey:    lookup(SessionKeyVariable),
		TokenProducts: lookup(TokenProductsVariable),
	}
}

// ModelServerRoutes returns a model server container's routes, nil when off.
func (s Settings) ModelServerRoutes() ([]string, error) {
	if strings.TrimSpace(s.BackendRoutes) != "" {
		return nil, fmt.Errorf("%s is for routing containers; use %s", BackendRoutesVariable, RequestRoutesVariable)
	}
	enabled, err := s.enabled()
	if err != nil {
		return nil, err
	}
	if _, err := s.Options(); err != nil {
		return nil, err
	}
	if !enabled {
		if strings.TrimSpace(s.Routes) != "" {
			return nil, fmt.Errorf("%s is set but %s is off", RequestRoutesVariable, RequestPolicyVariable)
		}
		return nil, nil
	}
	routes, err := ParseRoutes(s.Routes)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", RequestRoutesVariable, err)
	}
	if strings.TrimSpace(s.SessionKey) != "" && !slices.Contains(routes, RouteRealtime) {
		return nil, fmt.Errorf("%s needs the %s route", SessionKeyVariable, RouteRealtime)
	}
	return routes, nil
}

// RoutingRoutes returns a routing container's routes by backend, nil when off.
func (s Settings) RoutingRoutes() (map[string][]string, error) {
	if strings.TrimSpace(s.Routes) != "" {
		return nil, fmt.Errorf("%s is for containers that run a model server; use %s", RequestRoutesVariable, BackendRoutesVariable)
	}
	enabled, err := s.enabled()
	if err != nil {
		return nil, err
	}
	if _, err := s.Options(); err != nil {
		return nil, err
	}
	if !enabled {
		if strings.TrimSpace(s.BackendRoutes) != "" {
			return nil, fmt.Errorf("%s is set but %s is off", BackendRoutesVariable, RequestPolicyVariable)
		}
		return nil, nil
	}
	if strings.TrimSpace(s.RouteBy) != RouteBySubdomain {
		return nil, fmt.Errorf("%s needs %s=%s", RequestPolicyVariable, RouteByVariable, RouteBySubdomain)
	}
	routes, err := ParseBackendRoutes(s.BackendRoutes)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", BackendRoutesVariable, err)
	}
	backends, err := s.RoutedBackends()
	if err != nil {
		return nil, err
	}
	for _, backend := range backends {
		if _, listed := routes[backend.Name]; !listed {
			return nil, fmt.Errorf("%s: backend %q has no routes", BackendRoutesVariable, backend.Name)
		}
	}
	for name := range routes {
		if !slices.ContainsFunc(backends, func(backend Backend) bool { return backend.Name == name }) {
			return nil, fmt.Errorf("%s: %q is not a backend", BackendRoutesVariable, name)
		}
	}
	if strings.TrimSpace(s.SessionKey) != "" {
		realtime := false
		for _, admitted := range routes {
			realtime = realtime || slices.Contains(admitted, RouteRealtime)
		}
		if !realtime {
			return nil, fmt.Errorf("%s needs a backend with the %s route", SessionKeyVariable, RouteRealtime)
		}
	}
	return routes, nil
}

// Options returns a policy's options. With the policy off, none may be set.
func (s Settings) Options() (Options, error) {
	enabled, err := s.enabled()
	if err != nil {
		return Options{}, err
	}
	kinds := splitList(s.Media, listSeparator)
	salt, regex := strings.TrimSpace(s.CacheSalt), strings.TrimSpace(s.Regex)
	sessionKey := strings.TrimSpace(s.SessionKey)
	products := splitList(s.TokenProducts, listSeparator)
	if !enabled {
		if len(products) != 0 {
			return Options{}, fmt.Errorf("%s is set but %s is off", TokenProductsVariable, RequestPolicyVariable)
		}
		if sessionKey != "" {
			return Options{}, fmt.Errorf("%s is set but %s is off", SessionKeyVariable, RequestPolicyVariable)
		}
		if len(kinds) != 0 {
			return Options{}, fmt.Errorf("%s is set but %s is off", RequestMediaVariable, RequestPolicyVariable)
		}
		if salt != "" {
			return Options{}, fmt.Errorf("%s is set but %s is off", CacheSaltVariable, RequestPolicyVariable)
		}
		if regex != "" {
			return Options{}, fmt.Errorf("%s is set but %s is off", RegexVariable, RequestPolicyVariable)
		}
		if strings.TrimSpace(s.Arguments) != "" {
			return Options{}, fmt.Errorf("%s is set but %s is off", ArgumentsVariable, RequestPolicyVariable)
		}
		return Options{}, nil
	}
	if regex != "" && regex != RegexRefuse {
		return Options{}, fmt.Errorf("%s must be %q or unset", RegexVariable, RegexRefuse)
	}
	if salt != "" && salt != CacheSaltCaller {
		return Options{}, fmt.Errorf("%s must be %q or unset", CacheSaltVariable, CacheSaltCaller)
	}
	if sessionKey != "" && (!path.IsAbs(sessionKey) || path.Clean(sessionKey) != sessionKey) {
		return Options{}, fmt.Errorf("%s must be the absolute path of a key file", SessionKeyVariable)
	}
	options := Options{
		CountOnly:   strings.TrimSpace(s.Policy) == PolicyCount,
		CallerSalt:  salt == CacheSaltCaller,
		RefuseRegex: regex == RegexRefuse,
	}
	options.RealtimeSessionKey = sessionKey
	if options.RefusedTokenProducts, err = parseTokenProducts(products); err != nil {
		return Options{}, fmt.Errorf("%s: %w", TokenProductsVariable, err)
	}
	if options.ProcessorArguments, err = ParseProcessorArguments(s.Arguments); err != nil {
		return Options{}, fmt.Errorf("%s: %w", ArgumentsVariable, err)
	}
	// A policy that only counts cannot set a salt.
	if options.CallerSalt && options.CountOnly {
		return Options{}, fmt.Errorf("%s needs %s=%s", CacheSaltVariable, RequestPolicyVariable, PolicyStrict)
	}
	switch {
	case len(kinds) == 0:
		options.Media = slices.Clone(DefaultMedia)
		return options, nil
	case slices.Equal(kinds, []string{MediaNone}):
		options.Media = []string{}
		return options, nil
	}
	for index, kind := range kinds {
		if !slices.Contains(mediaKinds, kind) || slices.Contains(kinds[:index], kind) {
			return Options{}, fmt.Errorf("%s: %q must be %q or a list of %s without repeats", RequestMediaVariable, s.Media, MediaNone, strings.Join(mediaKinds, ", "))
		}
	}
	options.Media = kinds
	return options, nil
}

// parseTokenProducts checks a list of product names, as access tokens carry them.
func parseTokenProducts(products []string) ([]string, error) {
	for index, product := range products {
		if !isProductName(product) {
			return nil, fmt.Errorf("%q is not the name of a product", product)
		}
		if slices.Contains(products[:index], product) {
			return nil, fmt.Errorf("product %q is listed twice", product)
		}
	}
	return products, nil
}

// isProductName reports whether name is a lowercase product name.
func isProductName(name string) bool {
	if name == "" {
		return false
	}
	for _, character := range name {
		if (character < 'a' || character > 'z') && (character < '0' || character > '9') && character != '_' && character != '-' {
			return false
		}
	}
	return true
}

// ParseProcessorArguments reads a list such as "a=1,2,b=3"; empty means none.
func ParseProcessorArguments(list string) (map[string][]int64, error) {
	var arguments map[string][]int64
	name := ""
	for _, entry := range splitList(list, listSeparator) {
		number := entry
		if next, first, named := strings.Cut(entry, pairSeparator); named {
			name, number = strings.TrimSpace(next), strings.TrimSpace(first)
			if !isArgumentName(name) {
				return nil, fmt.Errorf("%q is not the name of an argument", name)
			}
			if _, repeated := arguments[name]; repeated {
				return nil, fmt.Errorf("argument %q is listed twice", name)
			}
			if arguments == nil {
				arguments = map[string][]int64{}
			}
			arguments[name] = nil
		}
		if name == "" {
			return nil, fmt.Errorf("%q comes before the name of an argument", entry)
		}
		// Only the way a request has to write the number is read as one.
		value, err := strconv.ParseInt(number, 10, 64)
		if err != nil || strconv.FormatInt(value, 10) != number {
			return nil, fmt.Errorf("argument %q: %q is not a whole number", name, number)
		}
		if slices.Contains(arguments[name], value) {
			return nil, fmt.Errorf("argument %q lists %d twice", name, value)
		}
		arguments[name] = append(arguments[name], value)
	}
	return arguments, nil
}

// isArgumentName reports whether name is a lowercase keyword argument name.
func isArgumentName(name string) bool {
	for index, character := range name {
		lowercase := character >= 'a' && character <= 'z'
		digit := character >= '0' && character <= '9'
		if !lowercase && (index == 0 || !digit && character != '_') {
			return false
		}
	}
	return name != ""
}

// enabled reports whether the policy inspects requests: strict or count.
func (s Settings) enabled() (bool, error) {
	switch mode := strings.TrimSpace(s.Policy); mode {
	case "", PolicyOff:
		return false, nil
	case PolicyStrict, PolicyCount:
		return true, nil
	default:
		return false, fmt.Errorf("%s: unknown request policy %q", RequestPolicyVariable, mode)
	}
}

// RoutedBackends returns a routing container's backends, checked for RouteBy.
func (s Settings) RoutedBackends() ([]Backend, error) {
	backends, err := ParseBackends(s.Backends)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", BackendsVariable, err)
	}
	switch mode := strings.TrimSpace(s.RouteBy); mode {
	case "", RouteByModel:
	case RouteBySubdomain:
		for _, backend := range backends {
			if !isHostLabel(backend.Name) {
				return nil, fmt.Errorf("%s: backend %q cannot be a subdomain; use lowercase letters, digits and hyphens", BackendsVariable, backend.Name)
			}
		}
	default:
		return nil, fmt.Errorf("%s must be %q or %q, not %q", RouteByVariable, RouteByModel, RouteBySubdomain, mode)
	}
	return backends, nil
}

// isHostLabel reports whether name is one DNS label in lowercase.
func isHostLabel(name string) bool {
	if name == "" || len(name) > maxHostLabelBytes || name[0] == '-' || name[len(name)-1] == '-' {
		return false
	}
	for _, character := range name {
		lowercase := character >= 'a' && character <= 'z'
		digit := character >= '0' && character <= '9'
		if !lowercase && !digit && character != '-' {
			return false
		}
	}
	return true
}

// Backend is one model server a routing container forwards to.
type Backend struct {
	Name string
	URL  *url.URL
}

// ParseBackends reads comma-separated "name=url" pairs.
func ParseBackends(list string) ([]Backend, error) {
	var backends []Backend
	for _, pair := range splitList(list, listSeparator) {
		name, address, found := strings.Cut(pair, pairSeparator)
		name, address = strings.TrimSpace(name), strings.TrimSpace(address)
		if !found || name == "" {
			return nil, fmt.Errorf("%q is not name=url", pair)
		}
		if slices.ContainsFunc(backends, func(backend Backend) bool { return backend.Name == name }) {
			return nil, fmt.Errorf("backend %q is listed twice", name)
		}
		upstream, err := url.Parse(address)
		if err != nil || upstream.Scheme == "" || upstream.Host == "" {
			return nil, fmt.Errorf("backend %q needs a URL with a scheme and host", name)
		}
		backends = append(backends, Backend{Name: name, URL: upstream})
	}
	if len(backends) == 0 {
		return nil, fmt.Errorf("no backends listed")
	}
	return backends, nil
}

// DefaultRoutes are admitted when a policy is on and lists no routes.
var DefaultRoutes = []string{RouteChat}

var routePaths = map[string][]string{
	RouteChat:          {"/v1/chat/completions", "/v1/responses", "/tokenize"},
	RouteDecisions:     {DecisionsPath},
	RouteDiarization:   {DiarizationPath},
	RouteEmbeddings:    {EmbeddingsPath},
	RouteRealtime:      {RealtimePath},
	RouteSpeech:        {SpeechPath},
	RouteSpeechClone:   {SpeechPath},
	RouteTranscription: {TranscriptionsPath, TranslationsPath},
}

// CheckServedModel requires a served model name for the realtime route.
func CheckServedModel(routes []string, model string) error {
	if slices.Contains(routes, RouteRealtime) && model == "" {
		return fmt.Errorf("route %q needs the model server to be started with --%s", RouteRealtime, ServedModelFlag)
	}
	return nil
}

// RoutePaths returns the paths route opens, or nil for an unknown name.
func RoutePaths(route string) []string {
	return routePaths[route]
}

// RouteNames returns every route name, sorted.
func RouteNames() []string {
	names := make([]string, 0, len(routePaths))
	for name := range routePaths {
		names = append(names, name)
	}
	slices.Sort(names)
	return names
}

// ParseRoutes reads comma-separated route names; empty means DefaultRoutes.
func ParseRoutes(list string) ([]string, error) {
	routes := splitList(list, listSeparator)
	if len(routes) == 0 {
		return slices.Clone(DefaultRoutes), nil
	}
	return routes, checkRoutes(routes)
}

// ParseBackendRoutes reads comma-separated "backend=route+route" entries.
func ParseBackendRoutes(list string) (map[string][]string, error) {
	backends := map[string][]string{}
	for _, entry := range splitList(list, listSeparator) {
		name, routeList, found := strings.Cut(entry, pairSeparator)
		if name = strings.TrimSpace(name); !found || name == "" {
			return nil, fmt.Errorf("%q is not backend=route", entry)
		}
		if _, repeated := backends[name]; repeated {
			return nil, fmt.Errorf("backend %q is listed twice", name)
		}
		routes := splitList(routeList, routeSeparator)
		if len(routes) == 0 {
			return nil, fmt.Errorf("backend %q lists no route", name)
		}
		if err := checkRoutes(routes); err != nil {
			return nil, fmt.Errorf("backend %q: %w", name, err)
		}
		backends[name] = routes
	}
	return backends, nil
}

// checkRoutes refuses unknown names and routes that claim the same path.
func checkRoutes(routes []string) error {
	claimed := map[string]string{}
	for _, route := range routes {
		paths, known := routePaths[route]
		if !known {
			return fmt.Errorf("unknown route %q (known: %s)", route, strings.Join(RouteNames(), ", "))
		}
		for _, path := range paths {
			if other, taken := claimed[path]; taken {
				return fmt.Errorf("routes %q and %q both claim %s", other, route, path)
			}
			claimed[path] = route
		}
	}
	return nil
}

func splitList(list, separator string) []string {
	var items []string
	for item := range strings.SplitSeq(list, separator) {
		if item = strings.TrimSpace(item); item != "" {
			items = append(items, item)
		}
	}
	return items
}
