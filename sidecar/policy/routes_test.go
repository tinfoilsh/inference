package policy

import (
	"slices"
	"strings"
	"testing"
)

func TestParseRoutes(t *testing.T) {
	routes, err := ParseRoutes("")
	if err != nil || !slices.Equal(routes, DefaultRoutes) {
		t.Fatalf("an empty list = %v, %v; want the defaults", routes, err)
	}
	routes, err = ParseRoutes(" chat , speech ")
	if err != nil || !slices.Equal(routes, []string{RouteChat, RouteSpeech}) {
		t.Fatalf("got %v, %v", routes, err)
	}
	for name, list := range map[string]string{
		"unknown route":         "chat,speach",
		"repeated route":        "chat,chat",
		"two shapes on a path":  "speech,speech-clone",
		"route in another case": "Chat",
	} {
		if _, err := ParseRoutes(list); err == nil {
			t.Errorf("%s: %q was accepted", name, list)
		}
	}
}

func TestParseBackendRoutes(t *testing.T) {
	backends, err := ParseBackendRoutes("qwen3-tts=speech, qwen3-tts-base = speech-clone ,both=chat+speech")
	if err != nil {
		t.Fatal(err)
	}
	want := map[string][]string{
		"qwen3-tts":      {RouteSpeech},
		"qwen3-tts-base": {RouteSpeechClone},
		"both":           {RouteChat, RouteSpeech},
	}
	if len(backends) != len(want) {
		t.Fatalf("got %v", backends)
	}
	for name, routes := range want {
		if !slices.Equal(backends[name], routes) {
			t.Errorf("%s: got %v, want %v", name, backends[name], routes)
		}
	}
	for name, list := range map[string]string{
		"no routes":        "qwen3-tts=",
		"no backend":       "=speech",
		"no separator":     "qwen3-tts",
		"repeated backend": "a=speech,a=chat",
		"unknown route":    "a=speech+tts",
		"clashing routes":  "a=speech+speech-clone",
	} {
		if _, err := ParseBackendRoutes(list); err == nil {
			t.Errorf("%s: %q was accepted", name, list)
		}
	}
}

func TestRealtimeRouteNeedsAServedModelName(t *testing.T) {
	if err := CheckServedModel([]string{RouteChat, RouteRealtime}, ""); err == nil {
		t.Error("the realtime route was accepted without a model name")
	}
	if err := CheckServedModel([]string{RouteRealtime}, "voxtral-mini-4b-realtime"); err != nil {
		t.Error(err)
	}
	if err := CheckServedModel([]string{RouteChat}, ""); err != nil {
		t.Errorf("a route that does not name the model needs no name: %v", err)
	}
}

func TestEveryRouteHasPaths(t *testing.T) {
	for _, name := range RouteNames() {
		if len(RoutePaths(name)) == 0 {
			t.Errorf("route %q opens no path", name)
		}
	}
	if RoutePaths("nope") != nil {
		t.Error("an unknown route must open nothing")
	}
}

func TestModelServerRoutes(t *testing.T) {
	routes, err := Settings{}.ModelServerRoutes()
	if err != nil || routes != nil {
		t.Fatalf("no settings = %v, %v; want the policy off", routes, err)
	}
	routes, err = Settings{Policy: PolicyStrict}.ModelServerRoutes()
	if err != nil || !slices.Equal(routes, DefaultRoutes) {
		t.Fatalf("a strict policy without routes = %v, %v; want the defaults", routes, err)
	}
	routes, err = Settings{Policy: " strict ", Routes: "speech"}.ModelServerRoutes()
	if err != nil || !slices.Equal(routes, []string{RouteSpeech}) {
		t.Fatalf("got %v, %v", routes, err)
	}
	for name, settings := range map[string]Settings{
		"routes without a policy":   {Routes: "chat"},
		"routes with policy off":    {Policy: PolicyOff, Routes: "chat"},
		"unknown policy":            {Policy: "strcit"},
		"unknown route":             {Policy: PolicyStrict, Routes: "speach"},
		"backend routes":            {Policy: PolicyStrict, BackendRoutes: "a=speech"},
		"backend routes, no policy": {BackendRoutes: "a=speech"},
	} {
		if _, err := settings.ModelServerRoutes(); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}

func TestRoutingRoutes(t *testing.T) {
	const backends = "a=http://a:1, b=http://b:2,"
	routes, err := Settings{Backends: backends}.RoutingRoutes()
	if err != nil || routes != nil {
		t.Fatalf("no policy = %v, %v; want the policy off", routes, err)
	}
	routes, err = Settings{Policy: PolicyStrict, RouteBy: RouteBySubdomain, Backends: backends, BackendRoutes: "a=speech,b=speech-clone"}.RoutingRoutes()
	if err != nil || !slices.Equal(routes["a"], []string{RouteSpeech}) || !slices.Equal(routes["b"], []string{RouteSpeechClone}) {
		t.Fatalf("got %v, %v", routes, err)
	}
	for name, settings := range map[string]Settings{
		"backend without routes":       {Policy: PolicyStrict, RouteBy: RouteBySubdomain, Backends: backends, BackendRoutes: "a=speech"},
		"routes for no backend":        {Policy: PolicyStrict, RouteBy: RouteBySubdomain, Backends: backends, BackendRoutes: "a=speech,b=speech,c=speech"},
		"policy without routes":        {Policy: PolicyStrict, RouteBy: RouteBySubdomain, Backends: backends},
		"routes without a policy":      {RouteBy: RouteBySubdomain, Backends: backends, BackendRoutes: "a=speech,b=speech"},
		"routes with policy off":       {Policy: PolicyOff, RouteBy: RouteBySubdomain, Backends: backends, BackendRoutes: "a=speech,b=speech"},
		"unknown policy":               {Policy: "strcit", RouteBy: RouteBySubdomain, Backends: backends, BackendRoutes: "a=speech,b=speech"},
		"unknown route":                {Policy: PolicyStrict, RouteBy: RouteBySubdomain, Backends: backends, BackendRoutes: "a=speech,b=speach"},
		"two shapes for one path":      {Policy: PolicyStrict, RouteBy: RouteBySubdomain, Backends: backends, BackendRoutes: "a=speech+speech-clone,b=speech"},
		"malformed backend routes":     {Policy: PolicyStrict, RouteBy: RouteBySubdomain, Backends: backends, BackendRoutes: "a,b=speech"},
		"malformed backends":           {Policy: PolicyStrict, RouteBy: RouteBySubdomain, Backends: "a,b=http://b:2", BackendRoutes: "a=speech,b=speech"},
		"backend without a URL":        {Policy: PolicyStrict, RouteBy: RouteBySubdomain, Backends: "a=,b=http://b:2", BackendRoutes: "a=speech,b=speech"},
		"repeated backend":             {Policy: PolicyStrict, RouteBy: RouteBySubdomain, Backends: "a=http://a:1,a=http://b:2", BackendRoutes: "a=speech"},
		"backend that is no subdomain": {Policy: PolicyStrict, RouteBy: RouteBySubdomain, Backends: "Qwen3.TTS=http://a:1", BackendRoutes: "Qwen3.TTS=speech"},
		"policy when routing by model": {Policy: PolicyStrict, Backends: backends, BackendRoutes: "a=speech,b=speech"},
		"model server routes":          {Policy: PolicyStrict, RouteBy: RouteBySubdomain, Backends: backends, Routes: "chat", BackendRoutes: "a=speech,b=speech"},
		"model server routes alone":    {Backends: backends, Routes: "chat"},
	} {
		if _, err := settings.RoutingRoutes(); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}

func TestRoutedBackendsAreNamedLikeSubdomainsWhenRoutedByOne(t *testing.T) {
	for name, accepted := range map[string]bool{
		"qwen3-tts":             true,
		"a":                     true,
		"Qwen3-TTS":             false,
		"qwen3.tts":             false,
		"qwen3_tts":             false,
		"-qwen":                 false,
		"qwen-":                 false,
		strings.Repeat("a", 64): false,
	} {
		list := name + "=http://backend:1"
		if _, err := (Settings{RouteBy: RouteBySubdomain, Backends: list}).RoutedBackends(); (err == nil) != accepted {
			t.Errorf("backend %q routed by subdomain: accepted = %v, want %v", name, err == nil, accepted)
		}
		if _, err := (Settings{Backends: list}).RoutedBackends(); err != nil {
			t.Errorf("backend %q routed by model: %v", name, err)
		}
	}
	if _, err := (Settings{}).RoutedBackends(); err == nil {
		t.Error("a routing container without backends was accepted")
	}
	for mode, accepted := range map[string]bool{"": true, RouteByModel: true, " subdomain ": true, "subdomains": false, "host": false} {
		if _, err := (Settings{RouteBy: mode, Backends: "a=http://backend:1"}).RoutedBackends(); (err == nil) != accepted {
			t.Errorf("routing by %q: accepted = %v, want %v", mode, err == nil, accepted)
		}
	}
}

func TestParseBackendsRefusesBadLists(t *testing.T) {
	for _, list := range []string{"", "a", "=http://x:1", "a=x", "a=", "a=http://x:1,a=http://y:1"} {
		if _, err := ParseBackends(list); err == nil {
			t.Errorf("%q was accepted", list)
		}
	}
	backends, err := ParseBackends(" a=http://x:1 ,, b = https://y ")
	if err != nil || len(backends) != 2 || backends[0].Name != "a" || backends[1].Name != "b" || backends[1].URL.Host != "y" {
		t.Errorf("got %v, %v", backends, err)
	}
	if _, err := ParseBackends("a=http://x:1, a =http://y:1"); err == nil {
		t.Error("a name repeated with spaces around it was accepted")
	}
}

func TestOptionsReadTheAcceptedMedia(t *testing.T) {
	for media, want := range map[string][]string{
		"":              DefaultMedia,
		"none":          {},
		" audio ":       {MediaAudio},
		"image,audio":   {MediaImage, MediaAudio},
		"audio , image": {MediaAudio, MediaImage},
	} {
		options, err := Settings{Policy: PolicyStrict, Media: media}.Options()
		if err != nil || !slices.Equal(options.Media, want) {
			t.Errorf("media %q = %v, %v; want %v", media, options.Media, err, want)
		}
	}
	for _, media := range []string{"video", "none,image", "image,image", "Audio", "image audio"} {
		if _, err := (Settings{Policy: PolicyStrict, Media: media}).Options(); err == nil {
			t.Errorf("media %q was accepted", media)
		}
	}
	for name, settings := range map[string]Settings{
		"policy off":     {Media: "audio"},
		"unknown policy": {Policy: "strcit", Media: "audio"},
	} {
		if _, err := settings.Options(); err == nil {
			t.Errorf("%s: accepted", name)
		}
		if _, err := settings.ModelServerRoutes(); err == nil {
			t.Errorf("%s: a model server accepted it", name)
		}
	}
	if _, err := (Settings{Policy: PolicyStrict, Media: "video"}).ModelServerRoutes(); err == nil {
		t.Error("a model server accepted unknown media")
	}
	routing := Settings{Policy: PolicyStrict, RouteBy: RouteBySubdomain, Backends: "a=http://a:1", BackendRoutes: "a=chat", Media: "video"}
	if _, err := routing.RoutingRoutes(); err == nil {
		t.Error("a routing container accepted unknown media")
	}
}

func TestCountingPolicyTakesTheSameSettingsAsAStrictOne(t *testing.T) {
	options, err := Settings{Policy: PolicyCount, Media: "audio"}.Options()
	if err != nil || !options.CountOnly || !slices.Equal(options.Media, []string{MediaAudio}) {
		t.Fatalf("got %+v, %v", options, err)
	}
	if options, err := (Settings{Policy: PolicyStrict}).Options(); err != nil || options.CountOnly {
		t.Fatalf("a strict policy only counts: %+v, %v", options, err)
	}
	routes, err := Settings{Policy: PolicyCount, Routes: "speech"}.ModelServerRoutes()
	if err != nil || !slices.Equal(routes, []string{RouteSpeech}) {
		t.Fatalf("got %v, %v", routes, err)
	}
	backends, err := Settings{Policy: PolicyCount, RouteBy: RouteBySubdomain, Backends: "a=http://a:1", BackendRoutes: "a=speech"}.RoutingRoutes()
	if err != nil || !slices.Equal(backends["a"], []string{RouteSpeech}) {
		t.Fatalf("got %v, %v", backends, err)
	}
	if _, err := (Settings{Policy: PolicyCount, RouteBy: RouteBySubdomain, Backends: "a=http://a:1"}).RoutingRoutes(); err == nil {
		t.Error("a counting policy without routes for a backend was accepted")
	}
}

func TestCacheSaltNeedsAStrictPolicy(t *testing.T) {
	options, err := Settings{Policy: PolicyStrict, CacheSalt: " caller "}.Options()
	if err != nil || !options.CallerSalt {
		t.Fatalf("got %+v, %v", options, err)
	}
	if options, err := (Settings{Policy: PolicyStrict}).Options(); err != nil || options.CallerSalt {
		t.Fatalf("a salt was derived without being asked for: %+v, %v", options, err)
	}
	for name, settings := range map[string]Settings{
		"policy off":      {CacheSalt: CacheSaltCaller},
		"policy counting": {Policy: PolicyCount, CacheSalt: CacheSaltCaller},
		"unknown value":   {Policy: PolicyStrict, CacheSalt: "router"},
	} {
		if _, err := settings.Options(); err == nil {
			t.Errorf("%s: accepted", name)
		}
		if _, err := settings.ModelServerRoutes(); err == nil {
			t.Errorf("%s: a model server accepted it", name)
		}
	}
}

func TestRegexConstraintsCanBeRefused(t *testing.T) {
	for policySpec, regex := range map[string]string{PolicyStrict: " refuse ", PolicyCount: RegexRefuse} {
		options, err := Settings{Policy: policySpec, Regex: regex}.Options()
		if err != nil || !options.RefuseRegex {
			t.Errorf("policy %q: got %+v, %v", policySpec, options, err)
		}
	}
	if options, err := (Settings{Policy: PolicyStrict}).Options(); err != nil || options.RefuseRegex {
		t.Errorf("regex constraints are refused without being asked: %+v, %v", options, err)
	}
	for name, settings := range map[string]Settings{
		"policy off":    {Regex: RegexRefuse},
		"unknown value": {Policy: PolicyStrict, Regex: "allow"},
	} {
		if _, err := settings.Options(); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}

func TestSessionKeyNeedsARealtimeRoute(t *testing.T) {
	const file = "/run/tinfoil/keys/realtime-session/private_key.pem"
	served := Settings{Policy: PolicyStrict, Routes: "transcription,realtime", SessionKey: " " + file + " "}
	if routes, err := served.ModelServerRoutes(); err != nil || len(routes) != 2 {
		t.Errorf("a model server with the realtime route: %v, %v", routes, err)
	}
	if options, err := served.Options(); err != nil || options.RealtimeSessionKey != file {
		t.Errorf("got %+v, %v", options, err)
	}
	routing := Settings{
		Policy: PolicyStrict, RouteBy: RouteBySubdomain, SessionKey: file,
		Backends: "a=http://a:1,b=http://b:2", BackendRoutes: "a=speech,b=transcription+realtime",
	}
	if _, err := routing.RoutingRoutes(); err != nil {
		t.Errorf("a routing container with a realtime backend: %v", err)
	}
	if options, err := (Settings{Policy: PolicyStrict}).Options(); err != nil || options.RealtimeSessionKey != "" {
		t.Errorf("a key without being asked: %+v, %v", options, err)
	}

	routing.BackendRoutes = "a=speech,b=transcription"
	if _, err := routing.RoutingRoutes(); err == nil {
		t.Error("a routing container without a realtime backend: accepted")
	}
	for name, settings := range map[string]Settings{
		"no realtime route": {Policy: PolicyStrict, Routes: "transcription", SessionKey: file},
		"policy off":        {SessionKey: file},
		"a relative path":   {Policy: PolicyStrict, Routes: "realtime", SessionKey: "keys/private_key.pem"},
		"a path with dots":  {Policy: PolicyStrict, Routes: "realtime", SessionKey: "/run/tinfoil/../key.pem"},
	} {
		if _, err := settings.ModelServerRoutes(); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}

func TestOptionsReadTheProcessorArguments(t *testing.T) {
	for list, want := range map[string]map[string][]int64{
		"":                                    nil,
		"max_soft_tokens=70,140,280,560,1120": {"max_soft_tokens": {70, 140, 280, 560, 1120}},
		" max_soft_tokens = 280 , 560 ,":      {"max_soft_tokens": {280, 560}},
		"a=1,b2=-3,4,c_d=0":                   {"a": {1}, "b2": {-3, 4}, "c_d": {0}},
	} {
		for _, mode := range []string{PolicyStrict, PolicyCount} {
			options, err := Settings{Policy: mode, Arguments: list}.Options()
			if err != nil || len(options.ProcessorArguments) != len(want) {
				t.Errorf("policy %s, %q = %v, %v; want %v", mode, list, options.ProcessorArguments, err, want)
			}
			for name, numbers := range want {
				if !slices.Equal(options.ProcessorArguments[name], numbers) {
					t.Errorf("policy %s, %q: %s = %v, want %v", mode, list, name, options.ProcessorArguments[name], numbers)
				}
			}
		}
	}
	for name, list := range map[string]string{
		"a number before a name":   "280,max_soft_tokens=560",
		"a name without a number":  "max_soft_tokens=",
		"a number without a name":  "=280",
		"a name listed twice":      "a=1,b=2,a=3",
		"a number listed twice":    "a=1,2,1",
		"a fraction":               "a=1.0",
		"an exponent":              "a=1e3",
		"a sign that is not kept":  "a=+1",
		"a leading zero":           "a=01",
		"a word":                   "a=many",
		"more than a number holds": "a=9223372036854775808",
		"a name in another case":   "Max_soft_tokens=280",
		"a name with a dash":       "max-soft-tokens=280",
		"a name that is a number":  "1=2",
		"a nested name":            "images_kwargs.max_soft_tokens=280",
	} {
		if _, err := (Settings{Policy: PolicyStrict, Arguments: list}).Options(); err == nil {
			t.Errorf("%s: %q was accepted", name, list)
		}
		if _, err := (Settings{Policy: PolicyStrict, Arguments: list}).ModelServerRoutes(); err == nil {
			t.Errorf("%s: a model server accepted %q", name, list)
		}
	}
	if _, err := (Settings{Arguments: "a=1"}).Options(); err == nil {
		t.Error("processor arguments were accepted with the policy off")
	}
}

func TestOptionsReadTheRefusedTokenProducts(t *testing.T) {
	for list, want := range map[string][]string{
		"":                    nil,
		"chat":                {"chat"},
		" chat , thunderbolt": {"chat", "thunderbolt"},
	} {
		for _, mode := range []string{PolicyStrict, PolicyCount} {
			options, err := Settings{Policy: mode, TokenProducts: list}.Options()
			if err != nil || !slices.Equal(options.RefusedTokenProducts, want) {
				t.Errorf("policy %s, %q = %v, %v; want %v", mode, list, options.RefusedTokenProducts, err, want)
			}
		}
	}
	for _, list := range []string{"Chat", "chat,chat", "chat thunderbolt", "chat;api"} {
		if _, err := (Settings{Policy: PolicyStrict, TokenProducts: list}).Options(); err == nil {
			t.Errorf("%q was accepted", list)
		}
	}
	if _, err := (Settings{TokenProducts: "chat"}).Options(); err == nil {
		t.Error("refused token products were accepted with the policy off")
	}
}
