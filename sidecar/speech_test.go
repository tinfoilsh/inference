package main

import (
	"encoding/base64"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"unicode/utf16"

	"github.com/tinfoilsh/inference/sidecar/policy"
)

const (
	presetSpeechBody = `{"model":"qwen3-tts","input":"Hello there.","voice":"vivian"}`
	referenceClip    = "data:audio/wav;base64,UklGRiQAAABXQVZFZm10IA=="
)

func cloneSpeechBody(extra string) string {
	return `{"model":"qwen3-tts-base","input":"Hello there.","ref_text":"A short clip.","ref_audio":"` + referenceClip + `"` + extra + `}`
}

// speechServer puts one speech route in front of a stub that records bodies.
func speechServer(t *testing.T, route string) (post func(contentType, body string) int, received *[]string) {
	t.Helper()
	received = &[]string{}
	backend := http.HandlerFunc(func(_ http.ResponseWriter, request *http.Request) {
		body, _ := io.ReadAll(request.Body)
		*received = append(*received, string(body))
	})
	handler := withRequestPolicy(backend, newRequestPolicy([]string{route}, modelServer{}, defaultTestOptions))
	post = func(contentType, body string) int {
		request := httptest.NewRequest(http.MethodPost, policy.SpeechPath, strings.NewReader(body))
		request.Header.Set("Content-Type", contentType)
		recorder := httptest.NewRecorder()
		handler.ServeHTTP(recorder, request)
		return recorder.Code
	}
	return post, received
}

func utf16Bytes(text string, bigEndian bool) string {
	var encoded strings.Builder
	for _, unit := range utf16.Encode([]rune(text)) {
		high, low := byte(unit>>8), byte(unit)
		if bigEndian {
			encoded.WriteByte(high)
			encoded.WriteByte(low)
		} else {
			encoded.WriteByte(low)
			encoded.WriteByte(high)
		}
	}
	return encoded.String()
}

func TestSpeechAdmitsOrdinaryRequestsUnchanged(t *testing.T) {
	longest := strings.Repeat("a", speechMaxInputCharacters)
	widest := strings.Repeat("語", speechMaxInputCharacters/speechWideCharacterWeight)
	cases := map[string]struct{ route, body string }{
		"preset voice":         {policy.RouteSpeech, presetSpeechBody},
		"voice object":         {policy.RouteSpeech, `{"input":"hi","voice":{"id":"ryan"}}`},
		"every plain field":    {policy.RouteSpeech, `{"model":"voxtral-tts","input":"hi","voice":"casual_male","instructions":"calm","response_format":"mp3","speed":1.25,"stream":true,"stream_format":"audio","sample_rate":24000,"language":"English","max_new_tokens":2048,"task_type":"CustomVoice"}`},
		"null optional fields": {policy.RouteSpeech, `{"input":"hi","voice":null,"instructions":null,"task_type":null}`},
		"slowest speed":        {policy.RouteSpeech, `{"input":"hi","voice":"vivian","speed":0.25,"response_format":"opus","stream_format":"sse"}`},
		"fastest speed":        {policy.RouteSpeech, `{"input":"hi","voice":"vivian","speed":4,"response_format":"flac"}`},
		"wav format":           {policy.RouteSpeech, `{"input":"hi","voice":"vivian","response_format":"wav"}`},
		"pcm format":           {policy.RouteSpeech, `{"input":"hi","voice":"vivian","response_format":"pcm"}`},
		"longest input":        {policy.RouteSpeech, `{"input":"` + longest + `","voice":"vivian"}`},
		"longest wide input":   {policy.RouteSpeech, `{"input":"` + widest + `","voice":"vivian"}`},
		"cloned voice":         {policy.RouteSpeechClone, cloneSpeechBody(`,"task_type":"Base","x_vector_only_mode":false`)},
	}
	for name, test := range cases {
		t.Run(name, func(t *testing.T) {
			post, received := speechServer(t, test.route)
			if status := post("application/json", test.body); status != http.StatusOK {
				t.Fatalf("status %d", status)
			}
			if len(*received) != 1 || (*received)[0] != test.body {
				t.Fatalf("the body changed on the way: %q", *received)
			}
		})
	}
}

func TestSpeechRefusesWhatItDoesNotList(t *testing.T) {
	remote := `"http://whisper-large-v3-turbo:8001/health"`
	cases := map[string]struct{ route, body string }{
		"input too long":                 {policy.RouteSpeech, `{"input":"` + strings.Repeat("a", speechMaxInputCharacters+1) + `"}`},
		"wide input too long":            {policy.RouteSpeech, `{"input":"` + strings.Repeat("語", speechMaxInputCharacters/speechWideCharacterWeight+1) + `"}`},
		"no input":                       {policy.RouteSpeech, `{"voice":"vivian"}`},
		"input of another type":          {policy.RouteSpeech, `{"input":["hi"],"voice":"vivian"}`},
		"null input":                     {policy.RouteSpeech, `{"input":null,"voice":"vivian"}`},
		"reference audio on preset":      {policy.RouteSpeech, `{"input":"hi","ref_audio":"` + referenceClip + `"}`},
		"null reference on preset":       {policy.RouteSpeech, `{"input":"hi","ref_audio":null}`},
		"reference text on preset":       {policy.RouteSpeech, `{"input":"hi","ref_text":"t"}`},
		"embedding on preset":            {policy.RouteSpeech, `{"input":"hi","speaker_embedding":[0.1,0.2]}`},
		"cloning task on preset":         {policy.RouteSpeech, `{"input":"hi","voice":"vivian","task_type":"Base"}`},
		"task of another type":           {policy.RouteSpeech, `{"input":"hi","voice":"vivian","task_type":["Base"]}`},
		"references alias":               {policy.RouteSpeech, `{"input":"hi","references":[{"audio_path":` + remote + `,"text":"t"}]}`},
		"stream as a number":             {policy.RouteSpeech, `{"input":"hi","voice":"vivian","stream":1}`},
		"stream as a string":             {policy.RouteSpeech, `{"input":"hi","voice":"vivian","stream":"false"}`},
		"token count as a string":        {policy.RouteSpeech, `{"input":"hi","voice":"vivian","max_new_tokens":"100"}`},
		"fractional token count":         {policy.RouteSpeech, `{"input":"hi","voice":"vivian","max_new_tokens":1.5}`},
		"sample rate out of range":       {policy.RouteSpeech, `{"input":"hi","voice":"vivian","sample_rate":96000000}`},
		"speed under the range":          {policy.RouteSpeech, `{"input":"hi","voice":"vivian","speed":0.2}`},
		"speed over the range":           {policy.RouteSpeech, `{"input":"hi","voice":"vivian","speed":4.5}`},
		"negative speed":                 {policy.RouteSpeech, `{"input":"hi","voice":"vivian","speed":-1}`},
		"speed as a string":              {policy.RouteSpeech, `{"input":"hi","voice":"vivian","speed":"1"}`},
		"unknown audio format":           {policy.RouteSpeech, `{"input":"hi","voice":"vivian","response_format":"aac"}`},
		"audio format in upper case":     {policy.RouteSpeech, `{"input":"hi","voice":"vivian","response_format":"WAV"}`},
		"audio format as a list":         {policy.RouteSpeech, `{"input":"hi","voice":"vivian","response_format":["wav"]}`},
		"unknown stream format":          {policy.RouteSpeech, `{"input":"hi","voice":"vivian","stream_format":"raw"}`},
		"unknown stream format on clone": {policy.RouteSpeechClone, cloneSpeechBody(`,"stream_format":"raw"`)},
		"voice object with more keys":    {policy.RouteSpeech, `{"input":"hi","voice":{"id":"ryan","url":` + remote + `}}`},
		"preset task on clone":           {policy.RouteSpeechClone, cloneSpeechBody(`,"task_type":"CustomVoice"`)},
		"remote reference":               {policy.RouteSpeechClone, `{"input":"hi","ref_text":"t","ref_audio":` + remote + `}`},
		"local reference":                {policy.RouteSpeechClone, `{"input":"hi","ref_text":"t","ref_audio":"file:///etc/hostname"}`},
		"reference list":                 {policy.RouteSpeechClone, `{"input":"hi","ref_text":"t","ref_audio":["` + referenceClip + `"]}`},
		"reference that is not base64":   {policy.RouteSpeechClone, `{"input":"hi","ref_text":"t","ref_audio":"data:audio/wav;base64,not base64!"}`},
		"reference without the marker":   {policy.RouteSpeechClone, `{"input":"hi","ref_text":"t","ref_audio":"data:audio/wav,UklGRg=="}`},
		"reference with a parameter":     {policy.RouteSpeechClone, `{"input":"hi","ref_text":"t","ref_audio":"data:audio/wav;x=1;base64,UklGRg=="}`},
		"reference in upper case":        {policy.RouteSpeechClone, `{"input":"hi","ref_text":"t","ref_audio":"DATA:audio/wav;base64,UklGRg=="}`},
		"reference with leading space":   {policy.RouteSpeechClone, `{"input":"hi","ref_text":"t","ref_audio":" http://127.0.0.1:8505/health"}`},
		"second reference":               {policy.RouteSpeechClone, cloneSpeechBody(`,"ref_audio_2":"` + referenceClip + `"`)},
		"embedding on clone":             {policy.RouteSpeechClone, cloneSpeechBody(`,"speaker_embedding":[[0.1,0.2]]`)},
		"reference codes":                {policy.RouteSpeechClone, cloneSpeechBody(`,"ref_audio_codes":[[1,2]]`)},
		"repeated key":                   {policy.RouteSpeech, `{"input":"hi","voice":"vivian","input":"` + strings.Repeat("a", speechMaxInputCharacters+1) + `"}`},
		"trailing document":              {policy.RouteSpeech, presetSpeechBody + `{"ref_audio":` + remote + `}`},
		"non-finite number":              {policy.RouteSpeech, `{"input":"hi","voice":"vivian","speed":NaN}`},
		"non-finite number as a new key": {policy.RouteSpeech, `{"input":"hi","voice":"vivian","zz":Infinity}`},
		"byte order mark":                {policy.RouteSpeech, "\xef\xbb\xbf" + presetSpeechBody},
		"UTF-16 little endian":           {policy.RouteSpeech, utf16Bytes(presetSpeechBody, false)},
		"UTF-16 big endian":              {policy.RouteSpeech, utf16Bytes(presetSpeechBody, true)},
		"UTF-16 with a byte order mark":  {policy.RouteSpeech, "\xff\xfe" + utf16Bytes(presetSpeechBody, false)},
		"invalid UTF-8":                  {policy.RouteSpeech, "{\"input\":\"hi\xff\",\"voice\":\"vivian\"}"},
		"not an object":                  {policy.RouteSpeech, `[` + presetSpeechBody + `]`},
		"empty body":                     {policy.RouteSpeech, ``},
	}
	for name, test := range cases {
		t.Run(name, func(t *testing.T) {
			post, received := speechServer(t, test.route)
			if status := post("application/json", test.body); status != http.StatusBadRequest {
				t.Errorf("status %d, want %d", status, http.StatusBadRequest)
			}
			if len(*received) != 0 {
				t.Errorf("the body reached the speech server: %q", *received)
			}
		})
	}
}

func TestSpeechLeavesOutFieldsItDoesNotList(t *testing.T) {
	remote := `"http://whisper-large-v3-turbo:8001/health"`
	cases := map[string]struct{ route, body, forwarded string }{
		"seed":                {policy.RouteSpeech, `{"input":"hi","voice":"vivian","seed":7}`, `{"input":"hi","voice":"vivian"}`},
		"speaker alias":       {policy.RouteSpeech, `{"speaker":"vivian","input":"hi"}`, `{"input":"hi"}`},
		"engine parameters":   {policy.RouteSpeech, `{"input":"hi","extra_params":{"tts_local_seed":"x"},"voice":"vivian"}`, `{"input":"hi","voice":"vivian"}`},
		"key in another case": {policy.RouteSpeech, `{"input":"hi","Ref_Audio":` + remote + `}`, `{"input":"hi"}`},
		"several":             {policy.RouteSpeech, `{"user":"u","input":"hi","non_streaming_mode":true,"speed":1.5,"word_timestamps":false}`, `{"input":"hi","speed":1.5}`},
		"on a cloned voice":   {policy.RouteSpeechClone, cloneSpeechBody(`,"seed":7`), cloneSpeechBody(``)},
	}
	for name, test := range cases {
		t.Run(name, func(t *testing.T) {
			post, received := speechServer(t, test.route)
			if status := post("application/json", test.body); status != http.StatusOK {
				t.Fatalf("status %d", status)
			}
			if len(*received) != 1 || (*received)[0] != test.forwarded {
				t.Fatalf("forwarded %q, want %q", *received, test.forwarded)
			}
		})
	}
}

func TestSpeechNamesTheDocumentedCodeForLongInput(t *testing.T) {
	handler := withRequestPolicy(http.NotFoundHandler(), newRequestPolicy([]string{policy.RouteSpeech}, modelServer{}, defaultTestOptions))
	request := httptest.NewRequest(http.MethodPost, policy.SpeechPath, strings.NewReader(`{"input":"`+strings.Repeat("a", speechMaxInputCharacters+1)+`"}`))
	request.Header.Set("Content-Type", "application/json")
	recorder := httptest.NewRecorder()
	handler.ServeHTTP(recorder, request)
	if body := recorder.Body.String(); recorder.Code != http.StatusBadRequest || !strings.Contains(body, `"code":"string_above_max_length"`) || !strings.Contains(body, `"param":"input"`) {
		t.Fatalf("status %d, body %s", recorder.Code, body)
	}
}

func TestSpeechBoundsTheBodyAndItsType(t *testing.T) {
	post, received := speechServer(t, policy.RouteSpeech)
	oversized := `{"input":"hi","voice":"` + strings.Repeat("v", speechMaxBodyBytes) + `"}`
	if status := post("application/json", oversized); status != http.StatusRequestEntityTooLarge {
		t.Errorf("oversized body: status %d", status)
	}
	for _, contentType := range []string{"application/vnd.speech+json", "text/plain", ""} {
		if status := post(contentType, presetSpeechBody); status != http.StatusUnsupportedMediaType {
			t.Errorf("content type %q: status %d", contentType, status)
		}
	}
	if len(*received) != 0 {
		t.Fatalf("refused bodies reached the speech server: %q", *received)
	}

	clip := "data:audio/wav;base64," + base64.StdEncoding.EncodeToString(make([]byte, speechMaxBodyBytes))
	body := `{"input":"hi","ref_text":"t","ref_audio":"` + clip + `"}`
	post, received = speechServer(t, policy.RouteSpeechClone)
	if status := post("application/json", body); status != http.StatusOK || len(*received) != 1 {
		t.Errorf("a reference clip larger than a preset body: status %d", status)
	}
}

func TestSpeechInputLengthWeighsWideCharacters(t *testing.T) {
	for text, want := range map[string]int{
		"":         0,
		"hello":    5,
		"héllo":    5,
		"你好":       2 * speechWideCharacterWeight,
		"こんにちは":    5 * speechWideCharacterWeight,
		"안녕":       2 * speechWideCharacterWeight,
		"hi 你好 ok": 6 + 2*speechWideCharacterWeight,
	} {
		if got := speechInputLength(text); got != want {
			t.Errorf("%q: length %d, want %d", text, got, want)
		}
	}
}
