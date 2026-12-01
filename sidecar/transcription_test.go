package main

import (
	"bytes"
	"io"
	"mime"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"net/textproto"
	"strings"
	"testing"

	"github.com/tinfoilsh/inference/sidecar/policy"
)

const testClip = "RIFF\x24\x00\x00\x00WAVEfmt \x00\xff\xfe\r\n--not-a-boundary\r\n"

type formPart struct {
	name, filename, value string
	header                map[string]string
}

func buildForm(t *testing.T, parts ...formPart) (contentType, body string) {
	t.Helper()
	var buffer bytes.Buffer
	writer := multipart.NewWriter(&buffer)
	for _, part := range parts {
		header := textproto.MIMEHeader{}
		disposition := `form-data; name="` + part.name + `"`
		if part.filename != "" {
			disposition += `; filename="` + part.filename + `"`
		}
		header.Set("Content-Disposition", disposition)
		for name, value := range part.header {
			header.Set(name, value)
		}
		target, err := writer.CreatePart(header)
		if err != nil {
			t.Fatal(err)
		}
		_, _ = io.WriteString(target, part.value)
	}
	if err := writer.Close(); err != nil {
		t.Fatal(err)
	}
	return writer.FormDataContentType(), buffer.String()
}

// transcribe sends an upload through a strict policy; it returns what arrived.
func transcribe(t *testing.T, path, contentType, body string) (status int, forwarded map[string][]string, file *multipart.FileHeader) {
	t.Helper()
	var reached bool
	backend := http.HandlerFunc(func(_ http.ResponseWriter, request *http.Request) {
		reached = true
		if err := request.ParseMultipartForm(transcriptionMaxFormBytes); err != nil {
			t.Errorf("the model server cannot read the forwarded form: %v", err)
			return
		}
		if length := request.Header.Get("Content-Length"); length == "" {
			t.Error("the forwarded form has no length")
		}
		forwarded = request.MultipartForm.Value
		if files := request.MultipartForm.File[fileField]; len(files) == 1 {
			file = files[0]
		}
		if len(request.MultipartForm.File) > 1 {
			t.Errorf("more than one file field was forwarded: %v", request.MultipartForm.File)
		}
	})
	server := httptest.NewServer(withRequestPolicy(backend, newRequestPolicy([]string{policy.RouteTranscription}, modelServer{}, defaultTestOptions)))
	defer server.Close()
	response, err := http.Post(server.URL+path, contentType, strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	response.Body.Close()
	if reached != (response.StatusCode == http.StatusOK) {
		t.Errorf("status %d, but the model server was reached = %v", response.StatusCode, reached)
	}
	return response.StatusCode, forwarded, file
}

func fileContent(t *testing.T, file *multipart.FileHeader) string {
	t.Helper()
	if file == nil {
		t.Fatal("no file was forwarded")
	}
	opened, err := file.Open()
	if err != nil {
		t.Fatal(err)
	}
	defer opened.Close()
	content, _ := io.ReadAll(opened)
	return string(content)
}

func TestTranscriptionForwardsACheckedForm(t *testing.T) {
	contentType, body := buildForm(t,
		formPart{name: "model", value: "whisper-large-v3-turbo"},
		formPart{name: "file", filename: "../../etc/cron.d/job.sh", value: testClip, header: map[string]string{"Content-Type": "text/x-shellscript"}},
		formPart{name: "language", value: "en"},
		formPart{name: "prompt", value: "Names: Zoë, 東京.\r\n--still text"},
		formPart{name: "response_format", value: "verbose_json"},
		formPart{name: "temperature", value: " 0.20 "},
		formPart{name: "seed", value: "0042"},
		formPart{name: "stream", value: "TRUE"},
		formPart{name: granularitiesField, value: "word"},
		formPart{name: granularitiesField, value: "segment"},
	)
	for _, path := range []string{policy.TranscriptionsPath, policy.TranslationsPath} {
		status, forwarded, file := transcribe(t, path, contentType, body)
		if status != http.StatusOK {
			t.Fatalf("%s: status %d", path, status)
		}
		want := map[string][]string{
			"model":            {"whisper-large-v3-turbo"},
			"language":         {"en"},
			"prompt":           {"Names: Zoë, 東京.\r\n--still text"},
			"response_format":  {"verbose_json"},
			"temperature":      {"0.2"},
			"seed":             {"42"},
			"stream":           {"true"},
			granularitiesField: {"word", "segment"},
		}
		if len(forwarded) != len(want) {
			t.Errorf("%s: forwarded fields %v, want %v", path, forwarded, want)
		}
		for name, values := range want {
			if strings.Join(forwarded[name], "|") != strings.Join(values, "|") {
				t.Errorf("%s: field %s forwarded as %q, want %q", path, name, forwarded[name], values)
			}
		}
		if content := fileContent(t, file); content != testClip {
			t.Errorf("%s: the file changed on the way: %q", path, content)
		}
		if file.Filename != "audio" || file.Header.Get("Content-Type") != forwardedFileType {
			t.Errorf("%s: the file was forwarded as %q of type %q", path, file.Filename, file.Header.Get("Content-Type"))
		}
	}
}

func TestTranscriptionReadsUploadsAsClientLibrariesSendThem(t *testing.T) {
	unnamed := map[string]string{"Content-Disposition": `form-data; name="file"; filename=""`}
	cases := map[string][]formPart{
		"empty filename":            {{name: "file", value: testClip, header: unnamed}},
		"binary transfer encoding":  {{name: "file", filename: "a.wav", value: testClip, header: map[string]string{transferEncoding: "binary"}}},
		"transfer encoding of text": {{name: "file", filename: "a.wav", value: testClip}, {name: "model", value: "m", header: map[string]string{transferEncoding: "8BIT"}}},
	}
	for name, parts := range cases {
		t.Run(name, func(t *testing.T) {
			contentType, body := buildForm(t, parts...)
			status, _, file := transcribe(t, policy.TranscriptionsPath, contentType, body)
			if status != http.StatusOK {
				t.Fatalf("status %d", status)
			}
			if content := fileContent(t, file); content != testClip || file.Filename != "audio" || file.Header.Get(transferEncoding) != "" {
				t.Errorf("forwarded %q as %q with headers %v", content, file.Filename, file.Header)
			}
		})
	}
}

func TestTranscriptionRefusesWhatItDoesNotList(t *testing.T) {
	file := formPart{name: "file", filename: "a.wav", value: testClip}
	cases := map[string][]formPart{
		"no file":                    {{name: "model", value: "m"}},
		"file as text":               {{name: "file", value: "http://127.0.0.1:8001/health"}},
		"empty file":                 {{name: "file", filename: "a.wav"}},
		"two files":                  {file, file},
		"second upload":              {file, {name: "file2", filename: "b.wav", value: testClip}},
		"text field as upload":       {file, {name: "prompt", filename: "p.txt", value: "hi"}},
		"unknown field":              {file, {name: "chunking_strategy", value: "auto"}},
		"extension arguments":        {file, {name: "vllm_xargs", value: `{"a":1}`}},
		"beam search":                {file, {name: "use_beam_search", value: "true"}},
		"candidate count":            {file, {name: "n", value: "64"}},
		"location field":             {file, {name: "url", value: "http://127.0.0.1:8001/health"}},
		"repeated field":             {file, {name: "model", value: "a"}, {name: "model", value: "b"}},
		"field in another case":      {file, {name: "Model", value: "a"}},
		"unnamed part":               {file, {name: "", value: "x"}},
		"two names in one part":      {{name: "model\"; name=\"file", filename: "a.wav", value: testClip}},
		"non-finite temperature":     {file, {name: "temperature", value: "nan"}},
		"infinite temperature":       {file, {name: "temperature", value: "inf"}},
		"temperature with units":     {file, {name: "temperature", value: "0.2f"}},
		"fractional seed":            {file, {name: "seed", value: "1.5"}},
		"boolean as a number":        {file, {name: "stream", value: "1"}},
		"boolean as a word":          {file, {name: "stream", value: "yes"}},
		"granularity off the list":   {file, {name: granularitiesField, value: "phoneme"}},
		"granularity without braces": {file, {name: "timestamp_granularities", value: "word"}},
		"oversized field":            {file, {name: "prompt", value: strings.Repeat("a", transcriptionMaxFieldBytes+1)}},
		"field that is not UTF-8":    {file, {name: "prompt", value: "caf\xe9"}},
		"transfer encoding":          {{name: "file", filename: "a.wav", value: "UklGRg==", header: map[string]string{transferEncoding: "base64"}}},
		"transfer encoding of text":  {file, {name: "prompt", value: "caf=C3=A9", header: map[string]string{transferEncoding: "quoted-printable"}}},
		"text field named as a file": {file, {name: "prompt", value: "hi", header: map[string]string{"Content-Disposition": `form-data; name="prompt"; filename=""`}}},
		"too many parts":             append([]formPart{file}, slicesRepeat(formPart{name: granularitiesField, value: "word"}, transcriptionMaxParts)...),
	}
	for name, parts := range cases {
		t.Run(name, func(t *testing.T) {
			contentType, body := buildForm(t, parts...)
			if status, _, _ := transcribe(t, policy.TranscriptionsPath, contentType, body); status != http.StatusBadRequest {
				t.Errorf("status %d, want %d", status, http.StatusBadRequest)
			}
		})
	}
}

func slicesRepeat(part formPart, count int) []formPart {
	parts := make([]formPart, count)
	for index := range parts {
		parts[index] = part
	}
	return parts
}

func TestTranscriptionRefusesFormsItCannotRead(t *testing.T) {
	contentType, body := buildForm(t, formPart{name: "file", filename: "a.wav", value: testClip})
	_, parameters, _ := mime.ParseMediaType(contentType)
	boundary := parameters[boundaryParameter]
	cases := map[string]struct {
		contentType, body string
		status            int
	}{
		"JSON body":              {"application/json", `{"file":"http://127.0.0.1:8001/health"}`, http.StatusUnsupportedMediaType},
		"no boundary":            {"multipart/form-data", body, http.StatusUnsupportedMediaType},
		"url-encoded form":       {"application/x-www-form-urlencoded", "file=x", http.StatusUnsupportedMediaType},
		"mixed multipart":        {"multipart/mixed; boundary=" + boundary, body, http.StatusUnsupportedMediaType},
		"cut off in a part":      {contentType, body[:len(body)-len(boundary)-10], http.StatusBadRequest},
		"other boundary":         {"multipart/form-data; boundary=other", body, http.StatusBadRequest},
		"empty body":             {contentType, "", http.StatusBadRequest},
		"file over the limit":    {contentType, oversizedUpload(t, boundary, transcriptionMaxFileBytes+1), http.StatusRequestEntityTooLarge},
		"form over the limit":    {contentType, strings.Repeat("preamble line\r\n", transcriptionMaxFormBytes/len("preamble line\r\n")+1) + body, http.StatusRequestEntityTooLarge},
		"file at the limit":      {contentType, oversizedUpload(t, boundary, transcriptionMaxFileBytes), http.StatusOK},
		"content after the form": {contentType, body + strings.Repeat("trailing content\r\n", 64<<10), http.StatusBadRequest},
		"line ending after it":   {contentType, body + "\r\n", http.StatusOK},
		"header without colon":   {contentType, "--" + boundary + "\r\nContent-Disposition form-data; name=\"file\"; filename=\"a\"\r\n\r\nx\r\n--" + boundary + "--\r\n", http.StatusBadRequest},
	}
	for name, test := range cases {
		t.Run(name, func(t *testing.T) {
			if status, _, _ := transcribe(t, policy.TranscriptionsPath, test.contentType, test.body); status != test.status {
				t.Errorf("status %d, want %d", status, test.status)
			}
		})
	}
}

// oversizedUpload builds a form whose only part is a file of the given size.
func oversizedUpload(t *testing.T, boundary string, size int) string {
	t.Helper()
	var buffer bytes.Buffer
	writer := multipart.NewWriter(&buffer)
	if err := writer.SetBoundary(boundary); err != nil {
		t.Fatal(err)
	}
	target, err := writer.CreateFormFile(fileField, "a.wav")
	if err != nil {
		t.Fatal(err)
	}
	_, _ = target.Write(make([]byte, size))
	writer.Close()
	return buffer.String()
}
